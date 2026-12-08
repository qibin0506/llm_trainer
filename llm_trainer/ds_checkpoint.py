import os
from glob import glob
from typing import Optional
import shutil

import torch
import torch.distributed as dist
from torch import nn

from .tools import TrainerTools

try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
except Exception: ...

"""
函数	功能	是否加载模型到内存	是否保存到文件 主要用途
get_fp32_state_dict_from_zero_checkpoint	从 ZeRO 检查点提取 FP32 状态字典	否	否	获取模型权重，用于推理、迁移等
load_state_dict_from_zero_checkpoint	从 ZeRO 检查点加载模型和优化器状态	是	否	恢复训练状态，继续训练
convert_zero_checkpoint_to_fp32_state_dict	将 ZeRO 检查点转换为独立的 FP32 状态字典文件	否	是	创建可移植的 FP32 权重文件，用于部署、分享等
"""

def _ckpt_sort_key(path: str):
    base = os.path.basename(path)
    step = -1
    if base.startswith("global_step"):
        step_str = base[len("global_step"):]
        if step_str.isdigit():
            step = int(step_str)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    return (mtime, step)


def _save_ds_checkpoint(
        model: nn.Module,
        extra_module: Optional[nn.Module] = None,
        checkpoint_path: Optional[str] = None
):
    assert isinstance(model, DeepSpeedEngine)

    if checkpoint_path:
        ckpt_dir = checkpoint_path
    else:
        ckpt_dir = os.environ.get('CHECKPOINT_DIR', './checkpoints')

    # 包括model、optimizer等状态。直接执行保存，避免静默吞异常导致多卡集合通信死锁
    model.save_checkpoint(save_dir=ckpt_dir)

    # 只在main rank上执行
    if TrainerTools().parallel.is_main_process:
        # 最多保存多少checkpoint，默认为2，且至少保留 1 份防止误删刚保存的最新目录
        max_to_keep = max(1, int(os.environ.get('CKPT_MAX_TO_KEEP', '2')))
        latest_tag = None
        latest_file = os.path.join(ckpt_dir, "latest")
        if os.path.isfile(latest_file):
            try:
                with open(latest_file, "r", encoding="utf-8") as lf:
                    latest_tag = lf.read().strip() or None
            except OSError: ...

        if extra_module is not None:
            extra_state_dict = extra_module.state_dict()
            target_paths = [os.path.join(ckpt_dir, "extra_module_state_dict.pt")]
            if latest_tag:
                tag_dir = os.path.join(ckpt_dir, latest_tag)
                if os.path.isdir(tag_dir):
                    target_paths.insert(0, os.path.join(tag_dir, "extra_module_state_dict.pt"))
            for extra_path in target_paths:
                extra_tmp_path = f"{extra_path}.tmp"
                torch.save(extra_state_dict, extra_tmp_path)
                os.replace(extra_tmp_path, extra_path)

        # 优先保留 latest 指向的最新目录，其余目录按 mtime（同 mtime 按步数）保留至多 max_to_keep - 1 份，
        # 既防止复用目录时误删本次运行的低步数目录，又严格遵守 CKPT_MAX_TO_KEEP 上限
        all_ckpts = [p for p in glob(os.path.join(ckpt_dir, "global_*")) if os.path.isdir(p)]
        latest_paths = [p for p in all_ckpts if latest_tag and os.path.basename(p) == latest_tag]
        other_ckpts = sorted(
            [p for p in all_ckpts if not (latest_tag and os.path.basename(p) == latest_tag)],
            key=_ckpt_sort_key
        )
        keep_others = max(0, max_to_keep - len(latest_paths))
        to_remove = other_ckpts[:max(0, len(other_ckpts) - keep_others)]
        for old_ckpt in to_remove:
            try:
                shutil.rmtree(old_ckpt)
            except OSError: ...

    TrainerTools().parallel.wait('remove old ds checkpoint')


def _load_ds_checkpoint(
        model: nn.Module,
        load_module_only: bool = False,
        extra_module: Optional[nn.Module] = None,
        checkpoint_path: Optional[str] = None
):
    assert isinstance(model, DeepSpeedEngine)
    if checkpoint_path:
        ckpt_dir = checkpoint_path
    else:
        ckpt_dir = os.environ.get('CHECKPOINT_DIR', './checkpoints')

    # 由主进程统一判定是否存在可加载的 DeepSpeed 检查点并广播给所有 rank，防止非共享存储下死锁
    should_load = False
    load_tag: Optional[str] = None
    if TrainerTools().parallel.is_main_process and os.path.exists(ckpt_dir):
        latest_file = os.path.join(ckpt_dir, "latest")
        if os.path.isfile(latest_file):
            try:
                with open(latest_file, "r", encoding="utf-8") as lf:
                    load_tag = lf.read().strip() or None
            except OSError:
                load_tag = None
            if load_tag is not None:
                should_load = True

        if load_tag is None:
            global_dirs = [p for p in glob(os.path.join(ckpt_dir, "global_*")) if os.path.isdir(p)]
            if global_dirs:
                global_dirs.sort(key=_ckpt_sort_key)
                load_tag = os.path.basename(global_dirs[-1])
                should_load = True

    if TrainerTools().parallel.world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        payload = [should_load, load_tag]
        torch.distributed.broadcast_object_list(payload, src=0)
        should_load = bool(payload[0])
        load_tag = payload[1]

    # 包括model、optimizer等状态
    if should_load:
        load_path, _ = model.load_checkpoint(
            load_dir=ckpt_dir,
            tag=load_tag,
            load_module_only=load_module_only
        )
        if load_path is None:
            raise RuntimeError(
                f"DeepSpeed failed to load checkpoint from '{ckpt_dir}' (tag={load_tag}). "
                "Aborting to prevent resuming with uninitialized model weights."
            )

        if not load_module_only and extra_module is not None:
            extra_state = None
            if TrainerTools().parallel.is_main_process:
                candidate_paths = []
                if load_tag:
                    candidate_paths.append(os.path.join(ckpt_dir, load_tag, "extra_module_state_dict.pt"))
                candidate_paths.append(os.path.join(ckpt_dir, "extra_module_state_dict.pt"))
                for path in candidate_paths:
                    if os.path.exists(path):
                        extra_state = torch.load(path, map_location="cpu", weights_only=True)
                        break

            if TrainerTools().parallel.world_size > 1 and dist.is_available() and dist.is_initialized():
                state_list = [extra_state]
                dist.broadcast_object_list(state_list, src=0)
                extra_state = state_list[0]

            if extra_state is not None:
                extra_module.load_state_dict(extra_state)

