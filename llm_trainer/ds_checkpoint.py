import os
from glob import glob
from typing import Optional
import shutil

import torch
from torch import nn

from .tools import TrainerTools

try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
except: ...

"""
函数	功能	是否加载模型到内存	是否保存到文件 主要用途
get_fp32_state_dict_from_zero_checkpoint	从 ZeRO 检查点提取 FP32 状态字典	否	否	获取模型权重，用于推理、迁移等
load_state_dict_from_zero_checkpoint	从 ZeRO 检查点加载模型和优化器状态	是	否	恢复训练状态，继续训练
convert_zero_checkpoint_to_fp32_state_dict	将 ZeRO 检查点转换为独立的 FP32 状态字典文件	否	是	创建可移植的 FP32 权重文件，用于部署、分享等
"""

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
        if extra_module is not None:
            extra_path = os.path.join(ckpt_dir, "extra_module_state_dict.pt")
            extra_tmp_path = f"{extra_path}.tmp"
            torch.save(extra_module.state_dict(), extra_tmp_path)
            os.replace(extra_tmp_path, extra_path)

        # 最多保存多少checkpoint，默认为2，且至少保留 1 份防止误删刚保存的最新目录
        max_to_keep = max(1, int(os.environ.get('CKPT_MAX_TO_KEEP', '2')))
        # 批量清理超出保留数量的历史checkpoint
        ckpt_paths = sorted(glob(os.path.join(ckpt_dir, "global_*")), key=os.path.getmtime)
        if len(ckpt_paths) > max_to_keep:
            for old_ckpt in ckpt_paths[:-max_to_keep]:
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

    # 包括model、optimizer等状态
    if os.path.exists(ckpt_dir):
        model.load_checkpoint(
            load_dir=ckpt_dir,
            load_module_only=load_module_only
        )

        path = os.path.join(ckpt_dir, "extra_module_state_dict.pt")
        if extra_module is not None and os.path.exists(path):
            state = torch.load(path, map_location=TrainerTools().parallel.device, weights_only=True)
            extra_module.load_state_dict(state)

