from typing import Optional, Tuple, List, Dict, Any
import os
import copy
import gc
import math
import importlib.metadata
from packaging import version
from itertools import islice
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from llm_model import LlmModel, ModelConfig

from .parallel import DsParallel
from .tools import TrainerTools
from .partition_utils import unwrap_model_for_generation
from .generate_utils import generate
from .log import Logger, _get_log_dir
from .train_configs import TrainConfig, GenerationService, OptimConfig
from .scheduler import LRScheduler, WarmupCosineAnnealingLRScheduler, NoneLRScheduler
from .checkpoint import (
    load_checkpoint,
    save_checkpoint,
    load_steps,
    save_steps,
    restore_rng_state_dict
)
from .utils import (
    default_seed,
    set_seed,
    autocast,
    is_bf16_supported,
    is_fp16_supported,
    empty_cache,
    _build_deepspeed_kwargs,
    _build_data_loader_config
)
from .muon import MuonWithAdamW, _get_ds_muon


class BaseTrainer:
    """
        BaseTrainer

        Args:
            train_config:
                - 全局训练配置类，包含模型配置、优化器、调度器以及特定算法配置（如 DPO、PPO、GRPO 等）。

            eval_prompts:
                - 用于评估阶段生成测试的文本提示词列表。
                - 长度为 [num_eval_prompts] 的字符串列表。

            generation_service:
                - 外部自定义生成服务接口

            gradient_accumulation_steps:
                - 梯度累积步数，用于通过累积多批数据的梯度来模拟更大的 Global Batch Size。

            return_logits:
                - 模型forward的时候是否返回logits
        """
    def __init__(
            self,
            *,
            train_config: TrainConfig,
            eval_prompts: List[str],
            generation_service: Optional[GenerationService] = None,
            gradient_accumulation_steps: int = 1,
            return_logits: bool = True
    ):
        set_seed(default_seed)

        self.is_ds = isinstance(TrainerTools().parallel, DsParallel)
        self.train_config: TrainConfig = train_config
        self.eval_prompts = eval_prompts
        self.generation_service = generation_service
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.return_logits = return_logits

        self.eval_idx = -1
        self.resume_epoch = 0
        self.resume_file_idx = 0
        self.resume_batch_idx = 0
        self.resume_rng_state: Optional[dict] = None
        self.resume_dataloader_rng_state: Optional[torch.Tensor] = None

        self.logger = Logger('log.txt')

        self.parallel_kwargs, self.data_loader_kwargs, self.sampler_kwargs = self._convert_train_args()
        # initialize a GradScaler. If enabled=False scaler is a no-op
        self._init_scaler()

        # 注意：学习率要根据GPU的数量进行倍增：
        # 在训练的过程中，损失梯度决定下降的方向，学习率决定下降的步长。如果有两块gpu，前进的综合步长为：平均学习率*2
        initial_lr = train_config.optim_config.initial_lr

        self.train_model, self.optimizer = self._init_train_model_and_optim(initial_lr)
        self.lr_scheduler = self._init_lr_scheduler(initial_lr, self.optimizer)

        set_seed(default_seed + TrainerTools().parallel.global_rank)

        self._load_train_model_checkpoint()
        self._apply_restore_ckpt()

        if TrainerTools().parallel.is_main_process:
            Logger.std_log(f'parallel_kwargs={self.parallel_kwargs}')
            Logger.std_log(f'data_loader_kwargs={self.data_loader_kwargs}')
            Logger.std_log(f'sampler_kwargs={self.sampler_kwargs}')

    def _init_scaler(self):
        device_type = TrainerTools().parallel.device_type
        enable_scaler = (
            TrainerTools().use_amp
            and device_type not in ('cpu', 'mps')
            and (
                TrainerTools().compute_dtype == 'fp16'
                or (
                    TrainerTools().compute_dtype == 'auto'
                    and not is_bf16_supported()
                    and is_fp16_supported()
                )
            )
        )
        try:
            self.scaler = torch.amp.GradScaler(device=device_type, enabled=enable_scaler)
        except (AttributeError, TypeError, ValueError):
            if device_type == 'mlu' and hasattr(torch, 'mlu') and hasattr(torch.mlu, 'amp'):
                self.scaler = torch.mlu.amp.GradScaler(enabled=enable_scaler)
            elif device_type == 'npu' and hasattr(torch, 'npu') and hasattr(torch.npu, 'amp'):
                self.scaler = torch.npu.amp.GradScaler(enabled=enable_scaler)
            elif device_type == 'mps' or device_type == 'cpu':
                self.scaler = torch.cuda.amp.GradScaler(enabled=False)
            else:
                self.scaler = torch.cuda.amp.GradScaler(enabled=enable_scaler)

    def _new_model_context(self, parallel_kwargs):
        if self.is_ds and parallel_kwargs and 'zero_optimization' in parallel_kwargs:
            stage = parallel_kwargs["zero_optimization"].get("stage", 0)
            if stage == 3:
                import deepspeed
                return deepspeed.zero.Init(config_dict_or_path=parallel_kwargs)

        return nullcontext()

    def _new_model(self, train_config: TrainConfig):
        return LlmModel(train_config.model_config)

    def _load_external_weights(
            self,
            model: torch.nn.Module,
            weights_path: str,
            prefixes: Optional[List[str]] = None,
            exclude_prefixes: Optional[List[str]] = None
    ):
        max_elements_per_chunk = int(os.environ.get('LOAD_WEIGHTS_MAX_ELEMENTS_PER_CHUNK', 100_000_000))
        ignored_metadata_files = {'steps.pt', 'extra_module_state_dict.pt'}

        if TrainerTools().parallel.is_main_process:
            Logger.std_log(f"Loading external weights from {weights_path} ...")

        if os.path.isfile(weights_path):
            files = [weights_path]
        elif os.path.isdir(weights_path):
            entries = os.listdir(weights_path)
            st_files = [
                f for f in entries
                if f.endswith('.safetensors') and os.path.isfile(os.path.join(weights_path, f))
            ]
            if st_files:
                files = [os.path.join(weights_path, f) for f in st_files]
            else:
                pt_files = [
                    f for f in entries
                    if f.endswith(('.bin', '.pt', '.pth'))
                    and f not in ignored_metadata_files
                    and os.path.isfile(os.path.join(weights_path, f))
                ]
                files = [os.path.join(weights_path, f) for f in pt_files]

            if not files:
                has_ds_ckpt = (
                    os.path.isfile(os.path.join(weights_path, 'latest'))
                    or any(
                        f.startswith('global_step') and os.path.isdir(os.path.join(weights_path, f))
                        for f in entries
                    )
                )
                if has_ds_ckpt:
                    raise ValueError(
                        f"'{weights_path}' appears to be a DeepSpeed ZeRO checkpoint directory "
                        "(contains 'latest' or 'global_step*' subdirectories) without consolidated weight files. "
                        "Please convert it first (e.g. via `zero_to_fp32.py` or "
                        "`deepspeed.utils.zero_to_fp32.convert_zero_checkpoint_to_fp32_state_dict`) "
                        "and pass the exported weight file."
                    )
        else:
            raise ValueError(f"Invalid weight_path: {weights_path}")

        if not files:
            raise FileNotFoundError(f"No valid weight files (.safetensors, .bin, .pt, .pth) found in {weights_path}")

        files.sort()

        is_zero3 = False
        try:
            import deepspeed
            if isinstance(model, deepspeed.DeepSpeedEngine):
                if hasattr(model, "zero_optimization_stage") and model.zero_optimization_stage() == 3:
                    is_zero3 = True
            elif any(hasattr(p, 'ds_id') for p in model.parameters()):
                is_zero3 = True
        except ImportError: ...

        target_model = model.module if hasattr(model, 'module') else model
        param_name_to_id = {name: id(p) for name, p in target_model.named_parameters(remove_duplicate=False)}
        total_unique_params = len(set(param_name_to_id.values()))
        buffer_names = {name for name, _ in target_model.named_buffers()}
        loaded_param_ids = set()

        for f in files:
            state_dict = {}
            if (not is_zero3) or TrainerTools().parallel.is_main_process:
                if f.endswith('.safetensors'):
                    try:
                        from safetensors.torch import load_file
                    except ImportError:
                        raise ImportError("Please install safetensors: pip install safetensors")
                    state_dict = load_file(f, device="cpu")
                else:
                    loaded_obj = torch.load(f, map_location="cpu", weights_only=True)
                    if isinstance(loaded_obj, dict) and 'model_state_dict' in loaded_obj:
                        loaded_obj = loaded_obj['model_state_dict']
                    if isinstance(loaded_obj, dict):
                        state_dict = {k: v for k, v in loaded_obj.items() if isinstance(v, torch.Tensor)}
                    else:
                        state_dict = {}

            if any(k.startswith('module.') for k in state_dict):
                state_dict = {
                    (k[len('module.'):] if k.startswith('module.') else k): v
                    for k, v in state_dict.items()
                }

            if exclude_prefixes:
                state_dict = {
                    k: v for k, v in state_dict.items()
                    if not any(k.startswith(ex) for ex in exclude_prefixes)
                }

            if prefixes:
                mapped_state_dict = dict(state_dict)
                for k, v in state_dict.items():
                    for prefix in prefixes:
                        if prefix:
                            mapped_state_dict.setdefault(prefix + k, v)
                            if k.startswith(prefix):
                                mapped_state_dict.setdefault(k[len(prefix):], v)
                state_dict = mapped_state_dict

            valid_keys = []
            if TrainerTools().parallel.is_main_process:
                valid_keys = list(state_dict.keys())

            if TrainerTools().parallel.world_size > 1:
                object_list = [valid_keys]
                torch.distributed.broadcast_object_list(object_list, src=0)
                valid_keys = object_list[0]

            valid_keys_set = set(valid_keys)

            if is_zero3:
                import deepspeed
                chunk_params = []
                chunk_names = []
                current_elements = 0

                def _flush_chunk():
                    nonlocal chunk_params, chunk_names, current_elements
                    if not chunk_params:
                        return

                    with deepspeed.zero.GatheredParameters(chunk_params, modifier_rank=0):
                        if TrainerTools().parallel.is_main_process:
                            for n, p in zip(chunk_names, chunk_params):
                                if n in state_dict:
                                    p.data.copy_(state_dict[n].to(p.device, dtype=p.dtype))

                    # GatheredParameters 仅同步带 ds_id 的 ZeRO-3 分片参数；普通参数需手动跨 rank 广播
                    if TrainerTools().parallel.world_size > 1:
                        for p in chunk_params:
                            if not hasattr(p, 'ds_id'):
                                orig_dtype = p.dtype
                                if orig_dtype == torch.bool:
                                    comm_dtype = torch.uint8
                                elif orig_dtype == torch.bfloat16 and dist.get_backend() == 'gloo':
                                    comm_dtype = torch.float32
                                else:
                                    comm_dtype = orig_dtype
                                tmp_tensor = p.data.to(device=TrainerTools().parallel.device, dtype=comm_dtype).contiguous()
                                torch.distributed.broadcast(tmp_tensor, src=0)
                                p.data.copy_(tmp_tensor.to(device=p.device, dtype=orig_dtype, non_blocking=False))

                    chunk_params.clear()
                    chunk_names.clear()
                    current_elements = 0

                with torch.no_grad():
                    for name, param in target_model.named_parameters(remove_duplicate=False):
                        param_id = id(param)
                        if param_id in loaded_param_ids:
                            continue
                        if name in valid_keys_set:
                            chunk_params.append(param)
                            chunk_names.append(name)
                            loaded_param_ids.add(param_id)
                            current_elements += getattr(param, 'ds_numel', param.numel())

                            if current_elements >= max_elements_per_chunk:
                                _flush_chunk()

                    _flush_chunk()

                    for name, buf in target_model.named_buffers():
                        if name in valid_keys_set:
                            if TrainerTools().parallel.is_main_process:
                                buf.data.copy_(state_dict[name].to(buf.device, dtype=buf.dtype))
                            if TrainerTools().parallel.world_size > 1:
                                orig_dtype = buf.dtype
                                if orig_dtype == torch.bool:
                                    comm_dtype = torch.uint8
                                elif orig_dtype == torch.bfloat16 and dist.get_backend() == 'gloo':
                                    comm_dtype = torch.float32
                                else:
                                    comm_dtype = orig_dtype
                                tmp_tensor = buf.data.to(device=TrainerTools().parallel.device, dtype=comm_dtype).contiguous()
                                torch.distributed.broadcast(tmp_tensor, src=0)
                                buf.data.copy_(tmp_tensor.to(device=buf.device, dtype=orig_dtype, non_blocking=False))
            else:
                matched_param_names = [n for n in param_name_to_id if n in valid_keys_set]
                has_matched_buffers = any(n in valid_keys_set for n in buffer_names)
                if matched_param_names or has_matched_buffers:
                    target_model.load_state_dict(state_dict, strict=False)
                    for n in matched_param_names:
                        loaded_param_ids.add(param_name_to_id[n])

            del state_dict
            import gc
            gc.collect()
            empty_cache()

        if total_unique_params > 0 and len(loaded_param_ids) == 0:
            raise RuntimeError(
                f"No parameters in target model matched any tensor keys from '{weights_path}' "
                f"(0/{total_unique_params} parameters loaded). "
                "Please verify the checkpoint path, format, and key prefixes."
            )

        if TrainerTools().parallel.is_main_process:
            missing_count = total_unique_params - len(loaded_param_ids)
            if missing_count > 0:
                Logger.std_log(
                    f"Successfully loaded {len(loaded_param_ids)}/{total_unique_params} parameters "
                    f"({missing_count} parameters not found in checkpoint and kept as initialized)."
                )
            else:
                Logger.std_log(
                    f"Successfully loaded all {len(loaded_param_ids)}/{total_unique_params} parameters."
                )

    def _init_train_model_and_optim(self, initial_lr: float):
        with self._new_model_context(self.parallel_kwargs):
            model = self._new_model(self.train_config)

        self._check_freeze_llm_model(model)
        self._check_add_fused_head(model)

        if self.train_config.is_gradient_checkpointing:
            if self.is_ds:
                import deepspeed
                model.gradient_checkpointing_enable(checkpoint_func=deepspeed.checkpointing.checkpoint)
            else:
                model.gradient_checkpointing_enable()

        if TrainerTools().parallel.is_main_process:
            total_params = sum(getattr(p, 'ds_numel', p.numel()) for p in model.parameters())
            Logger.std_log(f"Total number of parameters: {total_params:,}")

            trainable_params = sum(getattr(p, 'ds_numel', p.numel()) for p in model.parameters() if p.requires_grad)
            Logger.std_log(f"Trainable number of parameters: {trainable_params:,}")

            total_size_bytes = total_params * 4
            total_size_mb = total_size_bytes / (1024 * 1024)
            Logger.std_log(f"Total size of the model: {total_size_mb:.2f} MB")

        if self.train_config.init_weights_path is not None:
            self._load_external_weights(model, self.train_config.init_weights_path)

        optimizer = self._config_optim(model, initial_lr)

        model, optim = TrainerTools().parallel.process(
            model=model,
            optimizer=optimizer,
            kwargs=self.parallel_kwargs
        )

        return model, optim

    def _check_add_fused_head(self, model): ...

    def _check_freeze_llm_model(self, model): ...

    def _config_optim(self, model, initial_lr):
        optim_config = self.train_config.optim_config
        if optim_config.optim_type not in ('adam', 'lion', 'muon'):
            raise ValueError(
                f"Unsupported optim_type '{optim_config.optim_type}'. Expected one of ('adam', 'lion', 'muon')."
            )
        optim_cls = self._get_optim_cls()

        group_data = self._build_optimizer_param_groups(model, optim_config, name_prefix="base")
        if group_data["type"] == "muon":
            all_raw_groups = group_data["muon_groups"] + group_data["adamw_groups"]
        else:
            all_raw_groups = group_data["groups"]

        # 记录每个参数及原始参数组对应的 max_lr，防止 DeepSpeed 包装 optimizer 时抹除自定义 'max_lr' 字段
        self._param_id_to_max_lr = {}
        self._orig_group_max_lrs = []
        for g in all_raw_groups:
            g_max_lr = g.get("max_lr")
            if g_max_lr is None:
                g_max_lr = optim_config.max_lr if optim_config.max_lr is not None else g.get("lr", initial_lr)
            self._orig_group_max_lrs.append(g_max_lr)
            for p in g.get("params", []):
                self._param_id_to_max_lr[id(p)] = g_max_lr

        if group_data["type"] == "muon" and len(group_data["muon_groups"]) > 0:
            muon_wd = optim_config.muon_weight_decay
            if muon_wd is None:
                muon_wd = optim_config.weight_decay if optim_config.weight_decay is not None else 0.01

            if self._use_ds_zero_muon():
                self._warn_ds_muon_unsupported_options(optim_config)
                ds_muon = _get_ds_muon(all_raw_groups)

                if ds_muon is None:
                    raise RuntimeError('Current DeepSpeed version does not support Muon optimizer.')
                return ds_muon

            self._validate_ds_zero0_muon_compat()

            return MuonWithAdamW(
                muon_params=group_data["muon_groups"],
                adamw_params=group_data["adamw_groups"],
                muon_lr=optim_config.muon_lr if optim_config.muon_lr is not None else 0.02,
                muon_momentum=optim_config.muon_momentum if optim_config.muon_momentum is not None else 0.95,
                muon_weight_decay=muon_wd,
                muon_ns_steps=optim_config.muon_ns_steps if optim_config.muon_ns_steps is not None else 5,
                muon_adjust_lr_fn=optim_config.muon_adjust_lr_fn,
                adamw_lr=initial_lr,
                adamw_betas=optim_config.betas if optim_config.betas is not None else (0.9, 0.95),
                adamw_weight_decay=optim_config.weight_decay if optim_config.weight_decay is not None else 0.01,
                adamw_cls=optim_cls
            )
        else:
            fallback_groups = group_data["adamw_groups"] if group_data["type"] == "muon" else group_data["groups"]
            return optim_cls(
                fallback_groups,
                lr=initial_lr,
                betas=optim_config.betas if optim_config.betas is not None else (
                    (0.95, 0.98) if optim_config.optim_type == 'lion' else (0.9, 0.999)),
                weight_decay=optim_config.weight_decay if optim_config.weight_decay is not None else (
                    0.015 if optim_config.optim_type == 'lion' else 0.01)
            )

    def _validate_ds_zero0_muon_compat(self):
        if not self.is_ds:
            return
        kwargs = self.parallel_kwargs or {}
        bf16_enabled = isinstance(kwargs.get("bf16"), dict) and bool(kwargs["bf16"].get("enabled", False))
        fp16_enabled = isinstance(kwargs.get("fp16"), dict) and bool(kwargs["fp16"].get("enabled", False))
        if bf16_enabled or fp16_enabled:
            raise ValueError(
                "DeepSpeed ZeRO Stage 0 with BF16/FP16 flattens parameter groups into 1D tensors, "
                "which is incompatible with 2D Muon optimizer (`MuonWithAdamW`). "
                "Please use ZeRO Stage 1/2/3 (DsZero1Config/DsZero2Config/DsZero3Config), "
                "or switch to FP32 (`COMPUTE_DTYPE=fp32`), or use `PARALLEL_TYPE=none`."
            )

    def _use_ds_zero_muon(self) -> bool:
        """
        DeepSpeed 内置的 MuonWithAuxAdam 仅在 ZeRO Stage 1/2/3 下才由 ZeRO 优化器接管执行
        动量与 Newton-Schulz 正交化；在 ZeRO Stage 0 下会静默退化为普通 SGD 且无法处理 None 梯度。
        """
        if not self.is_ds:
            return False
        zero_opt = (self.parallel_kwargs or {}).get("zero_optimization")
        stage = zero_opt.get("stage", 0) if isinstance(zero_opt, dict) else 0
        return stage >= 1

    def _warn_ds_muon_unsupported_options(self, *optim_configs):
        if not self.is_ds or not TrainerTools().parallel.is_main_process:
            return
        for cfg in optim_configs:
            if cfg is None or cfg.optim_type != 'muon':
                continue
            if cfg.muon_ns_steps is not None and cfg.muon_ns_steps != 5:
                Logger.std_log(
                    f"[Warning] DeepSpeed built-in Muon hardcodes ns_steps=5 and ignores "
                    f"muon_ns_steps={cfg.muon_ns_steps}."
                )
            if cfg.muon_adjust_lr_fn is not None and cfg.muon_adjust_lr_fn != 'original':
                Logger.std_log(
                    f"[Warning] DeepSpeed built-in Muon hardcodes original LR scaling (sqrt(max(1, A/B))) "
                    f"and does not support muon_adjust_lr_fn='{cfg.muon_adjust_lr_fn}'."
                )

    def _get_optim_cls(self, optim_config: Optional[OptimConfig] = None):
        if optim_config is None:
            optim_config = self.train_config.optim_config

        optimizer = None

        if (optim_config.auto_optimize_optimizer
                and self.is_ds
                and self.parallel_kwargs
        ):
            import deepspeed
            if ('zero_optimization' in self.parallel_kwargs
                    and 'offload_optimizer' in self.parallel_kwargs['zero_optimization']
                    and self.parallel_kwargs['zero_optimization']['offload_optimizer'].get('device') in ('cpu', 'nvme')):
                if torch.cuda.is_available():
                    if optim_config.optim_type == 'lion':
                        if version.parse(importlib.metadata.version("deepspeed")) >= version.parse('0.17.6'):
                            optimizer = deepspeed.ops.lion.DeepSpeedCPULion
                        else:
                            optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam
                            if TrainerTools().parallel.is_main_process:
                                Logger.std_log(
                                    '[Warning] Lion optimizer is unsupported with CPU offload_optimizer. Falling back to DeepSpeedCPUAdam.')
                    else:
                        optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam
            else:
                if torch.cuda.is_available():
                    if optim_config.optim_type == 'lion':
                        optimizer = deepspeed.ops.lion.FusedLion
                    else:
                        optimizer = deepspeed.ops.adam.FusedAdam

        if not optimizer:
            if optim_config.optim_type == 'lion':
                try:
                    import lion_pytorch
                except ImportError:
                    raise ImportError(
                        'lion_pytorch is not installed. Please run `pip install lion_pytorch` to install or set optim_type to adam.')

                optimizer = lion_pytorch.Lion
            else:
                optimizer = torch.optim.AdamW

        return optimizer

    def _build_optimizer_param_groups(self, module: torch.nn.Module, optim_config, name_prefix: str = ""):
        optim_type = optim_config.optim_type
        if (
            optim_type == 'lion'
            and optim_config.auto_optimize_optimizer
            and self.is_ds
            and self.parallel_kwargs
            and 'zero_optimization' in self.parallel_kwargs
            and 'offload_optimizer' in self.parallel_kwargs['zero_optimization']
            and self.parallel_kwargs['zero_optimization']['offload_optimizer'].get('device') in ('cpu', 'nvme')
            and torch.cuda.is_available()
        ):
            try:
                if version.parse(importlib.metadata.version("deepspeed")) < version.parse('0.17.6'):
                    optim_type = 'adam'
            except Exception: ...
        weight_decay = optim_config.weight_decay if optim_config.weight_decay is not None else (
            0.015 if optim_type == 'lion' else 0.01)
        lr = optim_config.initial_lr
        max_lr = optim_config.max_lr

        def _make_group(params, wd, group_name, custom_lr=lr, custom_max_lr=max_lr, custom_wd=None, use_muon=False, momentum=0.95):
            g = {
                "params": params,
                "weight_decay": wd if custom_wd is None else custom_wd,
                "lr": custom_lr,
                "max_lr": custom_max_lr,
                "use_muon": use_muon,
                "name": f"{name_prefix}_{group_name}"
            }
            if use_muon:
                g["momentum"] = momentum
                g["ns_steps"] = optim_config.muon_ns_steps if optim_config.muon_ns_steps is not None else 5
                g["adjust_lr_fn"] = optim_config.muon_adjust_lr_fn
            if optim_config.betas is not None:
                g["betas"] = optim_config.betas
            else:
                if optim_type == 'lion':
                    g["betas"] = (0.95, 0.98)
                elif optim_type == 'muon':
                    g["betas"] = (0.9, 0.95)
                else:
                    g["betas"] = (0.9, 0.999)
            return g

        if optim_type != 'muon':
            no_decay_keywords = ["bias", "norm", "ln_"]
            decay_params, no_decay_params = [], []
            for name, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                orig_shape = getattr(param, "ds_shape", param.shape)
                param_ndim = len(orig_shape)
                if any(kw in name.lower() for kw in no_decay_keywords) or param_ndim <= 1:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)

            raw_groups = [
                _make_group(decay_params, weight_decay, "decay"),
                _make_group(no_decay_params, 0.0, "no_decay")
            ]
            return {
                "type": optim_type,
                "groups": [g for g in raw_groups if len(g["params"]) > 0]
            }

        muon_lr = optim_config.muon_lr if optim_config.muon_lr is not None else 0.02
        muon_momentum = optim_config.muon_momentum if optim_config.muon_momentum is not None else 0.95
        muon_wd = optim_config.muon_weight_decay if optim_config.muon_weight_decay is not None else weight_decay
        adam_keywords = ["embed", "wte", "wpe", "lm_head", "head", "output", "bias", "norm"]
        muon_params, adam_decay_params, adam_no_decay_params = [], [], []

        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            orig_shape = getattr(param, "ds_shape", param.shape)
            param_ndim = len(orig_shape)
            is_2d = (param_ndim == 2)
            name_lower = name.lower()
            is_moe_router = name_lower.endswith(".gate.weight") or name_lower == "gate.weight"
            is_special = any(kw in name_lower for kw in adam_keywords) or is_moe_router
            if is_2d and not is_special:
                muon_params.append(param)
            else:
                if "bias" in name_lower or "norm" in name_lower or param_ndim <= 1:
                    adam_no_decay_params.append(param)
                else:
                    adam_decay_params.append(param)

        muon_groups = [
            _make_group(muon_params, muon_wd, "muon", custom_lr=muon_lr, custom_max_lr=muon_lr, use_muon=True,
                        momentum=muon_momentum)
        ]
        adamw_groups = [
            _make_group(adam_decay_params, weight_decay, "adam_decay", use_muon=False),
            _make_group(adam_no_decay_params, 0.0, "adam_no_decay", use_muon=False)
        ]

        return {
            "type": "muon",
            "muon_groups": [g for g in muon_groups if len(g["params"]) > 0],
            "adamw_groups": [g for g in adamw_groups if len(g["params"]) > 0]
        }

    def _init_lr_scheduler(self, initial_lr: float, optimizer) -> LRScheduler:
        if self.train_config.optim_config.enable_lr_scheduler:
            optim_config = self.train_config.optim_config
            warmup_iters = optim_config.warmup_iters
            min_lr = optim_config.min_lr
            max_lr = optim_config.max_lr
            cosine_annealing_period = optim_config.cosine_annealing_period
            cosine_annealing_period_mul = optim_config.cosine_annealing_period_mul

            # 兼容 DeepSpeed 包装层级，恢复被 DeepSpeed 重建 param_groups 时可能剔除的 'max_lr'
            param_groups = getattr(optimizer, 'param_groups', None)
            if param_groups is None and hasattr(optimizer, 'optimizer'):
                param_groups = getattr(optimizer.optimizer, 'param_groups', None)

            if param_groups:
                param_id_to_max_lr = getattr(self, '_param_id_to_max_lr', {})
                orig_group_max_lrs = getattr(self, '_orig_group_max_lrs', [])
                muon_lr = optim_config.muon_lr if optim_config.muon_lr is not None else 0.02
                default_max_lr = max_lr if max_lr is not None else initial_lr

                for idx, g in enumerate(param_groups):
                    if g.get('max_lr') is not None:
                        continue
                    # 1. 优先通过 use_muon 标记或参数属性判定
                    params = g.get('params', [])
                    if g.get('use_muon', False) or any(getattr(p, 'use_muon', False) for p in params):
                        g['max_lr'] = muon_lr
                        continue
                    # 2. 通过参数内存 ID 映射恢复
                    matched_lrs = [param_id_to_max_lr[id(p)] for p in params if id(p) in param_id_to_max_lr]
                    if matched_lrs:
                        g['max_lr'] = matched_lrs[0]
                    # 3. 若组数未变，按初始参数组顺序恢复
                    elif idx < len(orig_group_max_lrs) and len(param_groups) == len(orig_group_max_lrs):
                        g['max_lr'] = orig_group_max_lrs[idx]
                    else:
                        g['max_lr'] = default_max_lr

            return WarmupCosineAnnealingLRScheduler(
                optimizer=optimizer,
                warmup_iters=warmup_iters,
                initial_lr=initial_lr,
                min_lr=min_lr,
                max_lr=max_lr,
                cosine_annealing_period=cosine_annealing_period,
                cosine_annealing_period_mul=cosine_annealing_period_mul,
                need_log=TrainerTools().parallel.is_main_process,
                log_initial=False
            )

        return NoneLRScheduler(initial_lr)

    def _load_train_model_checkpoint(self):
        load_checkpoint(
            self.train_model,
            optimizer=self.optimizer,
            device=TrainerTools().parallel.device,
            scaler=self.scaler
        )
        # 若续训时修改了 gradient_accumulation_steps，将 DeepSpeed 内部 micro_steps 对齐到边界，避免与窗口计数错位
        if self.is_ds and hasattr(self.train_model, 'micro_steps'):
            if self.train_model.micro_steps % self.gradient_accumulation_steps != 0:
                self.train_model.micro_steps = (
                        getattr(self.train_model, 'global_steps', 0) * self.gradient_accumulation_steps
                )

    def _apply_restore_ckpt(self):
        steps_dict = load_steps()
        if steps_dict:
            self.resume_epoch = steps_dict.get('epoch', 0)
            self.resume_file_idx = steps_dict.get('file_idx', 0)
            self.resume_batch_idx = steps_dict.get('batch_idx', 0)
            self.resume_rng_state = steps_dict.get('rng_state', None)
            self.resume_dataloader_rng_state = steps_dict.get('dataloader_rng_state', None)

            self.lr_scheduler.restore_ckpt_dict(steps_dict)
            restore_rng_state_dict(self.resume_rng_state)
            # 仅在需要快进 (resume_batch_idx > 0) 时保留 resume_rng_state 待快进后恢复；
            # 在 Epoch/文件起点 (resume_batch_idx == 0) 续训时，避免重复恢复回滚 iter(train_data_loader) 后的 RNG 状态
            if self.resume_batch_idx == 0:
                self.resume_rng_state = None

            if TrainerTools().parallel.is_main_process:
                log_dict = {k: v for k, v in steps_dict.items() if k not in ('rng_state', 'dataloader_rng_state')}
                Logger.std_log(f'[Resume] Restored steps state: {log_dict}')
        else:
            # 仅在非续训的全新训练启动时记录 step: 0 初始学习率，避免续训在 lr.txt 中插入假 step: 0 折返点
            self.lr_scheduler.log_current_lr()

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        parallel_kwargs: Optional[Dict[str, Any]] = None
        ds_config = self.train_config.ds_config

        if self.is_ds and ds_config:
            parallel_kwargs = _build_deepspeed_kwargs(
                ds_config,
                self.gradient_accumulation_steps,
                self.train_config.batch_size,
                self.train_config.optim_config.optim_type,
                gradient_clipping=self.train_config.gradient_clipping
            )

        data_loader_kwargs, sampler_kwargs = _build_data_loader_config(
            self.train_config.data_loader_config,
            self.train_config.batch_size
        )

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _init_ref_model_args(self, model_config: Optional[ModelConfig] = None) -> dict:
        parallel_kwargs = copy.deepcopy(self.parallel_kwargs) if self.parallel_kwargs else None

        if parallel_kwargs and self.is_ds:
            stage = parallel_kwargs.get("zero_optimization", {}).get("stage", 0)
            if stage == 3:
                zero_optimization = parallel_kwargs.get("zero_optimization", {})
                zero_optimization.update(
                    {
                        "stage3_param_persistence_threshold": 0,
                        "stage3_prefetch_bucket_size": 0,
                    }
                )

            parallel_kwargs.pop('activation_checkpointing', None)
            parallel_kwargs.pop('gradient_clipping', None)
            parallel_kwargs.pop('flops_profiler', None)
            parallel_kwargs.pop('wall_clock_breakdown', None)
            parallel_kwargs.get("zero_optimization", {}).pop("offload_optimizer", None)

            if stage != 3:
                parallel_kwargs["zero_optimization"] = {"stage": 0}

        return parallel_kwargs


    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]: ...

    def _calc_loss(
            self,
            inputs: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            result: dict,
            labels: torch.Tensor,
            model: Optional[torch.nn.Module] = None,
            teacher_logits: Optional[torch.Tensor] = None,
            kd_coef: Optional[float] = None,
            loss_denom: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]: ...

    def _get_teacher_logits_and_kd_coef(
            self, inputs: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], float]:
        return None, 0.0

    def _step_forward_and_loss(
            self,
            model: torch.nn.Module,
            inputs: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            pixel_values: Optional[torch.Tensor],
            labels: torch.Tensor,
            loss_denom: Optional[torch.Tensor] = None,
            has_padding: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        teacher_logits, kd_coef = self._get_teacher_logits_and_kd_coef(inputs, attention_mask)
        if getattr(self, "chunked_cross_entropy_size", None) is not None:
            result = model(
                inputs,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                labels=labels,
                fused_loss=True,
                teacher_logits=teacher_logits,
                kd_coef=kd_coef,
                loss_denom=loss_denom,
                return_logits=False,
                has_padding=has_padding,
            )
            loss = result["loss"]
            ce_loss = result.get("ce_loss", loss)
        else:
            result = model(
                inputs,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                return_logits=self.return_logits,
                has_padding=has_padding,
            )
            loss, ce_loss = self._calc_loss(
                inputs,
                attention_mask,
                result,
                labels,
                model=model,
                teacher_logits=teacher_logits,
                kd_coef=kd_coef,
                loss_denom=loss_denom,
            )

        del teacher_logits

        if result.get('aux_loss') is not None:
            aux_loss = result['aux_loss'].to(loss.dtype)
        else:
            aux_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)

        total_loss_unscaled = loss + aux_loss
        return total_loss_unscaled, ce_loss, aux_loss

    def _backward_loss(self, total_loss_unscaled, gradient_accumulation_steps, step = True):
        if self.is_ds:
            self.train_model.backward(total_loss_unscaled)
            if step:
                self.train_model.step()
        else:
            total_loss_scaled = total_loss_unscaled / gradient_accumulation_steps
            self.scaler.scale(total_loss_scaled).backward()

    def _apply_grad_clipping(self):
        clip_norm = self.train_config.gradient_clipping
        if clip_norm is not None and clip_norm > 0:
            if not self.is_ds:
                self.scaler.unscale_(self.optimizer)

                if hasattr(self.train_model, 'policy_model') and hasattr(self.train_model, 'value_model'):
                    policy_params = [p for p in self.train_model.policy_model.parameters() if p.requires_grad]
                    value_params = [p for p in self.train_model.value_model.parameters() if p.requires_grad]

                    if policy_params:
                        torch.nn.utils.clip_grad_norm_(policy_params, clip_norm)
                    if value_params:
                        torch.nn.utils.clip_grad_norm_(value_params, clip_norm)
                else:
                    trainable_params = [p for p in self.train_model.parameters() if p.requires_grad]
                    if trainable_params:
                        torch.nn.utils.clip_grad_norm_(trainable_params, clip_norm)

    def _apply_step(self):
        if not self.is_ds:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

    def _need_update_step(self, batches_accumulated, is_last_step=False):
        if self.is_ds:
            if is_last_step:
                self.train_model.set_gradient_accumulation_boundary(True)
                return True
            return self.train_model.is_gradient_accumulation_boundary()

        if self.gradient_accumulation_steps > 1:
            return (batches_accumulated + 1) % self.gradient_accumulation_steps == 0 or is_last_step

        return True

    def _reset_ds_gradient_accumulation_boundary(self):
        """
        安全重置 DeepSpeed Engine 与 ZeRO Optimizer 的梯度累积边界状态。
        DeepSpeed 内部 ZeROOptimizer.set_gradient_accumulation_boundary(is_boundary)
        在接收 None 时会执行 bool(None) 得到 False，导致 optimizer 内部状态泄漏锁死为 False。
        此处在将 engine 重置为 None (恢复基于 micro_steps 自动计数模式) 的同时，
        显式将 optimizer 的 _is_gradient_accumulation_boundary 复位为默认的 None。
        """
        if not self.is_ds:
            return

        self.train_model.set_gradient_accumulation_boundary(None)
        if hasattr(self.train_model, 'optimizer') and hasattr(self.train_model.optimizer, '_is_gradient_accumulation_boundary'):
            self.train_model.optimizer._is_gradient_accumulation_boundary = None

        if hasattr(self.train_model, 'micro_steps'):
            self.train_model.micro_steps = (
                getattr(self.train_model, 'global_steps', 0) * self.gradient_accumulation_steps
            )

    def _update_step(self, is_last_step: bool = False):
        self._apply_grad_clipping()
        overflow = False

        if self.is_ds:
            self._apply_step()
            if hasattr(self.train_model, 'optimizer') and hasattr(self.train_model.optimizer, 'overflow'):
                overflow = self.train_model.optimizer.overflow

            if is_last_step:
                self._reset_ds_gradient_accumulation_boundary()
        else:
            scale_before = self.scaler.get_scale()
            self._apply_step()
            scale_after = self.scaler.get_scale()
            overflow = scale_after < scale_before

        if not overflow:
            self.lr_scheduler.step()

    def _get_eval_data(self) -> Optional[str]:
        if len(self.eval_prompts) == 0:
            return None

        self.eval_idx += 1
        if self.eval_idx == len(self.eval_prompts):
            self.eval_idx = 0

        return self.eval_prompts[self.eval_idx]

    def _get_eval_pixel_values_and_tokens_count(self, eval_idx):
        return None, None

    def _log(self, keys: Dict[str, Any], values: Dict[str, Any]):
        """
        格式：keys_key1: keys_value1, keys_key2: keys_value2 -> values_key1: values_value1, values_key2: values_value2
        """
        if TrainerTools().parallel.is_main_process:
            log_tags = ', '.join([f'{k}: {v}' for k, v in keys.items()])
            log_values = ', '.join([f'{k}: {v}' for k, v in values.items()])

            log_msg = f'{log_tags} -> {log_values}'
            self.logger.log(log_msg)

    def _on_exception(
            self,
            e: Exception,
            epoch: int,
            batch: int
    ):
        import traceback
        tb_str = traceback.format_exc()
        log_msg = f"[Rank {TrainerTools().parallel.global_rank}] Exception at epoch: {epoch}, batch: {batch} -> {e}\n{tb_str}"
        Logger('exception.txt').log(log_msg, log_to_console=True).release()

        # 在分布式环境下主动销毁通信组，使得其他卡能立刻探测到通信断开并退出，避免 NCCL 集合通信卡死 30 分钟
        if dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception: ...

        raise e

    def _eval(self, tag: str):
        eval_prompt = self._get_eval_data()
        if eval_prompt is None:
            return

        img_load_error: Optional[BaseException] = None
        img_load_error_msg: Optional[str] = None
        eval_pixel_values, tokens_per_image = None, None
        if TrainerTools().parallel.is_main_process:
            try:
                eval_pixel_values, tokens_per_image = self._get_eval_pixel_values_and_tokens_count(self.eval_idx)
            except Exception as e:
                img_load_error = e
                img_load_error_msg = f"{type(e).__name__}: {e}"
        if TrainerTools().parallel.world_size > 1 and dist.is_available() and dist.is_initialized():
            err_list = [img_load_error_msg]
            dist.broadcast_object_list(err_list, src=0)
            img_load_error_msg = err_list[0]
        if img_load_error is not None:
            raise img_load_error
        if img_load_error_msg is not None:
            raise RuntimeError(f"Eval image loading failed on rank 0: {img_load_error_msg}")

        if tokens_per_image is None:
            tokens_per_image = -1
            eval_pixel_values = None

        if self.generation_service is not None:
            tokens = torch.tensor(TrainerTools().tokenizer.encode(eval_prompt), dtype=torch.long).unsqueeze(0)
            service_output = self.generation_service(
                self.train_model, tokens, self.train_config.eval_config,
                'eval', eval_pixel_values, tokens_per_image
            )
            response_ids = service_output['completions']

            if TrainerTools().parallel.is_main_process and response_ids:
                gen_text = TrainerTools().tokenizer.decode(response_ids[0])
                with open(os.path.join(_get_log_dir(), 'gen.txt'), 'a', encoding='utf-8') as f:
                    f.write(f"{tag}, gen->{eval_prompt}{gen_text}\n")

            TrainerTools().parallel.wait('eval')
        else:
            eval_error: Optional[BaseException] = None
            eval_error_msg: Optional[str] = None
            with unwrap_model_for_generation(self.train_model) as eval_model:
                eval_model = self._check_eval_model(eval_model)
                was_training = eval_model.training
                eval_model.eval()
                try:
                    if TrainerTools().parallel.is_main_process:
                        try:
                            tokens = torch.tensor(TrainerTools().tokenizer.encode(eval_prompt), dtype=torch.long).unsqueeze(0)
                            max_new_tokens = self.train_config.eval_config.max_new_tokens

                            with torch.no_grad():
                                gen_result = generate(
                                    eval_model,
                                    prompt=tokens,
                                    max_new_tokens=max_new_tokens,
                                    temperature=self.train_config.eval_config.temperature,
                                    top_k=self.train_config.eval_config.top_k,
                                    top_p=self.train_config.eval_config.top_p,
                                    repetition_penalty=self.train_config.eval_config.repetition_penalty,
                                    exclude_penalty_tokens=self.train_config.eval_config.exclude_penalty_tokens,
                                    suppress_tokens=self.train_config.eval_config.suppress_tokens,
                                    pixel_values=eval_pixel_values,
                                    tokens_per_image=tokens_per_image,
                                    device=TrainerTools().parallel.device
                                )

                            with open(os.path.join(_get_log_dir(), 'gen.txt'), 'a', encoding='utf-8') as f:
                                f.write(f"{tag}, gen->{gen_result}\n")
                        except Exception as e:
                            eval_error = e
                            eval_error_msg = f"{type(e).__name__}: {e}"

                    if TrainerTools().parallel.world_size > 1 and dist.is_available() and dist.is_initialized():
                        err_list = [eval_error_msg]
                        dist.broadcast_object_list(err_list, src=0)
                        eval_error_msg = err_list[0]

                    TrainerTools().parallel.wait('eval')
                finally:
                    if was_training:
                        eval_model.train()

            if eval_error is not None:
                raise eval_error
            if eval_error_msg is not None:
                raise RuntimeError(f"Eval failed on rank 0: {eval_error_msg}")

    def _check_eval_model(self, eval_model):
        return eval_model

    def _on_batch_end(self, tag: str):
        self._eval(f'sign:batch/{tag}')

    def _on_epoch_end(self, tag: str):
        self._eval(f'sign:epoch/{tag}')

    def _on_file_start(
            self,
            epoch: int,
            file_name: str
    ):
        if TrainerTools().parallel.is_main_process:
            self.logger.log(f"====epoch: {epoch}, start train {file_name}====", log_to_console=False)

    def _avg_loss(
            self,
            losses: List[float],
            batches_accumulated
    ) -> List[float]:
        loss_tensors =[
            torch.tensor(loss / batches_accumulated, device=TrainerTools().parallel.device)
            for loss in losses
        ]

        stacked_losses = torch.stack(loss_tensors)
        # 跨卡同步平均（使用 SUM + div_ 以兼容 NCCL/Gloo/HCCL/CNCL 全后端）
        if (
            TrainerTools().parallel.parallel_train
            and dist.is_available()
            and dist.is_initialized()
            and TrainerTools().parallel.world_size > 1
        ):
            dist.all_reduce(stacked_losses, op=dist.ReduceOp.SUM)
            stacked_losses.div_(TrainerTools().parallel.world_size)

        return stacked_losses.detach().cpu().tolist()

    def _get_pixel_values(self, batch_data):
        return None

    def _calc_attention_mask(self, inputs):
        pad_id = TrainerTools().tokenizer.pad
        if pad_id is None:
            return torch.ones_like(inputs, dtype=torch.bool)
        return inputs != pad_id

    def train(self):
        # 梯度累积步数
        loss_accumulation = 0.0
        aux_loss_accumulation = 0.0
        ce_loss_accumulation = 0.0
        batches_accumulated = 0
        global_steps_since_last_save = 0
        global_steps_since_last_eval = 0

        for epoch in range(self.resume_epoch, self.train_config.n_epochs):
            self.train_model.train()
            file_count = len(self.train_config.file_dataset)
            start_file_idx = self.resume_file_idx if epoch == self.resume_epoch else 0

            for file_idx in range(start_file_idx, file_count):
                dataset, file_path = self._create_dataset(file_idx)
                train_data_loader = TrainerTools().parallel.process_dataloader(
                    dataset=dataset,
                    data_loader_kwargs=self.data_loader_kwargs,
                    sampler_kwargs=self.sampler_kwargs
                )

                batch_count_per_file = len(train_data_loader)
                TrainerTools().parallel.on_epoch_start(epoch, file_idx)
                self._on_file_start(epoch, file_path)

                skip_batches = 0
                if epoch == self.resume_epoch and file_idx == self.resume_file_idx:
                    skip_batches = self.resume_batch_idx
                    if skip_batches > 0 and TrainerTools().parallel.is_main_process:
                        Logger.std_log(f"[Resume] Fast-forwarding {skip_batches} batches in {file_path}...")

                if skip_batches > 0 and self.resume_dataloader_rng_state is not None:
                    torch.set_rng_state(self.resume_dataloader_rng_state.cpu().to(torch.uint8))
                    self.resume_dataloader_rng_state = None

                dataloader_rng_state = torch.get_rng_state()
                data_iterator = iter(train_data_loader)

                if skip_batches > 0:
                    data_iterator = islice(data_iterator, skip_batches, None)

                current_batch_idx = skip_batches
                vocab_size = self.train_config.model_config.vocab_size

                while current_batch_idx < batch_count_per_file:
                    try:
                        window_end = min(
                            current_batch_idx + self.gradient_accumulation_steps,
                            batch_count_per_file
                        )
                        window_size = window_end - current_batch_idx
                        window_batches = list(islice(data_iterator, window_size))
                        if not window_batches:
                            break

                        actual_accum_steps = len(window_batches)

                        # 在累积窗口级别统计全局有效 Token 总数，消除同一累积窗口内不同 micro-batch 间因有效长度差异造成的梯度权重偏置
                        local_window_valid_tokens = 0
                        for b_data in window_batches:
                            b_labels = b_data['labels']
                            shift_b_labels = b_labels[..., 1:]
                            valid_mask = (shift_b_labels != -100) & (shift_b_labels >= 0) & (shift_b_labels < vocab_size)
                            local_window_valid_tokens += int(valid_mask.sum().item())

                        window_valid_tokens = torch.tensor(
                            float(local_window_valid_tokens),
                            dtype=torch.float32,
                            device=TrainerTools().parallel.device
                        )
                        world_size = 1
                        if (
                            TrainerTools().parallel.parallel_train
                            and dist.is_available()
                            and dist.is_initialized()
                            and TrainerTools().parallel.world_size > 1
                        ):
                            world_size = TrainerTools().parallel.world_size
                            dist.all_reduce(window_valid_tokens, op=dist.ReduceOp.SUM)

                        # 由于后续 backward 及 _avg_loss 均会除以 actual_accum_steps 并在 world_size 张卡间求平均，
                        # 此处将单 micro-batch 的归一化分母设为 window_valid_tokens / (world_size * actual_accum_steps)
                        loss_denom = window_valid_tokens.clamp(min=1.0) / float(world_size * actual_accum_steps)
                    except Exception as e:
                        self._on_exception(e, epoch, current_batch_idx)

                    for step_in_window, batch_data in enumerate(window_batches):
                        if self.resume_rng_state is not None:
                            restore_rng_state_dict(self.resume_rng_state)
                            self.resume_rng_state = None

                        batch = current_batch_idx + step_in_window

                        inputs = batch_data['inputs']
                        labels = batch_data['labels']
                        has_padding = batch_data.get('has_padding', None)
                        if has_padding is None:
                            pad_id = TrainerTools().tokenizer.pad
                            has_padding = bool((inputs == pad_id).any().item()) if pad_id is not None else False

                        try:
                            inputs, labels = inputs.to(TrainerTools().parallel.device), labels.to(TrainerTools().parallel.device)
                            pixel_values = self._get_pixel_values(batch_data)

                            attention_mask = batch_data.get('attention_mask', None)
                            if attention_mask is not None:
                                attention_mask = attention_mask.to(TrainerTools().parallel.device)
                            else:
                                attention_mask = self._calc_attention_mask(inputs)

                            with autocast(TrainerTools().parallel.device_type):
                                total_loss_unscaled, ce_loss, aux_loss = self._step_forward_and_loss(
                                    self.train_model,
                                    inputs,
                                    attention_mask,
                                    pixel_values,
                                    labels,
                                    loss_denom=loss_denom,
                                    has_padding=has_padding,
                                )

                            # 每个文件的最后一个 batch 作为累积边界强制提交梯度，确保每个文件起点 batches_accumulated 恒为 0，
                            is_last_step = (batch == batch_count_per_file - 1)

                            need_update_step = self._need_update_step(batches_accumulated, is_last_step)
                            if self.is_ds:
                                if actual_accum_steps < self.gradient_accumulation_steps:
                                    scale_factor = self.gradient_accumulation_steps / actual_accum_steps
                                    self._backward_loss(total_loss_unscaled * scale_factor, actual_accum_steps)
                                else:
                                    self._backward_loss(total_loss_unscaled, self.gradient_accumulation_steps)
                            else:
                                self._backward_loss(total_loss_unscaled, actual_accum_steps)

                            loss_accumulation += total_loss_unscaled.detach().item()
                            aux_loss_accumulation += aux_loss.detach().item()
                            ce_loss_accumulation += ce_loss.detach().item()
                            batches_accumulated += 1

                            if need_update_step:
                                self._update_step(is_last_step=is_last_step)
                                global_steps_since_last_save += 1
                                global_steps_since_last_eval += 1

                                avg_loss, avg_aux_loss, avg_ce_loss = self._avg_loss(
                                    losses=[
                                        loss_accumulation,
                                        aux_loss_accumulation,
                                        ce_loss_accumulation
                                    ],
                                    batches_accumulated=batches_accumulated
                                )

                                try:
                                    perplexity = math.exp(avg_ce_loss) if avg_ce_loss < 20 else float('inf')
                                except OverflowError:
                                    perplexity = float('inf')

                                self._log(
                                    keys={
                                        'epoch': epoch,
                                        'file': f'{file_idx + 1}/{file_count}',
                                        'batch': f'{batch + 1}/{batch_count_per_file}'
                                    },
                                    values={
                                        'loss/total': avg_loss,
                                        'loss/moe_aux': avg_aux_loss,
                                        'metrics/ppl': round(perplexity, 4) if avg_ce_loss >= 0 else float('inf')
                                    }
                                )

                                # reset to default
                                loss_accumulation = 0.0
                                aux_loss_accumulation = 0.0
                                ce_loss_accumulation = 0.0
                                batches_accumulated = 0

                                if 0 < self.train_config.save_interval <= global_steps_since_last_save:
                                    next_batch_idx = batch + 1
                                    is_epoch_last_batch = (next_batch_idx >= batch_count_per_file) and (file_idx + 1 >= file_count)
                                    if not is_epoch_last_batch:
                                        save_checkpoint(model=self.train_model, optimizer=self.optimizer, scaler=self.scaler)
                                        if next_batch_idx >= batch_count_per_file:
                                            save_steps(
                                                epoch=epoch,
                                                file_idx=file_idx + 1,
                                                batch_idx=0,
                                                lr_scheduler=self.lr_scheduler,
                                                dataloader_rng_state=None
                                            )
                                        else:
                                            save_steps(
                                                epoch=epoch,
                                                file_idx=file_idx,
                                                batch_idx=next_batch_idx,
                                                lr_scheduler=self.lr_scheduler,
                                                dataloader_rng_state=dataloader_rng_state
                                            )
                                    global_steps_since_last_save = 0

                                if 0 < self.train_config.eval_interval <= global_steps_since_last_eval:
                                    self._on_batch_end(tag=f'epoch:{epoch}/batch:{batch}')
                                    global_steps_since_last_eval = 0
                        except Exception as e:
                            self._on_exception(e, epoch, batch)

                    current_batch_idx += actual_accum_steps

                if self.resume_rng_state is not None:
                    restore_rng_state_dict(self.resume_rng_state)
                    self.resume_rng_state = None

                try:
                    # 一个文件训练结束后，清理内存
                    del train_data_loader
                    del dataset
                    del data_iterator
                    del dataloader_rng_state
                    del window_batches
                    del batch_data
                    del inputs
                    del labels
                    del attention_mask
                    del total_loss_unscaled
                    del ce_loss
                    del aux_loss
                    del pixel_values
                except (NameError, UnboundLocalError): ...

                if hasattr(TrainerTools().parallel, '_sampler'):
                    TrainerTools().parallel._sampler = None

                gc.collect()
                empty_cache()

            # end epoch
            # reset resume state
            self.resume_file_idx = 0
            self.resume_batch_idx = 0

            save_checkpoint(model=self.train_model, optimizer=self.optimizer, scaler=self.scaler)
            save_steps(
                epoch=epoch + 1,
                file_idx=0,
                batch_idx=0,
                lr_scheduler=self.lr_scheduler
            )

            global_steps_since_last_save = 0
            global_steps_since_last_eval = 0

            TrainerTools().parallel.on_epoch_end(epoch)
            try:
                self._on_epoch_end(tag=f'epoch:{epoch}')
            except Exception as e:
                self._on_exception(e, epoch, -1)

        TrainerTools().parallel.destroy()