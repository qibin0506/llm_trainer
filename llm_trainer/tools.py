from typing import Optional, Union, List, Sequence
from abc import ABC, abstractmethod
import os
import math

from .tokenizer import Tokenizer
from .parallel import DsParallel, NoneParallel
from .log import Logger


_PARALLEL_TYPES = {
    'ds': DsParallel,
    'none': NoneParallel
}

_SUPPORT_DTYPE = ['auto', 'bf16', 'fp16', 'fp32']

class TrainerTools:
    def __init__(self):
        if not hasattr(TrainerTools, "_first_init"):
            self.parallel = self._new_parallel()
            self.tokenizer = Tokenizer()

            self.compute_dtype = os.environ.get('COMPUTE_DTYPE', 'auto').lower()
            if self.compute_dtype not in _SUPPORT_DTYPE:
                raise ValueError(f'DTYPE not in {_SUPPORT_DTYPE}')

            self.use_amp = (self.compute_dtype != 'fp32'
                            and (self.parallel.device_type != 'cpu')
                            and not isinstance(self.parallel, DsParallel))

            Logger.std_log(f'world_size={self.parallel.world_size}, use_amp={self.use_amp}')
            TrainerTools._first_init = True

    def _new_parallel(self):
        parallel_type = os.environ.get('PARALLEL_TYPE', '').strip().lower()
        if parallel_type not in _PARALLEL_TYPES:
            is_distributed = any(
                k in os.environ for k in (
                    'RANK', 'LOCAL_RANK', 'WORLD_SIZE',
                    'OMPI_COMM_WORLD_RANK', 'OMPI_COMM_WORLD_LOCAL_RANK', 'OMPI_COMM_WORLD_SIZE',
                    'SLURM_PROCID', 'SLURM_LOCALID', 'SLURM_NTASKS',
                    'PMI_RANK', 'PMI_LOCAL_RANK', 'PMI_SIZE',
                    'PMIX_RANK', 'PMIX_LOCAL_RANK', 'PMIX_SIZE',
                )
            )
            try:
                import deepspeed
                has_ds = True
            except ImportError:
                has_ds = False
            parallel_type = 'ds' if (is_distributed and has_ds) else 'none'

        Logger.std_log(f'parallel_type={parallel_type}')
        return _PARALLEL_TYPES[parallel_type]()

    def __new__(cls, *args, **kwargs):
        if not hasattr(TrainerTools, "_instance"):
            TrainerTools._instance = object.__new__(cls)

        return TrainerTools._instance


class FileDataset(ABC):
    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx) -> str: ...


def estimate_data_size(
        file_dataset: FileDataset,
        block_size: int,
        type: str,
        return_per_file: bool = False
) -> Union[int, List[int]]:
    """
    估计数据集大小。

    Args:
        file_dataset (FileDataset): 文件数据集对象。
        block_size (int): 序列最大长度。
        type (str): 训练阶段类型 ('pretrain', 'sft', 'dpo', 'ppo', 'grpo', 'mopd')。
        return_per_file (bool): 若为 True，返回各文件独立的样本量列表 [len_f0, len_f1, ...]；
                               若为 False，返回总样本量 int（保持向后兼容）。
    """
    file_sizes = []
    files_count = len(file_dataset)

    stage_type = type.lower() if isinstance(type, str) else ''
    if stage_type == 'sft':
        from .dataset import SFTDataset
        for idx in range(files_count):
            dataset = SFTDataset(file_dataset[idx], block_size)
            file_sizes.append(len(dataset))
    elif stage_type == 'dpo':
        from .dataset import DPODataset
        for idx in range(files_count):
            dataset = DPODataset(file_dataset[idx], block_size)
            file_sizes.append(len(dataset))
    elif stage_type in ('grpo', 'gspo', 'ppo', 'ppo_value_warmup', 'mopd'):
        from .dataset import RLDataset
        for idx in range(files_count):
            dataset = RLDataset(file_dataset[idx])
            file_sizes.append(len(dataset))
    elif stage_type in ('pretrain', 'midtrain'):
        from .dataset import PretrainDataset
        for idx in range(files_count):
            dataset = PretrainDataset(
                file_dataset[idx],
                block_size,
                max(1, block_size - 1)
            )
            file_sizes.append(len(dataset))
    else:
        raise ValueError(
            f"Unsupported dataset type: '{type}'. "
            "Expected one of ('pretrain', 'midtrain', 'sft', 'dpo', 'ppo', 'ppo_value_warmup', 'grpo', 'gspo', 'mopd')."
        )

    if return_per_file:
        return file_sizes
    return sum(file_sizes)


def _extract_submodel_weights_from_ppo(ppo_weights: dict, sub_prefix: str) -> dict:
    if isinstance(ppo_weights, dict) and 'model_state_dict' in ppo_weights:
        state_dict = ppo_weights['model_state_dict']
    else:
        state_dict = ppo_weights

    extracted = {}
    module_prefix = f'module.{sub_prefix}'
    for k, v in state_dict.items():
        if k.startswith(sub_prefix):
            extracted[k[len(sub_prefix):]] = v
        elif k.startswith(module_prefix):
            extracted[k[len(module_prefix):]] = v

    if not extracted:
        raise KeyError(
            f"No keys starting with '{sub_prefix}' (or '{module_prefix}') found in ppo_weights."
        )

    return extracted


def extract_policy_weights_from_ppo(model_config, ppo_weights):
    """从 PPO 联合权重中按前缀提取 Policy 模型权重（无需实例化模型）。"""
    return _extract_submodel_weights_from_ppo(ppo_weights, 'policy_model.')


def extract_value_weights_from_ppo(model_config, ppo_weights):
    """从 PPO 联合权重中按前缀提取 Value 模型权重（无需实例化模型）。"""
    return _extract_submodel_weights_from_ppo(ppo_weights, 'value_model.')


def compute_lr_scheduler_steps(
        train_stage: str,
        epochs: int,
        all_data_size: Union[int, Sequence[int]],
        batch_size: int,
        gradient_accumulation_steps: int,
        warmup_rate: float,
        **kwargs
):
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if gradient_accumulation_steps <= 0:
        raise ValueError(f"gradient_accumulation_steps must be > 0, got {gradient_accumulation_steps}")

    world_size = TrainerTools().parallel.world_size
    batch_per_step_all_gpus = batch_size * world_size

    data_sizes_per_file = kwargs.get('data_sizes_per_file', None)
    if data_sizes_per_file is not None and isinstance(data_sizes_per_file, (list, tuple)):
        all_data_size = data_sizes_per_file

    if isinstance(all_data_size, (list, tuple)):
        file_sizes = list(all_data_size)
    else:
        file_sizes = [all_data_size]

    batches_per_file = [size // batch_per_step_all_gpus for size in file_sizes]
    stage = train_stage.lower() if isinstance(train_stage, str) else ''

    if stage in ('pretrain', 'midtrain', 'sft', 'dpo'):
        steps_per_epoch = sum(
            math.ceil(batches / gradient_accumulation_steps)
            for batches in batches_per_file
        )
        train_batch_per_world = epochs * steps_per_epoch
    elif stage in ('ppo', 'ppo_value_warmup'):
        ppo_epochs = kwargs.get('ppo_epochs', 1)
        ppo_batch_size = kwargs.get('ppo_batch_size', 1)
        if ppo_batch_size <= 0:
            raise ValueError(f"ppo_batch_size must be > 0, got {ppo_batch_size}")

        micro_batches_per_ppo_epoch = math.ceil(batch_size / ppo_batch_size)
        updates_per_ppo_epoch = math.ceil(micro_batches_per_ppo_epoch / gradient_accumulation_steps)
        updates_per_dataloader_batch = ppo_epochs * updates_per_ppo_epoch

        dataloader_batches_per_gpu = epochs * sum(batches_per_file)
        train_batch_per_world = dataloader_batches_per_gpu * updates_per_dataloader_batch
    elif stage in ('grpo', 'gspo'):
        grpo_epochs = kwargs.get('grpo_epochs', 1)
        group_size = kwargs.get('group_size', 1)
        grpo_batch_size = kwargs.get('grpo_batch_size', 1)
        if grpo_batch_size <= 0:
            raise ValueError(f"grpo_batch_size must be > 0, got {grpo_batch_size}")

        micro_batches_per_grpo_epoch = math.ceil((batch_size * group_size) / grpo_batch_size)
        updates_per_grpo_epoch = math.ceil(micro_batches_per_grpo_epoch / gradient_accumulation_steps)
        updates_per_dataloader_batch = grpo_epochs * updates_per_grpo_epoch

        dataloader_batches_per_gpu = epochs * sum(batches_per_file)
        train_batch_per_world = dataloader_batches_per_gpu * updates_per_dataloader_batch
    elif stage == 'mopd':
        mopd_epochs = kwargs.get('mopd_epochs', 1)
        group_size = kwargs.get('group_size', 1)
        mopd_batch_size = kwargs.get('mopd_batch_size', 1)
        if mopd_batch_size <= 0:
            raise ValueError(f"mopd_batch_size must be > 0, got {mopd_batch_size}")

        micro_batches_per_mopd_epoch = math.ceil((batch_size * group_size) / mopd_batch_size)
        updates_per_mopd_epoch = math.ceil(micro_batches_per_mopd_epoch / gradient_accumulation_steps)
        updates_per_dataloader_batch = mopd_epochs * updates_per_mopd_epoch

        dataloader_batches_per_gpu = epochs * sum(batches_per_file)
        train_batch_per_world = dataloader_batches_per_gpu * updates_per_dataloader_batch
    else:
        steps_per_epoch = sum(
            math.ceil(batches / gradient_accumulation_steps)
            for batches in batches_per_file
        )
        train_batch_per_world = epochs * steps_per_epoch

    train_batch_per_world = max(0, math.ceil(train_batch_per_world))
    warmup_iters = max(0, int(warmup_rate * train_batch_per_world))

    max_warmup_iters = kwargs.get('max_warmup_iters', -1)
    if max_warmup_iters > -1:
        warmup_iters = min(warmup_iters, max_warmup_iters)

    cosine_annealing_batches = max(0, math.ceil(train_batch_per_world - warmup_iters))

    return warmup_iters, cosine_annealing_batches


def save_ds_weights_to_safetensors(input_path: str, output_path: str, dtype: Optional[str] = None):
    import torch
    from safetensors.torch import save_file
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

    target_dtype = None
    if dtype is not None:
        dtype_str = dtype.lower()
        if dtype_str in ['fp16', 'float16']:
            target_dtype = torch.float16
        elif dtype_str in ['bf16', 'bfloat16']:
            target_dtype = torch.bfloat16
        elif dtype_str in ['fp32', 'float32']:
            target_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported dtype: '{dtype}'. Expected one of fp16/float16, bf16/bfloat16, fp32/float32.")

    state_dict = get_fp32_state_dict_from_zero_checkpoint(input_path)

    if target_dtype is not None:
        clean_dict = {
            k: (v.to(target_dtype) if v.is_floating_point() else v).clone().contiguous()
            for k, v in state_dict.items()
        }
    else:
        clean_dict = {k: v.clone().contiguous() for k, v in state_dict.items()}

    save_file(clean_dict, output_path)


def save_pt_weights_to_safetensors(input_path: str, output_path: str, dtype: Optional[str] = None):
    import torch
    from safetensors.torch import save_file

    target_dtype = None
    if dtype is not None:
        dtype_str = dtype.lower()
        if dtype_str in ['fp16', 'float16']:
            target_dtype = torch.float16
        elif dtype_str in ['bf16', 'bfloat16']:
            target_dtype = torch.bfloat16
        elif dtype_str in ['fp32', 'float32']:
            target_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported dtype: '{dtype}'. Expected one of fp16/float16, bf16/bfloat16, fp32/float32.")

    state_dict = torch.load(input_path, map_location="cpu", weights_only=True)

    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    if target_dtype is not None:
        clean_dict = {
            k: (v.to(target_dtype) if v.is_floating_point() else v).clone().contiguous()
            for k, v in state_dict.items()
            if isinstance(v, torch.Tensor)
        }
    else:
        clean_dict = {
            k: v.clone().contiguous()
            for k, v in state_dict.items()
            if isinstance(v, torch.Tensor)
        }

    save_file(clean_dict, output_path)