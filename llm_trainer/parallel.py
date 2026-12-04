import os
import atexit
from typing import Optional, Tuple
from abc import ABC, abstractmethod

import torch
from torch import nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

try:
    import deepspeed
except ImportError:
    deepspeed = None

from .log import Logger


def _detect_device_and_backend() -> Tuple[str, str]:
    user_backend = os.environ.get('USER_BACKEND', '').strip()
    if hasattr(torch, 'mlu') and torch.mlu.is_available():
        return 'mlu', user_backend or ('cncl' if hasattr(dist, 'is_cncl_available') and dist.is_cncl_available() else 'gloo')
    elif hasattr(torch, 'npu') and torch.npu.is_available():
        return 'npu', user_backend or ('hccl' if hasattr(dist, 'is_hccl_available') and dist.is_hccl_available() else 'gloo')
    elif torch.cuda.is_available():
        return 'cuda', user_backend or ('nccl' if dist.is_nccl_available() else 'gloo')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps', user_backend or 'gloo'
    else:
        return 'cpu', user_backend or 'gloo'


class Parallel(ABC):
    def __init__(self, init_process_group: bool = True, use_parallel: bool = True):
        self._global_rank: int = int(os.environ.get('RANK', -1))
        self._local_rank: int = int(os.environ.get('LOCAL_RANK', -1))
        self._world_size: int = int(os.environ.get('WORLD_SIZE', 1))

        self.device_type, self.dist_backend = _detect_device_and_backend()
        self._use_parallel: bool = use_parallel and (self._global_rank != -1)
        self._sampler: Optional[DistributedSampler] = None
        self.model: Optional[nn.Module] = None

        self._setup_hardware()
        if self._use_parallel and init_process_group and not dist.is_initialized():
            dist.init_process_group(backend=self.dist_backend)

        if self._use_parallel:
            atexit.register(self._cleanup_process_group)

        Logger.std_log(
            f'backend={self.dist_backend}, global_rank={self.global_rank}, '
            f'local_rank={self.local_rank}, world_size={self.world_size}, '
            f'device_type={self.device_type}, device={self.device}'
        )

    def _setup_hardware(self):
        if self.device_type == 'cuda':
            try:
                torch.set_float32_matmul_precision('high')
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except: ...

        if self._use_parallel and self._local_rank != -1:
            self.device = f"{self.device_type}:{self._local_rank}"
            if self.device_type == 'cuda':
                torch.cuda.set_device(self._local_rank)
            elif self.device_type == 'npu':
                torch.npu.set_device(self._local_rank)
            elif self.device_type == 'mlu':
                torch.mlu.set_device(self._local_rank)
        else:
            self.device = self.device_type

    @abstractmethod
    def process(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            kwargs: Optional[dict] = None,
            save_instance: bool = True
    ) -> Tuple[nn.Module, torch.optim.Optimizer]: ...

    def process_dataloader(
            self,
            dataset: Dataset,
            data_loader_kwargs: dict,
            sampler_kwargs: Optional[dict] = None
    ) -> DataLoader:
        if self._use_parallel:
            sampler_kwargs = sampler_kwargs or {}
            self._sampler = DistributedSampler(dataset=dataset, **sampler_kwargs)
            data_loader_kwargs = {k: v for k, v in data_loader_kwargs.items() if k != "shuffle"}
            return DataLoader(dataset=dataset, sampler=self._sampler, **data_loader_kwargs)

        return DataLoader(dataset=dataset, **data_loader_kwargs)

    def on_epoch_start(self, epoch: int, file_idx: int = 0):
        if self._sampler:
            self._sampler.set_epoch(epoch * 10000 + file_idx)

    def on_epoch_end(self, epoch): ...

    def _cleanup_process_group(self):
        if dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception: ...

    def destroy(self):
        if self._use_parallel and dist.is_initialized():
            try:
                dist.barrier()
            except Exception: ...

    @property
    def parallel_train(self) -> bool:
        return self._use_parallel

    @property
    def is_main_process(self) -> bool:
        if self._use_parallel:
            return self._global_rank == 0
        return True

    @property
    def local_rank(self) -> int:
        return max(0, self._local_rank) if self._use_parallel else 0

    @property
    def global_rank(self) -> int:
        return max(0, self._global_rank) if self._use_parallel else 0

    @property
    def world_size(self) -> int:
        if self._use_parallel:
            if dist.is_initialized():
                return dist.get_world_size()
            return self._world_size
        return 1

    def wait(self, msg=None):
        if self.world_size == 1 or not dist.is_initialized():
            return

        tag = f' ({msg})' if msg else ''
        Logger.std_log(f'[Sync] Rank {self.global_rank} waiting at barrier{tag}...')
        dist.barrier()
        Logger.std_log(f'[Sync] Rank {self.global_rank} passed barrier{tag}')


class DsParallel(Parallel):
    def __init__(self):
        if not deepspeed:
            raise ImportError("DeepSpeed not installed.")

        super().__init__(init_process_group=False)
        if not dist.is_initialized():
            if not self._use_parallel:
                import socket
                os.environ.setdefault("RANK", "0")
                os.environ.setdefault("LOCAL_RANK", "0")
                os.environ.setdefault("WORLD_SIZE", "1")
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                if "MASTER_PORT" not in os.environ:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.bind(("", 0))
                        os.environ["MASTER_PORT"] = str(s.getsockname()[1])
                atexit.register(self._cleanup_process_group)
            deepspeed.init_distributed(dist_backend=self.dist_backend)

    def process(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            kwargs: Optional[dict] = None,
            save_instance: bool = True
    ) -> Tuple[nn.Module, torch.optim.Optimizer]:
        if kwargs and kwargs.get("zero_optimization", {}).get("stage", 0) == 3:
            try:
                from deepspeed.utils import set_z3_leaf_modules
                from llm_model.sparse_moe import MoE
                # 将 MoE 容器模块标记为 Leaf Module：
                # 1. 传入 [MoE] 会自动匹配并标记所有 MoE 子模块
                # 2. raise_if_not_found=False 保证若训练非 MoE 模型（如普通 Dense 模型）时安全跳过
                set_z3_leaf_modules(model, [MoE], raise_if_not_found=False)
            except Exception as e:
                Logger.std_log(f'[Warning] Failed to set ZeRO-3 leaf modules: {e}')

        model, optim, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            dist_init_required=not dist.is_initialized(),
            config_params=kwargs
        )

        if save_instance:
            self.model = model

        return model, optim


class NoneParallel(Parallel):
    def __init__(self):
        super().__init__(init_process_group=False, use_parallel=False)

    def process(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            kwargs: Optional[dict] = None,
            save_instance: bool = True
    ) -> Tuple[nn.Module, torch.optim.Optimizer]:
        model.to(self.device)

        if save_instance:
            self.model = model

        return model, optimizer