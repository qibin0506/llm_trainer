from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset

from .base_trainer import BaseTrainer
from .utils import pretrain_collate_fn, TrainerTools
from .dataset import PretrainDataset
from .train_configs import TrainConfig, GenerationService
from .loss import LMLoss
from .partition_utils import add_fused_loss_head


class Trainer(BaseTrainer):
    """
    Trainer

    Args:
        train_config:
            - 全局训练配置，包含预训练配置 pretrain_config。

        eval_prompts:
            - 评估测试的提示词列表。
            - [num_eval_prompts] 长度的字符串列表。

        generation_service:
            - 自定义自回归生成服务。
    """
    def __init__(
            self,
            *,
            train_config: TrainConfig,
            eval_prompts: List[str],
            generation_service: Optional[GenerationService] = None,
    ):
        self.pretrain_config = train_config.pretrain_config
        self.chunked_cross_entropy_size = self.pretrain_config.chunked_cross_entropy_size

        super().__init__(
            train_config=train_config,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=self.pretrain_config.gradient_accumulation_steps,
            return_logits=self.chunked_cross_entropy_size is None
        )

        self.criterion = self._init_loss()

    def _check_add_fused_head(self, model):
        if self.chunked_cross_entropy_size is not None:
            add_fused_loss_head(model, chunk_size=self.chunked_cross_entropy_size)

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        parallel_kwargs, data_loader_kwargs, sampler_kwargs = super()._convert_train_args()
        data_loader_kwargs.update({"collate_fn": pretrain_collate_fn})

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        file_path = self.train_config.file_dataset[file_idx]
        block_size = self.pretrain_config.dataset_block_size
        return PretrainDataset(file_path, block_size, max(1, block_size - 1)), file_path

    def _calc_attention_mask(self, inputs):
        pad_id = TrainerTools().tokenizer.pad
        if pad_id is None:
            return torch.ones_like(inputs, dtype=torch.bool)
        return inputs != pad_id

    def _init_loss(self) -> torch.nn.Module:
        return LMLoss()

    def _calc_loss(
            self,
            inputs,
            attention_mask,
            result,
            labels,
            model: Optional[torch.nn.Module] = None,
            loss_denom: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(result, dict) and "loss" in result:
            return result["loss"]

        return self.criterion(result['logits'], labels, loss_denom=loss_denom)
