from typing import Optional, Tuple, List, Union

import torch
from torch.utils.data import Dataset

from llm_model import VLMConfig, LlmModel, VlmModel
from .base_trainer import BaseTrainer
from .dataset import SFTDataset
from .tools import TrainerTools
from .train_configs import TrainConfig, GenerationService
from .loss import LMLoss, KDLoss
from .utils import get_sft_collate_fn, get_dtype
from .partition_utils import add_fused_loss_head


class SFTTrainer(BaseTrainer):
    """
    SFTTrainer

    Args:
        train_config:
            - 全局训练配置，若为多模态模型，model_config 需为 VLMConfig 类型。

        eval_prompts:
            - 评估阶段用于测试生成的文本提示词列表。
            - [num_eval_prompts] 长度的字符串列表。

        generation_service:
            - 外部自定义生成服务接口

        eval_image_tags:
            - 用于多模态评估时，与 eval_prompts 严格一一对应的图像 Tag 标识列表（用于通过图片加载器解析像素特征）。
            - 与 eval_prompts 长度相同的列表，即 [num_eval_prompts]。
    """
    def __init__(
            self,
            *,
            train_config: TrainConfig,
            eval_prompts: List[str],
            generation_service: Optional[GenerationService] = None,
            eval_image_tags: Optional[List[Union[str, List[str]]]] = None
    ):
        self.sft_config = train_config.sft_config
        self.pixel_values_provider = (
            self.sft_config.pixel_values_provider
            if isinstance(train_config.model_config, VLMConfig)
            else None
        )
        self.eval_image_tags = eval_image_tags
        self.chunked_cross_entropy_size = self.sft_config.chunked_cross_entropy_size

        super().__init__(
            train_config=train_config,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=self.sft_config.gradient_accumulation_steps,
            return_logits=self.chunked_cross_entropy_size is None
        )

        self.criterion, self.kd_loss = self._init_loss()

    def _new_model(self, train_config: TrainConfig):
        if isinstance(train_config.model_config, VLMConfig):
            return VlmModel(train_config.model_config)
        else:
            return LlmModel(train_config.model_config)

    def _check_freeze_llm_model(self, model):
        # freeze llm model for vlm training
        if self.sft_config.freeze_llm_model:
            if not isinstance(model, VlmModel):
                raise ValueError(
                    "sft_config.freeze_llm_model=True is only supported for VlmModel "
                    "(freezes LLM backbone and trains only multi_modal_projector)."
                )
            for name, param in model.named_parameters():
                if not any(sub_module in name for sub_module in ['multi_modal_projector']):
                    param.requires_grad = False

            # model.embed_tokens.eval()
            # model.layers.eval()
            # model.head_norm.eval()
            # model.lm_head.eval()

    def _check_add_fused_head(self, model):
        if self.chunked_cross_entropy_size is not None:
            add_fused_loss_head(model, chunk_size=self.chunked_cross_entropy_size)

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        sft_collate_fn = get_sft_collate_fn(self.sft_config.mask_prompt)
        parallel_kwargs, data_loader_kwargs, sampler_kwargs = super()._convert_train_args()
        data_loader_kwargs.update({"collate_fn": sft_collate_fn})

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _get_pixel_values_dtype(self, model: Optional[torch.nn.Module] = None) -> torch.dtype:
        target_model = model if model is not None else getattr(self, 'train_model', None)
        if target_model is not None:
            unwrapped = target_model.module if hasattr(target_model, 'module') else target_model
            vision_tower = getattr(unwrapped, 'vision_tower', None)
            if isinstance(vision_tower, torch.nn.Module):
                first_param = next(vision_tower.parameters(), None)
                if first_param is not None:
                    return first_param.dtype
            first_param = next(unwrapped.parameters(), None)
            if first_param is not None:
                return first_param.dtype
        return get_dtype()

    def _get_pixel_values(self, batch_data):
        if self.pixel_values_provider and 'image_tags' in batch_data:
            valid_tags = []
            for tag in batch_data['image_tags']:
                if isinstance(tag, list):
                    valid_tags.extend(t for t in tag if t)
                elif tag:
                    valid_tags.append(tag)
            if len(valid_tags) > 0:
                pixel_values = self.pixel_values_provider(valid_tags)
                if pixel_values is not None:
                    return pixel_values.to(TrainerTools().parallel.device, self._get_pixel_values_dtype())

        return None

    def _get_eval_pixel_values_and_tokens_count(self, eval_idx):
        if not self.eval_image_tags or eval_idx >= len(self.eval_image_tags):
            return None, None

        eval_image_tag = self.eval_image_tags[eval_idx]
        if isinstance(self.train_config.model_config, VLMConfig) and self.pixel_values_provider and eval_image_tag:
            valid_tags = [t for t in eval_image_tag if t] if isinstance(eval_image_tag, list) else [eval_image_tag]
            if not valid_tags:
                return None, None
            raw_pixel_values = self.pixel_values_provider(valid_tags)
            if raw_pixel_values is not None:
                if self.generation_service is not None:
                    gen_model = getattr(self.generation_service, 'gen_model', None)
                    target_dtype = self._get_pixel_values_dtype(gen_model) if gen_model is not None else get_dtype()
                else:
                    target_dtype = self._get_pixel_values_dtype()
                pixel_values = raw_pixel_values.to(TrainerTools().parallel.device, target_dtype)
                return pixel_values, self.train_config.model_config.tokens_per_image

        return None, None

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        file_path = self.train_config.file_dataset[file_idx]
        block_size = self.sft_config.dataset_block_size

        image_tag_file_path = None
        tokens_per_image = -1
        image_tok = None

        if isinstance(self.train_config.model_config, VLMConfig):
            if self.sft_config.image_tags_file_dataset:
                image_tag_file_path = self.sft_config.image_tags_file_dataset[file_idx]

            if self.train_config.model_config.tokens_per_image:
                tokens_per_image = self.train_config.model_config.tokens_per_image

            image_tok = self.train_config.model_config.image_tok

        return SFTDataset(
            file_path,
            block_size,
            image_tag_file_path,
            tokens_per_image,
            image_tok=image_tok,
        ), file_path

    def _init_loss(self) -> Tuple[torch.nn.Module, Optional[torch.nn.Module]]:
        return LMLoss(), KDLoss() if self.sft_config.kd_config else None

    def _get_teacher_logits_and_kd_coef(
            self, inputs: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], float]:
        kd_config = self.sft_config.kd_config
        if kd_config is not None and kd_config.kd_coef > 0.0:
            with torch.no_grad():
                teacher_logits = kd_config.teacher_logits_provider(inputs, attention_mask)
            if teacher_logits is None:
                return None, 0.0
            return teacher_logits, kd_config.kd_coef
        return None, 0.0

    def _calc_loss(
            self,
            inputs,
            attention_mask,
            result,
            labels,
            model: Optional[torch.nn.Module] = None,
            teacher_logits: Optional[torch.Tensor] = None,
            kd_coef: Optional[float] = None,
            loss_denom: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(result, dict) and "loss" in result:
            return result["loss"], result.get("ce_loss", result["loss"])

        ce_loss = self.criterion(result['logits'], labels, loss_denom=loss_denom)

        if teacher_logits is None and kd_coef is None and self.sft_config.kd_config is not None and self.sft_config.kd_config.kd_coef > 0.0:
            teacher_logits, kd_coef = self._get_teacher_logits_and_kd_coef(inputs, attention_mask)

        if teacher_logits is None or not kd_coef or kd_coef <= 0.0:
            return ce_loss, ce_loss

        kd_loss = self.kd_loss(result['logits'], teacher_logits, labels, loss_denom=loss_denom)
        total_loss = (1.0 - kd_coef) * ce_loss + kd_coef * kd_loss
        return total_loss, ce_loss