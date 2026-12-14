from typing import Tuple, List, Optional, Dict, Any
from contextlib import nullcontext
import gc
import math
from itertools import islice

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
import torch.nn as nn
import torch.nn.functional as F
from llm_model import LlmModel, ModelConfig

from .base_trainer import BaseTrainer
from .dataset import RLDataset
from .tools import TrainerTools
from .generate_utils import batch_generate
from .log import Logger
from .train_configs import TrainConfig, RewardFun, GenerationService, GenerateConfig
from .utils import (
    left_pad_sequence,
    log_softmax,
    disable_dropout_in_model,
    calc_position_ids,
    empty_cache,
    build_completion_mask,
)
from .checkpoint import save_checkpoint, save_steps, restore_rng_state_dict, preserve_rng_state
from .partition_utils import unwrap_model_for_generation, zero3_trace_guard, add_fused_log_prob_head


class BaseRLTrainer(BaseTrainer):
    """
    强化学习训练器公共基类 (PPO / GRPO / MOPD / Value Warmup 共享基础设施)。

    统一封装：
    - 冻结参考/策略模型初始化与 fused log-prob head 挂载
    - Rollout 采样生成（兼容外部 generation_service 与本地分块 batch_generate，含跨卡长度同步与空补全兜底）
    - Completion / Action 掩码构建、EOS 检测与 missing_eos_penalty 惩罚
    - 单模型分块 LogProbs 前向计算（支持 ZeRO-3 trace guard 与 fused head 长度保护）
    - 微批次梯度累积与 DeepSpeed 尾窗缩放步进
    - 统一的主训练循环（含断点续训快进、RNG 恢复、周期性存档/评估与提前终止）
    """

    def __init__(
            self,
            *,
            train_config: TrainConfig,
            reward_func: Optional[RewardFun] = None,
            eval_prompts: List[str],
            generation_service: Optional[GenerationService] = None,
            gradient_accumulation_steps: int = 1,
            chunked_log_probs_size: Optional[int] = None,
            rollout_eval_batch_size: Optional[int] = None,
            generate_config: Optional[GenerateConfig] = None,
    ):
        self.chunked_log_probs_size = chunked_log_probs_size
        self.rollout_eval_batch_size = rollout_eval_batch_size
        self.rl_generate_config = generate_config

        super().__init__(
            train_config=train_config,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=gradient_accumulation_steps,
            return_logits=self.chunked_log_probs_size is None,
        )

        self.reward_func = reward_func
        with preserve_rng_state():
            self.ref_model = self._init_ref_model()
        self.criterion = self._init_loss()

        if self.rl_generate_config is not None:
            self._warn_rollout_sampling_config(self.rl_generate_config)

    # ------------------------------------------------------------------
    # 子类可覆写钩子
    # ------------------------------------------------------------------
    def _init_ref_model(self):
        return None

    def _init_loss(self):
        raise NotImplementedError

    def _get_rollout_task_type(self) -> str:
        raise NotImplementedError

    def _get_rollout_group_size(self) -> int:
        return 1

    def _get_rollout_model_for_generation(self):
        return self.train_model

    def _get_rollout_generation_model(self, unwrapped_model):
        return unwrapped_model

    def _get_checkpoint_extra_module(self) -> Optional[nn.Module]:
        return None

    def _should_stop_training(self) -> bool:
        return False

    def _on_rollout_start(self, batch: int, batch_count_per_file: int):
        pass

    def _on_learning_start(self, batch: int, batch_count_per_file: int):
        pass

    def _evaluate_rollout_data(self, sample_data: dict) -> dict:
        raise NotImplementedError

    def _postprocess_rollout_data(self, rollout_data: dict) -> None:
        pass

    def _learning_phase(self, rollout_data: dict) -> dict:
        raise NotImplementedError

    def _log_train_stats(
            self,
            train_stats: dict,
            rollout_data: dict,
            epoch: int,
            file_idx: int,
            file_count: int,
            batch: int,
            batch_count_per_file: int,
    ):
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 通用模型、配置与数据集辅助方法
    # ------------------------------------------------------------------
    def _warn_rollout_sampling_config(self, gen_cfg: GenerateConfig):
        # 校验生成采样参数与策略求值分布的一致性
        if (
            (gen_cfg.top_p is not None and gen_cfg.top_p < 1.0)
            or (gen_cfg.top_k is not None and gen_cfg.top_k > 0)
            or (gen_cfg.repetition_penalty is not None and gen_cfg.repetition_penalty != 1.0)
        ):
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] Rollout generate_config uses truncation or penalties (top_p={gen_cfg.top_p}, "
                    f"top_k={gen_cfg.top_k}, repetition_penalty={gen_cfg.repetition_penalty}). "
                    f"This creates discrepancy between the sampling distribution and the un-truncated log_softmax evaluation. "
                    f"For on-policy RL, top_p=1.0, top_k=None, and repetition_penalty=1.0 are recommended."
                )

    def _new_model(self, train_config: TrainConfig):
        model = super()._new_model(train_config)
        disable_dropout_in_model(model)
        return model

    def _check_add_fused_head(self, model):
        if self.chunked_log_probs_size is not None:
            add_fused_log_prob_head(model, chunk_size=self.chunked_log_probs_size)

    def _init_frozen_model(
            self,
            weights_path: Optional[str] = None,
            model_config: Optional[ModelConfig] = None,
            offload_to_cpu: bool = False,
    ) -> nn.Module:
        target_model_config = model_config if model_config is not None else self.train_config.model_config
        parallel_kwargs = self._init_ref_model_args(target_model_config)
        is_zero3 = (
            self.is_ds
            and parallel_kwargs is not None
            and parallel_kwargs.get("zero_optimization", {}).get("stage", 0) == 3
        )

        if offload_to_cpu and not is_zero3:
            model = LlmModel(target_model_config)
            disable_dropout_in_model(model)
            model.eval()
            for param in model.parameters():
                param.requires_grad = False

            if weights_path:
                self._load_external_weights(model, weights_path)
            self._check_add_fused_head(model)
            model._offloaded_to_cpu = True
            return model

        if offload_to_cpu and is_zero3 and TrainerTools().parallel.is_main_process:
            Logger.std_log(
                "[Info] `offload_teachers_to_cpu=True` is ignored under DeepSpeed ZeRO-3, "
                "where parameter sharding/offloading is managed natively by ZeRO-3 `ds_config`."
            )

        with self._new_model_context(parallel_kwargs):
            if model_config is not None:
                model = LlmModel(target_model_config)
                disable_dropout_in_model(model)
            else:
                model = self._new_model(self.train_config)

        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        if weights_path:
            self._load_external_weights(model, weights_path)
        self._check_add_fused_head(model)

        model, _ = TrainerTools().parallel.process(
            model=model,
            optimizer=None,
            kwargs=parallel_kwargs,
            save_instance=False,
        )

        return model

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        file_path = self.train_config.file_dataset[file_idx]
        return RLDataset(file_path), file_path

    @staticmethod
    def _get_pad_token_id() -> int:
        eos_id = TrainerTools().tokenizer.end
        if TrainerTools().tokenizer.pad is not None:
            return TrainerTools().tokenizer.pad
        return eos_id if eos_id is not None else 0

    # ------------------------------------------------------------------
    # 通用 LogProbs 计算
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_completion_log_probs(
            outputs: dict,
            comp_ids: torch.Tensor,
            temperature: float,
            batch_size: int,
    ) -> torch.Tensor:
        comp_len = comp_ids.size(1)
        if isinstance(outputs, dict) and 'log_probs' in outputs:
            log_probs = outputs['log_probs']
            if comp_len == 0:
                log_probs = log_probs[:, :0]
            elif log_probs.size(1) > comp_len:
                log_probs = log_probs[:, -comp_len:]
            return log_probs

        if comp_len == 0:
            return outputs['logits'].new_empty((batch_size, 0), dtype=torch.float32)

        logits_completion = outputs['logits'][:, :-1, :][:, -comp_len:, :].float()
        if temperature != 1.0:
            logits_completion = logits_completion / temperature
        return log_softmax(logits_completion, comp_ids)

    def _compute_single_model_log_probs(
            self,
            model,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            completion_ids: torch.Tensor,
            completion_mask: Optional[torch.Tensor] = None,
            batch_size: Optional[int] = None,
            temperature: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        单模型 Completion LogProbs 前向计算：
        1. 支持 Active Token Filtering（fused_log_probs）：跳过 Prompt/Padding/Feedback 的 lm_head 投影；
        2. 支持按 batch_size 切片并独立包裹 zero3_trace_guard，杜绝多子批 no_grad 前向下的 Trace 累积。
        """
        is_no_grad = not torch.is_grad_enabled()
        use_fused = (self.chunked_log_probs_size is not None)
        if temperature is None:
            temperature = (self.rl_generate_config.temperature if self.rl_generate_config is not None else None) or 1.0

        def _step_forward(inp_ids, att_mask, comp_ids, comp_mask):
            guard = zero3_trace_guard(model) if is_no_grad else nullcontext()
            with guard:
                pos_ids = calc_position_ids(att_mask) if att_mask is not None else None
                comp_len = comp_ids.size(1)
                if comp_mask is None and att_mask is not None:
                    if comp_len == 0:
                        comp_mask = att_mask[:, :0].bool()
                    elif att_mask.size(1) >= comp_len:
                        comp_mask = att_mask[:, -comp_len:].bool()

                outputs = model(
                    input_ids=inp_ids,
                    attention_mask=att_mask,
                    position_ids=pos_ids,
                    completion_ids=comp_ids if use_fused else None,
                    completion_mask=comp_mask if use_fused else None,
                    temperature=temperature,
                    fused_log_probs=use_fused,
                    return_logits=not use_fused,
                )

                log_probs = self._extract_completion_log_probs(
                    outputs, comp_ids, temperature, inp_ids.size(0)
                )
                aux_loss = outputs.get('aux_loss', None) if isinstance(outputs, dict) else None
                return log_probs, aux_loss

        if batch_size is None or batch_size <= 0 or batch_size >= input_ids.size(0):
            return _step_forward(input_ids, attention_mask, completion_ids, completion_mask)

        all_log_probs = []
        aux_losses = []
        for i in range(0, input_ids.size(0), batch_size):
            c_input_ids = input_ids[i: i + batch_size]
            c_attention_mask = attention_mask[i: i + batch_size] if attention_mask is not None else None
            c_completion_ids = completion_ids[i: i + batch_size]
            c_completion_mask = completion_mask[i: i + batch_size] if completion_mask is not None else None
            log_probs, aux_loss = _step_forward(c_input_ids, c_attention_mask, c_completion_ids, c_completion_mask)
            all_log_probs.append(log_probs)
            if aux_loss is not None:
                aux_losses.append(aux_loss)

        total_log_probs = torch.cat(all_log_probs, dim=0)
        total_aux_loss = sum(aux_losses) / len(aux_losses) if len(aux_losses) > 0 else None
        return total_log_probs, total_aux_loss

    # ------------------------------------------------------------------
    # 通用 Rollout 采样、掩码、EOS 检测与奖励惩罚
    # ------------------------------------------------------------------
    def _sample_rollout_completions(self, batch_data: List[dict]) -> dict:
        device = TrainerTools().parallel.device
        eos_token_id = TrainerTools().tokenizer.end
        pad_token_id = self._get_pad_token_id()
        gen_cfg = self.rl_generate_config
        group_size = self._get_rollout_group_size()

        prompt_ids = [item["prompt"] for item in batch_data]
        gt_answer_ids = [item["answer"] for item in batch_data]
        domains = [item.get("domain", None) for item in batch_data]

        padded_prompt_ids = left_pad_sequence(prompt_ids, padding_value=pad_token_id).to(device)
        prompt_len = padded_prompt_ids.shape[1]

        prompt_lens = torch.tensor([len(p) for p in prompt_ids], dtype=torch.long, device=device)
        prompt_masks = (
            torch.arange(prompt_len, device=device).unsqueeze(0)
            >= (prompt_len - prompt_lens.unsqueeze(1))
        )

        if group_size > 1:
            # [batch*group_size, max_prompt_len]
            padded_prompt_ids = padded_prompt_ids.repeat_interleave(group_size, 0)
            prompt_masks = prompt_masks.repeat_interleave(group_size, 0)

        max_new_tokens = max(1, gen_cfg.max_new_tokens)

        external_gen_mask = None
        comp_lens_tensor = None
        dones_list = None
        feedbacks_list = None
        padded_gen_masks = []

        with torch.no_grad():
            rollout_model = self._get_rollout_model_for_generation()
            if self.generation_service is not None:
                service_output = self.generation_service(
                    rollout_model, padded_prompt_ids, gen_cfg, self._get_rollout_task_type()
                )

                completion_ids_list = service_output['completions']
                dones_list = service_output.get('dones', None)
                gen_masks_list = service_output.get('generation_masks', None)
                feedbacks_list = service_output.get('feedbacks', None)

                if gen_masks_list is not None:
                    assert len(gen_masks_list) == len(completion_ids_list)

                if dones_list is not None:
                    dones = torch.tensor(dones_list, dtype=torch.bool, device=device)
                else:
                    dones = None

                padded_completions = []
                padded_gen_masks = []
                max_comp_len = max((len(c) for c in completion_ids_list), default=0)
                if TrainerTools().parallel.parallel_train and dist.is_initialized():
                    max_comp_len_t = torch.tensor(max_comp_len, dtype=torch.long, device=device)
                    dist.all_reduce(max_comp_len_t, op=dist.ReduceOp.MAX)
                    max_comp_len = int(max_comp_len_t.item())

                if max_comp_len == 0:
                    max_comp_len = 1

                truncated_indices = [
                    idx for idx, comp in enumerate(completion_ids_list)
                    if len(comp) > max_new_tokens
                ]
                if max_comp_len > max_new_tokens:
                    if TrainerTools().parallel.is_main_process:
                        Logger.std_log(
                            f"[Warning] generation_service returned completions of length {max_comp_len} "
                            f"exceeding max_new_tokens ({max_new_tokens}). Completions will be truncated, "
                            f"and terminal status will be invalidated for truncated sequences."
                        )
                    if dones is not None and truncated_indices:
                        for idx in truncated_indices:
                            dones[idx] = False

                max_comp_len = min(max_comp_len, max_new_tokens)

                comp_lens = []
                for idx, comp in enumerate(completion_ids_list):
                    if gen_masks_list is not None and idx < len(gen_masks_list):
                        assert len(gen_masks_list[idx]) == len(comp), (
                            f"Sample {idx}: len(generation_masks) ({len(gen_masks_list[idx])}) "
                            f"!= len(completions) ({len(comp)})"
                        )
                    comp = comp[:max_comp_len]
                    comp_lens.append(len(comp))
                    pad_len = max_comp_len - len(comp)
                    padded_completions.append(comp + [pad_token_id] * pad_len)

                    if gen_masks_list is not None and idx < len(gen_masks_list):
                        g_mask = gen_masks_list[idx][:max_comp_len]
                        mask_pad_len = max_comp_len - len(g_mask)
                        padded_gen_masks.append(g_mask + [False] * mask_pad_len)

                completion_ids = torch.tensor(padded_completions, dtype=torch.long, device=device)
                comp_lens_tensor = torch.tensor(comp_lens, dtype=torch.long, device=device)
                if padded_gen_masks:
                    external_gen_mask = torch.tensor(padded_gen_masks, dtype=torch.bool, device=device)

                if dones is None:
                    if eos_token_id is None or completion_ids.size(1) == 0:
                        dones = torch.zeros(completion_ids.size(0), dtype=torch.bool, device=device)
                    else:
                        valid_pos = torch.arange(completion_ids.size(1), device=device).unsqueeze(0) < comp_lens_tensor.unsqueeze(1)
                        if external_gen_mask is not None:
                            # 多轮 Agent 模式：仅检查最后一个有效 action token 是否为 EOS，避免前轮或环境反馈中的 </s> 误判为已终止
                            action_pos = valid_pos & external_gen_mask
                            seq_idx = torch.arange(completion_ids.size(1), device=device).unsqueeze(0)
                            last_act_idx = torch.where(action_pos, seq_idx, torch.tensor(-1, device=device)).max(dim=1).values
                            has_act = last_act_idx >= 0
                            b_idx = torch.arange(completion_ids.size(0), device=device)
                            last_act_tok = torch.where(
                                has_act,
                                completion_ids[b_idx, last_act_idx.clamp(min=0)],
                                torch.tensor(pad_token_id, device=device),
                            )
                            dones = (last_act_tok == eos_token_id) & has_act
                        else:
                            dones = torch.any((completion_ids == eos_token_id) & valid_pos, dim=1)
                    if truncated_indices:
                        dones[truncated_indices] = False

                dones_list = dones.cpu().tolist()
                full_ids = torch.cat([padded_prompt_ids, completion_ids], dim=1)
                TrainerTools().parallel.wait('rollout')
            else:
                with unwrap_model_for_generation(rollout_model) as unwrapped_model:
                    orig_training = unwrapped_model.training
                    unwrapped_model.eval()
                    try:
                        generation_model = self._get_rollout_generation_model(unwrapped_model)
                        gen_chunk_size = gen_cfg.chunked_generate_size
                        if gen_chunk_size is None or gen_chunk_size <= 0:
                            gen_chunk_size = padded_prompt_ids.size(0)

                        chunk_completions = []
                        max_comp_len = 0
                        for start_idx in range(0, padded_prompt_ids.size(0), gen_chunk_size):
                            chunk_prompts = padded_prompt_ids[start_idx: start_idx + gen_chunk_size]
                            chunk_masks = prompt_masks[start_idx: start_idx + gen_chunk_size]
                            chunk_out, _ = batch_generate(
                                model=generation_model,
                                tokens=chunk_prompts,
                                attention_mask=chunk_masks,
                                max_new_tokens=max_new_tokens,
                                temperature=gen_cfg.temperature,
                                top_k=gen_cfg.top_k,
                                top_p=gen_cfg.top_p,
                                repetition_penalty=gen_cfg.repetition_penalty,
                                exclude_penalty_tokens=gen_cfg.exclude_penalty_tokens,
                                suppress_tokens=gen_cfg.suppress_tokens,
                                device=device,
                                return_logits=False,
                                auto_prefix_cache=gen_cfg.auto_prefix_cache,
                            )
                            comp = chunk_out[:, prompt_len:]
                            max_comp_len = max(max_comp_len, comp.shape[1])
                            chunk_completions.append(comp)

                        # 跨卡全局同步最大补全长度：
                        # 1. 彻底解决各 Rank 生成结束时间不同、短序列 Rank 提前退出上下文引发的相移死锁 (Phase Mismatch)
                        # 2. 保证全卡 completion_ids 的 sequence_length 严格对齐，避免异构张量维度导致后续通信或计算错位
                        if TrainerTools().parallel.parallel_train and dist.is_initialized():
                            max_comp_len_t = torch.tensor(max_comp_len, dtype=torch.long, device=device)
                            dist.all_reduce(max_comp_len_t, op=dist.ReduceOp.MAX)
                            max_comp_len = int(max_comp_len_t.item())

                        is_empty_completion = (max_comp_len == 0)
                        if is_empty_completion:
                            if TrainerTools().parallel.is_main_process:
                                Logger.std_log(
                                    "[Warning] All sequences generated 0 new tokens (empty completion). "
                                    "Padding completion length to 1 with pad_token_id to prevent negative slice crash."
                                )
                            max_comp_len = 1
                            comp_lens_tensor = torch.zeros(padded_prompt_ids.size(0), dtype=torch.long, device=device)
                            chunk_completions = [
                                torch.full((comp.size(0), 1), pad_token_id, dtype=torch.long, device=device)
                                for comp in chunk_completions
                            ]

                        padded_comps = [
                            F.pad(comp, (0, max_comp_len - comp.shape[1]), value=pad_token_id)
                            if comp.shape[1] < max_comp_len else comp
                            for comp in chunk_completions
                        ]
                        completion_ids = torch.cat(padded_comps, dim=0)
                        full_ids = torch.cat([padded_prompt_ids, completion_ids], dim=1)

                        TrainerTools().parallel.wait('rollout')
                    finally:
                        if orig_training:
                            unwrapped_model.train()
                        else:
                            unwrapped_model.eval()

                    if is_empty_completion or eos_token_id is None:
                        dones = torch.zeros(completion_ids.size(0), dtype=torch.bool, device=device)
                    else:
                        dones = torch.any(completion_ids == eos_token_id, dim=1)
                    dones_list = dones.cpu().tolist()

        return {
            'prompt_ids': prompt_ids,
            'gt_answer_ids': gt_answer_ids,
            'domains': domains,
            'group_size': group_size,
            'padded_prompt_ids': padded_prompt_ids,
            'prompt_masks': prompt_masks,
            'completion_ids': completion_ids,
            'comp_lens': comp_lens_tensor,
            'full_ids': full_ids,
            'dones': dones,
            'dones_list': dones_list,
            'feedbacks_list': feedbacks_list,
            'external_gen_mask': external_gen_mask,
            'padded_gen_masks': padded_gen_masks,
            'max_new_tokens': max_new_tokens,
        }

    @staticmethod
    def _build_rollout_masks(
            completion_ids: torch.Tensor,
            external_gen_mask: Optional[torch.Tensor],
            comp_lens: Optional[torch.Tensor],
            eos_token_id: Optional[int],
            pad_token_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = completion_ids.device
        if external_gen_mask is not None:
            # 多轮 Agent 模式：按真实轨迹长度构造连续掩码，兼容 pad_token_id == eos_token_id
            if comp_lens is not None:
                max_comp_len = completion_ids.size(1)
                completion_pad_mask = torch.arange(max_comp_len, device=device).unsqueeze(0) < comp_lens.unsqueeze(1)
            else:
                completion_pad_mask = (completion_ids != pad_token_id)
            loss_mask = completion_pad_mask & external_gen_mask
        else:
            # 单轮模式：使用精准的 EOS 截断与 pad==eos 保护；若有 comp_lens 则同步截断有效长度
            loss_mask = build_completion_mask(completion_ids, eos_token_id, pad_token_id)
            if comp_lens is not None:
                valid_pos = torch.arange(completion_ids.size(1), device=device).unsqueeze(0) < comp_lens.unsqueeze(1)
                loss_mask = loss_mask & valid_pos
            completion_pad_mask = loss_mask

        return loss_mask, completion_pad_mask

    @staticmethod
    def _sync_can_skip_rollout_forward(can_skip: bool, device: torch.device) -> bool:
        # 跨卡同步跳过前向的布尔决策，防止多卡样本数微小差异下 ZeRO-3 AllGather 通信队列错位死锁
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            skip_tensor = torch.tensor(1 if can_skip else 0, dtype=torch.int32, device=device)
            dist.all_reduce(skip_tensor, op=dist.ReduceOp.MIN)
            return bool(skip_tensor.item() == 1)
        return can_skip

    @staticmethod
    def _build_extra_reward_kwargs(
            dones_list: Optional[List[bool]],
            padded_gen_masks: List[List[bool]],
            external_gen_mask: Optional[torch.Tensor],
            feedbacks_list: Optional[List[Any]],
    ) -> Dict[str, Any]:
        extra_reward_kwargs: Dict[str, Any] = {}
        if dones_list is not None:
            extra_reward_kwargs['dones'] = dones_list
        if padded_gen_masks:
            extra_reward_kwargs['generation_masks'] = padded_gen_masks
        elif external_gen_mask is not None:
            extra_reward_kwargs['generation_masks'] = external_gen_mask.cpu()
        if feedbacks_list is not None:
            extra_reward_kwargs['feedbacks'] = feedbacks_list
        return extra_reward_kwargs

    @staticmethod
    def _compute_last_token_and_eos(
            completion_ids: torch.Tensor,
            loss_mask: torch.Tensor,
            external_gen_mask: Optional[torch.Tensor],
            eos_token_id: Optional[int],
            pad_token_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        统一计算每个样本在模型生成区域（action tokens）的最后一个有效 Token 位置与 EOS 结束符判定。
        返回: (last_token_indices, valid_indices_mask, batch_range, has_eos)
        """
        device = completion_ids.device
        gen_indices = torch.where(
            loss_mask,
            torch.arange(completion_ids.size(1), device=device).unsqueeze(0),
            torch.tensor(-1, device=device),
        )
        last_token_indices = gen_indices.max(dim=1).values
        valid_indices_mask = last_token_indices >= 0
        batch_range = torch.arange(completion_ids.size(0), device=device)

        if eos_token_id is None:
            has_eos = torch.zeros(completion_ids.size(0), dtype=torch.bool, device=device)
        elif external_gen_mask is not None:
            # 多轮 Agent 模式：以模型最后一个有效 action token 是否为 eos_token_id 判定是否正常结束
            last_action_tokens = torch.where(
                valid_indices_mask,
                completion_ids[batch_range, last_token_indices.clamp(min=0)],
                torch.tensor(pad_token_id, device=device),
            )
            has_eos = (last_action_tokens == eos_token_id) & valid_indices_mask
        else:
            # 单轮模式：仅在有效 loss_mask 范围内判定是否包含 eos_token_id
            has_eos = torch.any((completion_ids == eos_token_id) & loss_mask, dim=1)

        return last_token_indices, valid_indices_mask, batch_range, has_eos

    @staticmethod
    def _apply_missing_eos_penalty(
            rewards_tensor: torch.Tensor,
            has_eos: torch.Tensor,
            valid_indices_mask: torch.Tensor,
            batch_range: torch.Tensor,
            last_token_indices: torch.Tensor,
            penalty: Optional[float],
            eos_token_id: Optional[int],
    ) -> None:
        if penalty is None or eos_token_id is None:
            return
        missing_eos_mask = (~has_eos) & valid_indices_mask
        if not missing_eos_mask.any():
            return
        if rewards_tensor.dim() == 2:
            m_batch = batch_range[missing_eos_mask]
            m_last = last_token_indices[missing_eos_mask]
            rewards_tensor[m_batch, m_last] -= penalty
        elif rewards_tensor.dim() == 1:
            rewards_tensor[missing_eos_mask] -= penalty

    def _init_cached_old_log_probs(
            self,
            old_log_probs: Optional[torch.Tensor],
            total_samples: int,
            comp_len: int,
            rl_epochs: int,
            micro_batch_size: int,
            device: torch.device,
    ) -> Optional[torch.Tensor]:
        """
        若 Rollout 阶段跳过了 old_log_probs 计算，在 multi-epoch (rl_epochs > 1) 情况下，
        仅当单批样本数未超过单个梯度累积窗口 (保证 epoch 0 内部模型权重无中途更新漂移) 时，
        分配缓存以记录首轮前向的 log_probs 供后续 epoch 复用。
        """
        samples_per_accum_window = micro_batch_size * self.gradient_accumulation_steps
        if old_log_probs is None and rl_epochs > 1 and total_samples <= samples_per_accum_window:
            return torch.empty((total_samples, comp_len), dtype=torch.float32, device=device)
        return None

    # ------------------------------------------------------------------
    # 通用微批次反向传播与梯度累积步进
    # ------------------------------------------------------------------
    def _step_micro_batch(
            self,
            loss_unscaled: torch.Tensor,
            mini_batch_start: int,
            total_samples: int,
            micro_batch_size: int,
            micro_batch_idx: int,
    ) -> Tuple[int, bool, bool]:
        """
        执行单个微批次的反向传播与梯度累积边界判定（兼容 DeepSpeed 与普通 DDP/单卡）。
        返回: (updated_micro_batch_idx, need_update_step, is_last_mini_batch)
        """
        is_last_mini_batch = (mini_batch_start + micro_batch_size >= total_samples)
        total_mbs = math.ceil(total_samples / micro_batch_size)
        mb_idx_0 = mini_batch_start // micro_batch_size
        window_start_mb = (mb_idx_0 // self.gradient_accumulation_steps) * self.gradient_accumulation_steps
        actual_accum_steps = min(self.gradient_accumulation_steps, total_mbs - window_start_mb)

        if self.is_ds:
            if is_last_mini_batch:
                self.train_model.set_gradient_accumulation_boundary(True)
                need_update_step = True
            else:
                need_update_step = self.train_model.is_gradient_accumulation_boundary()

            if actual_accum_steps < self.gradient_accumulation_steps:
                scale_factor = self.gradient_accumulation_steps / actual_accum_steps
                self._backward_loss(loss_unscaled * scale_factor, actual_accum_steps)
            else:
                self._backward_loss(loss_unscaled, self.gradient_accumulation_steps)
        else:
            micro_batch_idx += 1
            need_update_step = (
                micro_batch_idx % self.gradient_accumulation_steps == 0
                or is_last_mini_batch
            )
            self._backward_loss(loss_unscaled, actual_accum_steps)

        return micro_batch_idx, need_update_step, is_last_mini_batch

    # ------------------------------------------------------------------
    # 通用 RL 主训练循环
    # ------------------------------------------------------------------
    def train(self):
        global_steps_since_last_save = 0
        global_steps_since_last_eval = 0

        stop_training = self._should_stop_training()
        stop_dataloader_rng_state = None
        need_save_on_stop = False
        current_epoch = self.resume_epoch
        current_file_idx = self.resume_file_idx
        current_batch_idx = self.resume_batch_idx

        for epoch in range(self.resume_epoch, self.train_config.n_epochs):
            if stop_training:
                break
            self.train_model.train()
            file_count = len(self.train_config.file_dataset)
            start_file_idx = self.resume_file_idx if epoch == self.resume_epoch else 0

            for file_idx in range(start_file_idx, file_count):
                if stop_training:
                    break
                dataset, file_path = self._create_dataset(file_idx)
                train_data_loader = TrainerTools().parallel.process_dataloader(
                    dataset=dataset,
                    data_loader_kwargs=self.data_loader_kwargs,
                    sampler_kwargs=self.sampler_kwargs,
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

                for batch, batch_data in enumerate(data_iterator):
                    if self.resume_rng_state is not None:
                        restore_rng_state_dict(self.resume_rng_state)
                        self.resume_rng_state = None

                    batch = skip_batches + batch
                    next_batch_idx = batch + 1
                    if next_batch_idx >= batch_count_per_file:
                        if file_idx + 1 >= file_count:
                            current_epoch = epoch + 1
                            current_file_idx = 0
                            current_batch_idx = 0
                        else:
                            current_epoch = epoch
                            current_file_idx = file_idx + 1
                            current_batch_idx = 0
                    else:
                        current_epoch = epoch
                        current_file_idx = file_idx
                        current_batch_idx = next_batch_idx

                    self._on_rollout_start(batch, batch_count_per_file)
                    try:
                        sample_data = self._sample_rollout_completions(batch_data)
                        rollout_data = self._evaluate_rollout_data(sample_data)
                        del sample_data
                        self._postprocess_rollout_data(rollout_data)
                    except Exception as e:
                        self._on_exception(e, epoch, batch)

                    try:
                        self._on_learning_start(batch, batch_count_per_file)
                        steps_before = self.lr_scheduler.cur_steps
                        train_stats = self._learning_phase(rollout_data)
                        actual_updates = max(0, self.lr_scheduler.cur_steps - steps_before)
                        global_steps_since_last_save += actual_updates
                        global_steps_since_last_eval += actual_updates

                        self._log_train_stats(
                            train_stats=train_stats,
                            rollout_data=rollout_data,
                            epoch=epoch,
                            file_idx=file_idx,
                            file_count=file_count,
                            batch=batch,
                            batch_count_per_file=batch_count_per_file,
                        )

                        saved_this_batch = False
                        if 0 < self.train_config.save_interval <= global_steps_since_last_save:
                            is_epoch_last_batch = (next_batch_idx >= batch_count_per_file) and (file_idx + 1 >= file_count)
                            if not is_epoch_last_batch:
                                save_checkpoint(
                                    model=self.train_model,
                                    optimizer=self.optimizer,
                                    extra_module=self._get_checkpoint_extra_module(),
                                    scaler=self.scaler,
                                )
                                save_steps(
                                    epoch=current_epoch,
                                    file_idx=current_file_idx,
                                    batch_idx=current_batch_idx,
                                    lr_scheduler=self.lr_scheduler,
                                    dataloader_rng_state=None if next_batch_idx >= batch_count_per_file else dataloader_rng_state,
                                )
                                saved_this_batch = True
                            global_steps_since_last_save %= self.train_config.save_interval

                        if 0 < self.train_config.eval_interval <= global_steps_since_last_eval:
                            self._on_batch_end(tag=f'epoch:{epoch}/batch:{batch}')
                            global_steps_since_last_eval %= self.train_config.eval_interval

                        del rollout_data

                        if self._should_stop_training():
                            stop_training = True
                            stop_dataloader_rng_state = None if next_batch_idx >= batch_count_per_file else dataloader_rng_state
                            need_save_on_stop = not saved_this_batch
                            break
                    except Exception as e:
                        self._on_exception(e, epoch, batch)

                if self.resume_rng_state is not None:
                    restore_rng_state_dict(self.resume_rng_state)
                    self.resume_rng_state = None

                try:
                    # 一个文件训练结束后，清理内存
                    del train_data_loader
                    del dataset
                    del data_iterator
                    del dataloader_rng_state
                    del batch_data
                    del train_stats
                except UnboundLocalError:
                    pass

                if hasattr(TrainerTools().parallel, '_sampler'):
                    TrainerTools().parallel._sampler = None

                gc.collect()
                empty_cache()

            if stop_training:
                break

            # end epoch: reset resume state
            self.resume_file_idx = 0
            self.resume_batch_idx = 0

            save_checkpoint(
                model=self.train_model,
                optimizer=self.optimizer,
                extra_module=self._get_checkpoint_extra_module(),
                scaler=self.scaler,
            )
            save_steps(
                epoch=epoch + 1,
                file_idx=0,
                batch_idx=0,
                lr_scheduler=self.lr_scheduler,
            )

            global_steps_since_last_save = 0
            global_steps_since_last_eval = 0

            TrainerTools().parallel.on_epoch_end(epoch)
            try:
                self._on_epoch_end(tag=f'epoch:{epoch}')
            except Exception as e:
                self._on_exception(e, epoch, -1)

        if stop_training and need_save_on_stop:
            save_checkpoint(
                model=self.train_model,
                optimizer=self.optimizer,
                extra_module=self._get_checkpoint_extra_module(),
                scaler=self.scaler,
            )
            save_steps(
                epoch=current_epoch,
                file_idx=current_file_idx,
                batch_idx=current_batch_idx,
                lr_scheduler=self.lr_scheduler,
                dataloader_rng_state=stop_dataloader_rng_state,
            )

        TrainerTools().parallel.destroy()
