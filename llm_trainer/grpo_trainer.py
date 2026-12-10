from typing import Tuple, List, Optional
import math

import torch
import torch.distributed as dist

from .base_rl_trainer import BaseRLTrainer
from .loss import GRPOLoss
from .tools import TrainerTools
from .log import Logger
from .train_configs import TrainConfig, RewardFun, GenerationService
from .utils import (
    autocast,
    fold_rewards_to_preceding_action,
)


class GRPOTrainer(BaseRLTrainer):
    """
    GRPOTrainer

    Args:
        train_config:
            - 全局训练配置，必须包含 grpo_config。

        reward_func:
            - 基于 Rule 规则或 RM 模型的奖励打分函数，支持 1D 标量或 2D 逐 Token 序列奖励。

        generation_service:
            - 外部自定义生成服务接口

        eval_prompts:
            - 评估测试的提示词列表。
            - [num_eval_prompts] 长度的字符串列表。
    """
    def __init__(
            self,
            *,
            train_config: TrainConfig,
            reward_func: RewardFun,
            generation_service: Optional[GenerationService] = None,
            eval_prompts: List[str]
    ):
        self.grpo_config = train_config.grpo_config
        grpo_batch_size = self.grpo_config.grpo_batch_size
        grad_accum_steps = max(1, self.grpo_config.gradient_accumulation_steps)
        assert grpo_batch_size > 0, f'grpo_batch_size must be > 0, got {grpo_batch_size}'
        total_generated_seqs = train_config.batch_size * self.grpo_config.group_size
        assert total_generated_seqs % (grpo_batch_size * grad_accum_steps) == 0, \
            '(batch_size * group_size) % (grpo_batch_size * gradient_accumulation_steps) must be zero!'

        super().__init__(
            train_config=train_config,
            reward_func=reward_func,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=self.grpo_config.gradient_accumulation_steps,
            chunked_log_probs_size=self.grpo_config.chunked_log_probs_size,
            rollout_eval_batch_size=self.grpo_config.rollout_eval_batch_size,
            generate_config=self.grpo_config.generate_config,
        )

        self._validate_grpo_config()

    def _validate_grpo_config(self):
        if self.grpo_config.loss_type == "luspo" and self.grpo_config.loss_importance_sampling_level != "sequence":
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    "[Warning] When using 'luspo' loss, `loss_importance_sampling_level` should ideally "
                    "be set to 'sequence' to properly mirror the Length-Bias mitigation setup from the LUSPO paper."
                )

        # 校验 VESPO 的配置冗余
        if self.grpo_config.loss_type == "vespo" and self.grpo_config.loss_importance_sampling_level != "token":
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    "[Warning] VESPO computes sequence-level importance weights internally. "
                    "Your `loss_importance_sampling_level` setting will be ignored for the Gamma weights computation."
                )

        # 校验 CISPO 的 loss_clip_eps_high 配置合理性（CISPO 中该参数代表比率绝对上界，推荐值为 5.0）
        if self.grpo_config.loss_type == "cispo":
            overridden_from = getattr(self.grpo_config, "_cispo_eps_high_overridden_from", None)
            if overridden_from is not None and TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `loss_type` is 'cispo', where `loss_clip_eps_high` represents the absolute upper bound "
                    f"for importance sampling ratios (recommended: 5.0 in ScaleRL). "
                    f"Auto-calibrated `loss_clip_eps_high` from {overridden_from} to {self.grpo_config.loss_clip_eps_high}."
                )
            eff_eps_high = (
                self.grpo_config.loss_clip_eps_high
                if self.grpo_config.loss_clip_eps_high is not None
                else self.grpo_config.loss_clip_eps
            )
            if eff_eps_high <= 1.0 and TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `loss_type` is 'cispo', where `loss_clip_eps_high` represents the absolute upper bound "
                    f"for importance sampling ratios (recommended: 5.0 in ScaleRL), but it is currently set to "
                    f"{eff_eps_high} (<= 1.0). This will clip all normal ratios (~1.0). Please verify your config."
                )

        # 校验 clip_eps 与重要性采样级别的匹配性
        if self.grpo_config.loss_importance_sampling_level == "sequence" and self.grpo_config.loss_clip_eps > 0.05:
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `loss_importance_sampling_level` is 'sequence' (e.g. GSPO/LUSPO), but `loss_clip_eps` is set to "
                    f"{self.grpo_config.loss_clip_eps} (> 0.05). For sequence-level importance sampling, smaller epsilons "
                    f"(such as 3e-4 ~ 4e-4) are standard to prevent ratio explosion. Please verify your config."
                )
        elif self.grpo_config.loss_importance_sampling_level == "token" and self.grpo_config.loss_clip_eps < 1e-2:
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `loss_importance_sampling_level` is 'token', but `loss_clip_eps` is set to "
                    f"{self.grpo_config.loss_clip_eps} (< 0.01). This will cause severe over-clipping for token-level GRPO. "
                    f"Consider using standard clip epsilon (e.g. 0.2)."
                )

        if (self.grpo_config.loss_importance_sampling_level == "sequence"
                and self.grpo_config.loss_type in ["bnpo", "dr_grpo", "cispo", "dapo"]):
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `loss_importance_sampling_level='sequence'` (e.g. GSPO) is theoretically conflicting with "
                    f"token-level normalization in '{self.grpo_config.loss_type}'. For sequence-level importance sampling, "
                    f"use standard 'grpo' or 'luspo'."
                )

    def _get_rollout_task_type(self) -> str:
        return 'grpo'

    def _get_rollout_group_size(self) -> int:
        return self.grpo_config.group_size

    def _on_rollout_start(self, batch: int, batch_count_per_file: int):
        if TrainerTools().parallel.is_main_process:
            Logger.std_log(f'[GRPO] Generating rollouts for batch {batch + 1}/{batch_count_per_file}...')

    def _on_learning_start(self, batch: int, batch_count_per_file: int):
        if TrainerTools().parallel.is_main_process:
            Logger.std_log(f'[GRPO] Training on rollouts for batch {batch + 1}/{batch_count_per_file}...')

    def _init_ref_model(self):
        # beta == 0，不需要ref_model
        if self.grpo_config.loss_beta == 0.0:
            return None

        if not self.grpo_config.ref_model_weights_path:
            raise ValueError(
                "GRPO `loss_beta` > 0 requires a reference model to compute KL divergence, "
                "but `ref_model_weights_path` is not configured! "
                "Please configure `ref_model_weights_path` in GRPOConfig to prevent using randomly initialized weights in distributed training."
            )

        return self._init_frozen_model(self.grpo_config.ref_model_weights_path)

    def _init_loss(self):
        return GRPOLoss(
            beta=self.grpo_config.loss_beta,
            clip_eps_low=self.grpo_config.loss_clip_eps,
            clip_eps_high=self.grpo_config.loss_clip_eps_high,
            delta=self.grpo_config.loss_delta,
            importance_sampling_level=self.grpo_config.loss_importance_sampling_level,
            loss_type=self.grpo_config.loss_type,
            sapo_temperature_pos=self.grpo_config.sapo_temperature_pos,
            sapo_temperature_neg=self.grpo_config.sapo_temperature_neg,
            vespo_k_pos=self.grpo_config.vespo_k_pos,
            vespo_lambda_pos=self.grpo_config.vespo_lambda_pos,
            vespo_k_neg=self.grpo_config.vespo_k_neg,
            vespo_lambda_neg=self.grpo_config.vespo_lambda_neg,
            use_bias_correction_kl=self.grpo_config.use_bias_correction_kl,
        )

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        parallel_kwargs, data_loader_kwargs, sampler_kwargs = super()._convert_train_args()

        if parallel_kwargs:
            parallel_kwargs['train_micro_batch_size_per_gpu'] = self.grpo_config.grpo_batch_size

        data_loader_kwargs.update({"collate_fn": lambda x: x})

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _compute_completion_log_probs(
            self,
            model,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            completion_ids: torch.Tensor,
            completion_mask: Optional[torch.Tensor] = None,
            batch_size: Optional[int] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self._compute_single_model_log_probs(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            batch_size=batch_size,
        )

    def _compute_group_relative_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        group_size = self.grpo_config.group_size
        rewards_fp32 = rewards.float()

        # Reshape rewards to group by prompt: [batch, group_size]
        rewards_by_group = rewards_fp32.view(-1, group_size)

        # 使用 nanmean，仅基于组内有效样本计算均值，排除 NaN 干扰
        # 当某组全为 NaN 时，nanmean 得到 NaN，nan_to_num 兜底为 0.0
        group_means = torch.nan_to_num(torch.nanmean(rewards_by_group, dim=1, keepdim=True), nan=0.0)

        scale_rewards = self.grpo_config.scale_rewards
        if scale_rewards is None:
            scale_rewards = (self.grpo_config.loss_type != "dr_grpo")

        if scale_rewards:
            # 使用无偏 (unbiased=True) 估计计算组内有效标准差
            valid_mask = ~torch.isnan(rewards_by_group)
            valid_counts = valid_mask.sum(dim=1, keepdim=True)

            diff = torch.where(valid_mask, rewards_by_group - group_means, torch.zeros_like(rewards_by_group))
            variance = (diff ** 2).sum(dim=1, keepdim=True) / (valid_counts - 1).clamp(min=1.0)
            group_stds = torch.sqrt(variance)

            # 当组内有效样本 < 2 或标准差极小时，不进行 std 缩放
            is_valid = (valid_counts >= 2) & (group_stds > 1e-6)
            norm_adv = (rewards_by_group - group_means) / (group_stds + 1e-8)
            advantages = torch.where(is_valid, norm_adv, torch.zeros_like(rewards_by_group))
        else:
            advantages = rewards_by_group - group_means

        # 最终将包含 NaN 的无效样本优势置为 0.0，杜绝产生错误梯度
        advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)
        return advantages.view_as(rewards).to(dtype=rewards.dtype).unsqueeze(1)

    def _compute_multi_turn_advantages(
            self,
            rewards_tensor: torch.Tensor,
            loss_mask: torch.Tensor,
            gamma: float = 1.0
    ) -> torch.Tensor:
        """
        针对多轮交互 Agent 的轨迹级整体评估。

        - 轨迹级评估: 每个候选样本在整条多轮轨迹结束时给出一个全局评分 R_i (若为 2D 稠密奖励则累加属于 Action 的有效增量)；
        - 组内相对标准化: 基于同 Prompt 组计算均值与标准差，消除尺度与幸存者偏差；
        - 共享优势: 整条轨迹的所有有效 Action Token 共享该标准化优势，彻底解决多轮 Return-to-Go 量纲与时间视界失配问题。
        """
        if rewards_tensor.dim() == 2:
            masked_rewards = torch.where(
                loss_mask,
                rewards_tensor.float(),
                torch.zeros_like(rewards_tensor, dtype=torch.float32)
            )
            if gamma == 1.0:
                trajectory_rewards = masked_rewards.sum(dim=-1)
            else:
                # 按有效 Action 步序施加时间折扣，与 token-level PRM 的因果折扣语义保持一致
                action_steps = (loss_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
                discounts = torch.pow(
                    torch.tensor(gamma, device=rewards_tensor.device, dtype=torch.float32),
                    action_steps.float()
                )
                trajectory_rewards = torch.where(
                    loss_mask,
                    masked_rewards * discounts,
                    torch.zeros_like(masked_rewards)
                ).sum(dim=-1)
            # 2D 稠密奖励下，空补全（无任何有效 action token）求和为 0.0 会污染组内基线（尤其奖励偏负时），置为 NaN 剔除
            has_valid_action = loss_mask.any(dim=-1)
            trajectory_rewards = torch.where(
                has_valid_action,
                trajectory_rewards,
                torch.full_like(trajectory_rewards, float('nan')),
            )
        elif rewards_tensor.dim() == 1:
            trajectory_rewards = rewards_tensor.float()
        else:
            raise ValueError(f"Unsupported rewards_tensor dim: {rewards_tensor.dim()}, expected 1 or 2.")

        # 标准组内相对优势计算，返回 [batch_size, 1] 标量优势
        return self._compute_group_relative_advantages(trajectory_rewards)

    def _compute_token_level_prm_advantages(
            self,
            rewards_tensor: torch.Tensor,
            loss_mask: torch.Tensor,
            gamma: float = 1.0
    ) -> torch.Tensor:
        """
        针对单轮/多轮推理任务中 2D Token-level / Step-level PRM 过程奖励的细粒度因果时序信用分配。

        1. 沿时序从后向前反向累积计算各 Token 的因果未来折现回报 (Reward-to-Go):
           G_{i, t} = r_{i, t} + gamma * G_{i, t+1}
        2. 按同 Prompt 组在各时步活跃 Token 之间进行组内归一化：
           - 处于活跃状态的候选根据其 Reward-to-Go 进行组内标准化；
           - 已提前终止的候选在后续时步因果未来回报自然为 0.0，避免末步单 Token 奖励拉低基线导致长序列获得虚假正优势。
        3. 保留 Token-level 细粒度优势分布，彻底解决 PRM 奖励被粗暴求和退化为标量 ORM 的缺陷。
        """
        batch_size, seq_len = rewards_tensor.shape
        if seq_len == 0:
            return torch.zeros_like(rewards_tensor)
        group_size = self.grpo_config.group_size
        device = rewards_tensor.device

        # 使用 torch.where 屏蔽非动作位置，避免 NaN * 0.0 污染
        masked_rewards = torch.where(
            loss_mask,
            rewards_tensor.float(),
            torch.zeros_like(rewards_tensor, dtype=torch.float32)
        )

        # 1. 反向累积因果 Reward-to-Go：非动作 Token 透传未来回报，已终止尾部自然为 0.0
        causal_r2g = torch.zeros(batch_size, seq_len, device=device, dtype=torch.float32)
        running_r2g = torch.zeros(batch_size, device=device, dtype=torch.float32)
        for t in range(seq_len - 1, -1, -1):
            is_act = loss_mask[:, t]
            running_r2g = torch.where(is_act, masked_rewards[:, t] + gamma * running_r2g, running_r2g)
            causal_r2g[:, t] = running_r2g

        # 若单条轨迹中任意有效 Action Token 存在 NaN 奖励，则整条轨迹标记为 NaN，
        # 避免反向累积仅屏蔽 NaN 之前的时间步而残留后半段污染同组基线
        seq_has_nan = (torch.isnan(rewards_tensor) & loss_mask).any(dim=-1, keepdim=True)
        if seq_has_nan.any():
            causal_r2g = torch.where(seq_has_nan, torch.full_like(causal_r2g, float('nan')), causal_r2g)

        # 2. 组内归一化：基于未清零的因果未来回报计算组相对优势
        causal_r2g_by_group = causal_r2g.view(-1, group_size, seq_len)
        is_not_nan = ~torch.isnan(causal_r2g_by_group)
        valid_mask_by_group = loss_mask.view(-1, group_size, seq_len) & is_not_nan

        # 先基于原始 causal_r2g 过滤 NaN，同时仅将尚未终止的轨迹区间 [0, last_valid_idx] 纳入组基线，
        # 避免已提前结束的短序列尾部 0.0 混入后续时间步基线，导致长序列获得虚假正优势 (Length Hacking)。
        has_any_valid = valid_mask_by_group.any(dim=-1, keepdim=True)
        seq_pos = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        last_valid_idx = torch.where(
            valid_mask_by_group,
            seq_pos,
            torch.full_like(seq_pos, -1),
        ).max(dim=-1, keepdim=True).values
        active_span = seq_pos <= last_valid_idx
        baseline_mask = is_not_nan & has_any_valid & active_span
        valid_counts = baseline_mask.float().sum(dim=1, keepdim=True)

        safe_r2g = torch.where(baseline_mask, causal_r2g_by_group, torch.zeros_like(causal_r2g_by_group))
        group_means = safe_r2g.sum(dim=1, keepdim=True) / valid_counts.clamp(min=1.0)
        diff_sq = torch.where(
            baseline_mask,
            (safe_r2g - group_means) ** 2,
            torch.zeros_like(safe_r2g)
        )
        group_vars = diff_sq.sum(dim=1, keepdim=True) / (valid_counts - 1.0).clamp(min=1.0)
        group_stds = torch.sqrt(group_vars)

        scale_rewards = self.grpo_config.scale_rewards
        if scale_rewards is None:
            scale_rewards = (self.grpo_config.loss_type != "dr_grpo")

        # 当组内仅剩唯一最长序列活跃（valid_counts == 1）时，回退复用同组最后一个满足 valid_counts >= 2
        # 的时间步基线，避免最长序列尾段梯度全部归零，同时继续防止短序列尾部 0.0 混入基线引发 Length Hacking
        has_multi = valid_counts >= 2
        last_multi_idx = torch.where(
            has_multi, seq_pos, torch.full_like(seq_pos, -1)
        ).max(dim=-1, keepdim=True).values
        has_fallback = last_multi_idx >= 0
        fb_idx = last_multi_idx.clamp(min=0).expand_as(group_means)
        fb_means = group_means.gather(dim=-1, index=fb_idx)
        fb_stds = group_stds.gather(dim=-1, index=fb_idx)

        eff_means = torch.where(has_multi, group_means, fb_means)
        eff_stds = torch.where(has_multi, group_stds, fb_stds)
        eff_valid = (has_multi | ((valid_counts == 1) & has_fallback)) & valid_mask_by_group

        if scale_rewards:
            # 仅对当前有效生成 Token 计算非零优势
            is_valid = eff_valid & (eff_stds > 1e-6)
            norm_adv = (safe_r2g - eff_means) / (eff_stds + 1e-8)
            advantages = torch.where(is_valid, norm_adv, torch.zeros_like(safe_r2g))
        else:
            advantages = torch.where(
                eff_valid,
                safe_r2g - eff_means,
                torch.zeros_like(safe_r2g)
            )

        advantages = advantages.view(batch_size, seq_len)
        advantages = torch.where(loss_mask, advantages, torch.zeros_like(advantages))
        advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)
        return advantages.to(dtype=rewards_tensor.dtype)

    def _evaluate_rollout_data(self, sample_data: dict) -> dict:
        prompt_ids = sample_data['prompt_ids']
        gt_answer_ids = sample_data['gt_answer_ids']
        group_size = sample_data['group_size']
        padded_prompt_ids = sample_data['padded_prompt_ids']
        prompt_masks = sample_data['prompt_masks']
        completion_ids = sample_data['completion_ids']
        external_gen_mask = sample_data['external_gen_mask']
        dones_list = sample_data['dones_list']
        feedbacks_list = sample_data['feedbacks_list']
        padded_gen_masks = sample_data['padded_gen_masks']
        max_new_tokens = sample_data['max_new_tokens']

        eos_token_id = TrainerTools().tokenizer.end
        pad_token_id = self._get_pad_token_id()
        device = TrainerTools().parallel.device
        comp_lens = sample_data.get('comp_lens', None)

        loss_mask, completion_pad_mask = self._build_rollout_masks(
            completion_ids=completion_ids,
            external_gen_mask=external_gen_mask,
            comp_lens=comp_lens,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        input_ids = sample_data.get('full_ids')
        if input_ids is None:
            input_ids = torch.cat([padded_prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_masks, completion_pad_mask], dim=1)

        total_samples = input_ids.size(0)
        samples_per_accum_window = self.grpo_config.grpo_batch_size * self.gradient_accumulation_steps
        can_skip_rollout_forward = self._sync_can_skip_rollout_forward(
            total_samples <= samples_per_accum_window, device
        )

        eval_batch_size = self.rollout_eval_batch_size
        with torch.no_grad():
            if can_skip_rollout_forward:
                old_log_probs = None
            else:
                orig_training = self.train_model.training
                self.train_model.eval()
                try:
                    with autocast(TrainerTools().parallel.device_type):
                        old_log_probs, _ = self._compute_completion_log_probs(
                            self.train_model, input_ids, attention_mask, completion_ids,
                            completion_mask=loss_mask, batch_size=eval_batch_size
                        )
                finally:
                    if orig_training:
                        self.train_model.train()

            if self.ref_model:
                with autocast(TrainerTools().parallel.device_type):
                    ref_log_probs, _ = self._compute_completion_log_probs(
                        self.ref_model, input_ids, attention_mask, completion_ids,
                        completion_mask=loss_mask, batch_size=eval_batch_size
                    )
            else:
                ref_log_probs = None

        repeated_prompt_ids = [p for p in prompt_ids for _ in range(group_size)]
        repeated_gt_answer_ids = [a for a in gt_answer_ids for _ in range(group_size)]

        extra_reward_kwargs = self._build_extra_reward_kwargs(
            dones_list=dones_list,
            padded_gen_masks=padded_gen_masks,
            external_gen_mask=external_gen_mask,
            feedbacks_list=feedbacks_list,
        )

        raw_rewards = self.reward_func(
            repeated_prompt_ids,
            completion_ids.cpu(),
            repeated_gt_answer_ids,
            **extra_reward_kwargs
        )
        if isinstance(raw_rewards, torch.Tensor):
            rewards_tensor = raw_rewards.to(dtype=torch.float32, device=device).clone()
        else:
            rewards_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=device)

        # 将意外的 ±inf 标记为 NaN（由后续 nanmean 过滤），避免污染同组其他样本的均值与标准差
        rewards_tensor = torch.where(
            torch.isinf(rewards_tensor),
            torch.full_like(rewards_tensor, float('nan')),
            rewards_tensor
        )

        if rewards_tensor.dim() == 2:
            assert rewards_tensor.shape == completion_ids.shape, (
                f"2D dense reward shape {rewards_tensor.shape} must match completion_ids shape {completion_ids.shape}"
            )

        last_token_indices, valid_indices_mask, batch_range, has_eos = self._compute_last_token_and_eos(
            completion_ids=completion_ids,
            loss_mask=loss_mask,
            external_gen_mask=external_gen_mask,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        self._apply_missing_eos_penalty(
            rewards_tensor=rewards_tensor,
            has_eos=has_eos,
            valid_indices_mask=valid_indices_mask,
            batch_range=batch_range,
            last_token_indices=last_token_indices,
            penalty=self.grpo_config.missing_eos_penalty,
            eos_token_id=eos_token_id,
        )

        is_multi_turn = (external_gen_mask is not None)

        if is_multi_turn:
            if rewards_tensor.dim() == 1:
                # 多轮 RL 模式下接收 1D 轨迹标量奖励 R_i
                rewards = rewards_tensor
                advantages = self._compute_multi_turn_advantages(
                    rewards_tensor=rewards,
                    loss_mask=loss_mask,
                    gamma=self.grpo_config.gamma
                )
            else:
                assert rewards_tensor.shape == completion_ids.shape, (
                    f"2D dense reward shape {rewards_tensor.shape} must match completion_ids shape {completion_ids.shape}"
                )
                # 自动检查并折叠非 Action 位置（如 Feedback/Pad）的奖励至紧邻的前序 Action 最后一个 Token
                rewards_tensor = fold_rewards_to_preceding_action(
                    rewards_tensor,
                    loss_mask,
                    context_desc="GRPO"
                )
                masked_rewards = torch.where(loss_mask, rewards_tensor.float(), torch.zeros_like(rewards_tensor, dtype=torch.float32))
                rewards = torch.where(
                    loss_mask.any(dim=-1),
                    masked_rewards.sum(dim=-1),
                    torch.full((masked_rewards.size(0),), float('nan'), device=masked_rewards.device, dtype=torch.float32),
                )

                if self.grpo_config.multi_turn_advantage_mode == 'sequence':
                    advantages = self._compute_multi_turn_advantages(
                        rewards_tensor=rewards_tensor,
                        loss_mask=loss_mask,
                        gamma=self.grpo_config.gamma
                    )
                else:
                    advantages = self._compute_token_level_prm_advantages(
                        rewards_tensor=rewards_tensor,
                        loss_mask=loss_mask,
                        gamma=self.grpo_config.gamma
                    )
        elif rewards_tensor.dim() == 2:
            assert rewards_tensor.shape == completion_ids.shape, (
                f"2D dense reward shape {rewards_tensor.shape} must match completion_ids shape {completion_ids.shape}"
            )
            # 自动检查并折叠非 Action 位置（如 EOS 后的 Padding）的奖励至紧邻的前序 Action 最后一个 Token
            dense_rewards = fold_rewards_to_preceding_action(
                rewards_tensor,
                loss_mask,
                context_desc="GRPO"
            )
            masked_rewards = torch.where(loss_mask, dense_rewards.float(), torch.zeros_like(dense_rewards, dtype=torch.float32))
            rewards = torch.where(
                loss_mask.any(dim=-1),
                masked_rewards.sum(dim=-1),
                torch.full((masked_rewards.size(0),), float('nan'), device=masked_rewards.device, dtype=torch.float32),
            )

            advantages = self._compute_token_level_prm_advantages(
                rewards_tensor=dense_rewards,
                loss_mask=loss_mask,
                gamma=self.grpo_config.gamma
            )
        elif rewards_tensor.dim() == 1:
            # 单轮模式 1D 标量轨迹奖励：标准组内相对优势计算
            rewards = rewards_tensor
            advantages = self._compute_group_relative_advantages(rewards)
        else:
            raise ValueError(f"Unsupported reward dimension: {rewards_tensor.dim()}, expected 1 or 2.")

        return {
            'input_ids': input_ids.detach(),
            'attention_mask': attention_mask.detach(),
            'loss_mask': loss_mask.detach(),
            'old_log_probs': old_log_probs.detach() if old_log_probs is not None else None,
            'ref_log_probs': ref_log_probs.detach() if ref_log_probs is not None else None,
            'completion_ids': completion_ids.detach(),
            'advantages': advantages.detach(),
            'rewards': rewards.detach(),
            'max_new_tokens': max_new_tokens,
        }

    def _grpo_learning_phase(self, rollout_data: dict):
        grpo_batch_size = self.grpo_config.grpo_batch_size
        device = TrainerTools().parallel.device

        input_ids = rollout_data['input_ids']
        attention_mask = rollout_data['attention_mask']
        loss_mask = rollout_data['loss_mask']
        old_log_probs = rollout_data['old_log_probs']
        ref_log_probs = rollout_data['ref_log_probs']
        completion_ids = rollout_data['completion_ids']
        advantages = rollout_data['advantages']

        total_samples = input_ids.shape[0]
        cached_old_log_probs = self._init_cached_old_log_probs(
            old_log_probs=old_log_probs,
            total_samples=total_samples,
            comp_len=completion_ids.shape[1],
            rl_epochs=self.grpo_config.grpo_epochs,
            micro_batch_size=grpo_batch_size,
            device=device,
        )

        valid_rewards = rollout_data['rewards'].float()
        rewards_mean = torch.nanmean(valid_rewards).item() if not torch.isnan(valid_rewards).all() else 0.0

        grpo_stats = {
            "loss": 0.0,
            "moe_aux_loss": 0.0,
            "approx_kl": 0.0,
            "ref_kl": 0.0,
            "clip_frac": 0.0,
            "mean_nll": 0.0,
            "completion_len": 0.0,
            "rewards": 0.0 if math.isnan(rewards_mean) else rewards_mean,
        }

        total_micro_batches_processed = 0

        use_global_token_norm = (
            self.grpo_config.loss_type in ["bnpo", "cispo", "dapo", "vespo"]
            and self.grpo_config.token_level_loss_norm == "global"
        )
        accum_steps = self.gradient_accumulation_steps
        samples_per_accum_window = grpo_batch_size * accum_steps
        num_accum_windows = max((total_samples + samples_per_accum_window - 1) // samples_per_accum_window, 1)

        for _ in range(self.grpo_config.grpo_epochs):
            indices = torch.randperm(total_samples, device=device)
            micro_batch_idx = 0

            if use_global_token_norm:
                local_window_tokens = torch.zeros(num_accum_windows, device=device, dtype=torch.float32)
                window_divisors = torch.ones(num_accum_windows, device=device, dtype=torch.float32)
                world_size = TrainerTools().parallel.world_size
                for w in range(num_accum_windows):
                    w_start = w * samples_per_accum_window
                    w_end = min(w_start + samples_per_accum_window, total_samples)
                    w_indices = indices[w_start:w_end]
                    local_window_tokens[w] = loss_mask[w_indices].sum().float()
                    w_accum_steps = max(math.ceil((w_end - w_start) / grpo_batch_size), 1)
                    window_divisors[w] = max(float(world_size * w_accum_steps), 1.0)

                if TrainerTools().parallel.parallel_train and dist.is_initialized():
                    dist.all_reduce(local_window_tokens, op=dist.ReduceOp.SUM)

                # 先 clamp(min=1.0) 保证总 Token 非零，然后再除以各窗口实际的 effective_divisor
                window_norm_factors = local_window_tokens.clamp(min=1.0) / window_divisors
            else:
                window_norm_factors = None

            for i in range(0, total_samples, grpo_batch_size):
                window_idx = min(i // samples_per_accum_window, num_accum_windows - 1)
                avg_tokens_per_mb = (
                    window_norm_factors[window_idx].item()
                    if window_norm_factors is not None
                    else None
                )
                mini_batch_indices = indices[i:i + grpo_batch_size]

                mb_input_ids = input_ids[mini_batch_indices]
                mb_attention_mask = attention_mask[mini_batch_indices]
                mb_completion_ids = completion_ids[mini_batch_indices]
                mb_loss_mask = loss_mask[mini_batch_indices]
                mb_old_log_probs = old_log_probs[mini_batch_indices] if old_log_probs is not None else None
                mb_ref_log_probs = ref_log_probs[mini_batch_indices] if ref_log_probs is not None else None
                mb_advantages = advantages[mini_batch_indices]

                actual_completion_len = mb_loss_mask.sum(dim=-1).float().mean().item()
                if self.grpo_config.loss_type == "dr_grpo":
                    completion_len_for_loss = (
                        self.grpo_config.dr_grpo_max_completion_len
                        or self.grpo_config.generate_config.max_new_tokens
                    )
                else:
                    completion_len_for_loss = actual_completion_len

                with autocast(TrainerTools().parallel.device_type):
                    log_probs, aux_loss = self._compute_completion_log_probs(
                        self.train_model, mb_input_ids, mb_attention_mask, mb_completion_ids,
                        completion_mask=mb_loss_mask
                    )

                    # 核心复用：若 mb_old_log_probs 为 None（即首轮迭代且跳过了 Rollout 前向），
                    # 直接就地 detach 复用本次带梯度的前向 log_probs
                    if mb_old_log_probs is None:
                        mb_old_log_probs = log_probs.detach()
                        if cached_old_log_probs is not None:
                            cached_old_log_probs[mini_batch_indices] = log_probs.detach().float()

                    loss, clip_frac = self.criterion(
                        log_probs=log_probs,
                        old_log_probs=mb_old_log_probs,
                        ref_log_probs=mb_ref_log_probs,
                        completion_mask=mb_loss_mask,
                        advantages=mb_advantages,
                        completion_len=completion_len_for_loss,
                        avg_tokens_per_micro_batch=avg_tokens_per_mb
                    )

                    with torch.no_grad():
                        fp32_log_probs = log_probs.float()
                        fp32_mask = mb_loss_mask.float()
                        valid_bool = mb_loss_mask.bool()
                        mask_denom = fp32_mask.sum().clamp(min=1.0)

                        safe_fp32_log_probs = torch.where(valid_bool, fp32_log_probs, torch.zeros_like(fp32_log_probs))
                        mean_nll = -safe_fp32_log_probs.sum() / mask_denom
                        completion_len = fp32_mask.sum(dim=-1).mean()

                    if aux_loss is not None:
                        aux_loss = aux_loss.to(loss.dtype)
                    else:
                        aux_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)

                    with torch.no_grad():
                        step_log_ratio = torch.where(
                            valid_bool, fp32_log_probs - mb_old_log_probs.float(), torch.zeros_like(fp32_log_probs)
                        )
                        step_log_ratio = torch.clamp(step_log_ratio, min=-20.0, max=20.0)
                        step_approx_kl = torch.where(
                            valid_bool, torch.exp(step_log_ratio) - step_log_ratio - 1.0, torch.zeros_like(fp32_log_probs)
                        )
                        approx_kl = step_approx_kl.sum() / mask_denom

                        if mb_ref_log_probs is not None:
                            ref_log_ratio = torch.where(
                                valid_bool, mb_ref_log_probs.float() - fp32_log_probs, torch.zeros_like(fp32_log_probs)
                            )
                            ref_log_ratio = torch.clamp(ref_log_ratio, min=-20.0, max=20.0)
                            ref_kl_per_token = torch.where(
                                valid_bool, torch.exp(ref_log_ratio) - ref_log_ratio - 1.0, torch.zeros_like(fp32_log_probs)
                            )
                            ref_kl = ref_kl_per_token.sum() / mask_denom
                        else:
                            ref_kl = torch.tensor(0.0, device=loss.device)

                grpo_loss_unscaled = loss + aux_loss
                micro_batch_idx, need_update_step, is_last_mini_batch = self._step_micro_batch(
                    loss_unscaled=grpo_loss_unscaled,
                    mini_batch_start=i,
                    total_samples=total_samples,
                    micro_batch_size=grpo_batch_size,
                    micro_batch_idx=micro_batch_idx,
                )

                grpo_stats["loss"] += grpo_loss_unscaled.detach().item()
                grpo_stats["moe_aux_loss"] += aux_loss.detach().item()
                grpo_stats["approx_kl"] += approx_kl.detach().item()
                grpo_stats["ref_kl"] += ref_kl.detach().item()
                grpo_stats["clip_frac"] += clip_frac.detach().item()
                grpo_stats["mean_nll"] += mean_nll.detach().item()
                grpo_stats["completion_len"] += completion_len.detach().item()
                total_micro_batches_processed += 1

                if need_update_step:
                    self._update_step(is_last_step=is_last_mini_batch)

            if cached_old_log_probs is not None and old_log_probs is None:
                old_log_probs = cached_old_log_probs

        if total_micro_batches_processed > 0:
            for key in ["loss", "moe_aux_loss", "approx_kl", "ref_kl", "clip_frac", "mean_nll", "completion_len"]:
                grpo_stats[key] /= total_micro_batches_processed

        return grpo_stats

    def _learning_phase(self, rollout_data: dict) -> dict:
        return self._grpo_learning_phase(rollout_data)

    def _log_train_stats(
            self,
            train_stats: dict,
            rollout_data: dict,
            epoch: int,
            file_idx: int,
            file_count: int,
            batch: int,
            batch_count_per_file: int
    ):
        stats_tensor = torch.tensor([
            train_stats['loss'],
            train_stats['moe_aux_loss'],
            train_stats['approx_kl'],
            train_stats['ref_kl'],
            train_stats['clip_frac'],
            train_stats['mean_nll'],
            train_stats['rewards'],
            train_stats['completion_len']
        ], device=TrainerTools().parallel.device)

        if TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
            stats_tensor.div_(TrainerTools().parallel.world_size)

        self._log(
            keys={
                'epoch': epoch,
                'file': f'{file_idx + 1}/{file_count}',
                'batch': f'{batch + 1}/{batch_count_per_file}',
            },
            values={
                'loss/total': stats_tensor[0].item(),
                'loss/moe_aux': stats_tensor[1].item(),
                'rl/approx_kl': stats_tensor[2].item(),
                'rl/ref_kl': stats_tensor[3].item(),
                'rl/clip_frac': stats_tensor[4].item(),
                'rl/mean_nll': stats_tensor[5].item(),
                'env/reward_total': stats_tensor[6].item(),
                'env/completion_len': stats_tensor[7].item()
            }
        )