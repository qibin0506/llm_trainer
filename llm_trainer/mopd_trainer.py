from typing import Tuple, List, Optional, Dict
import math

import torch
import torch.nn as nn
import torch.distributed as dist

from .base_rl_trainer import BaseRLTrainer
from .loss import MOPDLoss
from .tools import TrainerTools
from .log import Logger
from .train_configs import (
    TrainConfig,
    RewardFun,
    GenerationService,
    TeacherLogProbService,
    TeacherRouter,
)
from .checkpoint import preserve_rng_state
from .utils import (
    autocast,
    get_dtype,
    empty_cache,
    fold_rewards_to_preceding_action,
)


class MOPDTrainer(BaseRLTrainer):
    """
    MOPDTrainer (Multi-Teacher On-Policy Distillation Trainer)

    支持多教师在线策略蒸馏（如 MiMo-V2-Flash / NeMo-RL / DN-MOPD 范式）：
    - 学生模型在线生成 Rollout（兼容本地分块采样、SyncCentral/Parallel 与 MultiTurnRL 多轮 Agent 服务）；
    - 根据样本 `domain`（或自定义 `teacher_router`）动态路由至对应领域专家教师（或外部 `teacher_log_prob_service`）计算逐 Token LogProbs；
    - 支持 `reverse_kl`（Token 级蒸馏优势 + PPO/GRPO 截断替代目标）、`k3_kl`（非负 Schulman K3 散度，直接反传期望梯度等价于方差缩减前向 KL 并做平滑上界保护）与 `forward_kl`（截断重要性加权前向 KL）；
    - 支持 `normalize_advantages='domain'` (DN-MOPD 按领域独立跨卡归一化)，防止高方差领域主导梯度；
    - 支持异构尺寸教师模型（各自配置 `TeacherConfig.model_config`）、非 ZeRO-3 下的多教师 CPU Offload 逐个换入，以及 ZeRO-3 跨卡无死锁同步；
    - 支持可选混合 RL 奖励（`reward_func` + `rl_reward_coef > 0`）与参考模型 KL 正则（`ref_kl_beta > 0`）。

    Args:
        train_config:
            - 全局训练配置，必须包含 `mopd_config`。

        eval_prompts:
            - 评估测试的提示词列表，长度为 `[num_eval_prompts]`。

        reward_func:
            - 可选外部奖励函数，仅在 `mopd_config.rl_reward_coef > 0` 时启用混合 MOPD + RL 训练。

        generation_service:
            - 可选外部自定义生成服务接口（如 `ParallelGenerationService` / `MultiTurnRLGenerationService`）。

        teacher_log_prob_service:
            - 可选外部教师 LogProbs 打分服务接口（适用于超大教师模型通过远程推理集群部署的场景）。
              若传入该服务，框架将跳过本地教师模型加载。

        teacher_router:
            - 可选自定义领域路由回调，根据 `(prompt_ids, gt_answer_ids, domain)` 返回目标教师名称。
    """

    def __init__(
            self,
            *,
            train_config: TrainConfig,
            eval_prompts: List[str],
            reward_func: Optional[RewardFun] = None,
            generation_service: Optional[GenerationService] = None,
            teacher_log_prob_service: Optional[TeacherLogProbService] = None,
            teacher_router: Optional[TeacherRouter] = None,
    ):
        if train_config.mopd_config is None:
            raise ValueError("`train_config.mopd_config` must be provided when using MOPDTrainer.")

        self.mopd_config = train_config.mopd_config
        self.train_config = train_config
        self.teacher_log_prob_service = teacher_log_prob_service
        self.teacher_router = teacher_router
        self.use_hybrid_rl = (reward_func is not None and self.mopd_config.rl_reward_coef > 0.0)

        mopd_batch_size = self.mopd_config.mopd_batch_size
        grad_accum_steps = max(1, self.mopd_config.gradient_accumulation_steps)
        assert mopd_batch_size > 0, f'mopd_batch_size must be > 0, got {mopd_batch_size}'
        total_generated_seqs = train_config.batch_size * self.mopd_config.group_size
        assert total_generated_seqs % (mopd_batch_size * grad_accum_steps) == 0, \
            '(batch_size * group_size) % (mopd_batch_size * gradient_accumulation_steps) must be zero!'

        self._validate_mopd_config(reward_func)

        super().__init__(
            train_config=train_config,
            reward_func=reward_func,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=self.mopd_config.gradient_accumulation_steps,
            chunked_log_probs_size=self.mopd_config.chunked_log_probs_size,
            rollout_eval_batch_size=self.mopd_config.rollout_eval_batch_size,
            generate_config=self.mopd_config.generate_config,
        )

        with preserve_rng_state():
            self.teacher_models: Dict[str, nn.Module] = self._init_teacher_models()

    def _validate_mopd_config(self, reward_func: Optional[RewardFun]):
        cfg = self.mopd_config

        if self.teacher_log_prob_service is None:
            if not cfg.teachers:
                raise ValueError(
                    "MOPDTrainer requires at least one teacher in `mopd_config.teachers` "
                    "when `teacher_log_prob_service` is not provided."
                )
            for t_name, t_cfg in cfg.teachers.items():
                if not t_cfg.weights_path:
                    raise ValueError(
                        f"Local teacher '{t_name}' requires `weights_path` to be configured in TeacherConfig "
                        "to prevent distilling from randomly initialized weights."
                    )
                if (
                    t_cfg.model_config is not None
                    and t_cfg.model_config.vocab_size != self.train_config.model_config.vocab_size
                    and TrainerTools().parallel.is_main_process
                ):
                    Logger.std_log(
                        f"[Warning] Teacher '{t_name}' vocab_size ({t_cfg.model_config.vocab_size}) differs from "
                        f"student vocab_size ({self.train_config.model_config.vocab_size}). "
                        "Ensure student and teacher share the same tokenizer ID mapping."
                    )
            if cfg.default_teacher is not None and cfg.default_teacher not in cfg.teachers:
                raise ValueError(
                    f"`MOPDConfig.default_teacher` ('{cfg.default_teacher}') is not found in "
                    f"`MOPDConfig.teachers` keys: {list(cfg.teachers.keys())}."
                )
        else:
            custom_temp_teachers = [
                t_name for t_name, t_cfg in cfg.teachers.items()
                if t_cfg.temperature is not None
            ]
            if custom_temp_teachers and TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `TeacherConfig.temperature` is set for {custom_temp_teachers}, "
                    "but `teacher_log_prob_service` only receives the global `temperature`. "
                    "Per-teacher temperature overrides are ignored in external service mode."
                )

        if cfg.rl_reward_coef > 0.0 and reward_func is None:
            raise ValueError(
                "`MOPDConfig.rl_reward_coef` > 0 requires `reward_func` to be provided to MOPDTrainer."
            )

        if reward_func is not None and cfg.rl_reward_coef == 0.0:
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    "[Warning] `reward_func` was passed to MOPDTrainer, but `MOPDConfig.rl_reward_coef` is 0.0. "
                    "The reward function will be ignored. Set `rl_reward_coef > 0` to enable hybrid MOPD + RL."
                )

        if cfg.distill_loss_type != 'reverse_kl' and cfg.normalize_advantages != 'none':
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `normalize_advantages='{cfg.normalize_advantages}'` only applies to "
                    f"`distill_loss_type='reverse_kl'`. It will be ignored for `distill_loss_type='{cfg.distill_loss_type}'`."
                )

        if (
            cfg.distill_loss_type != 'reverse_kl'
            and not self.use_hybrid_rl
            and cfg.missing_eos_penalty is not None
        ):
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `missing_eos_penalty={cfg.missing_eos_penalty}` in pure MOPD mode "
                    f"(without hybrid RL) only applies to `distill_loss_type='reverse_kl'`. "
                    f"It will be ignored for `distill_loss_type='{cfg.distill_loss_type}'`."
                )

        if cfg.loss_importance_sampling_level == "sequence" and cfg.loss_clip_eps > 0.05:
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[Warning] `loss_importance_sampling_level` is 'sequence', but `loss_clip_eps` is set to "
                    f"{cfg.loss_clip_eps} (> 0.05). For sequence-level importance sampling, smaller epsilons "
                    f"(such as 3e-4 ~ 4e-4) are standard to prevent ratio explosion."
                )

    def _get_rollout_task_type(self) -> str:
        return 'mopd'

    def _get_rollout_group_size(self) -> int:
        return self.mopd_config.group_size

    def _on_rollout_start(self, batch: int, batch_count_per_file: int):
        if TrainerTools().parallel.is_main_process:
            Logger.std_log(f'[MOPD] Generating rollouts for batch {batch + 1}/{batch_count_per_file}...')

    def _on_learning_start(self, batch: int, batch_count_per_file: int):
        if TrainerTools().parallel.is_main_process:
            Logger.std_log(f'[MOPD] Training on rollouts for batch {batch + 1}/{batch_count_per_file}...')

    def _init_ref_model(self):
        if self.mopd_config.ref_kl_beta == 0.0:
            return None

        if not self.mopd_config.ref_model_weights_path:
            raise ValueError(
                "MOPD `ref_kl_beta` > 0 requires a reference model to compute KL divergence, "
                "but `ref_model_weights_path` is not configured in MOPDConfig!"
            )

        return self._init_frozen_model(self.mopd_config.ref_model_weights_path)

    def _init_teacher_models(self) -> Dict[str, nn.Module]:
        if self.teacher_log_prob_service is not None:
            return {}

        teacher_models: Dict[str, nn.Module] = {}
        for t_name in sorted(self.mopd_config.teachers.keys()):
            t_cfg = self.mopd_config.teachers[t_name]
            if TrainerTools().parallel.is_main_process:
                Logger.std_log(
                    f"[MOPD] Initializing frozen teacher '{t_name}' from '{t_cfg.weights_path}' "
                    f"(weight={t_cfg.weight}, offload_to_cpu={self.mopd_config.offload_teachers_to_cpu})..."
                )
            teacher_models[t_name] = self._init_frozen_model(
                weights_path=t_cfg.weights_path,
                model_config=t_cfg.model_config,
                offload_to_cpu=self.mopd_config.offload_teachers_to_cpu,
            )

        return teacher_models

    def _init_loss(self):
        return MOPDLoss(
            distill_loss_type=self.mopd_config.distill_loss_type,
            distill_coef=self.mopd_config.distill_coef,
            clip_eps_low=self.mopd_config.loss_clip_eps,
            clip_eps_high=self.mopd_config.loss_clip_eps_high,
            importance_sampling_level=self.mopd_config.loss_importance_sampling_level,
            loss_agg_mode=self.mopd_config.loss_agg_mode,
            forward_kl_max_ratio=self.mopd_config.forward_kl_max_ratio,
            ref_kl_beta=self.mopd_config.ref_kl_beta,
            use_bias_correction_kl=self.mopd_config.use_bias_correction_kl,
        )

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        parallel_kwargs, data_loader_kwargs, sampler_kwargs = super()._convert_train_args()

        if parallel_kwargs:
            parallel_kwargs['train_micro_batch_size_per_gpu'] = self.mopd_config.mopd_batch_size

        data_loader_kwargs.update({"collate_fn": lambda x: x})

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    @staticmethod
    def _is_zero3_engine(model: nn.Module) -> bool:
        try:
            import deepspeed
            if isinstance(model, deepspeed.DeepSpeedEngine) and model.zero_optimization_stage() == 3:
                return True
        except ImportError:
            pass
        return any(hasattr(p, 'ds_id') for p in model.parameters())

    def _get_default_teacher_name(self) -> Optional[str]:
        if self.mopd_config.default_teacher is not None:
            return self.mopd_config.default_teacher
        if len(self.mopd_config.teachers) == 1:
            return next(iter(self.mopd_config.teachers.keys()))
        return None

    def _resolve_sample_teachers(
            self,
            prompt_ids: List[torch.Tensor],
            gt_answer_ids: List[Optional[torch.Tensor]],
            domains: List[Optional[str]],
            group_size: int,
            device: torch.device,
    ) -> Tuple[List[str], torch.Tensor]:
        default_teacher = self._get_default_teacher_name()
        resolved_per_prompt: List[str] = []

        for idx, (p_ids, gt_ids, domain) in enumerate(zip(prompt_ids, gt_answer_ids, domains)):
            if self.teacher_router is not None:
                t_name = self.teacher_router(p_ids, gt_ids, domain)
            else:
                t_name = domain

            if self.teacher_log_prob_service is None:
                if t_name is None or t_name not in self.teacher_models:
                    if default_teacher is not None:
                        t_name = default_teacher
                    else:
                        raise KeyError(
                            f"Sample {idx} has domain '{t_name}' which is not in configured "
                            f"MOPDConfig.teachers ({list(self.teacher_models.keys())}), "
                            "and `default_teacher` is not set."
                        )
            else:
                if t_name is None:
                    t_name = default_teacher if default_teacher is not None else 'default'

            resolved_per_prompt.append(str(t_name))

        repeated_names = [name for name in resolved_per_prompt for _ in range(group_size)]
        weights = [
            float(self.mopd_config.teachers[name].weight) if name in self.mopd_config.teachers else 1.0
            for name in repeated_names
        ]
        weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
        return repeated_names, weights_tensor

    def _get_offload_compute_dtype(self) -> torch.dtype:
        device_type = TrainerTools().parallel.device_type
        if device_type == 'cpu':
            return torch.float32
        if self.is_ds and self.parallel_kwargs:
            bf16_cfg = self.parallel_kwargs.get('bf16')
            if isinstance(bf16_cfg, dict) and bf16_cfg.get('enabled', False):
                return torch.bfloat16
            fp16_cfg = self.parallel_kwargs.get('fp16')
            if isinstance(fp16_cfg, dict) and fp16_cfg.get('enabled', False):
                return torch.float16
            return torch.float32
        return get_dtype()

    def _compute_teachers_log_probs(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            completion_ids: torch.Tensor,
            loss_mask: torch.Tensor,
            teacher_names: List[str],
            eval_batch_size: Optional[int],
    ) -> torch.Tensor:
        device = input_ids.device
        device_type = TrainerTools().parallel.device_type
        total_samples, comp_len = completion_ids.shape
        base_temp = (
            self.mopd_config.teacher_temperature
            if self.mopd_config.teacher_temperature is not None
            else (self.mopd_config.generate_config.temperature or 1.0)
        )

        if self.teacher_log_prob_service is not None:
            t_log_probs = self.teacher_log_prob_service(
                input_ids=input_ids,
                attention_mask=attention_mask,
                completion_ids=completion_ids,
                completion_mask=loss_mask,
                teacher_names=teacher_names,
                temperature=base_temp,
            )
            if not isinstance(t_log_probs, torch.Tensor):
                t_log_probs = torch.tensor(t_log_probs, dtype=torch.float32, device=device)
            else:
                t_log_probs = t_log_probs.to(device=device, dtype=torch.float32)
            assert t_log_probs.shape == completion_ids.shape, (
                f"teacher_log_prob_service returned shape {t_log_probs.shape}, "
                f"expected {completion_ids.shape}"
            )
            return t_log_probs.detach()

        teacher_log_probs = torch.zeros((total_samples, comp_len), dtype=torch.float32, device=device)
        is_dist = TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized()

        # 按确定性字典序遍历所有本地教师，并同步各卡前向分块次数，保证多卡在 ZeRO-3 模式下严格对齐 AllGather 轮次
        for t_name in sorted(self.teacher_models.keys()):
            local_indices = [i for i, name in enumerate(teacher_names) if name == t_name]
            if not local_indices:
                local_num_chunks = 0
            elif eval_batch_size is None or eval_batch_size <= 0 or eval_batch_size >= len(local_indices):
                local_num_chunks = 1
            else:
                local_num_chunks = math.ceil(len(local_indices) / eval_batch_size)

            if is_dist:
                max_chunks_t = torch.tensor(local_num_chunks, dtype=torch.int32, device=device)
                dist.all_reduce(max_chunks_t, op=dist.ReduceOp.MAX)
                max_chunks = int(max_chunks_t.item())
            else:
                max_chunks = local_num_chunks

            if max_chunks == 0:
                continue

            teacher_model = self.teacher_models[t_name]
            t_cfg = self.mopd_config.teachers[t_name]
            t_temp = t_cfg.temperature if t_cfg.temperature is not None else base_temp
            is_zero3 = self._is_zero3_engine(teacher_model)
            is_offloaded = getattr(teacher_model, '_offloaded_to_cpu', False)

            if local_indices:
                idx_tensor = torch.tensor(local_indices, dtype=torch.long, device=device)
                sub_input_ids = input_ids[idx_tensor]
                sub_attention_mask = attention_mask[idx_tensor]
                sub_completion_ids = completion_ids[idx_tensor]
                sub_loss_mask = loss_mask[idx_tensor]

                if is_offloaded:
                    target_dtype = self._get_offload_compute_dtype()
                    teacher_model.to(device=device, dtype=target_dtype)

                try:
                    with autocast(device_type):
                        sub_log_probs, _ = self._compute_single_model_log_probs(
                            teacher_model,
                            sub_input_ids,
                            sub_attention_mask,
                            sub_completion_ids,
                            completion_mask=sub_loss_mask,
                            batch_size=eval_batch_size,
                            temperature=t_temp,
                        )
                    teacher_log_probs[idx_tensor] = sub_log_probs.float()
                finally:
                    if is_offloaded:
                        teacher_model.to(device='cpu')
                        empty_cache(device)

            if is_zero3 and local_num_chunks < max_chunks:
                # 本卡该教师的分块前向次数少于其他卡（含本卡无样本或 0 样本批次）：
                # 使用固定 [1, 2] 全 0 占位张量补齐空掩码前向，兼顾 ZeRO-3 AllGather 队列严格对齐、
                # 异构小词表安全（避免借用其他领域 token 越界）与零长序列开销
                dummy_input_ids = torch.zeros((1, 2), dtype=input_ids.dtype, device=device)
                dummy_attention_mask = torch.ones((1, 2), dtype=attention_mask.dtype, device=device)
                dummy_completion_ids = torch.zeros((1, 1), dtype=completion_ids.dtype, device=device)
                dummy_mask = torch.zeros((1, 1), dtype=torch.bool, device=device)
                for _ in range(max_chunks - local_num_chunks):
                    with autocast(device_type):
                        self._compute_single_model_log_probs(
                            teacher_model,
                            dummy_input_ids,
                            dummy_attention_mask,
                            dummy_completion_ids,
                            completion_mask=dummy_mask,
                            batch_size=1,
                            temperature=t_temp,
                        )

        return teacher_log_probs.detach()

    @staticmethod
    def _gather_sorted_domain_names(local_names: List[str], configured_names: List[str]) -> List[str]:
        if configured_names:
            merged = set(configured_names) | set(local_names)
        else:
            merged = set(local_names)

        if TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized():
            gathered = [None for _ in range(TrainerTools().parallel.world_size)]
            dist.all_gather_object(gathered, sorted(merged))
            all_names = set()
            for item in gathered:
                if item:
                    all_names.update(item)
            return sorted(all_names)

        return sorted(merged)

    def _compute_distillation_advantages(
            self,
            teacher_log_probs: torch.Tensor,
            old_log_probs: torch.Tensor,
            loss_mask: torch.Tensor,
            teacher_names: List[str],
            sample_weights: torch.Tensor,
            normalize_mode: Optional[str] = None,
    ) -> torch.Tensor:
        """
        计算 Token 级在线蒸馏优势：
        1. 基础信号: r_t = log pi_teacher(y_t | x, y_<t) - log pi_old(y_t | x, y_<t)；
        2. 若 distill_gamma > 0，沿有效 Action Token 反向累积因果折现回报 (Reward-to-Go)；
        3. 支持 'none' / 'batch' (全局跨卡标准化) / 'domain' (DN-MOPD 按领域独立跨卡标准化)；
        4. 可选 advantage_clip 截断并乘以领域教师权重与全局 distill_coef。
        """
        valid_bool = (
            loss_mask.bool()
            & torch.isfinite(teacher_log_probs)
            & torch.isfinite(old_log_probs)
        )
        raw_diff = torch.where(
            valid_bool,
            teacher_log_probs.float() - old_log_probs.float(),
            torch.zeros_like(teacher_log_probs, dtype=torch.float32),
        )
        raw_diff = torch.nan_to_num(raw_diff, nan=0.0, posinf=0.0, neginf=0.0)

        gamma = self.mopd_config.distill_gamma
        if gamma > 0.0 and raw_diff.size(1) > 0:
            adv = torch.zeros_like(raw_diff)
            running = torch.zeros(raw_diff.size(0), device=raw_diff.device, dtype=torch.float32)
            for t in range(raw_diff.size(1) - 1, -1, -1):
                is_act = valid_bool[:, t]
                running = torch.where(is_act, raw_diff[:, t] + gamma * running, running)
                adv[:, t] = running
            adv = torch.where(valid_bool, adv, torch.zeros_like(adv))
        else:
            adv = raw_diff

        norm_mode = normalize_mode if normalize_mode is not None else self.mopd_config.normalize_advantages
        is_dist = TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized()

        if norm_mode == 'batch':
            local_count = valid_bool.float().sum()
            local_sum = adv.sum()
            sum_count = torch.stack([local_sum, local_count])
            if is_dist:
                dist.all_reduce(sum_count, op=dist.ReduceOp.SUM)
            total_sum, total_count = sum_count[0], sum_count[1]
            if total_count.item() >= 2.0:
                mean = total_sum / total_count
                centered = torch.where(valid_bool, adv - mean, torch.zeros_like(adv))
                sq_diff_sum = (centered * centered).sum()
                if is_dist:
                    dist.all_reduce(sq_diff_sum, op=dist.ReduceOp.SUM)
                var = (sq_diff_sum / total_count).clamp(min=0.0)
                std = torch.sqrt(var)
                if std.item() > 1e-6:
                    adv = torch.where(valid_bool, centered / (std + 1e-8), torch.zeros_like(adv))
                else:
                    adv = centered

        elif norm_mode == 'domain':
            # DN-MOPD: 按领域/教师独立跨卡两遍统计均值与中心化方差并标准化，防止高方差领域梯度淹没其他领域
            all_domains = self._gather_sorted_domain_names(
                local_names=teacher_names,
                configured_names=list(self.mopd_config.teachers.keys()),
            )
            num_domains = len(all_domains)
            if num_domains > 0:
                domain_to_idx = {d: idx for idx, d in enumerate(all_domains)}
                sample_domain_idx = torch.tensor(
                    [domain_to_idx[name] for name in teacher_names],
                    dtype=torch.long,
                    device=adv.device,
                )
                domain_sum_count = torch.zeros((num_domains, 2), dtype=torch.float32, device=adv.device)
                domain_masks = []
                for d_idx in range(num_domains):
                    d_mask = (sample_domain_idx == d_idx).unsqueeze(1) & valid_bool
                    domain_masks.append(d_mask)
                    d_vals = torch.where(d_mask, adv, torch.zeros_like(adv))
                    domain_sum_count[d_idx, 0] = d_vals.sum()
                    domain_sum_count[d_idx, 1] = d_mask.float().sum()

                if is_dist:
                    dist.all_reduce(domain_sum_count, op=dist.ReduceOp.SUM)

                domain_means = domain_sum_count[:, 0] / domain_sum_count[:, 1].clamp(min=1.0)
                domain_sq_diff = torch.zeros(num_domains, dtype=torch.float32, device=adv.device)
                for d_idx in range(num_domains):
                    d_mask = domain_masks[d_idx]
                    d_centered = torch.where(d_mask, adv - domain_means[d_idx], torch.zeros_like(adv))
                    domain_sq_diff[d_idx] = (d_centered * d_centered).sum()

                if is_dist:
                    dist.all_reduce(domain_sq_diff, op=dist.ReduceOp.SUM)

                norm_adv = adv.clone()
                for d_idx in range(num_domains):
                    d_total_count = domain_sum_count[d_idx, 1]
                    if d_total_count.item() >= 2.0:
                        d_mask = domain_masks[d_idx]
                        d_mean = domain_means[d_idx]
                        d_var = (domain_sq_diff[d_idx] / d_total_count).clamp(min=0.0)
                        d_std = torch.sqrt(d_var)
                        if d_std.item() > 1e-6:
                            norm_adv = torch.where(d_mask, (adv - d_mean) / (d_std + 1e-8), norm_adv)
                        else:
                            norm_adv = torch.where(d_mask, adv - d_mean, norm_adv)
                adv = norm_adv

        if self.mopd_config.advantage_clip is not None:
            clip_val = self.mopd_config.advantage_clip
            adv = torch.clamp(adv, min=-clip_val, max=clip_val)

        adv = adv * sample_weights.float().view(-1, 1) * self.mopd_config.distill_coef
        adv = torch.where(valid_bool, adv, torch.zeros_like(adv))
        return torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)

    def _compute_rl_advantages(
            self,
            rewards_tensor: torch.Tensor,
            loss_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        可选混合 RL 优势计算（支持 1D Outcome Reward 与 2D Dense PRM Reward，兼容 group_size == 1 与 > 1）。
        返回: (trajectory_rewards [N], rl_advantages [N, 1] 或 [N, T])
        """
        device = rewards_tensor.device
        group_size = self.mopd_config.group_size
        scale_rewards = self.mopd_config.rl_scale_rewards
        rl_gamma = self.mopd_config.rl_gamma
        is_dist = TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized()

        if rewards_tensor.dim() == 2:
            dense_rewards = fold_rewards_to_preceding_action(
                rewards_tensor,
                loss_mask,
                context_desc="MOPD",
            )
            masked_rewards = torch.where(
                loss_mask,
                dense_rewards.float(),
                torch.zeros_like(dense_rewards, dtype=torch.float32),
            )
            trajectory_rewards = torch.where(
                loss_mask.any(dim=-1),
                masked_rewards.sum(dim=-1),
                torch.full((masked_rewards.size(0),), float('nan'), device=device, dtype=torch.float32),
            )

            batch_size, seq_len = dense_rewards.shape
            causal_r2g = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)
            running_r2g = torch.zeros(batch_size, device=device, dtype=torch.float32)
            for t in range(seq_len - 1, -1, -1):
                is_act = loss_mask[:, t]
                running_r2g = torch.where(is_act, masked_rewards[:, t] + rl_gamma * running_r2g, running_r2g)
                causal_r2g[:, t] = running_r2g

            # 若单条轨迹中任意有效 Action Token 存在 NaN 奖励，则整条轨迹屏蔽，
            # 防止反向递推 causal_r2g 将 NaN 向前传播并通过 all_reduce 污染所有卡
            seq_has_nan = (torch.isnan(dense_rewards) & loss_mask).any(dim=-1, keepdim=True)
            valid_mask = loss_mask & (~seq_has_nan) & (~torch.isnan(causal_r2g))
            safe_r2g = torch.where(valid_mask, causal_r2g, torch.zeros_like(causal_r2g))
            sum_count = torch.stack([safe_r2g.sum(), valid_mask.float().sum()])
            if is_dist:
                dist.all_reduce(sum_count, op=dist.ReduceOp.SUM)
            if sum_count[1].item() >= 2.0:
                mean = sum_count[0] / sum_count[1]
                centered = torch.where(valid_mask, safe_r2g - mean, torch.zeros_like(safe_r2g))
                sq_diff_sum = (centered * centered).sum()
                if is_dist:
                    dist.all_reduce(sq_diff_sum, op=dist.ReduceOp.SUM)
                std = torch.sqrt((sq_diff_sum / sum_count[1]).clamp(min=0.0))
                if scale_rewards and std.item() > 1e-6:
                    rl_adv = torch.where(valid_mask, centered / (std + 1e-8), torch.zeros_like(safe_r2g))
                else:
                    rl_adv = centered
            else:
                rl_adv = safe_r2g

            rl_adv = torch.nan_to_num(rl_adv, nan=0.0, posinf=0.0, neginf=0.0) * self.mopd_config.rl_reward_coef
            return trajectory_rewards, rl_adv

        if rewards_tensor.dim() != 1:
            raise ValueError(f"Unsupported reward dimension: {rewards_tensor.dim()}, expected 1 or 2.")

        trajectory_rewards = rewards_tensor.float()
        if group_size > 1:
            rewards_by_group = trajectory_rewards.view(-1, group_size)
            group_means = torch.nan_to_num(torch.nanmean(rewards_by_group, dim=1, keepdim=True), nan=0.0)
            if scale_rewards:
                valid_mask = ~torch.isnan(rewards_by_group)
                valid_counts = valid_mask.sum(dim=1, keepdim=True)
                diff = torch.where(valid_mask, rewards_by_group - group_means, torch.zeros_like(rewards_by_group))
                variance = (diff ** 2).sum(dim=1, keepdim=True) / (valid_counts - 1).clamp(min=1.0)
                group_stds = torch.sqrt(variance)
                is_valid = (valid_counts >= 2) & (group_stds > 1e-6)
                norm_adv = (rewards_by_group - group_means) / (group_stds + 1e-8)
                rl_adv = torch.where(is_valid, norm_adv, torch.zeros_like(rewards_by_group))
            else:
                rl_adv = rewards_by_group - group_means
            rl_adv = torch.nan_to_num(rl_adv, nan=0.0, posinf=0.0, neginf=0.0).view(-1, 1)
        else:
            valid_mask = ~torch.isnan(trajectory_rewards)
            safe_r = torch.where(valid_mask, trajectory_rewards, torch.zeros_like(trajectory_rewards))
            sum_count = torch.stack([safe_r.sum(), valid_mask.float().sum()])
            if is_dist:
                dist.all_reduce(sum_count, op=dist.ReduceOp.SUM)
            if sum_count[1].item() >= 2.0:
                mean = sum_count[0] / sum_count[1]
                centered = torch.where(valid_mask, safe_r - mean, torch.zeros_like(safe_r))
                sq_diff_sum = (centered * centered).sum()
                if is_dist:
                    dist.all_reduce(sq_diff_sum, op=dist.ReduceOp.SUM)
                std = torch.sqrt((sq_diff_sum / sum_count[1]).clamp(min=0.0))
                if scale_rewards and std.item() > 1e-6:
                    rl_adv = torch.where(valid_mask, centered / (std + 1e-8), torch.zeros_like(safe_r))
                else:
                    rl_adv = centered
            else:
                rl_adv = safe_r
            rl_adv = torch.nan_to_num(rl_adv, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-1)

        return trajectory_rewards, rl_adv * self.mopd_config.rl_reward_coef

    def _evaluate_rollout_data(self, sample_data: dict) -> dict:
        prompt_ids = sample_data['prompt_ids']
        gt_answer_ids = sample_data['gt_answer_ids']
        domains = sample_data.get('domains', [None] * len(prompt_ids))
        group_size = sample_data['group_size']
        padded_prompt_ids = sample_data['padded_prompt_ids']
        prompt_masks = sample_data['prompt_masks']
        completion_ids = sample_data['completion_ids']
        external_gen_mask = sample_data['external_gen_mask']
        dones_list = sample_data['dones_list']
        feedbacks_list = sample_data['feedbacks_list']
        padded_gen_masks = sample_data['padded_gen_masks']
        comp_lens = sample_data.get('comp_lens', None)

        eos_token_id = TrainerTools().tokenizer.end
        pad_token_id = self._get_pad_token_id()
        device = TrainerTools().parallel.device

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

        teacher_names, sample_weights = self._resolve_sample_teachers(
            prompt_ids=prompt_ids,
            gt_answer_ids=gt_answer_ids,
            domains=domains,
            group_size=group_size,
            device=device,
        )

        total_samples = input_ids.size(0)
        samples_per_accum_window = self.mopd_config.mopd_batch_size * self.gradient_accumulation_steps
        needs_full_batch_old_lp = (
            self.mopd_config.distill_loss_type == 'reverse_kl'
            and (
                self.mopd_config.normalize_advantages != 'none'
                or (not self.use_hybrid_rl and self.mopd_config.missing_eos_penalty is not None)
            )
        )
        can_skip_rollout_forward = self._sync_can_skip_rollout_forward(
            (total_samples <= samples_per_accum_window) and (not needs_full_batch_old_lp),
            device,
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
                        old_log_probs, _ = self._compute_single_model_log_probs(
                            self.train_model,
                            input_ids,
                            attention_mask,
                            completion_ids,
                            completion_mask=loss_mask,
                            batch_size=eval_batch_size,
                        )
                finally:
                    if orig_training:
                        self.train_model.train()

            teacher_log_probs = self._compute_teachers_log_probs(
                input_ids=input_ids,
                attention_mask=attention_mask,
                completion_ids=completion_ids,
                loss_mask=loss_mask,
                teacher_names=teacher_names,
                eval_batch_size=eval_batch_size,
            )

            if self.ref_model is not None:
                with autocast(TrainerTools().parallel.device_type):
                    ref_log_probs, _ = self._compute_single_model_log_probs(
                        self.ref_model,
                        input_ids,
                        attention_mask,
                        completion_ids,
                        completion_mask=loss_mask,
                        batch_size=eval_batch_size,
                    )
            else:
                ref_log_probs = None

        last_token_indices, valid_indices_mask, batch_range, has_eos = self._compute_last_token_and_eos(
            completion_ids=completion_ids,
            loss_mask=loss_mask,
            external_gen_mask=external_gen_mask,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        distill_advantages: Optional[torch.Tensor] = None
        if self.mopd_config.distill_loss_type == 'reverse_kl' and old_log_probs is not None:
            distill_advantages = self._compute_distillation_advantages(
                teacher_log_probs=teacher_log_probs,
                old_log_probs=old_log_probs,
                loss_mask=loss_mask,
                teacher_names=teacher_names,
                sample_weights=sample_weights,
            )
            if (not self.use_hybrid_rl) and self.mopd_config.missing_eos_penalty is not None:
                self._apply_missing_eos_penalty(
                    rewards_tensor=distill_advantages,
                    has_eos=has_eos,
                    valid_indices_mask=valid_indices_mask,
                    batch_range=batch_range,
                    last_token_indices=last_token_indices,
                    penalty=self.mopd_config.missing_eos_penalty,
                    eos_token_id=eos_token_id,
                )

        rl_advantages: Optional[torch.Tensor] = None
        rewards: Optional[torch.Tensor] = None
        if self.use_hybrid_rl:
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
                **extra_reward_kwargs,
            )
            if isinstance(raw_rewards, torch.Tensor):
                rewards_tensor = raw_rewards.to(dtype=torch.float32, device=device).clone()
            else:
                rewards_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=device)

            rewards_tensor = torch.where(
                torch.isinf(rewards_tensor),
                torch.full_like(rewards_tensor, float('nan')),
                rewards_tensor,
            )
            if rewards_tensor.dim() == 2:
                assert rewards_tensor.shape == completion_ids.shape, (
                    f"2D dense reward shape {rewards_tensor.shape} must match completion_ids shape {completion_ids.shape}"
                )

            self._apply_missing_eos_penalty(
                rewards_tensor=rewards_tensor,
                has_eos=has_eos,
                valid_indices_mask=valid_indices_mask,
                batch_range=batch_range,
                last_token_indices=last_token_indices,
                penalty=self.mopd_config.missing_eos_penalty,
                eos_token_id=eos_token_id,
            )
            rewards, rl_advantages = self._compute_rl_advantages(
                rewards_tensor=rewards_tensor,
                loss_mask=loss_mask,
            )

        return {
            'input_ids': input_ids.detach(),
            'attention_mask': attention_mask.detach(),
            'loss_mask': loss_mask.detach(),
            'completion_ids': completion_ids.detach(),
            'old_log_probs': old_log_probs.detach() if old_log_probs is not None else None,
            'teacher_log_probs': teacher_log_probs.detach(),
            'ref_log_probs': ref_log_probs.detach() if ref_log_probs is not None else None,
            'distill_advantages': distill_advantages.detach() if distill_advantages is not None else None,
            'rl_advantages': rl_advantages.detach() if rl_advantages is not None else None,
            'rewards': rewards.detach() if rewards is not None else None,
            'sample_weights': sample_weights.detach(),
            'teacher_names': teacher_names,
        }

    def _mopd_learning_phase(self, rollout_data: dict) -> dict:
        mopd_batch_size = self.mopd_config.mopd_batch_size
        device = TrainerTools().parallel.device

        input_ids = rollout_data['input_ids']
        attention_mask = rollout_data['attention_mask']
        loss_mask = rollout_data['loss_mask']
        completion_ids = rollout_data['completion_ids']
        old_log_probs = rollout_data['old_log_probs']
        teacher_log_probs = rollout_data['teacher_log_probs']
        ref_log_probs = rollout_data['ref_log_probs']
        distill_advantages = rollout_data['distill_advantages']
        rl_advantages = rollout_data['rl_advantages']
        sample_weights = rollout_data['sample_weights']
        teacher_names = rollout_data['teacher_names']

        total_samples = input_ids.shape[0]
        cached_old_log_probs = self._init_cached_old_log_probs(
            old_log_probs=old_log_probs,
            total_samples=total_samples,
            comp_len=completion_ids.shape[1],
            rl_epochs=self.mopd_config.mopd_epochs,
            micro_batch_size=mopd_batch_size,
            device=device,
        )
        cached_distill_adv = (
            torch.empty((total_samples, completion_ids.shape[1]), dtype=torch.float32, device=device)
            if (
                cached_old_log_probs is not None
                and distill_advantages is None
                and self.mopd_config.distill_loss_type == 'reverse_kl'
            )
            else None
        )

        if rollout_data['rewards'] is not None:
            valid_rewards = rollout_data['rewards'].float()
            rewards_mean = torch.nanmean(valid_rewards).item() if not torch.isnan(valid_rewards).all() else 0.0
            rewards_mean = 0.0 if math.isnan(rewards_mean) else rewards_mean
        else:
            rewards_mean = 0.0

        mopd_stats = {
            "loss": 0.0,
            "moe_aux_loss": 0.0,
            "teacher_kl": 0.0,
            "distill_adv_mean": 0.0,
            "approx_kl": 0.0,
            "ref_kl": 0.0,
            "clip_frac": 0.0,
            "mean_nll": 0.0,
            "completion_len": 0.0,
            "rewards": rewards_mean,
        }

        total_micro_batches_processed = 0
        use_global_token_norm = (
            self.mopd_config.loss_agg_mode == 'token_mean'
            and self.mopd_config.token_level_loss_norm == 'global'
        )
        accum_steps = self.gradient_accumulation_steps
        samples_per_accum_window = mopd_batch_size * accum_steps
        num_accum_windows = max((total_samples + samples_per_accum_window - 1) // samples_per_accum_window, 1)

        for _ in range(self.mopd_config.mopd_epochs):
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
                    w_accum_steps = max(math.ceil((w_end - w_start) / mopd_batch_size), 1)
                    window_divisors[w] = max(float(world_size * w_accum_steps), 1.0)

                if TrainerTools().parallel.parallel_train and dist.is_initialized():
                    dist.all_reduce(local_window_tokens, op=dist.ReduceOp.SUM)

                window_norm_factors = local_window_tokens.clamp(min=1.0) / window_divisors
            else:
                window_norm_factors = None

            for i in range(0, total_samples, mopd_batch_size):
                window_idx = min(i // samples_per_accum_window, num_accum_windows - 1)
                avg_tokens_per_mb = (
                    window_norm_factors[window_idx].item()
                    if window_norm_factors is not None
                    else None
                )
                mini_batch_indices = indices[i:i + mopd_batch_size]

                mb_input_ids = input_ids[mini_batch_indices]
                mb_attention_mask = attention_mask[mini_batch_indices]
                mb_completion_ids = completion_ids[mini_batch_indices]
                mb_loss_mask = loss_mask[mini_batch_indices]
                mb_old_log_probs = old_log_probs[mini_batch_indices] if old_log_probs is not None else None
                mb_teacher_log_probs = teacher_log_probs[mini_batch_indices]
                mb_ref_log_probs = ref_log_probs[mini_batch_indices] if ref_log_probs is not None else None
                mb_distill_adv = distill_advantages[mini_batch_indices] if distill_advantages is not None else None
                mb_rl_adv = rl_advantages[mini_batch_indices] if rl_advantages is not None else None
                mb_sample_weights = sample_weights[mini_batch_indices]

                with autocast(TrainerTools().parallel.device_type):
                    log_probs, aux_loss = self._compute_single_model_log_probs(
                        self.train_model,
                        mb_input_ids,
                        mb_attention_mask,
                        mb_completion_ids,
                        completion_mask=mb_loss_mask,
                    )

                    if mb_old_log_probs is None:
                        mb_old_log_probs = log_probs.detach()
                        if cached_old_log_probs is not None:
                            cached_old_log_probs[mini_batch_indices] = mb_old_log_probs.float()

                    if self.mopd_config.distill_loss_type == 'reverse_kl' and mb_distill_adv is None:
                        mb_indices_list = mini_batch_indices.cpu().tolist()
                        mb_teacher_names = [teacher_names[idx] for idx in mb_indices_list]
                        mb_distill_adv = self._compute_distillation_advantages(
                            teacher_log_probs=mb_teacher_log_probs,
                            old_log_probs=mb_old_log_probs,
                            loss_mask=mb_loss_mask,
                            teacher_names=mb_teacher_names,
                            sample_weights=mb_sample_weights,
                            normalize_mode='none',
                        )
                        if cached_distill_adv is not None:
                            cached_distill_adv[mini_batch_indices] = mb_distill_adv.float()

                    loss, clip_frac, teacher_kl = self.criterion(
                        log_probs=log_probs,
                        old_log_probs=mb_old_log_probs,
                        teacher_log_probs=mb_teacher_log_probs,
                        completion_mask=mb_loss_mask,
                        distill_advantages=mb_distill_adv,
                        rl_advantages=mb_rl_adv,
                        sample_weights=mb_sample_weights,
                        ref_log_probs=mb_ref_log_probs,
                        avg_tokens_per_micro_batch=avg_tokens_per_mb,
                    )

                    if aux_loss is not None:
                        aux_loss = aux_loss.to(loss.dtype)
                    else:
                        aux_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)

                    with torch.no_grad():
                        fp32_log_probs = log_probs.float()
                        fp32_mask = mb_loss_mask.float()
                        valid_bool = mb_loss_mask.bool()
                        mask_denom = fp32_mask.sum().clamp(min=1.0)

                        safe_fp32_log_probs = torch.where(valid_bool, fp32_log_probs, torch.zeros_like(fp32_log_probs))
                        mean_nll = -safe_fp32_log_probs.sum() / mask_denom
                        completion_len = fp32_mask.sum(dim=-1).mean()

                        if mb_distill_adv is not None:
                            safe_d_adv = torch.where(valid_bool, mb_distill_adv.float(), torch.zeros_like(fp32_log_probs))
                            distill_adv_mean = safe_d_adv.sum() / mask_denom
                        else:
                            t_lp = mb_teacher_log_probs.float()
                            teacher_valid = valid_bool & torch.isfinite(t_lp)
                            safe_raw_gap = torch.where(
                                teacher_valid,
                                t_lp - mb_old_log_probs.float(),
                                torch.zeros_like(fp32_log_probs),
                            )
                            distill_adv_mean = safe_raw_gap.sum() / teacher_valid.float().sum().clamp(min=1.0)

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

                mopd_loss_unscaled = loss + aux_loss
                micro_batch_idx, need_update_step, is_last_mini_batch = self._step_micro_batch(
                    loss_unscaled=mopd_loss_unscaled,
                    mini_batch_start=i,
                    total_samples=total_samples,
                    micro_batch_size=mopd_batch_size,
                    micro_batch_idx=micro_batch_idx,
                )

                mopd_stats["loss"] += mopd_loss_unscaled.detach().item()
                mopd_stats["moe_aux_loss"] += aux_loss.detach().item()
                mopd_stats["teacher_kl"] += teacher_kl.detach().item()
                mopd_stats["distill_adv_mean"] += distill_adv_mean.detach().item()
                mopd_stats["approx_kl"] += approx_kl.detach().item()
                mopd_stats["ref_kl"] += ref_kl.detach().item()
                mopd_stats["clip_frac"] += clip_frac.detach().item()
                mopd_stats["mean_nll"] += mean_nll.detach().item()
                mopd_stats["completion_len"] += completion_len.detach().item()
                total_micro_batches_processed += 1

                if need_update_step:
                    self._update_step(is_last_step=is_last_mini_batch)

            if cached_old_log_probs is not None and old_log_probs is None:
                old_log_probs = cached_old_log_probs
            if cached_distill_adv is not None and distill_advantages is None:
                distill_advantages = cached_distill_adv

        if total_micro_batches_processed > 0:
            for key in [
                "loss", "moe_aux_loss", "teacher_kl", "distill_adv_mean",
                "approx_kl", "ref_kl", "clip_frac", "mean_nll", "completion_len",
            ]:
                mopd_stats[key] /= total_micro_batches_processed

        return mopd_stats

    def _learning_phase(self, rollout_data: dict) -> dict:
        return self._mopd_learning_phase(rollout_data)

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
        stats_tensor = torch.tensor([
            train_stats['loss'],
            train_stats['moe_aux_loss'],
            train_stats['teacher_kl'],
            train_stats['distill_adv_mean'],
            train_stats['approx_kl'],
            train_stats['ref_kl'],
            train_stats['clip_frac'],
            train_stats['mean_nll'],
            train_stats['completion_len'],
            train_stats['rewards'],
        ], device=TrainerTools().parallel.device)

        if TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
            stats_tensor.div_(TrainerTools().parallel.world_size)

        values = {
            'loss/total': stats_tensor[0].item(),
            'loss/moe_aux': stats_tensor[1].item(),
            'distill/teacher_kl': stats_tensor[2].item(),
            'distill/adv_mean': stats_tensor[3].item(),
            'rl/approx_kl': stats_tensor[4].item(),
            'rl/ref_kl': stats_tensor[5].item(),
            'rl/clip_frac': stats_tensor[6].item(),
            'rl/mean_nll': stats_tensor[7].item(),
            'env/completion_len': stats_tensor[8].item(),
        }
        if self.use_hybrid_rl:
            values['env/reward_total'] = stats_tensor[9].item()

        self._log(
            keys={
                'epoch': epoch,
                'file': f'{file_idx + 1}/{file_count}',
                'batch': f'{batch + 1}/{batch_count_per_file}',
            },
            values=values,
        )
