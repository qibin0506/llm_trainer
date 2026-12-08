from typing import Tuple, List, Union, Optional, Dict, Any
from contextlib import nullcontext
import gc
import math
from itertools import islice

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
import torch.nn as nn
import torch.nn.functional as F
from llm_model import LlmModel, VlmModel

from .base_trainer import BaseTrainer
from .dataset import RLDataset
from .loss import PPOLoss
from .tools import TrainerTools
from .generate_utils import batch_generate
from .log import Logger
from .train_configs import TrainConfig, RewardFun, GenerationService
from .utils import (
    autocast,
    left_pad_sequence,
    log_softmax,
    masked_whiten,
    disable_dropout_in_model,
    calc_position_ids,
    RunningMeanStd,
    empty_cache,
    _build_deepspeed_kwargs,
    _build_data_loader_config,
    fold_rewards_to_preceding_action,
    build_completion_mask,
    _masked_var,
    build_left_pad_attention_mask
)
from .checkpoint import (
    save_checkpoint,
    save_steps,
    load_checkpoint,
    restore_rng_state_dict,
    preserve_rng_state,
)
from .scheduler import LRScheduler, WarmupCosineAnnealingLRScheduler, CompositeLRScheduler, NoneLRScheduler
from .partition_utils import unwrap_model_for_generation, zero3_trace_guard, add_fused_log_prob_head
from .muon import MuonWithAdamW, _get_ds_muon


class ValueHead(nn.Linear):
    def reset_parameters(self):
        # ZeRO-3 safe: runs inside nn.Linear.__init__ before deepspeed.zero.Init post-hook partitions parameters
        nn.init.normal_(self.weight, mean=0.0, std=0.01)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ValueModel(nn.Module):
    def __init__(self, base_model: Union[LlmModel, VlmModel], freeze_backbone: bool = False):
        super().__init__()
        self.is_gradient_checkpointing = False
        self.base_model = base_model

        # 冻结 base_model.lm_head：ValueModel 仅利用 hidden_states 通过 value_head 输出标量，
        # 绝不调用 base_model.lm_head。若不冻结，优化器会为极其庞大的 lm_head (vocab_size * hidden_size)
        # 分配全量状态（如 AdamW 的 exp_avg, exp_avg_sq 等），浪费数 GB 至十数 GB 显存。
        # 注意：如果启用了 tie_word_embeddings，lm_head.weight 与 embed_tokens.weight 共享，则不可冻结。
        if hasattr(self.base_model, 'lm_head'):
            embed_weight = getattr(getattr(self.base_model, 'embed_tokens', None), 'weight', None)
            for p in self.base_model.lm_head.parameters():
                if p is not embed_weight:
                    p.requires_grad = False

        if freeze_backbone:
            for p in self.base_model.parameters():
                p.requires_grad = False

        self.value_head = ValueHead(base_model.config.hidden_size, 1, bias=True)

    def gradient_checkpointing_enable(self, checkpoint_func=None):
        if any(p.requires_grad for p in self.base_model.parameters()):
            self.is_gradient_checkpointing = True
            self.base_model.gradient_checkpointing_enable(checkpoint_func)
        else:
            self.is_gradient_checkpointing = False
            self.base_model.gradient_checkpointing_disable()

    def gradient_checkpointing_disable(self):
        self.is_gradient_checkpointing = False
        self.base_model.gradient_checkpointing_disable()

    def forward(self, *args, **kwargs) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        base_kwargs = {k: v for k, v in kwargs.items() if k not in ('return_logits', 'logits_to_keep', 'fused_lm_head', 'fused_loss', 'fused_log_probs', 'completion_ids', 'completion_mask', 'temperature')}
        outputs = self.base_model(*args, return_logits=False, **base_kwargs)
        # [batch_size, seq_len, hidden_size]
        last_hidden_state = outputs['hidden_states']
        # [batch_size, seq_len, 1]
        values = self.value_head(last_hidden_state)
        # [batch_size, seq_len]
        return values.squeeze(-1), outputs['aux_loss']


class PolicyAndValueModelWrapper(nn.Module):
    def __init__(self, policy_model: nn.Module, value_model: nn.Module):
        super().__init__()
        self.is_gradient_checkpointing = False
        self.policy_model = policy_model
        self.value_model = value_model

    def gradient_checkpointing_enable(self, checkpoint_func=None):
        self.is_gradient_checkpointing = True
        self.policy_model.gradient_checkpointing_enable(checkpoint_func)
        self.value_model.gradient_checkpointing_enable(checkpoint_func)

    def gradient_checkpointing_disable(self):
        self.is_gradient_checkpointing = False
        self.policy_model.gradient_checkpointing_disable()
        self.value_model.gradient_checkpointing_disable()

    def forward(self, *args, forward_type='both', **kwargs):
        if forward_type == 'policy':
            return self.policy_model(*args, **kwargs), None

        if forward_type == 'value':
            return None, self.value_model(*args, **kwargs)

        return self.policy_model(*args, **kwargs), self.value_model(*args, **kwargs)


class PPOTrainer(BaseTrainer):
    """
    PPOTrainer

    Args:
        train_config:
            - 全局训练配置，必须包含 ppo_config。

        reward_func:
            - 奖励函数，支持返回 1D 标量 (List[float]) 或 2D 逐 Token 稠密序列 (List[List[float]])。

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
        self.ppo_config = train_config.ppo_config
        self.reward_normalizer = None
        if self.ppo_config.normalize_rewards:
            if self.ppo_config.normalize_method == 'RunningMeanStd':
                self.reward_normalizer = RunningMeanStd(shape=()).to(TrainerTools().parallel.device)

        ppo_batch_size = self.ppo_config.ppo_batch_size
        grad_accum_steps = max(1, self.ppo_config.gradient_accumulation_steps)
        assert ppo_batch_size > 0, f'ppo_batch_size must be > 0, got {ppo_batch_size}'
        assert train_config.batch_size % (ppo_batch_size * grad_accum_steps) == 0, \
            'batch_size % (ppo_batch_size * gradient_accumulation_steps) must be zero!'

        self.chunked_log_probs_size = self.ppo_config.chunked_log_probs_size
        self.rollout_eval_batch_size = self.ppo_config.rollout_eval_batch_size
        super().__init__(
            train_config=train_config,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=self.ppo_config.gradient_accumulation_steps,
            return_logits=self.chunked_log_probs_size is None
        )

        self.reward_func = reward_func
        with preserve_rng_state():
            self.ref_model = self._init_ref_model()
        self.criterion = self._init_loss()

        # 校验生成采样参数与策略求值分布的一致性
        gen_cfg = self.ppo_config.generate_config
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

    def _init_train_model_and_optim(self, initial_lr: float):
        with self._new_model_context(self.parallel_kwargs):
            policy_model = self._new_model(self.train_config)
            value_model = ValueModel(
                self._new_model(self.train_config),
                freeze_backbone=self.ppo_config.freeze_value_backbone
            )

        self._check_add_fused_head(policy_model)
        train_model = PolicyAndValueModelWrapper(policy_model, value_model)

        if self.train_config.is_gradient_checkpointing:
            if self.is_ds:
                import deepspeed
                train_model.gradient_checkpointing_enable(checkpoint_func=deepspeed.checkpointing.checkpoint)
            else:
                train_model.gradient_checkpointing_enable()

        if TrainerTools().parallel.is_main_process:
            for name, model in zip(['policy', 'value'], [policy_model, value_model]):
                model_tag = f"[{name.capitalize()} Model]"
                total_params = sum(getattr(p, 'ds_numel', p.numel()) for p in model.parameters())
                Logger.std_log(f"{model_tag} Total number of parameters: {total_params:,}")

                trainable_params = sum(getattr(p, 'ds_numel', p.numel()) for p in model.parameters() if p.requires_grad)
                Logger.std_log(f"{model_tag} Trainable number of parameters: {trainable_params:,}")

                total_size_bytes = total_params * 4
                total_size_mb = total_size_bytes / (1024 * 1024)
                Logger.std_log(f"{model_tag} Total size: {total_size_mb:.2f} MB")

        if self.train_config.init_weights_path is not None:
            self._load_external_weights(
                train_model,
                self.train_config.init_weights_path,
                prefixes=['policy_model.', 'value_model.base_model.', '']
            )

        if self.ppo_config.value_model_weights_path is not None:
            self._load_external_weights(
                train_model.value_model,
                self.ppo_config.value_model_weights_path,
                prefixes=['', 'base_model.', 'value_model.'],
                exclude_prefixes=['policy_model.']
            )

        optimizer = self._config_optim(train_model, initial_lr)

        model, optim = TrainerTools().parallel.process(
            model=train_model,
            optimizer=optimizer,
            kwargs=self.parallel_kwargs
        )

        return model, optim


    def _check_add_fused_head(self, model):
        if self.chunked_log_probs_size is not None:
            add_fused_log_prob_head(model, chunk_size=self.chunked_log_probs_size)

    def _config_optim(self, model, initial_lr):
        policy_config = self.train_config.optim_config
        value_config = self.ppo_config.value_optim_config if self.ppo_config.value_optim_config else policy_config
        for cfg_name, cfg in (('policy', policy_config), ('value', value_config)):
            if cfg.optim_type not in ('adam', 'lion', 'muon'):
                raise ValueError(
                    f"Unsupported {cfg_name} optim_type '{cfg.optim_type}'. Expected one of ('adam', 'lion', 'muon')."
                )

        if policy_config.optim_type != value_config.optim_type:
            if not ({policy_config.optim_type, value_config.optim_type} <= {'muon', 'adam'}):
                raise ValueError(
                    f"Unsupported heterogeneous optimizer combination for Policy ({policy_config.optim_type}) "
                    f"and Value ({value_config.optim_type}). Policy and Value share a single optimizer engine; "
                    f"supported combinations are homogeneous ('adam'/'lion'/'muon') or 'muon' + 'adam'."
                )

        is_muon = (policy_config.optim_type == 'muon' or value_config.optim_type == 'muon')
        adam_source_config = policy_config if policy_config.optim_type != 'muon' else value_config
        optim_cls = self._get_optim_cls(adam_source_config if is_muon else policy_config)
        policy_data = self._build_optimizer_param_groups(model.policy_model, policy_config, name_prefix="policy")
        value_data = self._build_optimizer_param_groups(model.value_model, value_config, name_prefix="value")

        # 记录 Policy 与 Value 模型可训练参数的内存 ID，以便在 DeepSpeed 等包装器重构参数组并丢失 'name' 属性时精准恢复
        self._policy_param_ids = {id(p) for p in model.policy_model.parameters() if p.requires_grad}
        self._value_param_ids = {id(p) for p in model.value_model.parameters() if p.requires_grad}

        if is_muon:
            all_muon_groups = []
            all_adamw_groups = []
            muon_owners = []
            adamw_owners = []
            for data, owner in [(policy_data, "policy"), (value_data, "value")]:
                if data["type"] == "muon":
                    all_muon_groups.extend(data["muon_groups"])
                    muon_owners.extend([owner] * len(data["muon_groups"]))
                    all_adamw_groups.extend(data["adamw_groups"])
                    adamw_owners.extend([owner] * len(data["adamw_groups"]))
                else:
                    all_adamw_groups.extend(data["groups"])
                    adamw_owners.extend([owner] * len(data["groups"]))

            self._orig_group_owners = muon_owners + adamw_owners
            self._num_policy_groups = sum(1 for o in self._orig_group_owners if o == "policy")
            self._num_value_groups = sum(1 for o in self._orig_group_owners if o == "value")

            if len(all_muon_groups) == 0:
                default_betas = adam_source_config.betas if adam_source_config.betas is not None else (0.9, 0.95)
                default_wd = adam_source_config.weight_decay if adam_source_config.weight_decay is not None else 0.01
                return optim_cls(
                    all_adamw_groups,
                    lr=adam_source_config.initial_lr,
                    betas=default_betas,
                    weight_decay=default_wd
                )

            # 优先从实际启用了 optim_type == 'muon' 的配置读取 Muon 默认超参，避免非 Muon 侧配置覆盖
            muon_configs = [c for c in (policy_config, value_config) if c.optim_type == 'muon']
            primary_muon_cfg = muon_configs[0]

            muon_wd = primary_muon_cfg.muon_weight_decay
            if muon_wd is None:
                muon_wd = primary_muon_cfg.weight_decay if primary_muon_cfg.weight_decay is not None else 0.01

            if self._use_ds_zero_muon():
                self._warn_ds_muon_unsupported_options(policy_config, value_config)
                unified_momentum = primary_muon_cfg.muon_momentum if primary_muon_cfg.muon_momentum is not None else 0.95
                for group in all_muon_groups:
                    if group.get("momentum") != unified_momentum:
                        if TrainerTools().parallel.is_main_process:
                            Logger.std_log(
                                f"[ZeRO-3 + Muon] Overriding group '{group.get('name')}' momentum "
                                f"from {group.get('momentum')} to {unified_momentum} to satisfy ZeRO-3 uniform momentum constraint."
                            )
                        group["momentum"] = unified_momentum

                all_groups = all_muon_groups + all_adamw_groups
                ds_muon = _get_ds_muon(all_groups)

                if ds_muon is None:
                    raise RuntimeError('Current DeepSpeed version does not support Muon optimizer.')
                return ds_muon

            self._validate_ds_zero0_muon_compat()

            return MuonWithAdamW(
                muon_params=all_muon_groups,
                adamw_params=all_adamw_groups,
                muon_lr=primary_muon_cfg.muon_lr if primary_muon_cfg.muon_lr is not None else 0.02,
                muon_momentum=primary_muon_cfg.muon_momentum if primary_muon_cfg.muon_momentum is not None else 0.95,
                muon_weight_decay=muon_wd,
                muon_ns_steps=primary_muon_cfg.muon_ns_steps if primary_muon_cfg.muon_ns_steps is not None else 5,
                muon_adjust_lr_fn=primary_muon_cfg.muon_adjust_lr_fn,
                adamw_lr=adam_source_config.initial_lr,
                adamw_betas=adam_source_config.betas if adam_source_config.betas is not None else (0.9, 0.95),
                adamw_weight_decay=adam_source_config.weight_decay if adam_source_config.weight_decay is not None else 0.01,
                adamw_cls=optim_cls
            )
        else:
            all_groups = policy_data["groups"] + value_data["groups"]
            self._orig_group_owners = ["policy"] * len(policy_data["groups"]) + ["value"] * len(value_data["groups"])
            self._num_policy_groups = len(policy_data["groups"])
            self._num_value_groups = len(value_data["groups"])

            default_betas = policy_config.betas if policy_config.betas else ((0.95, 0.98) if policy_config.optim_type == 'lion' else (0.9, 0.999))
            default_weight_decay = policy_config.weight_decay if policy_config.weight_decay is not None else (0.015 if policy_config.optim_type == 'lion' else 0.01)

            return optim_cls(
                all_groups,
                lr=policy_config.initial_lr,
                betas=default_betas,
                weight_decay=default_weight_decay
            )

    def _init_lr_scheduler(self, initial_lr: float, optimizer) -> LRScheduler:
        policy_config = self.train_config.optim_config
        value_config = self.ppo_config.value_optim_config if self.ppo_config.value_optim_config else policy_config
        schedulers = []

        # 获取底层 param_groups，兼容 DeepSpeed 各种包装层级
        param_groups = getattr(optimizer, 'param_groups', None)
        if param_groups is None and hasattr(optimizer, 'optimizer'):
            param_groups = getattr(optimizer.optimizer, 'param_groups', None)

        if param_groups is None:
            param_groups = []

        policy_indices = []
        value_indices = []

        # 策略 1: 检查参数组字典中的 'name' 属性
        for i, g in enumerate(param_groups):
            name = g.get('name', '')
            if name.startswith('policy'):
                policy_indices.append(i)
            elif name.startswith('value'):
                value_indices.append(i)

        # 策略 2: 若 'name' 丢失（常见于 DeepSpeed 包装重构 param_groups），通过参数对象的内存 ID 集合判定
        if not policy_indices or not value_indices:
            recovered_policy_indices = []
            recovered_value_indices = []
            policy_ids = getattr(self, '_policy_param_ids', set())
            value_ids = getattr(self, '_value_param_ids', set())

            for i, g in enumerate(param_groups):
                params = g.get('params', [])
                group_param_ids = {id(p) for p in params}
                p_cnt = len(group_param_ids & policy_ids)
                v_cnt = len(group_param_ids & value_ids)

                if p_cnt > 0 and p_cnt >= v_cnt:
                    recovered_policy_indices.append(i)
                    if 'name' not in g:
                        g['name'] = f"policy_recovered_group_{i}"
                elif v_cnt > 0 and v_cnt > p_cnt:
                    recovered_value_indices.append(i)
                    if 'name' not in g:
                        g['name'] = f"value_recovered_group_{i}"

            if not policy_indices and recovered_policy_indices:
                policy_indices = recovered_policy_indices
            if not value_indices and recovered_value_indices:
                value_indices = recovered_value_indices

        # 策略 3: 若策略 2 仍无法完全解析（如极端 ZeRO-3 虚拟参数切片），按初始组分配顺序兜底
        if not policy_indices or not value_indices:
            orig_owners = getattr(self, '_orig_group_owners', None)
            if orig_owners and len(orig_owners) == len(param_groups):
                if not policy_indices:
                    policy_indices = [i for i, o in enumerate(orig_owners) if o == 'policy']
                if not value_indices:
                    value_indices = [i for i, o in enumerate(orig_owners) if o == 'value']
            else:
                has_muon_groups = any(
                    g.get('use_muon', False) or any(getattr(p, 'use_muon', False) for p in g.get('params', []))
                    for g in param_groups
                )
                if has_muon_groups:
                    # Muon 下参数组按 [policy_muon, value_muon, policy_adam..., value_adam...] 交错排列，
                    # 需结合 policy/value 各自是否启用 Muon 精确切分，避免异构 policy=adam, value=muon 时错配
                    muon_idxs = [
                        i for i, g in enumerate(param_groups)
                        if g.get('use_muon', False) or any(getattr(p, 'use_muon', False) for p in g.get('params', []))
                    ]
                    other_idxs = [i for i in range(len(param_groups)) if i not in muon_idxs]
                    policy_uses_muon = (policy_config is not None and policy_config.optim_type == 'muon')
                    value_uses_muon = (
                        value_config is not None
                        and value_config.optim_type == 'muon'
                        and not self.ppo_config.freeze_value_backbone
                    )
                    if policy_uses_muon and not value_uses_muon:
                        policy_muon_idxs, value_muon_idxs = muon_idxs, []
                    elif value_uses_muon and not policy_uses_muon:
                        policy_muon_idxs, value_muon_idxs = [], muon_idxs
                    else:
                        policy_muon_idxs, value_muon_idxs = muon_idxs[:1], muon_idxs[1:]

                    assigned = set(policy_indices) | set(value_indices)
                    if not policy_indices:
                        policy_indices = [
                            i for i in policy_muon_idxs + other_idxs[:max(1, len(other_idxs) // 2)]
                            if i not in assigned
                        ]
                    assigned = set(policy_indices) | set(value_indices)
                    if not value_indices:
                        rem_others = [i for i in other_idxs if i not in assigned]
                        value_indices = [i for i in value_muon_idxs + rem_others if i not in assigned]
                    if TrainerTools().parallel.is_main_process:
                        Logger.std_log(
                            f"[Warning] PPO LR scheduler fell back to heuristic Muon group split "
                            f"(policy={policy_indices}, value={value_indices})."
                        )
                else:
                    num_policy = getattr(self, '_num_policy_groups', 0)
                    if 0 < num_policy < len(param_groups):
                        if not policy_indices:
                            policy_indices = list(range(num_policy))
                        if not value_indices:
                            value_indices = list(range(num_policy, len(param_groups)))
                    else:
                        if not policy_indices:
                            policy_indices = list(range(len(param_groups)))

        # 确保每个 group 拥有正确的 max_lr 属性（防止 DeepSpeed 剔除自定义字段导致 scheduler 回退失效）
        for idx in policy_indices:
            if idx < len(param_groups):
                g = param_groups[idx]
                if g.get('max_lr') is None and policy_config is not None:
                    params = g.get('params', [])
                    if g.get('use_muon', False) or any(getattr(p, 'use_muon', False) for p in params):
                        g['max_lr'] = policy_config.muon_lr if policy_config.muon_lr is not None else 0.02
                    else:
                        g['max_lr'] = policy_config.max_lr if policy_config.max_lr is not None else policy_config.initial_lr

        for idx in value_indices:
            if idx < len(param_groups):
                g = param_groups[idx]
                if g.get('max_lr') is None and value_config is not None:
                    params = g.get('params', [])
                    if g.get('use_muon', False) or any(getattr(p, 'use_muon', False) for p in params):
                        g['max_lr'] = value_config.muon_lr if value_config.muon_lr is not None else 0.02
                    else:
                        g['max_lr'] = value_config.max_lr if value_config.max_lr is not None else value_config.initial_lr

        if TrainerTools().parallel.is_main_process:
            Logger.std_log(
                f"[PPO LR Scheduler] Param groups mapped: Policy groups = {policy_indices}, "
                f"Value groups = {value_indices} (total {len(param_groups)} groups)"
            )

        def create_scheduler(config, group_indices, need_log):
            real_initial_lr = initial_lr if config is None else config.initial_lr
            if config is not None and config.enable_lr_scheduler:
                warmup_iters = config.warmup_iters
                min_lr = config.min_lr
                max_lr = config.max_lr
                cosine_annealing_period = config.cosine_annealing_period
                cosine_annealing_period_mul = config.cosine_annealing_period_mul
                return WarmupCosineAnnealingLRScheduler(
                    optimizer=optimizer,
                    warmup_iters=warmup_iters,
                    initial_lr=real_initial_lr,
                    min_lr=min_lr,
                    max_lr=max_lr,
                    cosine_annealing_period=cosine_annealing_period,
                    cosine_annealing_period_mul=cosine_annealing_period_mul,
                    param_group_indices=group_indices,
                    need_log=TrainerTools().parallel.is_main_process and need_log,
                    log_initial=False
                )
            else:
                return NoneLRScheduler(real_initial_lr)

        schedulers.append(create_scheduler(policy_config, policy_indices, True))
        schedulers.append(create_scheduler(value_config, value_indices, False))

        return CompositeLRScheduler(schedulers)

    def _init_frozen_model(self, weights_path: Optional[str] = None) -> nn.Module:
        parallel_kwargs = self._init_ref_model_args(self.train_config.model_config)
        with self._new_model_context(parallel_kwargs):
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
            save_instance=False
        )

        return model

    def _init_ref_model(self):
        if self.ppo_config.kl_beta == 0.0:
            return None

        if not self.ppo_config.ref_model_weights_path:
            raise ValueError(
                "PPO `kl_beta` > 0 requires a reference model to compute KL penalty, "
                "but `ref_model_weights_path` is not configured! "
                "Please configure `ref_model_weights_path` in PPOConfig to prevent using randomly initialized weights in distributed training."
            )

        return self._init_frozen_model(self.ppo_config.ref_model_weights_path)

    def _new_model(self, train_config: TrainConfig):
        model = super()._new_model(train_config)
        disable_dropout_in_model(model)
        return model

    def _init_loss(self):
        ppo_criterion = PPOLoss(
            clip_eps=self.ppo_config.clip_eps,
            vf_coef=self.ppo_config.vf_coef,
            huber_delta=self.ppo_config.huber_delta,
            value_clip_eps=self.ppo_config.value_clip_eps,
            value_loss_type=self.ppo_config.value_loss_type,
        )

        return ppo_criterion

    def _load_train_model_checkpoint(self):
        load_checkpoint(
            self.train_model,
            optimizer=self.optimizer,
            device=TrainerTools().parallel.device,
            extra_module=self.reward_normalizer,
            scaler=self.scaler
        )
        # 若续训时修改了 gradient_accumulation_steps，将 DeepSpeed 内部 micro_steps 对齐到边界，避免与窗口计数错位
        if self.is_ds and hasattr(self.train_model, 'micro_steps'):
            if self.train_model.micro_steps % self.gradient_accumulation_steps != 0:
                self.train_model.micro_steps = (
                    getattr(self.train_model, 'global_steps', 0) * self.gradient_accumulation_steps
                )

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        parallel_kwargs: Optional[Dict[str, Any]] = None
        ds_config = self.train_config.ds_config

        if self.is_ds and ds_config:
            value_is_muon = (
                    self.ppo_config.value_optim_config is not None
                    and self.ppo_config.value_optim_config.optim_type == 'muon'
                    and not self.ppo_config.freeze_value_backbone
            )
            policy_is_muon = (self.train_config.optim_config.optim_type == 'muon')
            optim_type = 'muon' if (policy_is_muon or value_is_muon) else self.train_config.optim_config.optim_type

            parallel_kwargs = _build_deepspeed_kwargs(
                ds_config,
                self.gradient_accumulation_steps,
                self.ppo_config.ppo_batch_size,
                optim_type,
                gradient_clipping=self.train_config.gradient_clipping
            )

        data_loader_kwargs, sampler_kwargs = _build_data_loader_config(
            self.train_config.data_loader_config,
            self.train_config.batch_size
        )

        data_loader_kwargs.update({"collate_fn": lambda x: x})
        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        file_path = self.train_config.file_dataset[file_idx]
        return RLDataset(file_path), file_path

    def _check_eval_model(self, eval_model):
        return eval_model.policy_model

    def _compute_advantages_and_returns(
            self,
            rewards: torch.Tensor,
            values: torch.Tensor,
            last_values: torch.Tensor,
            completion_mask: torch.Tensor,
            dones: torch.Tensor,
            action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rewards = rewards.float()
        values = values.float()
        last_values = last_values.float()
        completion_mask = completion_mask.float()

        # action_mask 标识真实的动作决策 Token（在多轮 Agent 中排除环境 Feedback，在单轮中等价于 completion_mask）
        if action_mask is None:
            action_mask = completion_mask.bool()
        else:
            action_mask = action_mask.bool() & completion_mask.bool()

        gamma, lam = self.ppo_config.gamma, self.ppo_config.lam
        advantages = torch.zeros_like(rewards)
        seq_len = rewards.size(1)
        batch_size = rewards.size(0)
        device = rewards.device

        # 跨轮单步桥接 GAE (Action-level Bridge GAE)
        # 将环境反馈区间视为单步外部状态转移，避免在连续环境 token 上重复乘以 (gamma * lam)
        has_next_action = torch.zeros(batch_size, dtype=torch.bool, device=device)
        next_action_val = torch.zeros(batch_size, dtype=torch.float32, device=device)
        next_action_adv = torch.zeros(batch_size, dtype=torch.float32, device=device)

        bootstrap_val = torch.where(
            dones.bool(),
            torch.zeros_like(last_values),
            last_values.to(dtype=torch.float32)
        )

        zeros_f32 = torch.zeros(batch_size, dtype=torch.float32, device=device)
        discount_f32 = torch.full((batch_size,), gamma * lam, dtype=torch.float32, device=device)

        for t in reversed(range(seq_len)):
            is_action = action_mask[:, t]  # [batch_size] bool
            next_val = torch.where(
                has_next_action,
                next_action_val,
                bootstrap_val
            )

            next_adv = torch.where(has_next_action, next_action_adv, zeros_f32)
            next_discount = torch.where(has_next_action, discount_f32, zeros_f32)

            delta = rewards[:, t] + gamma * next_val - values[:, t]
            adv = delta + next_discount * next_adv

            # 仅对真实的 Action Token 记录 advantage 并更新反向状态
            advantages[:, t] = torch.where(is_action, adv, zeros_f32)

            next_action_val = torch.where(is_action, values[:, t], next_action_val)
            next_action_adv = torch.where(is_action, adv, next_action_adv)
            has_next_action = has_next_action | is_action

        returns = advantages + values
        return (
            torch.where(action_mask, advantages, torch.zeros_like(advantages)),
            torch.where(action_mask, returns, torch.zeros_like(returns)),
        )

    def _compute_log_probs_and_values(
            self,
            model,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            completion_ids: torch.Tensor,
            completion_mask: Optional[torch.Tensor] = None,
            batch_size: Optional[int] = None,
            forward_type: str = 'both'
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        is_no_grad = not torch.is_grad_enabled()
        use_fused = (self.chunked_log_probs_size is not None)

        def _step_forward(inp_ids, att_mask, comp_ids, comp_mask):
            guard = zero3_trace_guard(model) if is_no_grad else nullcontext()
            with guard:
                pos_ids = calc_position_ids(att_mask) if att_mask is not None else None
                comp_len = comp_ids.size(1)
                if comp_mask is None and att_mask is not None and att_mask.size(1) >= comp_len:
                    comp_mask = att_mask[:, -comp_len:].bool()

                temperature = self.ppo_config.generate_config.temperature or 1.0
                policy_output, value_output = model(
                    inp_ids,
                    attention_mask=att_mask,
                    position_ids=pos_ids,
                    completion_ids=comp_ids if (use_fused and forward_type in ('both', 'policy')) else None,
                    completion_mask=comp_mask if (use_fused and forward_type in ('both', 'policy')) else None,
                    fused_log_probs=use_fused if forward_type in ('both', 'policy') else False,
                    forward_type=forward_type,
                    temperature=temperature,
                    return_logits=not use_fused
                )

                if policy_output is not None:
                    if 'log_probs' in policy_output:
                        log_probs = policy_output['log_probs']
                    elif comp_len == 0:
                        log_probs = policy_output['logits'].new_empty((inp_ids.size(0), 0), dtype=torch.float32)
                    else:
                        logits_completion = policy_output['logits'][:, :-1, :][:, -comp_len:, :].float()
                        if temperature != 1.0:
                            logits_completion = logits_completion / temperature
                        log_probs = log_softmax(logits_completion, comp_ids)
                else:
                    log_probs = None
                values = value_output[0] if value_output is not None else None

                return log_probs, values

        if batch_size is None or batch_size <= 0 or batch_size >= input_ids.size(0):
            return _step_forward(input_ids, attention_mask, completion_ids, completion_mask)

        all_log_probs = []
        all_values = []
        for i in range(0, input_ids.size(0), batch_size):
            c_input_ids = input_ids[i: i + batch_size]
            c_attention_mask = attention_mask[i: i + batch_size] if attention_mask is not None else None
            c_completion_ids = completion_ids[i: i + batch_size]
            c_completion_mask = completion_mask[i: i + batch_size] if completion_mask is not None else None
            log_probs, values = _step_forward(c_input_ids, c_attention_mask, c_completion_ids, c_completion_mask)
            if log_probs is not None:
                all_log_probs.append(log_probs)
            if values is not None:
                all_values.append(values)

        total_log_probs = torch.cat(all_log_probs, dim=0) if all_log_probs else None
        total_values = torch.cat(all_values, dim=0) if all_values else None
        return total_log_probs, total_values

    def _compute_ref_log_probs(
            self,
            model,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            completion_ids: torch.Tensor,
            completion_mask: Optional[torch.Tensor] = None,
            batch_size: Optional[int] = None
    ) -> torch.Tensor:
        is_no_grad = not torch.is_grad_enabled()
        use_fused = (self.chunked_log_probs_size is not None)
        temperature = self.ppo_config.generate_config.temperature or 1.0

        def _step_forward(inp_ids, att_mask, comp_ids, comp_mask):
            guard = zero3_trace_guard(model) if is_no_grad else nullcontext()
            with guard:
                pos_ids = calc_position_ids(att_mask) if att_mask is not None else None
                comp_len = comp_ids.size(1)
                if comp_mask is None and att_mask is not None and att_mask.size(1) >= comp_len:
                    comp_mask = att_mask[:, -comp_len:].bool()

                outputs = model(
                    inp_ids,
                    attention_mask=att_mask,
                    position_ids=pos_ids,
                    completion_ids=comp_ids if use_fused else None,
                    completion_mask=comp_mask if use_fused else None,
                    temperature=temperature,
                    fused_log_probs=use_fused,
                    return_logits=not use_fused
                )

                if isinstance(outputs, dict) and 'log_probs' in outputs:
                    log_probs = outputs['log_probs']
                elif comp_len == 0:
                    log_probs = outputs['logits'].new_empty((inp_ids.size(0), 0), dtype=torch.float32)
                else:
                    logits_completion = outputs['logits'][:, :-1, :][:, -comp_len:, :].float()
                    if temperature != 1.0:
                        logits_completion = logits_completion / temperature
                    log_probs = log_softmax(logits_completion, comp_ids)

                return log_probs

        if batch_size is None or batch_size <= 0 or batch_size >= input_ids.size(0):
            return _step_forward(input_ids, attention_mask, completion_ids, completion_mask)

        all_log_probs = []
        for i in range(0, input_ids.size(0), batch_size):
            c_input_ids = input_ids[i: i + batch_size]
            c_attention_mask = attention_mask[i: i + batch_size] if attention_mask is not None else None
            c_completion_ids = completion_ids[i: i + batch_size]
            c_completion_mask = completion_mask[i: i + batch_size] if completion_mask is not None else None
            log_probs = _step_forward(c_input_ids, c_attention_mask, c_completion_ids, c_completion_mask)
            all_log_probs.append(log_probs)

        return torch.cat(all_log_probs, dim=0)

    def _get_rollout_model_for_generation(self):
        return self.train_model

    def _get_rollout_generation_model(self, unwrapped_model):
        return unwrapped_model.policy_model

    def _sample_rollout_completions(self, batch_data: List[dict]) -> dict:
        device = TrainerTools().parallel.device
        eos_token_id = TrainerTools().tokenizer.end
        pad_token_id = TrainerTools().tokenizer.pad if TrainerTools().tokenizer.pad is not None else (eos_token_id if eos_token_id is not None else 0)

        prompt_ids = [item["prompt"] for item in batch_data]
        gt_answer_ids = [item["answer"] for item in batch_data]

        padded_prompt_ids = left_pad_sequence(prompt_ids, padding_value=pad_token_id)
        padded_prompt_ids = padded_prompt_ids.to(device)
        prompt_len = padded_prompt_ids.shape[1]
        prompt_lens = torch.tensor([len(p) for p in prompt_ids], dtype=torch.long, device=device)
        prompt_masks = (
            torch.arange(prompt_len, device=device).unsqueeze(0)
            >= (prompt_len - prompt_lens.unsqueeze(1))
        )
        max_new_tokens = max(1, self.ppo_config.generate_config.max_new_tokens)

        external_gen_mask = None
        comp_lens_tensor = None
        dones_list = None
        feedbacks_list = None
        padded_gen_masks = []

        with torch.no_grad():
            rollout_model = self._get_rollout_model_for_generation()
            if self.generation_service is not None:
                service_output = self.generation_service(
                    rollout_model, padded_prompt_ids, self.ppo_config.generate_config,
                    'ppo', None, None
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

                full_ids = torch.cat([padded_prompt_ids, completion_ids], dim=1)

                TrainerTools().parallel.wait('rollout')
            else:
                with unwrap_model_for_generation(rollout_model) as unwrapped_model:
                    orig_training = unwrapped_model.training
                    unwrapped_model.eval()
                    try:
                        generation_model = self._get_rollout_generation_model(unwrapped_model)
                        gen_chunk_size = self.ppo_config.generate_config.chunked_generate_size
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
                                temperature=self.ppo_config.generate_config.temperature,
                                top_k=self.ppo_config.generate_config.top_k,
                                top_p=self.ppo_config.generate_config.top_p,
                                repetition_penalty=self.ppo_config.generate_config.repetition_penalty,
                                exclude_penalty_tokens=self.ppo_config.generate_config.exclude_penalty_tokens,
                                suppress_tokens=self.ppo_config.generate_config.suppress_tokens,
                                device=device,
                                return_logits=False,
                                auto_prefix_cache=self.ppo_config.generate_config.auto_prefix_cache
                            )
                            comp = chunk_out[:, prompt_len:]
                            max_comp_len = max(max_comp_len, comp.shape[1])
                            chunk_completions.append(comp)

                        # 跨卡全局同步最大补全长度：
                        # 消除不同 Rank 因提前遇到 EOS 生成长度不同导致的退出相移死锁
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

        return {
            'prompt_ids': prompt_ids,
            'gt_answer_ids': gt_answer_ids,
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
        }

    def _evaluate_rollout_model(
            self,
            full_ids: torch.Tensor,
            full_attention_mask: torch.Tensor,
            completion_ids: torch.Tensor,
            loss_mask: torch.Tensor,
            can_skip_policy: bool
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        eval_batch_size = self.rollout_eval_batch_size
        if can_skip_policy:
            old_log_probs, value_output = self._compute_log_probs_and_values(
                self.train_model,
                full_ids,
                full_attention_mask,
                completion_ids,
                completion_mask=loss_mask,
                batch_size=eval_batch_size,
                forward_type='value'
            )
        else:
            old_log_probs, value_output = self._compute_log_probs_and_values(
                self.train_model,
                full_ids,
                full_attention_mask,
                completion_ids,
                completion_mask=loss_mask,
                batch_size=eval_batch_size,
                forward_type='both'
            )

        if self.ref_model is not None and not can_skip_policy:
            ref_log_probs_completion = self._compute_ref_log_probs(
                self.ref_model,
                full_ids,
                full_attention_mask,
                completion_ids,
                completion_mask=loss_mask,
                batch_size=eval_batch_size
            )
        else:
            ref_log_probs_completion = None

        return old_log_probs, value_output, ref_log_probs_completion

    def _evaluate_rollout_data(self, sample_data: dict) -> dict:
        device = TrainerTools().parallel.device
        pad_token_id = TrainerTools().tokenizer.pad if TrainerTools().tokenizer.pad is not None else (TrainerTools().tokenizer.end if TrainerTools().tokenizer.end is not None else 0)

        prompt_ids = sample_data['prompt_ids']
        gt_answer_ids = sample_data['gt_answer_ids']
        padded_prompt_ids = sample_data['padded_prompt_ids']
        completion_ids = sample_data['completion_ids']
        full_ids = sample_data['full_ids']
        dones = sample_data['dones']
        dones_list = sample_data['dones_list']
        feedbacks_list = sample_data['feedbacks_list']
        external_gen_mask = sample_data['external_gen_mask']
        padded_gen_masks = sample_data['padded_gen_masks']

        eos_token_id = TrainerTools().tokenizer.end
        comp_lens = sample_data.get('comp_lens', None)
        if external_gen_mask is not None:
            # 多轮 Agent 模式：按真实轨迹长度构造连续掩码，兼容 pad_token_id == eos_token_id
            if comp_lens is not None:
                max_comp_len = completion_ids.size(1)
                completion_pad_mask = torch.arange(max_comp_len, device=device).unsqueeze(0) < comp_lens.unsqueeze(1)
            else:
                completion_pad_mask = (completion_ids != pad_token_id)
            loss_mask = completion_pad_mask & external_gen_mask
        else:
            # 单轮模式：使用精准的 EOS 截断与 pad==eos 保护
            loss_mask = build_completion_mask(completion_ids, eos_token_id, pad_token_id)
            if comp_lens is not None:
                valid_pos = torch.arange(completion_ids.size(1), device=device).unsqueeze(0) < comp_lens.unsqueeze(1)
                loss_mask = loss_mask & valid_pos
            completion_pad_mask = loss_mask

        prompt_masks = sample_data.get('prompt_masks', None)
        if prompt_masks is None:
            prompt_masks = build_left_pad_attention_mask(padded_prompt_ids, pad_token_id).bool()
        full_attention_mask = torch.cat([prompt_masks, completion_pad_mask], dim=1)

        total_samples = full_ids.size(0)
        accum_steps = self.gradient_accumulation_steps
        samples_per_accum_window = self.ppo_config.ppo_batch_size * accum_steps
        can_skip_policy = (
                (self.ppo_config.kl_beta == 0.0 or self.ref_model is None)
                and (total_samples <= samples_per_accum_window)
        )
        # 跨卡同步 can_skip_policy 布尔决策：只要任意一张卡需要执行 policy/ref 前向，所有卡必须一致进入 forward_type='both'，
        # 防止多轮对话或样本数微小差异下 ZeRO-3 AllGather 通信队列错位死锁
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            skip_tensor = torch.tensor(1 if can_skip_policy else 0, dtype=torch.int32, device=device)
            dist.all_reduce(skip_tensor, op=dist.ReduceOp.MIN)
            can_skip_policy = bool(skip_tensor.item() == 1)

        with torch.no_grad():
            orig_training = self.train_model.training
            self.train_model.eval()
            try:
                with autocast(TrainerTools().parallel.device_type):
                    old_log_probs, value_output, ref_log_probs_completion = self._evaluate_rollout_model(
                        full_ids=full_ids,
                        full_attention_mask=full_attention_mask,
                        completion_ids=completion_ids,
                        loss_mask=loss_mask,
                        can_skip_policy=can_skip_policy
                    )
            finally:
                if orig_training:
                    self.train_model.train()

            rewards = torch.zeros_like(completion_ids, dtype=torch.float32, device=device)



            if self.ppo_config.kl_beta > 0.0 and ref_log_probs_completion is not None and old_log_probs is not None:
                valid_bool = loss_mask.bool()
                logr = torch.where(
                    valid_bool,
                    ref_log_probs_completion.float() - old_log_probs.float(),
                    torch.zeros_like(old_log_probs, dtype=torch.float32),
                )
                logr = torch.clamp(logr, min=-20.0, max=20.0)
                kl = -logr if self.ppo_config.kl_estimator == "k1" else (logr.exp() - 1.0) - logr
                kl = torch.where(valid_bool, kl, torch.zeros_like(kl))
                kl_rewards = -self.ppo_config.kl_beta * kl
                rewards += torch.where(valid_bool, kl_rewards.to(rewards.dtype), torch.zeros_like(rewards))
                ref_kl_mean = kl.sum() / loss_mask.float().sum().clamp(min=1.0)
            else:
                ref_kl_mean = torch.tensor(0.0, device=device)

            if dones is not None:
                dones_list = dones.cpu().tolist()

            extra_reward_kwargs = {}
            if dones_list is not None:
                extra_reward_kwargs['dones'] = dones_list
            if padded_gen_masks:
                extra_reward_kwargs['generation_masks'] = padded_gen_masks
            elif external_gen_mask is not None:
                extra_reward_kwargs['generation_masks'] = external_gen_mask.cpu()
            if feedbacks_list is not None:
                extra_reward_kwargs['feedbacks'] = feedbacks_list

            raw_env_rewards = self.reward_func(
                prompt_ids,
                completion_ids.cpu(),
                gt_answer_ids,
                **extra_reward_kwargs
            )

            if isinstance(raw_env_rewards, torch.Tensor):
                env_rewards_tensor = raw_env_rewards.to(device=device, dtype=torch.float32)
            else:
                env_rewards_tensor = torch.tensor(raw_env_rewards, device=device, dtype=torch.float32)
            env_rewards_tensor = torch.nan_to_num(env_rewards_tensor, nan=0.0, posinf=0.0, neginf=0.0)

            # 统一计算每个样本在模型生成区域（action tokens）的最后一个有效 Token 位置与结束符判断
            gen_indices = torch.where(
                loss_mask,
                torch.arange(completion_ids.size(1), device=device).unsqueeze(0),
                torch.tensor(-1, device=device)
            )
            last_token_indices = gen_indices.max(dim=1).values
            valid_indices_mask = last_token_indices >= 0
            batch_range = torch.arange(padded_prompt_ids.size(0), device=device)

            # 解耦：判断模型最终输出是否正常包含 EOS 结束符（而非依赖环境 MDP 的自然终止状态 dones）
            if eos_token_id is None:
                has_eos = torch.zeros(completion_ids.size(0), dtype=torch.bool, device=device)
            elif external_gen_mask is not None:
                # 多轮 Agent 模式：以模型最后一个有效 action token 是否为 eos_token_id 判定是否正常结束
                last_action_tokens = torch.where(
                    valid_indices_mask,
                    completion_ids[batch_range, last_token_indices.clamp(min=0)],
                    torch.tensor(pad_token_id, device=device)
                )
                has_eos = (last_action_tokens == eos_token_id) & valid_indices_mask
            else:
                # 单轮模式：只要 completion 中包含 eos_token_id 即视为正常结束
                has_eos = torch.any((completion_ids == eos_token_id) & loss_mask, dim=1)

            if env_rewards_tensor.dim() == 2:
                # 2D 逐 Token / 分步稠密序列奖励 [batch_size, seq_len]
                assert env_rewards_tensor.shape == completion_ids.shape, (
                    f"2D dense reward shape {env_rewards_tensor.shape} must match completion_ids shape {completion_ids.shape}"
                )

                if self.ppo_config.missing_eos_penalty is not None and eos_token_id is not None:
                    missing_eos_mask = (~has_eos) & valid_indices_mask
                    if missing_eos_mask.any():
                        m_batch = batch_range[missing_eos_mask]
                        m_last = last_token_indices[missing_eos_mask]
                        env_rewards_tensor[m_batch, m_last] -= self.ppo_config.missing_eos_penalty

                # 自动检查并折叠非 Action 位置（如 Feedback/Pad）的奖励至紧邻的前序 Action 最后一个 Token
                env_rewards_tensor = fold_rewards_to_preceding_action(
                    env_rewards_tensor,
                    loss_mask,
                    context_desc="PPO"
                )

                # 屏蔽非生成 / Padding 位置的噪声，精确注入到各 Token
                env_rewards_masked = torch.where(loss_mask, env_rewards_tensor, torch.zeros_like(env_rewards_tensor))
                traj_sums = env_rewards_masked.sum(dim=1)
                raw_reward_mean = (
                    torch.where(valid_indices_mask, traj_sums, torch.zeros_like(traj_sums)).sum()
                    / valid_indices_mask.float().sum().clamp(min=1.0)
                )

            elif env_rewards_tensor.dim() == 1:
                # 1D 轨迹级标量奖励 [batch_size]
                if self.ppo_config.missing_eos_penalty is not None and eos_token_id is not None:
                    missing_eos_mask = (~has_eos) & valid_indices_mask
                    if missing_eos_mask.any():
                        env_rewards_tensor[missing_eos_mask] -= self.ppo_config.missing_eos_penalty

                raw_reward_mean = (
                    torch.where(valid_indices_mask, env_rewards_tensor, torch.zeros_like(env_rewards_tensor)).sum()
                    / valid_indices_mask.float().sum().clamp(min=1.0)
                )
            else:
                raise ValueError(f"Unsupported reward dimension: {env_rewards_tensor.dim()}, expected 1 or 2.")

        return {
            'prompt_ids': padded_prompt_ids.detach(),
            'prompt_masks': prompt_masks.detach(),
            'completion_ids': completion_ids.detach(),
            'old_log_probs': old_log_probs.detach() if old_log_probs is not None else None,
            'values': value_output.detach() if value_output is not None else None,
            'rewards': rewards.detach(),
            'env_rewards_tensor': env_rewards_tensor.detach(),
            'env_rewards': raw_reward_mean.detach(),
            'ref_kl': ref_kl_mean.detach(),
            'dones': dones.detach(),
            'loss_mask': loss_mask.detach(),
            'completion_pad_mask': completion_pad_mask.detach(),
            'valid_indices_mask': valid_indices_mask.detach(),
            'last_token_indices': last_token_indices.detach(),
            'batch_range': batch_range.detach(),
        }

    def _normalize_rollout_rewards(self, rollout_data: dict) -> None:
        """
        在所有 Rank 确认评估成功后统一调用，执行奖励归一化更新并注入到 rollout_data['rewards'] 中。
        将包含 dist.all_reduce 的 RunningMeanStd.update 移出 _evaluate_rollout_data，
        彻底杜绝部分 Rank 异常导致的 NCCL 集合通信错位死锁。
        """
        env_rewards_tensor = rollout_data['env_rewards_tensor']
        loss_mask = rollout_data['loss_mask']
        rewards = rollout_data['rewards']

        # 安全 nan_to_num 保护
        env_rewards_tensor = torch.nan_to_num(env_rewards_tensor, nan=0.0)

        valid_indices_mask = rollout_data['valid_indices_mask']

        if env_rewards_tensor.dim() == 2:
            env_rewards_masked = env_rewards_tensor * loss_mask.float()
            if self.ppo_config.normalize_rewards:
                trajectory_returns = env_rewards_masked.sum(dim=-1)
                if self.reward_normalizer:
                    self.reward_normalizer.update(trajectory_returns[valid_indices_mask])
                    env_rewards_masked = self.reward_normalizer(env_rewards_masked,
                                                                shift_mean=False) * loss_mask.float()
                else:
                    # 跨卡分布式全局方差计算（仅统计非空有效补全样本）
                    var = _masked_var(trajectory_returns, valid_indices_mask.float(), distributed=True)
                    batch_std = torch.sqrt(var)
                    if not torch.isnan(batch_std) and batch_std > 1e-8:
                        env_rewards_masked = (env_rewards_masked / batch_std) * loss_mask.float()

            rewards += env_rewards_masked

        elif env_rewards_tensor.dim() == 1:
            batch_range = rollout_data['batch_range']
            last_token_indices = rollout_data['last_token_indices']

            if self.ppo_config.normalize_rewards:
                if self.reward_normalizer:
                    self.reward_normalizer.update(env_rewards_tensor[valid_indices_mask])
                    env_rewards_tensor = self.reward_normalizer(env_rewards_tensor, shift_mean=False)
                else:
                    var = _masked_var(env_rewards_tensor, valid_indices_mask.float(), distributed=True)
                    batch_std = torch.sqrt(var)
                    if not torch.isnan(batch_std) and batch_std > 1e-8:
                        env_rewards_tensor = env_rewards_tensor / batch_std

            if valid_indices_mask.any():
                valid_batch_indices = batch_range[valid_indices_mask]
                valid_last_token_indices = last_token_indices[valid_indices_mask]
                valid_env_rewards = env_rewards_tensor[valid_indices_mask]
                rewards[valid_batch_indices, valid_last_token_indices] += valid_env_rewards

    def _ppo_learning_phase(self, rollout_data: dict):
        prompt_ids: torch.Tensor = rollout_data['prompt_ids']
        completion_ids: torch.Tensor = rollout_data['completion_ids']
        old_log_probs: torch.Tensor = rollout_data['old_log_probs']
        old_values: torch.Tensor = rollout_data['values']
        rewards: torch.Tensor = rollout_data['rewards']
        dones: torch.Tensor = rollout_data['dones']

        loss_mask = rollout_data['loss_mask']
        completion_pad_mask = rollout_data['completion_pad_mask']

        batch_size = prompt_ids.shape[0]
        comp_len = completion_ids.shape[1]

        # 若 Rollout 阶段跳过了 Policy 前向 (old_log_probs is None)，在 multi-epoch (ppo_epochs > 1) 情况下，
        # 仅当单批样本数未超过单个梯度累积窗口 (保证 epoch 0 内部模型权重无中途更新漂移) 时，
        # 记录初始 log_probs 以供后续 epoch 准确作为 old_log_probs 复用
        samples_per_accum_window = self.ppo_config.ppo_batch_size * self.gradient_accumulation_steps
        if old_log_probs is None and self.ppo_config.ppo_epochs > 1 and batch_size <= samples_per_accum_window:
            cached_old_log_probs = torch.empty(
                (batch_size, comp_len),
                dtype=torch.float32,
                device=prompt_ids.device
            )
        else:
            cached_old_log_probs = None

        comp_values = old_values[:, -(comp_len + 1):]
        values_for_gae = comp_values[:, :-1]
        next_state_values = comp_values[:, 1:]
        assert values_for_gae.shape[1] == comp_len

        # 多轮模式下轨迹可能以环境反馈结尾，使用 completion_pad_mask 的最后一个有效位置提取截断后状态价值，
        # 与中间轮次观测完反馈后的 post-feedback V(s) 语义保持一致（单轮模式下等价于 last_token_indices）
        comp_indices = torch.where(
            completion_pad_mask,
            torch.arange(comp_len, device=prompt_ids.device).unsqueeze(0),
            torch.tensor(-1, device=prompt_ids.device),
        )
        last_comp_indices = comp_indices.max(dim=1).values.clamp(min=0)
        valid_indices_mask = rollout_data['valid_indices_mask']
        batch_range = rollout_data['batch_range']
        last_values = torch.zeros(batch_size, device=prompt_ids.device, dtype=old_values.dtype)

        if valid_indices_mask.any():
            last_values[valid_indices_mask] = next_state_values[
                batch_range[valid_indices_mask], last_comp_indices[valid_indices_mask]
            ]

        advantages, returns = self._compute_advantages_and_returns(
            rewards, values_for_gae, last_values, completion_pad_mask, dones, action_mask=loss_mask
        )

        advantages_whitened = masked_whiten(advantages, loss_mask, shift_mean=True)
        advantages_whitened = torch.masked_fill(advantages_whitened, ~loss_mask, 0.0)

        input_ids = torch.cat((prompt_ids, completion_ids), dim=1)
        prompt_masks = rollout_data.get('prompt_masks', None)
        if prompt_masks is None:
            pad_token_id = TrainerTools().tokenizer.pad if TrainerTools().tokenizer.pad is not None else (TrainerTools().tokenizer.end if TrainerTools().tokenizer.end is not None else 0)
            prompt_masks = build_left_pad_attention_mask(prompt_ids, pad_token_id).bool()
        attention_mask = torch.cat((prompt_masks, completion_pad_mask), dim=1)

        ppo_stats = {
            "loss": 0.0, "moe_aux_loss": 0.0, "actor_loss": 0.0,
            "value_loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "mean_nll": 0.0,
            "completion_len": 0.0, "value_mean": 0.0, "return_mean": 0.0, "value_error": 0.0
        }

        ppo_batch_size = self.ppo_config.ppo_batch_size
        total_micro_batches_processed = 0

        for ppo_epoch in range(self.ppo_config.ppo_epochs):
            indices = torch.randperm(batch_size, device=TrainerTools().parallel.device)
            micro_batch_idx = 0

            for i in range(0, batch_size, ppo_batch_size):
                mini_batch_indices = indices[i: i + ppo_batch_size]

                mb_input_ids = input_ids[mini_batch_indices]
                mb_attention_mask = attention_mask[mini_batch_indices]
                mb_completion_ids = completion_ids[mini_batch_indices]
                mb_loss_mask = loss_mask[mini_batch_indices]
                mb_old_log_probs = old_log_probs[mini_batch_indices] if old_log_probs is not None else None
                mb_values = values_for_gae[mini_batch_indices]
                mb_returns = returns[mini_batch_indices]
                mb_advantages = advantages_whitened[mini_batch_indices]
                mb_position_ids = calc_position_ids(mb_attention_mask)
                temperature = self.ppo_config.generate_config.temperature or 1.0

                with autocast(TrainerTools().parallel.device_type):
                    mb_comp_len = mb_completion_ids.size(1)
                    use_fused = (self.chunked_log_probs_size is not None)
                    policy_output, value_output = self.train_model(
                        mb_input_ids,
                        attention_mask=mb_attention_mask,
                        position_ids=mb_position_ids,
                        completion_ids=mb_completion_ids if use_fused else None,
                        completion_mask=mb_loss_mask if use_fused else None,
                        temperature=temperature,
                        fused_log_probs=use_fused,
                        forward_type='both',
                        return_logits=not use_fused
                    )

                    if isinstance(policy_output, dict) and 'log_probs' in policy_output:
                        current_log_probs = policy_output['log_probs']
                    elif mb_comp_len == 0:
                        current_log_probs = policy_output['logits'].new_empty((mb_input_ids.size(0), 0), dtype=torch.float32)
                    else:
                        logits_completion = policy_output['logits'][:, :-1, :][:, -mb_comp_len:, :].float()
                        if temperature != 1.0:
                            logits_completion = logits_completion / temperature
                        current_log_probs = log_softmax(logits_completion, mb_completion_ids)

                    # 核心复用：若 mb_old_log_probs 为 None（即首轮迭代且跳过了 Rollout Policy 前向），
                    # 直接就地 detach 复用本次带梯度的前向 log_probs
                    if mb_old_log_probs is None:
                        mb_old_log_probs = current_log_probs.detach()
                        if cached_old_log_probs is not None:
                            cached_old_log_probs[mini_batch_indices] = current_log_probs.detach().float()

                    current_values = value_output[0][:, -(mb_comp_len + 1): -1]
                    value_aux_loss = value_output[1]

                    loss, actor_loss, value_loss, approx_kl, clip_frac, mean_nll = self.criterion(
                        log_probs=current_log_probs,
                        old_log_probs=mb_old_log_probs,
                        values=current_values,
                        old_values=mb_values,
                        returns=mb_returns,
                        advantages=mb_advantages,
                        mask=mb_loss_mask,
                        value_mask=mb_loss_mask
                    )

                    with torch.no_grad():
                        mask_bool = mb_loss_mask.bool()
                        mask_denom = mask_bool.float().sum().clamp(min=1.0)
                        safe_v = torch.where(mask_bool, current_values.detach().float(), torch.zeros_like(current_values, dtype=torch.float32))
                        safe_r = torch.where(mask_bool, mb_returns.float(), torch.zeros_like(mb_returns, dtype=torch.float32))
                        value_mean = safe_v.sum() / mask_denom
                        return_mean = safe_r.sum() / mask_denom
                        value_error = value_mean - return_mean
                        completion_len = mb_loss_mask.sum(dim=-1).float().mean()

                    if isinstance(policy_output, dict) and policy_output.get('aux_loss') is not None:
                        aux_loss = policy_output['aux_loss'].to(loss.dtype)
                    else:
                        aux_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)

                    if value_aux_loss is not None:
                        aux_loss = aux_loss + value_aux_loss.to(loss.dtype)

                ppo_loss_unscaled = loss + aux_loss

                # 每个 ppo_epoch 的最后一个 micro-batch 强制作为边界提交累积梯度，防止跨 epoch 泄漏
                is_last_mini_batch = (i + ppo_batch_size >= batch_size)
                total_mbs = math.ceil(batch_size / ppo_batch_size)
                mb_idx_0 = i // ppo_batch_size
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
                        self._backward_loss(ppo_loss_unscaled * scale_factor, actual_accum_steps)
                    else:
                        self._backward_loss(ppo_loss_unscaled, self.gradient_accumulation_steps)
                else:
                    micro_batch_idx += 1
                    need_update_step = (
                            micro_batch_idx % self.gradient_accumulation_steps == 0
                            or is_last_mini_batch
                    )
                    self._backward_loss(ppo_loss_unscaled, actual_accum_steps)

                ppo_stats["loss"] += ppo_loss_unscaled.detach().item()
                ppo_stats["moe_aux_loss"] += aux_loss.detach().item()
                ppo_stats["actor_loss"] += actor_loss.detach().item()
                ppo_stats["value_loss"] += value_loss.detach().item()
                ppo_stats["approx_kl"] += approx_kl.detach().item()
                ppo_stats["clip_frac"] += clip_frac.detach().item()
                ppo_stats["mean_nll"] += mean_nll.detach().item()
                ppo_stats["completion_len"] += completion_len.detach().item()
                ppo_stats["value_mean"] += value_mean.detach().item()
                ppo_stats["return_mean"] += return_mean.detach().item()
                ppo_stats["value_error"] += value_error.detach().item()
                total_micro_batches_processed += 1

                if need_update_step:
                    self._update_step(is_last_step=is_last_mini_batch)

            if cached_old_log_probs is not None and old_log_probs is None:
                old_log_probs = cached_old_log_probs

        if total_micro_batches_processed > 0:
            for key in ppo_stats:
                ppo_stats[key] /= total_micro_batches_processed

        return ppo_stats

    def _learning_phase(self, rollout_data: dict) -> dict:
        return self._ppo_learning_phase(rollout_data)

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
            train_stats['actor_loss'],
            train_stats['value_loss'],
            train_stats['approx_kl'],
            rollout_data['ref_kl'].item(),
            train_stats['clip_frac'],
            train_stats['mean_nll'],
            train_stats['value_mean'],
            train_stats['return_mean'],
            train_stats['value_error'],
            rollout_data['env_rewards'].item(),
            train_stats['completion_len'],
        ], device=TrainerTools().parallel.device)

        if TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
            stats_tensor.div_(TrainerTools().parallel.world_size)

        self._log(
            keys={
                'epoch': epoch,
                'file': f'{file_idx + 1}/{file_count}',
                'batch': f'{batch + 1}/{batch_count_per_file}'
            },
            values={
                'loss/total': stats_tensor[0].item(),
                'loss/moe_aux': stats_tensor[1].item(),
                'loss/actor': stats_tensor[2].item(),
                'loss/value': stats_tensor[3].item(),
                'rl/approx_kl': stats_tensor[4].item(),
                'rl/ref_kl': stats_tensor[5].item(),
                'rl/clip_frac': stats_tensor[6].item(),
                'rl/mean_nll': stats_tensor[7].item(),
                'value/mean': stats_tensor[8].item(),
                'value/return': stats_tensor[9].item(),
                'value/error': stats_tensor[10].item(),
                'env/reward_total': stats_tensor[11].item(),
                'env/completion_len': stats_tensor[12].item(),
            }
        )

    def _should_stop_training(self) -> bool:
        return False

    def train(self, destroy_parallel: bool = True):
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

                    try:
                        sample_data = self._sample_rollout_completions(batch_data)
                        rollout_data = self._evaluate_rollout_data(sample_data)
                        del sample_data
                        self._normalize_rollout_rewards(rollout_data)
                    except Exception as e:
                        self._on_exception(e, epoch, batch)

                    try:
                        steps_before = self.lr_scheduler.cur_steps
                        ppo_stats = self._learning_phase(rollout_data)
                        actual_updates = max(0, self.lr_scheduler.cur_steps - steps_before)
                        global_steps_since_last_save += actual_updates
                        global_steps_since_last_eval += actual_updates

                        self._log_train_stats(
                            train_stats=ppo_stats,
                            rollout_data=rollout_data,
                            epoch=epoch,
                            file_idx=file_idx,
                            file_count=file_count,
                            batch=batch,
                            batch_count_per_file=batch_count_per_file
                        )

                        saved_this_batch = False
                        if 0 < self.train_config.save_interval <= global_steps_since_last_save:
                            is_epoch_last_batch = (next_batch_idx >= batch_count_per_file) and (file_idx + 1 >= file_count)
                            if not is_epoch_last_batch:
                                save_checkpoint(
                                    model=self.train_model,
                                    optimizer=self.optimizer,
                                    extra_module=self.reward_normalizer,
                                    scaler=self.scaler
                                )
                                save_steps(
                                    epoch=current_epoch,
                                    file_idx=current_file_idx,
                                    batch_idx=current_batch_idx,
                                    lr_scheduler=self.lr_scheduler,
                                    dataloader_rng_state=None if next_batch_idx >= batch_count_per_file else dataloader_rng_state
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
                    del ppo_stats
                except UnboundLocalError: ...

                if hasattr(TrainerTools().parallel, '_sampler'):
                    TrainerTools().parallel._sampler = None

                gc.collect()
                empty_cache()

            if stop_training:
                break

            # end epoch
            # reset resume state
            self.resume_file_idx = 0
            self.resume_batch_idx = 0

            save_checkpoint(
                model=self.train_model,
                optimizer=self.optimizer,
                extra_module=self.reward_normalizer,
                scaler=self.scaler
            )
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

        if stop_training and need_save_on_stop:
            save_checkpoint(
                model=self.train_model,
                optimizer=self.optimizer,
                extra_module=self.reward_normalizer,
                scaler=self.scaler
            )
            save_steps(
                epoch=current_epoch,
                file_idx=current_file_idx,
                batch_idx=current_batch_idx,
                lr_scheduler=self.lr_scheduler,
                dataloader_rng_state=stop_dataloader_rng_state
            )

        if destroy_parallel:
            TrainerTools().parallel.destroy()