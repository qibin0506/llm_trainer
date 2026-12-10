from typing import Tuple, List, Optional, Dict, Any
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
from llm_model import LlmModel

from .base_rl_trainer import BaseRLTrainer
from .loss import PPOLoss
from .tools import TrainerTools
from .log import Logger
from .train_configs import TrainConfig, RewardFun, GenerationService
from .utils import (
    autocast,
    masked_whiten,
    calc_position_ids,
    RunningMeanStd,
    _build_deepspeed_kwargs,
    _build_data_loader_config,
    fold_rewards_to_preceding_action,
    _masked_var,
    build_left_pad_attention_mask,
)
from .checkpoint import load_checkpoint
from .scheduler import LRScheduler, WarmupCosineAnnealingLRScheduler, CompositeLRScheduler, NoneLRScheduler
from .partition_utils import zero3_trace_guard
from .muon import MuonWithAdamW, _get_ds_muon


class ValueHead(nn.Linear):
    def reset_parameters(self):
        # ZeRO-3 safe: runs inside nn.Linear.__init__ before deepspeed.zero.Init post-hook partitions parameters
        nn.init.normal_(self.weight, mean=0.0, std=0.01)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ValueModel(nn.Module):
    def __init__(self, base_model: LlmModel, freeze_backbone: bool = False):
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
        base_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in (
                'return_logits', 'logits_to_keep', 'fused_lm_head', 'fused_loss',
                'fused_log_probs', 'completion_ids', 'completion_mask', 'temperature'
            )
        }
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


class PPOTrainer(BaseRLTrainer):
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

        super().__init__(
            train_config=train_config,
            reward_func=reward_func,
            eval_prompts=eval_prompts,
            generation_service=generation_service,
            gradient_accumulation_steps=self.ppo_config.gradient_accumulation_steps,
            chunked_log_probs_size=self.ppo_config.chunked_log_probs_size,
            rollout_eval_batch_size=self.ppo_config.rollout_eval_batch_size,
            generate_config=self.ppo_config.generate_config,
        )

    def _get_rollout_task_type(self) -> str:
        return 'ppo'

    def _get_rollout_generation_model(self, unwrapped_model):
        return unwrapped_model.policy_model

    def _get_checkpoint_extra_module(self) -> Optional[nn.Module]:
        return self.reward_normalizer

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
                return WarmupCosineAnnealingLRScheduler(
                    optimizer=optimizer,
                    warmup_iters=config.warmup_iters,
                    initial_lr=real_initial_lr,
                    min_lr=config.min_lr,
                    max_lr=config.max_lr,
                    cosine_annealing_period=config.cosine_annealing_period,
                    cosine_annealing_period_mul=config.cosine_annealing_period_mul,
                    param_group_indices=group_indices,
                    need_log=TrainerTools().parallel.is_main_process and need_log,
                    log_initial=False
                )
            else:
                return NoneLRScheduler(real_initial_lr)

        schedulers.append(create_scheduler(policy_config, policy_indices, True))
        schedulers.append(create_scheduler(value_config, value_indices, False))

        return CompositeLRScheduler(schedulers)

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

    def _init_loss(self):
        return PPOLoss(
            clip_eps=self.ppo_config.clip_eps,
            vf_coef=self.ppo_config.vf_coef,
            huber_delta=self.ppo_config.huber_delta,
            value_clip_eps=self.ppo_config.value_clip_eps,
            value_loss_type=self.ppo_config.value_loss_type,
        )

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
        temperature = self.ppo_config.generate_config.temperature or 1.0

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
                    log_probs = self._extract_completion_log_probs(
                        policy_output, comp_ids, temperature, inp_ids.size(0)
                    )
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
        log_probs, _ = self._compute_single_model_log_probs(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            batch_size=batch_size,
        )
        return log_probs

    def _evaluate_rollout_model(
            self,
            full_ids: torch.Tensor,
            full_attention_mask: torch.Tensor,
            completion_ids: torch.Tensor,
            loss_mask: torch.Tensor,
            can_skip_policy: bool
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        eval_batch_size = self.rollout_eval_batch_size
        old_log_probs, value_output = self._compute_log_probs_and_values(
            self.train_model,
            full_ids,
            full_attention_mask,
            completion_ids,
            completion_mask=loss_mask,
            batch_size=eval_batch_size,
            forward_type='value' if can_skip_policy else 'both'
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
        eos_token_id = TrainerTools().tokenizer.end
        pad_token_id = self._get_pad_token_id()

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
        comp_lens = sample_data.get('comp_lens', None)

        loss_mask, completion_pad_mask = self._build_rollout_masks(
            completion_ids=completion_ids,
            external_gen_mask=external_gen_mask,
            comp_lens=comp_lens,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        prompt_masks = sample_data.get('prompt_masks', None)
        if prompt_masks is None:
            prompt_masks = build_left_pad_attention_mask(padded_prompt_ids, pad_token_id).bool()
        full_attention_mask = torch.cat([prompt_masks, completion_pad_mask], dim=1)

        total_samples = full_ids.size(0)
        samples_per_accum_window = self.ppo_config.ppo_batch_size * self.gradient_accumulation_steps
        can_skip_policy = self._sync_can_skip_rollout_forward(
            (self.ppo_config.kl_beta == 0.0 or self.ref_model is None)
            and (total_samples <= samples_per_accum_window),
            device,
        )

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

            if dones_list is None and dones is not None:
                dones_list = dones.cpu().tolist()

            extra_reward_kwargs = self._build_extra_reward_kwargs(
                dones_list=dones_list,
                padded_gen_masks=padded_gen_masks,
                external_gen_mask=external_gen_mask,
                feedbacks_list=feedbacks_list,
            )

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

            last_token_indices, valid_indices_mask, batch_range, has_eos = self._compute_last_token_and_eos(
                completion_ids=completion_ids,
                loss_mask=loss_mask,
                external_gen_mask=external_gen_mask,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )

            if env_rewards_tensor.dim() == 2:
                # 2D 逐 Token / 分步稠密序列奖励 [batch_size, seq_len]
                assert env_rewards_tensor.shape == completion_ids.shape, (
                    f"2D dense reward shape {env_rewards_tensor.shape} must match completion_ids shape {completion_ids.shape}"
                )

                self._apply_missing_eos_penalty(
                    rewards_tensor=env_rewards_tensor,
                    has_eos=has_eos,
                    valid_indices_mask=valid_indices_mask,
                    batch_range=batch_range,
                    last_token_indices=last_token_indices,
                    penalty=self.ppo_config.missing_eos_penalty,
                    eos_token_id=eos_token_id,
                )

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
                self._apply_missing_eos_penalty(
                    rewards_tensor=env_rewards_tensor,
                    has_eos=has_eos,
                    valid_indices_mask=valid_indices_mask,
                    batch_range=batch_range,
                    last_token_indices=last_token_indices,
                    penalty=self.ppo_config.missing_eos_penalty,
                    eos_token_id=eos_token_id,
                )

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

    def _postprocess_rollout_data(self, rollout_data: dict) -> None:
        self._normalize_rollout_rewards(rollout_data)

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
                    env_rewards_masked = self.reward_normalizer(
                        env_rewards_masked, shift_mean=False
                    ) * loss_mask.float()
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

        cached_old_log_probs = self._init_cached_old_log_probs(
            old_log_probs=old_log_probs,
            total_samples=batch_size,
            comp_len=comp_len,
            rl_epochs=self.ppo_config.ppo_epochs,
            micro_batch_size=self.ppo_config.ppo_batch_size,
            device=prompt_ids.device,
        )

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
            prompt_masks = build_left_pad_attention_mask(prompt_ids, self._get_pad_token_id()).bool()
        attention_mask = torch.cat((prompt_masks, completion_pad_mask), dim=1)

        ppo_stats = {
            "loss": 0.0, "moe_aux_loss": 0.0, "actor_loss": 0.0,
            "value_loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "mean_nll": 0.0,
            "completion_len": 0.0, "value_mean": 0.0, "return_mean": 0.0, "value_error": 0.0
        }

        ppo_batch_size = self.ppo_config.ppo_batch_size
        total_micro_batches_processed = 0

        for _ in range(self.ppo_config.ppo_epochs):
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

                    current_log_probs = self._extract_completion_log_probs(
                        policy_output, mb_completion_ids, temperature, mb_input_ids.size(0)
                    )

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
                micro_batch_idx, need_update_step, is_last_mini_batch = self._step_micro_batch(
                    loss_unscaled=ppo_loss_unscaled,
                    mini_batch_start=i,
                    total_samples=batch_size,
                    micro_batch_size=ppo_batch_size,
                    micro_batch_idx=micro_batch_idx,
                )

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