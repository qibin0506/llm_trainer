from typing import Optional, Union, List, Tuple, Protocol, Dict, Any
from dataclasses import dataclass, field

import torch
from llm_model import ModelConfig

from .tools import FileDataset


@dataclass(kw_only=True)
class DsFlopsProfilerConfig:
    """
    DeepSpeed Flops Profiler 配置，用于分析模型前向/反向传播的算子耗时与真实 TFLOPS。

    Args:
        enabled (`bool`): 是否开启性能分析器。
        profile_step (`int`): 在指定的 global step 开启性能剖析（通常跳过前几步以绕过 warmup 和图图构建）。
        module_depth (`int`): 打印模型结构的深度层级，-1 表示没有限制，打印所有细节。
        top_modules (`int`): 在报告中展示耗时最长或计算量排名前 N 的子模块。
        detailed (`bool`): 是否打印包含各个算子及内存带宽详细信息的深度报告。
        output_file (`Optional[str]`): 报告写入的文件路径。若为 None，则直接打印到标准输出终端。
    """
    enabled: bool = False
    profile_step: int = 1
    module_depth: int = -1
    top_modules: int = 1
    detailed: bool = True
    output_file: Optional[str] = None


@dataclass(kw_only=True)
class DsOffloadConfig:
    """
    DeepSpeed 参数/优化器状态卸载 (Offload) 配置，支持 CPU 和 NVMe (ZeRO-Infinity) 卸载。

    Args:
        device (`str`): 卸载的目标设备，可选 'cpu' (系统内存) 或 'nvme' (高速固态硬盘)。
        pin_memory (`bool`): 是否使用锁页内存（Pinned Memory），这能显著加速 CPU 到 GPU 的数据传输。
        nvme_path (`Optional[str]`): 当 device='nvme' 时，指定用于存放缓存张量的 NVMe 挂载目录。
        buffer_count (`Optional[int]`): NVMe 异步 I/O 的缓冲区数量。
        buffer_size (`Optional[int]`): 单个 NVMe I/O 缓冲区的大小（字节）。
        max_in_cpu (`Optional[int]`): 限制在系统内存 (CPU RAM) 中保留的最大数据量（字节），防止 CPU OOM。
    """
    device: str = 'cpu'
    pin_memory: bool = True
    nvme_path: Optional[str] = None
    buffer_count: Optional[int] = 5
    buffer_size: Optional[int] = int(1e8)
    max_in_cpu: Optional[int] = int(1e9)


@dataclass(kw_only=True)
class DsActivationCheckpointingConfig:
    """
    DeepSpeed 激活检查点 (Activation Checkpointing/Gradient Checkpointing) 配置。

    Args:
        partition_activations (`bool`): 是否跨多张 GPU 切分（Partition）激活状态以节省极大的显存。
        cpu_checkpointing (`bool`): 是否将激活检查点进一步卸载到 CPU 内存中。
        contiguous_memory_optimization (`bool`): 是否启用连续内存优化，减少显存碎片化。
        number_checkpoints (`Optional[int]`): 检查点数量，用于在内存节省和重计算开销间寻找平衡。
        synchronize_checkpoint_boundary (`bool`): 是否在每个检查点边界强制进行 GPU 同步。
        profile (`bool`): 是否开启激活检查点的性能分析日志。
    """
    partition_activations: bool = True
    cpu_checkpointing: bool = False
    contiguous_memory_optimization: bool = True
    number_checkpoints: Optional[int] = None
    synchronize_checkpoint_boundary: bool = False
    profile: bool = False


@dataclass(kw_only=True)
class DsZeROConfig:
    """
    DeepSpeed ZeRO 基础配置基类。

    Args:
        stage (`int`): ZeRO 优化阶段，0 (无), 1 (优化器状态分区), 2 (梯度分区), 3 (参数分区)。
        allgather_partitions (`Optional[bool]`): 在每个 forward 结束时是否自动 Gather 收集分布式的参数。
        allgather_bucket_size (`Optional[int]`): All-Gather 通信的桶大小（字节），控制网络通信包的大小。
        overlap_comm (`Optional[bool]`): 是否重叠通信与计算过程，利用计算时间隐藏网络延迟。
        reduce_scatter (`Optional[bool]`): 是否在 backward 阶段使用 Reduce-Scatter 操作聚合梯度。
        reduce_bucket_size (`Optional[Union[str, int]]`): Reduce-Scatter 通信的桶大小（字节）。
        contiguous_gradients (`Optional[bool]`): 是否在连续的显存块中分配梯度，从而极大提升通信效率。
        ignore_unused_parameters (`Optional[bool]`): 是否忽略 forward 中未产生梯度的参数。RLHF 算法中存在某些旁路或特定步骤无梯度的情况，需设为 True 防止崩溃。
        communication_data_type (`Optional[str]`): 指定底层通信时使用的数据类型 (如 "fp16" 或 "bf16")，降低通信带宽高要求。
    """
    stage: int
    allgather_partitions: Optional[bool] = True
    allgather_bucket_size: Optional[int] = int(5e8)
    overlap_comm: Optional[bool] = True
    reduce_scatter: Optional[bool] = True
    reduce_bucket_size: Optional[Union[str, int]] = int(5e8)
    contiguous_gradients: Optional[bool] = True
    ignore_unused_parameters: Optional[bool] = True
    communication_data_type: Optional[str] = None  # "fp16" or "bf16"


@dataclass(kw_only=True)
class DsZero0Config(DsZeROConfig):
    """ZeRO Stage 0 配置 (等同于不进行 ZeRO 优化)。"""
    stage: int = field(default=0, init=False)


@dataclass(kw_only=True)
class DsZero1Config(DsZeROConfig):
    """ZeRO Stage 1 配置 (仅切割优化器状态)。"""
    stage: int = field(default=1, init=False)


@dataclass(kw_only=True)
class DsZero2Config(DsZeROConfig):
    """
    ZeRO Stage 2 配置 (切割优化器状态和梯度)。

    Args:
        offload_optimizer (`Optional[DsOffloadConfig]`): 优化器状态卸载配置。
        offload_param (`Optional[DsOffloadConfig]`): 注意：ZeRO-2 理论上只卸载优化器和梯度，参数卸载(offload_param)部分特性受限。
    """
    stage: int = field(default=2, init=False)
    offload_optimizer: Optional[DsOffloadConfig] = None
    offload_param: Optional[DsOffloadConfig] = None


@dataclass(kw_only=True)
class DsZero3Config(DsZeROConfig):
    """
    ZeRO Stage 3 (ZeRO-Infinity & ZeRO++) 配置 (切割优化器、梯度和参数)。

    Args:
        sub_group_size (`Optional[int]`): 参数切分时的子通信组大小。
        stage3_prefetch_bucket_size (`Optional[Union[str, int]]`): ZeRO-3 预取参数的缓冲区大小。
        stage3_param_persistence_threshold (`Optional[Union[str, int]]`): 控制多大的参数矩阵会常驻显存不被切分释放。
        stage3_max_live_parameters (`Optional[int]`): 允许常驻在显存中的最大参数量。
        stage3_max_reuse_distance (`Optional[int]`): 决定参数是否保留用于下次重用的评估距离指标。
        stage3_gather_16bit_weights_on_model_save (`Optional[bool]`): 在保存 Checkpoint 时是否自动 Gather 半精度权重。
        memory_efficient_linear (`Optional[bool]`): 在 Linear 算子中开启更精细的显存优化。
        offload_optimizer (`Optional[DsOffloadConfig]`): 优化器卸载配置。
        offload_param (`Optional[DsOffloadConfig]`): 模型参数卸载配置。
        zero_quantized_weights (`Optional[bool]`): ZeRO++ QWZ 特性，开启 INT8 权重 All-Gather 传输，减少一半通信量。
        zero_hpz_partition_size (`Optional[int]`): ZeRO++ HPZ 特性，层级切分策略。多机训练时建议设为单台机器的 GPU 数（如 8），消除机器间参数拉取的网络瓶颈。
        zero_quantized_gradients (`Optional[bool]`): ZeRO++ QGZ 特性，开启 INT4/INT8 的梯度 Reduce-Scatter，大幅压缩梯度通信量。
        save_muon_momentum_buffer_in_memory (`Optional[bool]`): ZeRO-3 下使用 Muon 时，将动量缓冲区常驻内存（配合 NVMe offload 极大提升性能）
    """
    stage: int = field(default=3, init=False)
    sub_group_size: Optional[int] = int(1e9)
    stage3_prefetch_bucket_size: Optional[Union[str, int]] = int(5e8)
    stage3_param_persistence_threshold: Optional[Union[str, int]] = int(1e5)
    stage3_max_live_parameters: Optional[int] = int(1e9)
    stage3_max_reuse_distance: Optional[int] = int(1e9)
    stage3_gather_16bit_weights_on_model_save: Optional[bool] = True
    memory_efficient_linear: Optional[bool] = True
    offload_optimizer: Optional[DsOffloadConfig] = None
    offload_param: Optional[DsOffloadConfig] = None
    zero_quantized_weights: Optional[bool] = False
    zero_hpz_partition_size: Optional[int] = 1
    zero_quantized_gradients: Optional[bool] = False
    save_muon_momentum_buffer_in_memory: Optional[bool] = None


@dataclass(kw_only=True)
class DsFp16Config:
    """
    DeepSpeed FP16 混合精度配置。

    Args:
        enabled (`Union[str, bool]`): 是否开启 FP16。
        loss_scale (`int`): 静态 loss scale 的值，若为 0 则使用动态缩放。
        loss_scale_window (`int`): 连续不发生 NaN/Inf 的 step 数量，达到后放大 scale。
        initial_scale_power (`int`): 动态 loss scale 初始化时的 2 的幂次方大小 (2^16)。
        hysteresis (`int`): 发生 NaN 后推迟放大 scale 的容忍周期。
        min_loss_scale (`int`): loss scale 可以下降到的最小下限。
        fp16_opt_level (`Optional[str]`): 已废弃占位字段（DeepSpeed JSON 配置构建时会忽略该项）。
    """
    enabled: Union[str, bool] = 'auto'
    loss_scale: int = 0
    loss_scale_window: int = 1000
    initial_scale_power: int = 16
    hysteresis: int = 2
    min_loss_scale: int = 1
    fp16_opt_level: Optional[str] = None


@dataclass(kw_only=True)
class DsBf16Config:
    """
    DeepSpeed BF16 混合精度配置。BF16 的动态范围更大，通常无需 loss scale。

    Args:
        enabled (`bool`): 是否开启 BF16。
    """
    enabled: bool = True


@dataclass(kw_only=True)
class DsConfig:
    """
    DeepSpeed 引擎顶层封装配置。

    Args:
        zero_config (`Optional[DsZeROConfig]`): ZeRO 优化器核心配置 (阶段0/1/2/3)。
        fp16_config (`Optional[DsFp16Config]`): FP16 混合精度设置。
        bf16_config (`Optional[DsBf16Config]`): BF16 混合精度设置。
        activation_checkpointing (`Optional[DsActivationCheckpointingConfig]`): 激活重计算设置。
        wall_clock_breakdown (`bool`): 是否打印耗时拆解（Forward/Backward/Comm 等时间的占比分析）。
        flops_profiler (`Optional[DsFlopsProfilerConfig]`): DeepSpeed 算子性能与 TFLOPS 分析器配置。
        zero_allow_untested_optimizer (`Optional[bool]`): 允许未在 DeepSpeed 官方白名单中测试的自定义优化器（ZeRO-1/2/3 通用）
    """
    zero_config: Optional[DsZeROConfig] = field(default_factory=DsZero3Config)
    fp16_config: Optional[DsFp16Config] = field(default_factory=DsFp16Config)
    bf16_config: Optional[DsBf16Config] = field(default_factory=DsBf16Config)
    activation_checkpointing: Optional[DsActivationCheckpointingConfig] = None
    wall_clock_breakdown: bool = False
    flops_profiler: Optional[DsFlopsProfilerConfig] = None
    zero_allow_untested_optimizer: Optional[bool] = None


@dataclass(kw_only=True)
class DataLoaderConfig:
    """
    DataLoader 加载器配置。

    Args:
        pin_memory (`bool`): 是否使用锁页内存加速向 GPU 转移批次数据。
        num_workers (`int`): 数据加载使用的子进程数。
        shuffle (`bool`): 是否在每个 epoch 开始时随机打乱数据。
    """
    pin_memory: bool = False
    num_workers: int = 0
    shuffle: bool = False


@dataclass(kw_only=True)
class OptimConfig:
    """
    优化器及学习率调度器 (LR Scheduler) 核心配置。

    Args:
        optim_type (`str`): 优化器类型，支持 'adam', 'lion', 'muon'。
        auto_optimize_optimizer (`bool`): 如果允许，是否由 DeepSpeed 自行替换并接管 CPU/Fused 优化器实现。
        enable_lr_scheduler (`bool`): 是否启用学习率调度器。
        initial_lr (`float`): 初始学习率 (或经过 warmup 后达到的最大学习率)。
        weight_decay (`Optional[float]`): 权重衰减系数 (L2 正则化)。
        betas (`Optional[Tuple[float, float]]`): Adam/Lion 的 beta 参数。
        warmup_iters (`Optional[int]`): 学习率线性预热的步数。
        max_lr (`Optional[float]`): 调度器允许的最大学习率。
        min_lr (`Optional[float]`): 余弦退火到达周期末尾时的最小学习率。
        cosine_annealing_period (`Optional[int]`): 余弦退火的一个完整周期的步数。
        cosine_annealing_period_mul (`int`): 周期的乘积系数，控制后续周期是否成倍变长。
        muon_lr (`Optional[float]`): Muon 专用初始学习率 (建议 0.01 ~ 0.05，默认 0.02)。
        muon_momentum (`float`): Muon 动量因子 (默认 0.95)。
        muon_weight_decay (`Optional[float]`): Muon 权重衰减 (若为 None 则复用通用 weight_decay)。
        muon_ns_steps (`int`): Newton-Schulz 迭代步数 (默认 5)。
        muon_adjust_lr_fn (`Optional[str]`)： 取值original或match_rms_adamw
    """
    optim_type: str = 'adam'
    auto_optimize_optimizer: bool = True
    enable_lr_scheduler: bool = False
    initial_lr: float = 1e-4
    weight_decay: Optional[float] = None
    betas: Optional[Tuple[float, float]] = None
    warmup_iters: Optional[int] = None
    max_lr: Optional[float] = None
    min_lr: Optional[float] = None
    cosine_annealing_period: Optional[int] = None
    cosine_annealing_period_mul: int = 0

    muon_lr: Optional[float] = 0.02
    muon_momentum: float = 0.95
    muon_weight_decay: Optional[float] = None
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: Optional[str] = None


@dataclass(kw_only=True)
class GenerateConfig:
    """
    模型自回归生成 (Eval / Generation / Rollout) 阶段的解码配置。
    Args:
        max_new_tokens (`int`): 自回归生成阶段允许生成的最大新 Token 数量（不包含 Prompt）。
        chunked_generate_size (`Optional[int]`): 自回归生成阶段 (batch_generate) 的 Batch 分块大小，防止并发 KV Cache 过大导致显存 OOM。
        temperature (`float`): 采样温度，控制生成随机性。值越高结果越随机。
        top_p (`float`): Nucleus 采样阈值，保留累计概率大于 top_p 的最小词集。
        top_k (`Optional[int]`): 限制每步仅从概率最高的前 K 个词中进行采样。
        repetition_penalty (`Optional[float]`): 重复惩罚因子 (大于 1.0 开启)，防止模型反复生成相同 Token。
        exclude_penalty_tokens (`Optional[List[int]]`): 在重复惩罚中需要被豁免的 Token IDs (如标点符号、换行)。
        suppress_tokens (`Optional[List[int]]`): 强行抑制不被生成的 Token IDs，将其 Logits 置为 -inf。
        auto_prefix_cache (`bool`): 是否开启自动公共前缀 KV Cache 复用（当 Batch 内样本具有相同 Prompt 前缀且无左填充时大幅加速生成）。
    """
    max_new_tokens: int = 512
    chunked_generate_size: Optional[int] = None
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = 1.0
    exclude_penalty_tokens: Optional[List[int]] = None
    suppress_tokens: Optional[List[int]] = None
    auto_prefix_cache: bool = True


@dataclass(kw_only=True)
class PretrainConfig:
    """
    无监督预训练 (Pre-Training) 参数配置项。

    Args:
        dataset_block_size (`Optional[int]`): 序列截断长度。如果不传将取 Model 的 max_position_embeddings。
        gradient_accumulation_steps (`int`): 梯度累积步数，模拟更大的 Batch Size 以适应小显存。
        chunked_cross_entropy_size (Optional[int]): 分块交叉熵大小，默认为None不分块计算
    """
    dataset_block_size: Optional[int] = None
    gradient_accumulation_steps: int = 1
    chunked_cross_entropy_size: Optional[int] = None


@dataclass(kw_only=True)
class SFTConfig:
    """
    监督微调 (Supervised Fine-Tuning) 参数配置项。

    Args:
        dataset_block_size (`Optional[int]`): 序列截断长度。如果不传将取 Model 的 max_position_embeddings。
        mask_prompt (`bool`): 是否使用 ignore_index (-100) Mask 掉输入中的 Prompt 部分，使模型只对回答计算 Loss。
        gradient_accumulation_steps (`int`): 梯度累积步数。
        chunked_cross_entropy_size (Optional[int]): 分块交叉熵大小，默认为None不分块计算
    """
    dataset_block_size: Optional[int] = None
    mask_prompt: bool = True
    gradient_accumulation_steps: int = 1
    chunked_cross_entropy_size: Optional[int] = None


@dataclass(kw_only=True)
class DPOConfig:
    """
    直接偏好优化 (Direct Preference Optimization) 训练配置。

    Args:
        dataset_block_size (`Optional[int]`): 序列截断长度。如果不传将取 Model 的 max_position_embeddings。
        ref_model_weights_path (Optional[str]): 参考模型 (Reference Model) 的初始化权重路径。
        mask_prompt (`bool`): 是否在 Chosen 和 Rejected 数据中屏蔽掉 Prompt 部分的损失。
        gradient_accumulation_steps (`int`): 梯度累积步数。
        loss_type (`str`): 偏好对齐算法，支持 'dpo', 'ipo', 'orpo', 'simpo'。
        loss_beta (`float`): DPO 的 KL 散度约束强度参数 (通常为 0.1)。值越大，模型越紧贴参考模型。
        loss_label_smoothing (`float`): DPO Loss 的标签平滑系数 (c-DPO 变体)。
        loss_ipo (`bool`): 是否采用 IPO (Identity Preference Optimization) 的 Loss 形式。
        nll_loss_coef (`Optional[float]`): 加入辅助的负对数似然 (NLL) 损失权重，缓解 DPO 生成质量退化。ORPO 必须设置此项 (通常为 1.0)
        simpo_gamma (`float`): SimPO 算法独有的 Target Reward Margin 参数 (建议 0.5~2.0)。
    """
    dataset_block_size: Optional[int] = None
    ref_model_weights_path: Optional[str] = None
    mask_prompt: bool = True
    gradient_accumulation_steps: int = 1
    loss_type: str = 'dpo'
    loss_beta: float
    loss_label_smoothing: float = 0.0
    loss_ipo: bool = False
    nll_loss_coef: Optional[float] = None
    simpo_gamma: float = 0.5
    chunked_log_probs_size: Optional[int] = None


@dataclass(kw_only=True)
class PPOConfig:
    """
    近端策略优化 (Proximal Policy Optimization, PPO) 算法训练配置。
    Args:
        ppo_epochs (`int`): 在当前 Rollout 数据批次上，反复更新 Policy 和 Value 模型的次数。
        ppo_batch_size (`int`): PPO 内部计算 Loss 时的微批次 (Micro-batch) 大小。
        ref_model_weights_path (`Optional[str]`): PPO 计算 KL 惩罚奖励时参考模型的权重路径。
        value_model_weights_path (`Optional[str]`): Value (Critic) 模型的初始化权重路径。
        value_optim_config (`Optional[OptimConfig]`): 专门为 Value 模型配置独立的优化器及学习率。
        gradient_accumulation_steps (`int`): 梯度累积步数。
        chunked_log_probs_size (`Optional[int]`): Token 序列维度（LM Head 投影）的分块大小，用于在计算 Log Prob 时分块做矩阵乘与 log_softmax，避免物化 [B, S, V] 巨额 Logits 显存。若为 None 则不启用分块计算。推荐值如 256、512 或 1024。
        rollout_eval_batch_size (`Optional[int]`): 样本 Batch 维度（Backbone 主干前向）的分块批次大小，用于在 Rollout 评估阶段（计算旧策略及参考模型 Log Prob 和 Value）分批前向模型主干，降低激活值显存峰值。若为 None 则默认一次性前向全部样本。
        gamma (`float`): 优势函数 (GAE) 中的折扣因子 (Discount Factor)，决定长期奖励的衰减。
        lam (`float`): GAE 中的 lambda 参数，权衡偏差与方差。
        clip_eps (`float`): PPO 的核心裁剪阈值，限制新旧策略更新的步长差距，防止更新崩溃。
        value_clip_eps (`Optional[float]`): Critic 价值函数更新的裁剪阈值。若为 None 则默认使用 clip_eps。可设为更大值以适应不同 Reward 尺度，或设为 0 关闭价值裁剪。
        vf_coef (`float`): 总 Loss 中 Value Loss 的权重系数。
        kl_beta (`float`): 基于 KL 散度的初始惩罚奖励系数。
        kl_estimator (`str`): 计算近似 KL 散度的方法，支持 "k1" (log ratio) 或 "k3" (Schulman 非负无偏估计器，默认 "k3")。
        value_loss_type (`str`): Value 损失函数类型，支持 "mse" (标准 0.5 * MSE) 或 "huber" (Smooth L1 Loss)。默认 "mse"。
        huber_delta (`float`): Value 损失函数中 Smooth L1 (Huber Loss) 的平滑阈值 beta。
        missing_eos_penalty (`Optional[float]`): 针对模型未能正常生成 EOS (结束符) 的硬性奖励惩罚值。
        normalize_rewards (`bool`): 是否在喂给 GAE 前对环境 Reward 进行标准化。
        normalize_method (`str`): Reward 标准化方法，"RunningMeanStd" (流式均值方差) 或 "BatchStd" (当前批次方差)。
        generate_config (`GenerateConfig`): PPO Rollout 交互生成数据时的解码策略 (RL 默认 top_p=1.0 保证采样与求值无偏)。
    """
    ppo_epochs: int
    ppo_batch_size: int
    ref_model_weights_path: Optional[str] = None
    value_model_weights_path: Optional[str] = None
    value_optim_config: Optional[OptimConfig] = None
    gradient_accumulation_steps: int = 1
    chunked_log_probs_size: Optional[int] = None
    rollout_eval_batch_size: Optional[int] = None
    gamma: float = 1.0
    lam: float = 0.95
    clip_eps: float = 0.1
    value_clip_eps: Optional[float] = None
    vf_coef: float = 0.1
    kl_beta: float = 0.02
    kl_estimator: str = 'k3'
    value_loss_type: str = 'mse'
    huber_delta: float = 1.0
    missing_eos_penalty: Optional[float] = None
    normalize_rewards: bool = False
    normalize_method: str = 'RunningMeanStd'
    freeze_value_backbone: bool = False
    generate_config: GenerateConfig = field(default_factory=lambda: GenerateConfig(top_p=1.0))

    def __post_init__(self):
        if self.kl_beta < 0:
            raise ValueError(f"PPOConfig.kl_beta must be >= 0, got {self.kl_beta}")
        if self.kl_estimator not in ('k1', 'k3'):
            raise ValueError(f"Unsupported PPOConfig.kl_estimator '{self.kl_estimator}', expected 'k1' or 'k3'")
        if self.normalize_method not in ('RunningMeanStd', 'BatchStd'):
            raise ValueError(
                f"Unsupported PPOConfig.normalize_method '{self.normalize_method}', "
                "expected 'RunningMeanStd' or 'BatchStd'"
            )


@dataclass(kw_only=True)
class GRPOConfig:
    """
    组相对策略优化 (Group Relative Policy Optimization, DeepSeek V3 核心强化学习算法) 配置。
    Args:
        grpo_epochs (`int`): 同一批数据的复用训练次数。
        grpo_batch_size (`int`): 模型前向/反向的微批次大小。
        group_size (`int`): 对同一个 Prompt 并行生成多少个不同的答案，用于组内 Advantage 优势归一化计算。
        ref_model_weights_path (Optional[str]): GRPO 计算 KL 惩罚奖励时参考模型的权重路径。
        gradient_accumulation_steps (`int`): 梯度累积步数。
        chunked_log_probs_size (`Optional[int]`): Token 序列维度（LM Head 投影）的分块大小，用于在计算 Log Prob 时分块做矩阵乘与 log_softmax，避免物化 [B, S, V] 巨额 Logits 显存。若为 None 则不启用分块计算。推荐值如 256、512 或 1024。
        rollout_eval_batch_size (`Optional[int]`): 样本 Batch 维度（Backbone 主干前向）的分块批次大小，用于在 Rollout 评估阶段（计算旧策略及参考模型 Log Prob）分批前向模型主干，降低激活值显存峰值。若为 None 则默认一次性前向全部样本。
        loss_beta (`float`): KL 惩罚强度。在特定模式下(loss_importance_sampling_level=sequence) 可设为 0.0 改为隐式约束。
        loss_clip_eps (`float`): PPO 基础截断的下限 epsilon (token 级截断推荐 0.2，sequence 级截断如 GSPO 推荐 3e-4)。
        loss_clip_eps_high (`Optional[float]`): 不对称裁剪中的上限参数。在常规模式（如 grpo/dapo）下代表偏移量 epsilon_high（默认 0.28，即裁剪上界为 1 + 0.28）；在 loss_type='cispo' 下代表重要性采样比率的绝对上界 epsilon_max（ScaleRL 论文推荐值为 5.0）。
        loss_delta (`Optional[float]`): Advantage 权重的绝对上限阈值。
        loss_importance_sampling_level (`str`): 组相对优化的计算层级，支持 'token' 或 'sequence' 级截断。
        loss_type (`str`): GRPO 的 Loss 变体族，支持 'grpo', 'bnpo', 'dr_grpo', 'cispo', 'dapo', 'luspo', 'sapo', 'vespo' 等前沿算子。
        sapo_temperature_pos (`float`): SAPO/VESPO 针对正向优势的调节温度。
        sapo_temperature_neg (`float`): SAPO/VESPO 针对负向优势的调节温度。
        vespo_k_pos (`float`): VESPO 特定参数。
        vespo_lambda_pos (`float`): VESPO 特定参数。
        vespo_k_neg (`float`): VESPO 特定参数。
        vespo_lambda_neg (`float`): VESPO 特定参数。
        dr_grpo_max_completion_len (`Optional[int]`): Dr. GRPO 算法使用的固定常数长度归一化因子。若为 None，自动使用当前 rollout 的 max_new_tokens，确保不退化为动态平均的 BNPO。
        scale_rewards (`Optional[bool]`): 是否在组内 Advantage 计算中除以标准差 (std)。若为 None，在 loss_type == 'dr_grpo' 时默认设为 False（符合 Dr. GRPO 算法规范），其他模式下默认设为 True。
        use_bias_correction_kl (`bool`): 是否对 KL 散度惩罚项乘以重要性采样比率 (coef_1) 进行偏置修正（消除多 Epoch 或 Off-policy 下采样自旧策略造成的 KL 梯度偏移）。默认设为 True。
        token_level_loss_norm (`str`): Token 级损失归一化策略（适用于 'dapo', 'bnpo', 'cispo', 'vespo' 等）。可选 'global'（默认：按全局累积 Batch 的 Token 总量归一化，消除因 micro-batch 划分造成的长度梯度权重偏差）或 'micro_batch'（仅在当前单个 micro-batch 内部归一化）。
        multi_turn_advantage_mode (`str`): 多轮对话模式下接收 2D 稠密 PRM 过程奖励时的优势分配模式。可选 'sequence' (默认：将 2D 奖励求和折叠为 1D 轨迹标量，整条轨迹所有 Token 共享全局标量优势) 或 'token' (细粒度 Token-level PRM 时序因果信用分配)。
        gamma (`float`): 多轮 Agent 强化学习的时间折扣衰减因子，默认 1.0 (纯因果 Reward-to-Go)。
        missing_eos_penalty (`Optional[float]`): 针对模型未能正常生成 EOS (结束符) 的硬性奖励惩罚值。
        generate_config (`GenerateConfig`): Rollout 时的采样与生成策略 (RL 默认 top_p=1.0 保证采样与求值无偏)。
    """
    grpo_epochs: int
    grpo_batch_size: int
    group_size: int = 12
    ref_model_weights_path: Optional[str] = None
    gradient_accumulation_steps: int = 1
    chunked_log_probs_size: Optional[int] = None
    rollout_eval_batch_size: Optional[int] = None
    loss_beta: float = 0.04
    loss_clip_eps: float = 0.2
    loss_clip_eps_high: Optional[float] = 0.28
    loss_delta: Optional[float] = None
    loss_importance_sampling_level: str = 'token'
    loss_type: str = 'grpo'
    sapo_temperature_pos: float = 1.0
    sapo_temperature_neg: float = 1.0
    vespo_k_pos: float = 2.0
    vespo_lambda_pos: float = 3.0
    vespo_k_neg: float = 3.0
    vespo_lambda_neg: float = 2.0
    dr_grpo_max_completion_len: Optional[int] = None
    scale_rewards: Optional[bool] = None
    use_bias_correction_kl: bool = True
    token_level_loss_norm: str = 'global'
    multi_turn_advantage_mode: str = 'sequence'
    gamma: float = 1.0
    missing_eos_penalty: Optional[float] = None
    generate_config: GenerateConfig = field(default_factory=lambda: GenerateConfig(top_p=1.0))

    def __post_init__(self):
        if self.loss_beta < 0:
            raise ValueError(f"GRPOConfig.loss_beta must be >= 0, got {self.loss_beta}")
        self._cispo_eps_high_overridden_from = None
        if self.loss_type == "cispo":
            # CISPO 中 loss_clip_eps_high 代表重要性采样比率的绝对上界 (ScaleRL 论文推荐值为 5.0)
            # 若沿用传统相对偏移默认值 0.28 或未设置，自动校准为 5.0 并记录原值供 Trainer 打印提示
            if self.loss_clip_eps_high is None or self.loss_clip_eps_high <= 1.0:
                self._cispo_eps_high_overridden_from = self.loss_clip_eps_high
                self.loss_clip_eps_high = 5.0


@dataclass(kw_only=True)
class TeacherConfig:
    """
    MOPD 单个领域教师模型配置。

    Args:
        weights_path (`Optional[str]`): 本地冻结教师模型的权重路径（目录或单文件）。使用外部 teacher_log_prob_service 时可为 None。
        model_config (`Optional[ModelConfig]`): 教师模型架构配置。若为 None 则默认复用学生模型的 train_config.model_config；支持异构尺寸/架构（需共享同一 Tokenizer 词表）。
        weight (`float`): 该领域教师的蒸馏权重系数，默认 1.0，可用于调节多领域之间的梯度占比。
        temperature (`Optional[float]`): 计算该本地教师 LogProbs 时的温度。若为 None 则回退至 MOPDConfig.teacher_temperature 或 rollout generate_config.temperature。使用外部 teacher_log_prob_service 时由全局 temperature 参数统一传递，该字段不生效。
    """
    weights_path: Optional[str] = None
    model_config: Optional[ModelConfig] = None
    weight: float = 1.0
    temperature: Optional[float] = None

    def __post_init__(self):
        if self.weight < 0:
            raise ValueError(f"TeacherConfig.weight must be >= 0, got {self.weight}")
        if self.temperature is not None and self.temperature <= 0:
            raise ValueError(f"TeacherConfig.temperature must be > 0, got {self.temperature}")


@dataclass(kw_only=True)
class MOPDConfig:
    """
    多教师在线策略蒸馏 (Multi-Teacher On-Policy Distillation, MOPD) 训练配置。
    通过学生模型在线 Rollout 采样 + 多领域专家教师逐 Token LogProb 打分（Reverse KL / K3 KL / Forward KL），
    将多个独立领域专家（如数学、代码、指令遵循、Agent 等）统一融合到单个通用学生模型中，
    并可选结合外部 RewardFun 进行混合蒸馏 + RL 训练（Hybrid MOPD + RL）。

    Args:
        mopd_epochs (`int`): 同一批 Rollout 数据的复用更新轮数。
        mopd_batch_size (`int`): 模型前向/反向的微批次大小。
        group_size (`int`): 对同一个 Prompt 并行生成的候选回答数量。纯 MOPD 可设为 1，开启多样本方差缩减或结合混合 RL 组归一化时可设为 > 1。
        teachers (`Dict[str, TeacherConfig]`): 领域名到教师配置的映射字典（如 `{'math': TeacherConfig(...), 'code': TeacherConfig(...)}`）。使用外部 `teacher_log_prob_service` 时可留空或仅用于配置各领域权重 `weight`（温度由外部服务按全局 `temperature` 或服务端自行管理）。
        default_teacher (`Optional[str]`): 当样本未标注 `domain` 或标注的领域不在 `teachers` 中时的默认回退教师名。若为 None 且 `teachers` 仅含单个教师，则自动回退到该唯一教师。
        offload_teachers_to_cpu (`bool`): 非 ZeRO-3 模式下，是否将本地教师模型常驻 CPU 并在 Rollout 评分阶段按领域逐个换入设备计算，大幅节省多教师显存占用。
        ref_model_weights_path (`Optional[str]`): 可选参考模型权重路径，仅在 `ref_kl_beta > 0` 时生效，用于额外锚定初始学生策略。
        gradient_accumulation_steps (`int`): 梯度累积步数。
        chunked_log_probs_size (`Optional[int]`): Token 序列维度（LM Head 投影）的分块大小，避免物化 `[B, S, V]` 巨额 Logits 显存，同时作用于学生与本地教师模型。
        rollout_eval_batch_size (`Optional[int]`): 样本 Batch 维度（Backbone 主干前向）的分块大小，用于降低 Rollout 评估阶段学生与教师前向的显存峰值。
        distill_loss_type (`str`): 蒸馏损失类型，支持 'reverse_kl' (默认, MiMo-V2-Flash / NeMo-RL 标准 Token 级蒸馏优势), 'k3_kl' (非负 Schulman K3 散度目标，直接反传期望梯度等价于方差缩减前向 KL，受 forward_kl_max_ratio 上界平滑保护), 'forward_kl' (重要性加权前向 KL)。
        distill_coef (`float`): 蒸馏损失 / 蒸馏优势的全局权重系数。
        teacher_temperature (`Optional[float]`): 教师模型全局默认温度。若为 None 则与 `generate_config.temperature` 保持一致。
        distill_gamma (`float`): 蒸馏优势的因果时间折扣因子。默认 0.0 表示即时 Token 级低方差优势；设为 (0, 1] 时沿序列反向累积折现未来 KL (Reward-to-Go)。
        normalize_advantages (`str`): 蒸馏优势归一化策略，支持 'none' (默认，保留原始对数概率差), 'batch' (全局批内跨卡标准化), 'domain' (DN-MOPD 按领域独立跨卡标准化)。
        advantage_clip (`Optional[float]`): 可选的 Token 级蒸馏优势绝对值截断阈值（如 10.0），防止极端离群 Token 引发梯度爆炸。
        loss_clip_eps (`float`): 重要性采样比率下限裁剪阈值 epsilon_low（设为 0 且 loss_clip_eps_high == 0 时关闭裁剪）。
        loss_clip_eps_high (`Optional[float]`): 重要性采样比率上限裁剪阈值 epsilon_high（若为 None 则默认等于 loss_clip_eps）。
        loss_importance_sampling_level (`str`): 重要性采样计算层级，支持 'token' 或 'sequence'。
        loss_agg_mode (`str`): 损失聚合模式，支持 'token_mean'（逐 Token 归一化，推荐）或 'seq_mean_token_mean'（先序列内平均再按样本平均）。
        token_level_loss_norm (`str`): 当 `loss_agg_mode == 'token_mean'` 时的 Token 归一化策略，支持 'global'（按全局累积窗口有效 Token 总量归一化）或 'micro_batch'。
        forward_kl_max_ratio (`float`): `distill_loss_type == 'forward_kl'` 时重要性权重 pi_T / pi_old 的最大截断上界。
        ref_kl_beta (`float`): 对初始参考模型 (`ref_model`) 的额外 KL 正则惩罚系数，默认 0.0（关闭，无需加载参考模型）。
        use_bias_correction_kl (`bool`): 是否对 `k3_kl` 和 `ref_kl` 施加截断重要性采样偏置修正。
        rl_reward_coef (`float`): 可选混合 RL 奖励优势权重系数。设为 > 0 且传入 `reward_func` 时启用 Hybrid MOPD + RL。
        rl_gamma (`float`): 混合 RL 模式下多轮 / 2D PRM 过程奖励的时间折扣因子。
        rl_scale_rewards (`bool`): 混合 RL 模式下是否在组/批优势计算中除以标准差。
        missing_eos_penalty (`Optional[float]`): 未生成 EOS 结束符的惩罚值（混合 RL 模式下扣除 RL 奖励；纯 MOPD 模式下若显式设置，将在最后一个有效 Token 的蒸馏优势上施加惩罚）。
        generate_config (`GenerateConfig`): Rollout 采样生成解码策略 (RL/OPD 默认 top_p=1.0 保证采样与求值无偏)。
    """
    mopd_epochs: int = 1
    mopd_batch_size: int
    group_size: int = 1
    teachers: Dict[str, TeacherConfig] = field(default_factory=dict)
    default_teacher: Optional[str] = None
    offload_teachers_to_cpu: bool = False
    ref_model_weights_path: Optional[str] = None
    gradient_accumulation_steps: int = 1
    chunked_log_probs_size: Optional[int] = None
    rollout_eval_batch_size: Optional[int] = None
    distill_loss_type: str = 'reverse_kl'
    distill_coef: float = 1.0
    teacher_temperature: Optional[float] = None
    distill_gamma: float = 0.0
    normalize_advantages: str = 'none'
    advantage_clip: Optional[float] = None
    loss_clip_eps: float = 0.2
    loss_clip_eps_high: Optional[float] = 0.28
    loss_importance_sampling_level: str = 'token'
    loss_agg_mode: str = 'token_mean'
    token_level_loss_norm: str = 'global'
    forward_kl_max_ratio: float = 5.0
    ref_kl_beta: float = 0.0
    use_bias_correction_kl: bool = True
    rl_reward_coef: float = 0.0
    rl_gamma: float = 1.0
    rl_scale_rewards: bool = True
    missing_eos_penalty: Optional[float] = None
    generate_config: GenerateConfig = field(default_factory=lambda: GenerateConfig(top_p=1.0))

    def __post_init__(self):
        if self.mopd_epochs <= 0:
            raise ValueError(f"MOPDConfig.mopd_epochs must be > 0, got {self.mopd_epochs}")
        if self.mopd_batch_size <= 0:
            raise ValueError(f"MOPDConfig.mopd_batch_size must be > 0, got {self.mopd_batch_size}")
        if self.group_size <= 0:
            raise ValueError(f"MOPDConfig.group_size must be > 0, got {self.group_size}")
        if self.distill_loss_type not in ('reverse_kl', 'k3_kl', 'forward_kl'):
            raise ValueError(
                f"Unsupported MOPDConfig.distill_loss_type '{self.distill_loss_type}', "
                "expected one of ('reverse_kl', 'k3_kl', 'forward_kl')"
            )
        if self.distill_coef < 0:
            raise ValueError(f"MOPDConfig.distill_coef must be >= 0, got {self.distill_coef}")
        if self.teacher_temperature is not None and self.teacher_temperature <= 0:
            raise ValueError(f"MOPDConfig.teacher_temperature must be > 0, got {self.teacher_temperature}")
        if not (0.0 <= self.distill_gamma <= 1.0):
            raise ValueError(f"MOPDConfig.distill_gamma must be in [0.0, 1.0], got {self.distill_gamma}")
        if self.normalize_advantages not in ('none', 'batch', 'domain'):
            raise ValueError(
                f"Unsupported MOPDConfig.normalize_advantages '{self.normalize_advantages}', "
                "expected one of ('none', 'batch', 'domain')"
            )
        if self.advantage_clip is not None and self.advantage_clip <= 0:
            raise ValueError(f"MOPDConfig.advantage_clip must be > 0, got {self.advantage_clip}")
        if self.loss_clip_eps < 0:
            raise ValueError(f"MOPDConfig.loss_clip_eps must be >= 0, got {self.loss_clip_eps}")
        if self.loss_clip_eps_high is not None and self.loss_clip_eps_high < 0:
            raise ValueError(f"MOPDConfig.loss_clip_eps_high must be >= 0, got {self.loss_clip_eps_high}")
        if self.loss_importance_sampling_level not in ('token', 'sequence'):
            raise ValueError(
                f"Unsupported MOPDConfig.loss_importance_sampling_level '{self.loss_importance_sampling_level}', "
                "expected 'token' or 'sequence'"
            )
        if self.loss_agg_mode not in ('token_mean', 'seq_mean_token_mean'):
            raise ValueError(
                f"Unsupported MOPDConfig.loss_agg_mode '{self.loss_agg_mode}', "
                "expected 'token_mean' or 'seq_mean_token_mean'"
            )
        if self.token_level_loss_norm not in ('global', 'micro_batch'):
            raise ValueError(
                f"Unsupported MOPDConfig.token_level_loss_norm '{self.token_level_loss_norm}', "
                "expected 'global' or 'micro_batch'"
            )
        if self.forward_kl_max_ratio <= 0:
            raise ValueError(f"MOPDConfig.forward_kl_max_ratio must be > 0, got {self.forward_kl_max_ratio}")
        if self.ref_kl_beta < 0:
            raise ValueError(f"MOPDConfig.ref_kl_beta must be >= 0, got {self.ref_kl_beta}")
        if self.rl_reward_coef < 0:
            raise ValueError(f"MOPDConfig.rl_reward_coef must be >= 0, got {self.rl_reward_coef}")


@dataclass(kw_only=True)
class TrainConfig:
    """
    全局训练入口参数配置项。控制训练的所有核心层级调度。
    Args:
        n_epochs (`int`): 全局数据集需要训练的 Epoch 轮数。
        batch_size (`int`): Global Batch Size (每个 GPU 每次 Data Loader 取出的数据条数)。
        model_config (`ModelConfig`): LLM 底层模型的元配置定义。
        init_weights_path (`Optional[str]`): 初始化主干模型的权重路径。
        file_dataset (`FileDataset`): 用于加载训练数据的 DataSet 类实例。
        data_loader_config (`DataLoaderConfig`): PyTorch Dataloader 配置项（如 shuffle/worker）。
        optim_config (`OptimConfig`): 优化器 (Lion/Adam) 及学习率配置。
        ds_config (`DsConfig`): 掌控分布式底层的 DeepSpeed 引擎配置（含 ZeRO）。
        eval_config (`GenerateConfig`): 训练期间触发 Evaluation 测试集时的生成配置。
        save_interval (`int`): 指定多少个 global batch step 后触发一次 Checkpoint 保存。
        eval_interval (`int`): 指定多少个 global batch step 后触发一次评估/测试集 Evaluation。
        is_gradient_checkpointing (`bool`): 是否开启梯度检查点，如果开启且使用ds模式，会自动配置DsActivationCheckpointingConfig
        gradient_clipping (`float`): 全局梯度裁剪阈值，防止梯度爆炸。若 <= 0 或 None 则不进行裁剪。默认值为 1.0。
        pretrain_config (`Optional[PretrainConfig]`): 使用基础 Trainer 时的配置组。
        sft_config (`Optional[SFTConfig]`): 使用 SFTTrainer 时的监督微调配置组。
        dpo_config (`Optional[DPOConfig]`): 使用 DPOTrainer 时的对齐微调配置组。
        ppo_config (`Optional[PPOConfig]`): 使用 PPOTrainer 时的强化学习微调配置组。
        grpo_config (`Optional[GRPOConfig]`): 使用 GRPOTrainer 时的核心组相关强化学习微调配置组。
        mopd_config (`Optional[MOPDConfig]`): 使用 MOPDTrainer 时的多教师在线策略蒸馏配置组。
    """
    n_epochs: int
    batch_size: int
    model_config: ModelConfig
    init_weights_path: Optional[str] = None

    file_dataset: FileDataset
    data_loader_config: DataLoaderConfig = field(default_factory=DataLoaderConfig)

    optim_config: OptimConfig = field(default_factory=OptimConfig)
    ds_config: DsConfig = field(default_factory=DsConfig)

    eval_config: GenerateConfig = field(default_factory=GenerateConfig)
    save_interval: int = 100
    eval_interval: int = 100
    is_gradient_checkpointing: bool = False
    gradient_clipping: Optional[float] = 1.0

    pretrain_config: Optional[PretrainConfig] = None
    sft_config: Optional[SFTConfig] = None
    dpo_config: Optional[DPOConfig] = None
    ppo_config: Optional[PPOConfig] = None
    grpo_config: Optional[GRPOConfig] = None
    mopd_config: Optional[MOPDConfig] = None

    def __post_init__(self):
        if self.is_gradient_checkpointing and self.ds_config is not None and self.ds_config.activation_checkpointing is None:
            self.ds_config.activation_checkpointing = DsActivationCheckpointingConfig()
        elif not self.is_gradient_checkpointing and self.ds_config is not None and self.ds_config.activation_checkpointing is not None:
            self.is_gradient_checkpointing = True

        for stage_cfg in (self.pretrain_config, self.sft_config, self.dpo_config):
            if stage_cfg is not None and stage_cfg.dataset_block_size is None:
                stage_cfg.dataset_block_size = self.model_config.max_position_embeddings


class RewardFun(Protocol):
    def __call__(
            self,
            prompt_ids: List[torch.Tensor],
            completion_ids: torch.Tensor,
            gt_answer_ids: List[Optional[torch.Tensor]],
            *,
            dones: Optional[List[bool]] = None,
            generation_masks: Optional[Union[List[List[bool]], torch.Tensor]] = None,
            feedbacks: Optional[List[str]] = None,
            **kwargs: Any
    ) -> Union[List[float], List[List[float]], torch.Tensor]:
        """
        计算奖励分数。

        Args:
            prompt_ids: 长度为 [N] 的列表。内层 Tensor 形状为 [prompt_len]，为对齐前的原始 prompt ids。
            completion_ids: 形状为 [N, max_completion_len] 的 CPU Tensor，为当前生成的 Completion IDs。
            gt_answer_ids: 长度为 [N] 的列表。表示真值（用于匹配或指标判定）。
            dones (Optional[List[bool]]): 多轮交互中各样本的环境终止状态（任务是否成功完成）。
            generation_masks (Optional[Union[List[List[bool]], torch.Tensor]]): 形状为 [N, max_completion_len]，True 表示该位置由模型生成，False 表示为环境反馈或 Padding。
            feedbacks (Optional[List[str]]): 长度为 [N] 的列表，多轮交互中环境给出的最终反馈文本。

        Note:
            - 在 PPO 训练中，N 通常等于 batch_size (B)。
            - 在 GRPO 训练中，N 通常等于 batch_size * group_size。

        Returns:
            支持以下两种返回格式：
            1. 1D 轨迹标量奖励 (List[float] 或 [N] Tensor):
               - 传统的 Outcome Reward（结果导向），框架会自动将得分赋给序列的最后一个有效 Token。
            2. 2D 逐 Token / 分步稠密奖励 (List[List[float]] 或 [N, max_completion_len] Tensor):
               - Process / Turn-level Dense Reward（过程监督/多轮分步），用于在指定 Token / 轮次结束位置精确打分。
        """
        ...


class GenerationService(Protocol):
    def __call__(
            self,
            model: torch.nn.Module,
            prompt_ids: torch.Tensor,
            generate_config: GenerateConfig,
            task_type: str,
    ) -> Dict[str, Any]:
        """
        外部自定义生成服务接口。

        Args:
            model (torch.nn.Module): 传入的正在执行训练的模型实例（可能已被 DeepSpeed 封装）。
            prompt_ids (torch.Tensor): 待生成的一组 Prompt 文本。Shape: [batch_size]。
            generate_config (GenerateConfig): 生成解码控制配置（如 temp, top_p, top_k 等）。
            task_type (str): 调用任务上下文类型，如 'eval', 'ppo', 'grpo', 'mopd'。

        Returns:
             Dict[str, Any]:
                - 包含以下 key 的字典：
                    - 'completions' (List[List[int]]): 包含完整交互轨迹的 Token ID 序列。
                    - 'dones' (Optional[List[bool]]): 每个样本最终的环境终止状态标志。
                    - 'generation_masks' (Optional[List[List[bool]]]): 精确标记哪些 Token 是模型生成的 (True) 以及哪些是环境反馈的 (False)。
        """
        ...


class TeacherLogProbService(Protocol):
    def __call__(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            completion_ids: torch.Tensor,
            completion_mask: torch.Tensor,
            teacher_names: List[str],
            temperature: float,
    ) -> torch.Tensor:
        """
        外部自定义教师 LogProbs 打分服务接口（适用于超大教师模型通过 vLLM/SGLang/独立集群远程部署的场景）。

        Args:
            input_ids (torch.Tensor): 完整拼接序列 (Prompt + Completion)，形状 `[N, seq_len]`。
            attention_mask (Optional[torch.Tensor]): 注意力掩码，形状 `[N, seq_len]`。
            completion_ids (torch.Tensor): 学生生成的补全 Token IDs，形状 `[N, comp_len]`。
            completion_mask (torch.Tensor): 有效 Action Token 掩码，形状 `[N, comp_len]`。
            teacher_names (List[str]): 长度为 `N` 的列表，指明每条样本路由到的目标领域教师名。
            temperature (float): 默认打分温度。

        Returns:
            torch.Tensor: 教师模型对每个 Completion Token 的 log_probs，形状 `[N, comp_len]`。
        """
        ...


class TeacherRouter(Protocol):
    def __call__(
            self,
            prompt_ids: torch.Tensor,
            gt_answer_ids: Optional[torch.Tensor],
            domain: Optional[str],
    ) -> str:
        """
        自定义领域教师路由函数，根据样本 Prompt / GT Answer / 数据集 domain 字段动态决定该样本使用的教师名。

        Args:
            prompt_ids (torch.Tensor): 单条样本原始 Prompt Token IDs。
            gt_answer_ids (Optional[torch.Tensor]): 单条样本真值 Token IDs（若有）。
            domain (Optional[str]): 数据集记录中携带的 domain / teacher 字段（若有）。

        Returns:
            str: 目标教师名称（需对应 `MOPDConfig.teachers` 中的键，或外部 `teacher_log_prob_service` 可识别的教师标识）。
        """
        ...