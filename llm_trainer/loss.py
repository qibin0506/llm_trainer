from typing import Optional, Tuple
import math

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def _get_compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    device_type = hidden.device.type
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    except TypeError:
        if device_type == 'cuda' and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if device_type == 'cpu' and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
    return hidden.dtype


def _get_global_valid_token_denom(local_n_valid: torch.Tensor) -> torch.Tensor:
    """
    计算跨卡平均有效 Token 数作为归一化分母，消除多卡之间因有效回答长度不均或单卡全 -100 导致的梯度偏置与稀释。
    """
    denom = local_n_valid.to(dtype=torch.float32)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        global_n_valid = denom.clone()
        if global_n_valid.device.type == "cpu" and dist.get_backend() in ("nccl", "hccl", "cncl"):
            from .tools import TrainerTools
            if TrainerTools().parallel.device_type != "cpu":
                global_n_valid_dev = global_n_valid.to(TrainerTools().parallel.device)
                dist.all_reduce(global_n_valid_dev, op=dist.ReduceOp.SUM)
                global_n_valid = global_n_valid_dev.to(global_n_valid.device)
            else:
                dist.all_reduce(global_n_valid, op=dist.ReduceOp.SUM)
        else:
            dist.all_reduce(global_n_valid, op=dist.ReduceOp.SUM)
        return global_n_valid.clamp(min=1.0) / float(dist.get_world_size())
    return denom.clamp(min=1.0)


_ADDMM_OUT_DTYPE_SUPPORTED: Optional[bool] = None
def _addmm_fp32(acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    """
    fp32 累加 `acc += a @ b`，防止分块半精度累加导致 entropy drift。
    当 a, b 同为 bf16/fp16 时直接调用 Tensor Core FP32 累加。
    """
    global _ADDMM_OUT_DTYPE_SUPPORTED
    if (
        _ADDMM_OUT_DTYPE_SUPPORTED is not False
        and acc.device.type == "cuda"
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.dtype == b.dtype
    ):
        try:
            torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
            _ADDMM_OUT_DTYPE_SUPPORTED = True
            return
        except (TypeError, RuntimeError):
            _ADDMM_OUT_DTYPE_SUPPORTED = False
    acc.addmm_(a.float(), b.float())


class ChunkedCrossEntropyFunction(torch.autograd.Function):
    """
    1. 前向与反向：由挂载在模型上的 ChunkedLMLoss 子模块配合 DeepSpeed ZeRO-3 的
       register_external_parameter 原生生命周期钩子负责 lm_head 权重的收集与释放，
       算子内部直接执行分块 GEMM，不保存中间 Logits，且保证 AccumulateGrad 完成后再释放分片。
    2. 显式记录 compute_dtype 并全程采用 FP32 累加 grad_hidden 与 grad_weight，无任何 .item()/.any() GPU-CPU 同步阻塞。
    """
    @staticmethod
    def forward(
            ctx,
            hidden: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor],
            labels: torch.Tensor,
            chunk_size: int,
            ignore_index: int,
            loss_denom: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        ctx.set_materialize_grads(False)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        compute_dtype = _get_compute_dtype(hidden)
        ctx.compute_dtype = compute_dtype

        orig_h_shape = hidden.shape
        if hidden.dim() == 3:
            hidden_flat = hidden.reshape(-1, hidden.shape[-1])
            labels_flat = labels.reshape(-1)
        else:
            hidden_flat = hidden
            labels_flat = labels

        vocab_size = weight.ds_shape[0] if hasattr(weight, "ds_shape") else weight.shape[0]
        n_tokens = hidden_flat.size(0)
        valid_mask = (labels_flat != ignore_index) & (labels_flat >= 0) & (labels_flat < vocab_size)
        if loss_denom is not None:
            denom = loss_denom.to(device=hidden.device, dtype=torch.float32).clamp(min=1e-8)
        else:
            local_n_valid = valid_mask.sum()
            denom = _get_global_valid_token_denom(local_n_valid)

        ce_loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)

        if n_tokens > 0:
            w_compute = weight.to(compute_dtype)
            b_float = bias.float() if bias is not None else None

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden_flat[start:end].to(compute_dtype)
                lbl_c = labels_flat[start:end]
                valid_c = valid_mask[start:end]
                safe_lbl_c = torch.where(valid_c, lbl_c, torch.full_like(lbl_c, ignore_index))

                logits_c = (h_c @ w_compute.t()).float()
                if b_float is not None:
                    logits_c = logits_c + b_float

                log_p_c = F.log_softmax(logits_c, dim=-1)
                chunk_ce = F.nll_loss(log_p_c, safe_lbl_c, ignore_index=ignore_index, reduction="sum")
                ce_loss_sum = ce_loss_sum + chunk_ce

        ce_loss = ce_loss_sum / denom

        ctx.save_for_backward(hidden_flat, weight, bias, labels_flat, denom)
        ctx.n_tokens = n_tokens
        ctx.vocab_size = vocab_size
        ctx.orig_h_shape = orig_h_shape
        ctx.hidden_dtype = hidden.dtype
        return ce_loss

    @staticmethod
    def backward(ctx, grad_loss: Optional[torch.Tensor]):
        hidden_flat, weight, bias, labels_flat, denom = ctx.saved_tensors
        n_tokens = ctx.n_tokens
        vocab_size = ctx.vocab_size
        ignore_index = ctx.ignore_index
        orig_h_shape = getattr(ctx, "orig_h_shape", hidden_flat.shape)
        hidden_dtype = getattr(ctx, "hidden_dtype", hidden_flat.dtype)
        compute_dtype = getattr(ctx, "compute_dtype", hidden_dtype)

        needs_h_grad = ctx.needs_input_grad[0]
        needs_w_grad = ctx.needs_input_grad[1]
        needs_b_grad = bias is not None and ctx.needs_input_grad[2]

        chunk_size = ctx.chunk_size

        grad_hidden = torch.zeros(orig_h_shape, dtype=torch.float32, device=hidden_flat.device) if needs_h_grad else None
        grad_hidden_flat = grad_hidden.view(-1, orig_h_shape[-1]) if grad_hidden is not None else None
        grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if needs_w_grad else None
        grad_bias = torch.zeros(bias.shape, dtype=torch.float32, device=bias.device) if needs_b_grad else None

        if grad_loss is not None and n_tokens > 0:
            g_out = grad_loss.float()
            base_scale = g_out / denom

            w_compute = weight.to(compute_dtype)
            b_float = bias.float() if bias is not None else None

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden_flat[start:end].to(compute_dtype)
                lbl_c = labels_flat[start:end]
                valid_c = (lbl_c != ignore_index) & (lbl_c >= 0) & (lbl_c < vocab_size)
                valid_col = valid_c.unsqueeze(-1)
                safe_lbl_c = lbl_c.clamp(min=0, max=vocab_size - 1)
                scale_c = torch.where(valid_c, base_scale, torch.zeros_like(base_scale)).unsqueeze(-1)

                logits_c = (h_c @ w_compute.t()).float()
                if b_float is not None:
                    logits_c = logits_c + b_float

                d_logits = F.softmax(logits_c, dim=-1)
                d_logits.scatter_add_(
                    dim=1,
                    index=safe_lbl_c.unsqueeze(1),
                    src=torch.full((safe_lbl_c.shape[0], 1), -1.0, dtype=d_logits.dtype, device=d_logits.device),
                )

                d_logits = torch.where(valid_col, d_logits, torch.zeros_like(d_logits))
                d_logits.mul_(scale_c)
                if needs_b_grad:
                    grad_bias.add_(d_logits.sum(dim=0))

                d_logits_c = d_logits if compute_dtype == torch.float16 else d_logits.to(compute_dtype)
                if needs_h_grad:
                    _addmm_fp32(grad_hidden_flat[start:end], d_logits_c, w_compute)
                if needs_w_grad:
                    h_c_safe = torch.where(valid_col, h_c, torch.zeros_like(h_c))
                    _addmm_fp32(grad_weight, d_logits_c.t(), h_c_safe)

        # 保留 ctx 生命周期由 PyTorch autograd 自动回收，兼容 retain_graph=True

        return (
            grad_hidden.to(hidden_dtype) if grad_hidden is not None else None,
            grad_weight.to(weight.dtype) if grad_weight is not None else None,
            grad_bias.to(bias.dtype) if grad_bias is not None else None,
            None, None, None, None
        )


class ChunkedLogProbFunction(torch.autograd.Function):
    """
    分块计算目标 token 的 log_probs，彻底避免物化 [B, S, V] 全量 Logits。
    - 统一捕获 compute_dtype 并在循环外一次性转换 weight，避免每个分块重复转换主权重；
    - 反向传播中 grad_hidden 与 grad_weight 均采用 FP32 缓冲区配合 _addmm_fp32 原地累加；
    - 全程使用纯张量掩码替代 .item() / .any() / nonzero()，消除所有 GPU-CPU 同步阻塞。
    """
    @staticmethod
    def forward(
            ctx,
            hidden: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor],
            targets: torch.Tensor,
            chunk_size: int = 256,
            ignore_index: int = -100,
            temperature: float = 1.0,
            vocab_chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        ctx.set_materialize_grads(False)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.temperature = max(temperature, 1e-6)
        compute_dtype = _get_compute_dtype(hidden)
        ctx.compute_dtype = compute_dtype

        orig_targets_shape = targets.shape
        orig_h_shape = hidden.shape
        if hidden.dim() == 3:
            hidden_flat = hidden.reshape(-1, hidden.shape[-1])
            targets_flat = targets.reshape(-1)
        else:
            hidden_flat = hidden
            targets_flat = targets

        n_tokens = targets_flat.numel()
        log_probs_flat = torch.zeros(targets_flat.shape, dtype=torch.float32, device=hidden.device)
        lse_flat = torch.zeros(targets_flat.shape, dtype=torch.float32, device=hidden.device)

        vocab_size = weight.ds_shape[0] if hasattr(weight, "ds_shape") else weight.size(0)
        v_chunk_size = vocab_chunk_size if (vocab_chunk_size is not None and 0 < vocab_chunk_size < vocab_size) else vocab_size
        ctx.v_chunk_size = v_chunk_size
        ctx.vocab_size = vocab_size

        inv_t = 1.0 / ctx.temperature
        if n_tokens > 0:
            b_float = bias.float() if bias is not None else None
            w_compute_full = weight.to(compute_dtype)

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden_flat[start:end].to(compute_dtype)
                tgt_c = targets_flat[start:end]
                valid_c = (tgt_c != ignore_index) & (tgt_c >= 0) & (tgt_c < vocab_size)
                safe_tgt_c = tgt_c.clamp(min=0, max=vocab_size - 1)

                if v_chunk_size == vocab_size:
                    logits_c = (h_c @ w_compute_full.t()).float()
                    if b_float is not None:
                        logits_c = logits_c + b_float
                    if ctx.temperature != 1.0:
                        logits_c = logits_c * inv_t

                    lse_c = torch.logsumexp(logits_c, dim=-1)
                    finite_lse = torch.isfinite(lse_c)
                    safe_lse_c = torch.where(finite_lse, lse_c, torch.zeros_like(lse_c))
                    target_logits = logits_c.gather(-1, safe_tgt_c.unsqueeze(-1)).squeeze(-1)
                    chunk_log_probs = target_logits - safe_lse_c
                    log_probs_flat[start:end] = torch.where(valid_c & finite_lse, chunk_log_probs, torch.zeros_like(chunk_log_probs))
                    lse_flat[start:end] = lse_c
                else:
                    m = torch.full((h_c.size(0),), float("-inf"), dtype=torch.float32, device=hidden.device)
                    s = torch.zeros((h_c.size(0),), dtype=torch.float32, device=hidden.device)
                    target_logits = torch.zeros((h_c.size(0),), dtype=torch.float32, device=hidden.device)

                    for v_start in range(0, vocab_size, v_chunk_size):
                        v_end = min(v_start + v_chunk_size, vocab_size)
                        w_v = w_compute_full[v_start:v_end]
                        logits_v = (h_c @ w_v.t()).float()
                        if b_float is not None:
                            logits_v = logits_v + b_float[v_start:v_end]
                        if ctx.temperature != 1.0:
                            logits_v = logits_v * inv_t

                        in_chunk = (safe_tgt_c >= v_start) & (safe_tgt_c < v_end)
                        local_tgt = (safe_tgt_c - v_start).clamp(min=0, max=(v_end - v_start - 1)).unsqueeze(-1)
                        gathered_logits = logits_v.gather(-1, local_tgt).squeeze(-1)
                        target_logits = torch.where(in_chunk, gathered_logits, target_logits)

                        chunk_max = logits_v.max(dim=-1).values
                        new_m = torch.maximum(m, chunk_max)
                        finite_new_m = torch.isfinite(new_m)
                        safe_new_m = torch.where(finite_new_m, new_m, torch.zeros_like(new_m))
                        both_finite = torch.isfinite(m) & finite_new_m
                        safe_diff = torch.where(both_finite, m - safe_new_m, torch.zeros_like(m))
                        rescale = torch.where(
                            both_finite,
                            torch.where(m == new_m, torch.ones_like(m), torch.exp(safe_diff)),
                            torch.zeros_like(m),
                        )
                        s = s * rescale + torch.exp(logits_v - safe_new_m.unsqueeze(-1)).sum(dim=-1)
                        m = new_m

                    lse_c = m + torch.log(s)
                    finite_lse = torch.isfinite(lse_c)
                    safe_lse_c = torch.where(finite_lse, lse_c, torch.zeros_like(lse_c))
                    chunk_log_probs = target_logits - safe_lse_c
                    log_probs_flat[start:end] = torch.where(
                        valid_c & finite_lse,
                        chunk_log_probs,
                        torch.zeros_like(chunk_log_probs),
                    )
                    lse_flat[start:end] = lse_c

        ctx.save_for_backward(hidden_flat, weight, bias, targets_flat, lse_flat)

        ctx.n_tokens = n_tokens
        ctx.orig_h_shape = orig_h_shape
        ctx.orig_targets_shape = orig_targets_shape
        return log_probs_flat.view(orig_targets_shape)

    @staticmethod
    def backward(ctx, grad_log_probs: Optional[torch.Tensor]):
        hidden_flat, weight, bias, targets_flat, lse_flat = ctx.saved_tensors
        n_tokens = ctx.n_tokens
        ignore_index = ctx.ignore_index
        orig_h_shape = getattr(ctx, "orig_h_shape", hidden_flat.shape)
        compute_dtype = getattr(ctx, "compute_dtype", hidden_flat.dtype)
        temperature = ctx.temperature
        inv_t = 1.0 / temperature
        v_chunk_size = ctx.v_chunk_size
        vocab_size = ctx.vocab_size

        needs_h_grad = ctx.needs_input_grad[0]
        needs_w_grad = ctx.needs_input_grad[1]
        needs_b_grad = bias is not None and ctx.needs_input_grad[2]

        chunk_size = ctx.chunk_size

        grad_hidden = torch.zeros(orig_h_shape, dtype=torch.float32, device=hidden_flat.device) if needs_h_grad else None
        grad_hidden_flat = grad_hidden.view(-1, hidden_flat.shape[-1]) if grad_hidden is not None else None
        grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if needs_w_grad else None
        grad_bias = torch.zeros(bias.shape, dtype=torch.float32, device=bias.device) if needs_b_grad else None

        if grad_log_probs is not None and n_tokens > 0:
            g_in = grad_log_probs.float()
            g_in_flat = g_in.reshape(-1) if g_in.dim() > 1 else g_in
            b_float = bias.float() if bias is not None else None
            w_compute_full = weight.to(compute_dtype)

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                g_c = g_in_flat[start:end]
                h_c = hidden_flat[start:end].to(compute_dtype)
                tgt_c = targets_flat[start:end]
                lse_c = lse_flat[start:end]

                valid_c = (tgt_c != ignore_index) & (tgt_c >= 0) & (tgt_c < vocab_size)
                finite_lse = torch.isfinite(lse_c)
                eff_valid_c = valid_c & finite_lse
                eff_valid_col = eff_valid_c.unsqueeze(-1)
                safe_lse_c = torch.where(finite_lse, lse_c, torch.zeros_like(lse_c))
                safe_tgt_c = tgt_c.clamp(min=0, max=vocab_size - 1)
                scale_c = torch.where(eff_valid_c, g_c * inv_t, torch.zeros_like(g_c)).unsqueeze(-1)

                if v_chunk_size == vocab_size:
                    logits_c = (h_c @ w_compute_full.t()).float()
                    if b_float is not None:
                        logits_c = logits_c + b_float
                    if temperature != 1.0:
                        logits_c = logits_c * inv_t

                    d_logits = torch.exp(logits_c - safe_lse_c.unsqueeze(-1)).neg_()
                    d_logits.scatter_add_(
                        dim=1,
                        index=safe_tgt_c.unsqueeze(1),
                        src=torch.ones((safe_tgt_c.shape[0], 1), dtype=d_logits.dtype, device=d_logits.device),
                    )
                    d_logits = torch.where(eff_valid_col, d_logits, torch.zeros_like(d_logits))
                    d_logits.mul_(scale_c)

                    if needs_b_grad:
                        grad_bias.add_(d_logits.sum(dim=0))

                    d_logits_c = d_logits if compute_dtype == torch.float16 else d_logits.to(compute_dtype)
                    if needs_h_grad:
                        _addmm_fp32(grad_hidden_flat[start:end], d_logits_c, w_compute_full)
                    if needs_w_grad:
                        h_c_safe = torch.where(eff_valid_col, h_c, torch.zeros_like(h_c))
                        _addmm_fp32(grad_weight, d_logits_c.t(), h_c_safe)
                else:
                    grad_h_accum = grad_hidden_flat[start:end] if needs_h_grad else None
                    h_c_safe = torch.where(eff_valid_col, h_c, torch.zeros_like(h_c)) if needs_w_grad else None

                    for v_start in range(0, vocab_size, v_chunk_size):
                        v_end = min(v_start + v_chunk_size, vocab_size)
                        w_v = w_compute_full[v_start:v_end]
                        logits_v = (h_c @ w_v.t()).float()
                        if b_float is not None:
                            logits_v = logits_v + b_float[v_start:v_end]
                        if temperature != 1.0:
                            logits_v = logits_v * inv_t

                        d_logits_v = torch.exp(logits_v - safe_lse_c.unsqueeze(-1)).neg_()
                        in_chunk = (safe_tgt_c >= v_start) & (safe_tgt_c < v_end) & eff_valid_c
                        local_tgt = (safe_tgt_c - v_start).clamp(min=0, max=(v_end - v_start - 1)).unsqueeze(1)
                        d_logits_v.scatter_add_(
                            dim=1,
                            index=local_tgt,
                            src=in_chunk.unsqueeze(1).to(d_logits_v.dtype),
                        )
                        d_logits_v = torch.where(eff_valid_col, d_logits_v, torch.zeros_like(d_logits_v))
                        d_logits_v.mul_(scale_c)

                        if needs_b_grad:
                            grad_bias[v_start:v_end].add_(d_logits_v.sum(dim=0))

                        d_logits_v_c = d_logits_v if compute_dtype == torch.float16 else d_logits_v.to(compute_dtype)
                        if needs_h_grad:
                            _addmm_fp32(grad_h_accum, d_logits_v_c, w_v)
                        if needs_w_grad:
                            _addmm_fp32(grad_weight[v_start:v_end], d_logits_v_c.t(), h_c_safe)

        return (
            grad_hidden.to(hidden_flat.dtype) if grad_hidden is not None else None,
            grad_weight.to(weight.dtype) if grad_weight is not None else None,
            grad_bias.to(bias.dtype) if grad_bias is not None else None,
            None, None, None, None, None
        )


class ChunkedLogProb(nn.Module):
    def __init__(
            self,
            chunk_size: int = 256,
            ignore_index: int = -100,
            vocab_chunk_size: Optional[int] = None,
    ):
        super().__init__()
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index
        self.vocab_chunk_size = vocab_chunk_size

    def forward(
            self,
            hidden_states: torch.Tensor,
            lm_head_weight: torch.Tensor,
            targets: torch.Tensor,
            lm_head_bias: Optional[torch.Tensor] = None,
            temperature: float = 1.0,
    ) -> torch.Tensor:
        vocab_size = lm_head_weight.ds_shape[0] if hasattr(lm_head_weight, "ds_shape") else lm_head_weight.size(0)
        mask = (targets != self.ignore_index) & (targets >= 0) & (targets < vocab_size)

        valid_log_probs = ChunkedLogProbFunction.apply(
            hidden_states[mask],
            lm_head_weight,
            lm_head_bias,
            targets[mask],
            self.chunk_size,
            self.ignore_index,
            temperature,
            self.vocab_chunk_size,
        )

        # 即使当前 rank 的 mask 全为 False (valid_log_probs 形状为 [0])，也必须保持 full_log_probs 连接到
        # ChunkedLogProbFunctionBackward，确保 backward 时所有 rank 同步触发 ZeRO-3 钩子，杜绝 NCCL 死锁
        return valid_log_probs.new_zeros(targets.shape).masked_scatter(mask, valid_log_probs)


class ChunkedLMLoss(nn.Module):
    def __init__(
            self,
            chunk_size: int = 256,
            ignore_index: int = -100,
    ):
        super().__init__()
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index

    def forward(
            self,
            hidden_states: torch.Tensor,
            lm_head_weight: torch.Tensor,
            labels: torch.Tensor,
            lm_head_bias: Optional[torch.Tensor] = None,
            loss_denom: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden_states.dim() == 3:
            if labels.dim() == 2 and labels.size(1) == hidden_states.size(1):
                hidden = hidden_states[:, :-1, :]
                shift_labels = labels[:, 1:]
            else:
                hidden = hidden_states
                shift_labels = labels
        else:
            hidden = hidden_states
            shift_labels = labels

        # 通过布尔掩码过滤有效 Token，避免对非连续切片调用 .reshape() 触发全量显存深拷贝
        vocab_size = lm_head_weight.ds_shape[0] if hasattr(lm_head_weight, "ds_shape") else lm_head_weight.size(0)
        mask = (shift_labels != self.ignore_index) & (shift_labels >= 0) & (shift_labels < vocab_size)
        hidden_filtered = hidden[mask]
        labels_filtered = shift_labels[mask]

        loss = ChunkedCrossEntropyFunction.apply(
            hidden_filtered,
            lm_head_weight,
            lm_head_bias,
            labels_filtered,
            self.chunk_size,
            self.ignore_index,
            loss_denom,
        )

        # 始终保持 loss 与主干 hidden 的 Autograd 梯度图连通，防止全 -100 微批次下梯度断连
        loss = loss + hidden.reshape(-1)[:0].sum().to(loss.dtype)
        return loss


class LMLoss(nn.Module):
    """
    llm loss
    """
    def __init__(
            self,
            ignore_index: int = -100,
    ):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
            self,
            logits: torch.Tensor,
            labels: torch.Tensor,
            loss_denom: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if labels.size(-1) == 0:
            if loss_denom is None:
                _get_global_valid_token_denom(torch.zeros((), dtype=torch.long, device=logits.device))
            return logits.reshape(-1)[:0].sum().float()
        shift_labels = F.pad(labels[..., 1:], (0, 1), value=self.ignore_index)
        logits = logits.reshape(-1, logits.shape[-1])
        targets = shift_labels.reshape(-1)
        vocab_size = logits.shape[-1]
        valid_mask = (targets != self.ignore_index) & (targets >= 0) & (targets < vocab_size)
        safe_targets = torch.where(valid_mask, targets, torch.full_like(targets, self.ignore_index))
        if loss_denom is not None:
            denom = loss_denom.to(device=logits.device, dtype=torch.float32).clamp(min=1e-8)
        else:
            denom = _get_global_valid_token_denom(valid_mask.sum())

        ce_loss_sum = F.cross_entropy(
            logits.float(),
            safe_targets,
            ignore_index=self.ignore_index,
            reduction="sum",
        )
        return ce_loss_sum / denom + logits.reshape(-1)[:0].sum().to(ce_loss_sum.dtype)


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable computation of log(1 - exp(x)) for x <= 0.
    Branches at -ln 2 ≈ -0.6931471805599453 to avoid catastrophic cancellation:
    - For x < -ln 2, exp(x) < 0.5, so 1 - exp(x) does not suffer cancellation; use log1p(-exp(x)).
    - For x >= -ln 2, exp(x) >= 0.5; use log(-expm1(x)) to preserve precision as expm1(x) avoids subtraction cancellation.
    """
    t = -0.6931471805599453
    t_tensor = x.new_tensor(t)
    cond = x < t_tensor
    x_left = torch.where(cond, x, t_tensor)
    x_right = torch.where(cond, t_tensor, x)
    return torch.where(cond, torch.log1p(-torch.exp(x_left)), torch.log(-torch.expm1(x_right)))


class DPOLoss(nn.Module):
    _SUPPORTED_LOSS_TYPES = ('dpo', 'ipo', 'orpo', 'simpo')

    def __init__(
            self,
            beta: float,
            label_smoothing: float = 0.0,
            ipo: bool = False,
            loss_type: str = 'dpo',
            simpo_gamma: float = 0.5
    ):
        super().__init__()
        if loss_type not in self._SUPPORTED_LOSS_TYPES:
            raise ValueError(
                f"Unsupported DPO loss_type: '{loss_type}'. "
                f"Expected one of {self._SUPPORTED_LOSS_TYPES}."
            )
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.loss_type = loss_type
        self.ipo = bool(ipo or loss_type == 'ipo') if loss_type in ('dpo', 'ipo') else False
        self.simpo_gamma = simpo_gamma
        if (self.loss_type in ('simpo', 'ipo') or self.ipo) and self.beta <= 0:
            raise ValueError(f"DPOLoss with loss_type='{self.loss_type}' (ipo={self.ipo}) requires beta > 0, got {self.beta}")

    @staticmethod
    def _masked_mean(
            losses: torch.Tensor,
            chosen_lengths: Optional[torch.Tensor],
            reject_lengths: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if chosen_lengths is not None and reject_lengths is not None:
            valid_pair = (chosen_lengths > 0) & (reject_lengths > 0)
            valid_losses = torch.where(valid_pair, losses, torch.zeros_like(losses))
            denom = _get_global_valid_token_denom(valid_pair.float().sum())
            return valid_losses.sum() / denom
        return losses.mean()

    def forward(
            self,
            policy_chosen_logps: torch.Tensor,
            policy_reject_logps: torch.Tensor,
            ref_chosen_logps: Optional[torch.Tensor] = None,
            ref_reject_logps: Optional[torch.Tensor] = None,
            policy_chosen_means: Optional[torch.Tensor] = None,
            policy_reject_means: Optional[torch.Tensor] = None,
            chosen_lengths: Optional[torch.Tensor] = None,
            reject_lengths: Optional[torch.Tensor] = None,
            ref_chosen_means: Optional[torch.Tensor] = None,
            ref_reject_means: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid_pair = (
            (chosen_lengths > 0) & (reject_lengths > 0)
            if (chosen_lengths is not None and reject_lengths is not None)
            else None
        )

        def _mask_input(t: torch.Tensor, fill_val: float = 0.0) -> torch.Tensor:
            if valid_pair is None:
                return t
            return torch.where(valid_pair, t, torch.full_like(t, fill_val))

        if self.loss_type in ('orpo', 'simpo'):
            if policy_chosen_means is None:
                if chosen_lengths is None:
                    raise ValueError(f"DPOLoss(loss_type='{self.loss_type}') requires policy_chosen_means or chosen_lengths")
                policy_chosen_means = policy_chosen_logps.float() / chosen_lengths.float().clamp(min=1.0)
            if policy_reject_means is None:
                if reject_lengths is None:
                    raise ValueError(f"DPOLoss(loss_type='{self.loss_type}') requires policy_reject_means or reject_lengths")
                policy_reject_means = policy_reject_logps.float() / reject_lengths.float().clamp(min=1.0)

        if self.loss_type == 'orpo':
            p_chosen = torch.clamp(_mask_input(policy_chosen_means.float(), -1.0), max=-1e-7)
            log_odds_chosen = p_chosen - log1mexp(p_chosen)

            p_reject = torch.clamp(_mask_input(policy_reject_means.float(), -1.0), max=-1e-7)
            log_odds_rejected = p_reject - log1mexp(p_reject)

            log_odds_ratio = log_odds_chosen - log_odds_rejected
            losses = self.beta * -F.logsigmoid(log_odds_ratio)
            return self._masked_mean(losses, chosen_lengths, reject_lengths)

        if self.loss_type == 'simpo':
            # SimPO: Simple Preference Optimization
            # Incorporates label_smoothing regularization
            pc_mean = _mask_input(policy_chosen_means.float())
            pr_mean = _mask_input(policy_reject_means.float())
            logits = (pc_mean - pr_mean) - (self.simpo_gamma / self.beta)
            losses = (
                -F.logsigmoid(self.beta * logits) * (1.0 - self.label_smoothing)
                - F.logsigmoid(-self.beta * logits) * self.label_smoothing
            )
            return self._masked_mean(losses, chosen_lengths, reject_lengths)

        policy_chosen_logps = _mask_input(policy_chosen_logps.float())
        policy_reject_logps = _mask_input(policy_reject_logps.float())
        ref_chosen_logps = _mask_input(ref_chosen_logps.float()) if ref_chosen_logps is not None else torch.zeros_like(policy_chosen_logps)
        ref_reject_logps = _mask_input(ref_reject_logps.float()) if ref_reject_logps is not None else torch.zeros_like(policy_reject_logps)

        pi_logratios = policy_chosen_logps - policy_reject_logps
        ref_logratios = ref_chosen_logps - ref_reject_logps
        logits = pi_logratios - ref_logratios

        if self.ipo:
            # IPO uses sequence-level log-prob differences; in code these are token-summed over the completion,
            # which makes the squared loss scale quadratically with completion length.
            # We therefore normalize by the number of completion tokens (average per token) to prevent squared loss explosion.
            if chosen_lengths is not None and reject_lengths is not None:
                chosen_avg_score = (policy_chosen_logps - ref_chosen_logps) / chosen_lengths.float().clamp(min=1.0)
                reject_avg_score = (policy_reject_logps - ref_reject_logps) / reject_lengths.float().clamp(min=1.0)
                ipo_delta = chosen_avg_score - reject_avg_score
            elif (policy_chosen_means is not None and ref_chosen_means is not None and
                  policy_reject_means is not None and ref_reject_means is not None):
                chosen_avg_score = _mask_input(policy_chosen_means.float()) - _mask_input(ref_chosen_means.float())
                reject_avg_score = _mask_input(policy_reject_means.float()) - _mask_input(ref_reject_means.float())
                ipo_delta = chosen_avg_score - reject_avg_score
            else:
                ipo_delta = logits

            losses = (ipo_delta - 1 / (2 * self.beta)) ** 2  # Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf
        else:
            # Eq. 3 https://ericmitchell.ai/cdpo.pdf; label_smoothing=0 gives original DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
            losses = (
                    -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
                    - F.logsigmoid(-self.beta * logits) * self.label_smoothing
            )

        return self._masked_mean(losses, chosen_lengths, reject_lengths)


class PPOLoss(nn.Module):
    """
    PPO (Proximal Policy Optimization) 损失函数。
    这个类统一计算 Actor 和 Value 的损失。
    """

    def __init__(
            self,
            clip_eps: float,
            vf_coef: float,
            huber_delta: float = 1.0,
            value_clip_eps: Optional[float] = None,
            value_loss_type: str = 'mse',
    ):
        """
        初始化PPO损失函数。
        :param clip_eps: PPO策略裁剪范围的epsilon值。
        :param vf_coef: 价值函数损失的系数。
        :param huber_delta: Huber Loss 的阈值（当 value_loss_type='huber' 时生效）。
        :param value_clip_eps: 价值函数裁剪范围的epsilon值。若为 None 则默认使用 clip_eps；若 <= 0 则禁用价值裁剪。
        :param value_loss_type: 价值函数损失类型，支持 'mse' 或 'huber'。
        """
        super().__init__()
        if value_loss_type not in ('mse', 'huber'):
            raise ValueError(f"Unsupported value_loss_type: '{value_loss_type}'. Expected 'mse' or 'huber'.")
        if huber_delta <= 0:
            raise ValueError(f"huber_delta must be > 0, got {huber_delta}")
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.huber_delta = huber_delta
        self.value_clip_eps = value_clip_eps if value_clip_eps is not None else clip_eps
        self.value_loss_type = value_loss_type

    def _compute_elementwise_vf_loss(self, pred_values: torch.Tensor, target_returns: torch.Tensor) -> torch.Tensor:
        if self.value_loss_type == 'huber':
            # 标准 Huber Loss：|x - y| < delta 区间恒为 0.5 * (x - y)^2，与 MSE 严格对齐且不受 delta 额外缩放
            return F.huber_loss(pred_values, target_returns, reduction='none', delta=self.huber_delta)
        # 标准 MSE Value Loss: 0.5 * (V - R)^2，与 Huber 二次区间的 0.5 系数严格对齐
        return 0.5 * ((pred_values - target_returns) ** 2)

    def forward(
            self,
            log_probs: torch.Tensor,
            old_log_probs: torch.Tensor,
            values: torch.Tensor,
            old_values: torch.Tensor,
            returns: torch.Tensor,
            advantages: torch.Tensor,
            mask: torch.Tensor,
            value_mask: Optional[torch.Tensor] = None
    ):
        """
        计算PPO的总损失、Actor损失和Value损失。

        :param log_probs: 当前策略的log probabilities, 形状: [batch_size, seq_len]
        :param old_log_probs: 生成rollout时的旧策略的log probabilities, 形状: [batch_size, seq_len]
        :param values: 当前评论家模型输出的价值, 形状: [batch_size, seq_len]
        :param old_values: 生成rollout时的旧价值, 形状: [batch_size, seq_len]
        :param returns: GAE计算出的回报, 形状: [batch_size, seq_len]
        :param advantages: GAE计算出的优势, 形状: [batch_size, seq_len]
        :param mask: 掩码，只计算生成部分的损失, 形状: [batch_size, seq_len]
        :return: (总损失, Actor损失, Value损失, Mean NLL)
        """
        if value_mask is None:
            value_mask = mask

        log_probs = log_probs.float()
        old_log_probs = old_log_probs.float()
        values = values.float()
        old_values = old_values.float()
        returns = returns.float()
        advantages = advantages.float()
        mask = mask.float()
        value_mask = value_mask.float()

        value_valid_bool = value_mask.bool()
        safe_values = torch.where(value_valid_bool, values, torch.zeros_like(values))
        safe_old_values = torch.where(value_valid_bool, old_values, torch.zeros_like(old_values))
        safe_returns = torch.where(value_valid_bool, returns, torch.zeros_like(returns))

        if self.value_clip_eps is not None and self.value_clip_eps > 0:
            values_clipped = safe_old_values + torch.clamp(safe_values - safe_old_values, -self.value_clip_eps, self.value_clip_eps)
            vf_loss_unclipped = self._compute_elementwise_vf_loss(safe_values, safe_returns)
            vf_loss_clipped = self._compute_elementwise_vf_loss(values_clipped, safe_returns)
            value_loss = torch.max(vf_loss_unclipped, vf_loss_clipped)
        else:
            value_loss = self._compute_elementwise_vf_loss(safe_values, safe_returns)

        # Apply mask and average (MSE 与 Huber 内部均已包含 0.5 系数，外层无需重复乘 0.5)
        value_denom = _get_global_valid_token_denom(value_valid_bool.float().sum())
        value_loss = torch.where(value_valid_bool, value_loss, torch.zeros_like(value_loss)).sum() / value_denom
        value_loss = value_loss * self.vf_coef

        # Actor Loss (策略损失)
        # 计算新旧策略的概率比 r_t = exp(log_prob_new - log_prob_old)
        # 先按有效掩码清零非动作位置并做安全截断，杜绝 exp 溢出及 inf * 0.0 = NaN
        valid_bool = mask.bool()
        safe_advantages = torch.where(valid_bool, advantages, torch.zeros_like(advantages))
        log_ratio = torch.where(valid_bool, log_probs - old_log_probs, torch.zeros_like(log_probs))
        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)

        # PPO裁剪替代目标（Clipped Surrogate Objective）
        # surr1 形状: [batch_size, seq_len]
        surr1 = ratio * safe_advantages
        # surr2 形状: [batch_size, seq_len]
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * safe_advantages

        # 取两者中较小的一个，并加负号（因为我们要最大化这个目标，所以最小化它的负值）
        # 我们只关心生成部分（由mask标记）的损失
        per_token_surr = torch.where(valid_bool, torch.min(surr1, surr2), torch.zeros_like(surr1))
        actor_denom = _get_global_valid_token_denom(mask.float().sum())
        actor_loss = -torch.sum(per_token_surr) / actor_denom

        # 总损失
        total_loss = actor_loss + value_loss

        with torch.no_grad():
            # 计算近似KL散度
            approx_kl_per_token = torch.where(valid_bool, (ratio - 1.0) - log_ratio, torch.zeros_like(log_ratio))
            approx_kl = torch.sum(approx_kl_per_token) / mask.sum().clamp(min=1.0)

            # 计算裁剪比例：只有 A>0 且 r>1+eps，或者 A<0 且 r<1-eps 时才真正触发有效截断
            clipped = ((safe_advantages > 0) & ratio.gt(1.0 + self.clip_eps)) | \
                      ((safe_advantages < 0) & ratio.lt(1.0 - self.clip_eps))
            clip_frac = torch.sum(clipped.float() * mask) / mask.sum().clamp(min=1.0)

            safe_log_probs = torch.where(valid_bool, log_probs, torch.zeros_like(log_probs))
            mean_nll = -torch.sum(safe_log_probs) / mask.sum().clamp(min=1.0)

        return total_loss, actor_loss, value_loss, approx_kl, clip_frac, mean_nll


class GRPOLoss(nn.Module):
    def __init__(
            self,
            beta: float,
            clip_eps_low: float,
            clip_eps_high: Optional[float] = None,
            delta: Optional[float] = None,
            importance_sampling_level: str = 'token',
            loss_type: str = 'grpo',
            sapo_temperature_pos: float = 1.0,
            sapo_temperature_neg: float = 1.0,
            vespo_k_pos: float = 2.0,
            vespo_lambda_pos: float = 3.0,
            vespo_k_neg: float = 3.0,
            vespo_lambda_neg: float = 2.0,
            use_bias_correction_kl: bool = True,
    ):
        super().__init__()

        self.beta = beta
        self.clip_eps_low = clip_eps_low
        if loss_type == "cispo":
            # CISPO 中 clip_eps_high 代表重要性采样比率的绝对截断上界 (ScaleRL 推荐值为 5.0)
            # 若未显式传入或沿用了传统 GRPO 默认的相对偏移量 (<= 1.0)，自动重设为 5.0
            if clip_eps_high is None or clip_eps_high <= 1.0:
                self.clip_eps_high = 5.0
            else:
                self.clip_eps_high = clip_eps_high
        else:
            self.clip_eps_high = clip_eps_high if clip_eps_high is not None else clip_eps_low
        if (
            delta is not None
            and loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]
            and delta < 1.0 + self.clip_eps_high
        ):
            raise ValueError(
                f"Dual-Clip delta ({delta}) must be >= 1.0 + clip_eps_high ({1.0 + self.clip_eps_high}) "
                f"for loss_type='{loss_type}'"
            )
        self.delta = delta
        self.importance_sampling_level = importance_sampling_level
        self.loss_type = loss_type

        if loss_type == "sapo":
            if sapo_temperature_pos <= 0 or sapo_temperature_neg <= 0:
                raise ValueError(
                    f"SAPO temperatures must be > 0, got pos={sapo_temperature_pos}, neg={sapo_temperature_neg}"
                )
        self.sapo_temperature_pos = sapo_temperature_pos
        self.sapo_temperature_neg = sapo_temperature_neg
        self.vespo_k_pos = vespo_k_pos
        self.vespo_lambda_pos = vespo_lambda_pos
        self.vespo_k_neg = vespo_k_neg
        self.vespo_lambda_neg = vespo_lambda_neg
        self.use_bias_correction_kl = use_bias_correction_kl

    @staticmethod
    @torch.no_grad()
    def get_gamma_weights(
            advantages: torch.Tensor,
            log_ratio_per_token: torch.Tensor,
            mask: torch.Tensor,
            k_pos: float,
            lambda_pos: float,
            k_neg: float,
            lambda_neg: float,
    ) -> torch.Tensor:
        advantages = advantages.float()
        log_ratio_per_token = log_ratio_per_token.float()
        mask = mask.float()

        lower_clamp = math.log(1e-8)
        log_ratio_clamped = torch.clamp(log_ratio_per_token, -20.0, 20.0)
        seq_log_ratio = torch.sum(log_ratio_clamped * mask, dim=-1, keepdim=True)

        log_w_seq = torch.clamp(seq_log_ratio, lower_clamp, 20.0)
        w_seq = torch.exp(log_w_seq)

        # 确保 advantages 为序列级标量 (B, 1)，消除逐 token 或高维 advantages 造成的张量维度广播错误
        if advantages.dim() >= 2 and advantages.size(-1) > 1:
            mask_sum = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            adv_seq = (advantages * mask).sum(dim=-1, keepdim=True) / mask_sum
        elif advantages.dim() == 1:
            adv_seq = advantages.unsqueeze(-1)
        else:
            adv_seq = advantages

        is_nonneg_adv = adv_seq >= 0
        k_seq = torch.where(
            is_nonneg_adv,
            torch.tensor(k_pos, device=advantages.device),
            torch.tensor(k_neg, device=advantages.device)
        )
        lambda_seq = torch.where(
            is_nonneg_adv,
            torch.tensor(lambda_pos, device=advantages.device),
            torch.tensor(lambda_neg, device=advantages.device)
        ).clamp(min=1e-4)

        # log(φ(w)) = λ + k × log(w) - λ × w
        log_phi = lambda_seq + k_seq * log_w_seq - lambda_seq * w_seq
        phi_seq = torch.exp(log_phi).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)

        return phi_seq  # (B, 1)

    def forward(
            self,
            log_probs: torch.Tensor,
            old_log_probs: torch.Tensor,
            ref_log_probs: torch.Tensor,
            completion_mask: torch.Tensor,
            advantages: torch.Tensor,
            completion_len: int,
            avg_tokens_per_micro_batch: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        log_probs = log_probs.float()
        old_log_probs = old_log_probs.float()
        if ref_log_probs is not None:
            ref_log_probs = ref_log_probs.float()
        completion_mask = completion_mask.float()
        advantages = advantages.float()

        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(-1)

        valid_bool = completion_mask.bool()
        safe_advantages = torch.where(valid_bool, advantages, torch.zeros_like(log_probs))
        safe_log_probs = torch.where(valid_bool, log_probs, torch.zeros_like(log_probs))
        log_ratio = torch.where(valid_bool, log_probs - old_log_probs, torch.zeros_like(log_probs))
        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        if self.importance_sampling_level == "sequence":
            log_importance_weights = log_ratio.sum(-1, keepdim=True) / completion_mask.sum(-1, keepdim=True).clamp(min=1.0)
            log_importance_weights = torch.clamp(log_importance_weights, min=-20.0, max=20.0)
        else:
            log_importance_weights = log_ratio

        raw_coef = torch.exp(log_importance_weights)
        coef_1 = raw_coef

        if self.beta != 0.0 and ref_log_probs is not None:
            ref_log_ratio = torch.where(valid_bool, ref_log_probs - log_probs, torch.zeros_like(log_probs))
            ref_log_ratio = torch.clamp(ref_log_ratio, min=-20.0, max=20.0)
            per_token_kl = torch.where(
                valid_bool,
                torch.exp(ref_log_ratio) - ref_log_ratio - 1.0,
                torch.zeros_like(log_probs),
            )
            if self.use_bias_correction_kl:
                if self.delta is not None:
                    kl_upper = self.delta
                elif self.loss_type == "cispo":
                    kl_upper = self.clip_eps_high
                else:
                    kl_upper = 1.0 + self.clip_eps_high
                per_token_kl = per_token_kl * torch.clamp(coef_1.detach(), max=kl_upper)
        else:
            per_token_kl = None

        if self.loss_type == "cispo":
            clamped_ratios = torch.clamp(coef_1, max=self.clip_eps_high).detach()
            per_token_loss = -clamped_ratios * safe_advantages * safe_log_probs

        elif self.loss_type == "sapo":
            temperatures = torch.where(
                safe_advantages > 0,
                torch.tensor(self.sapo_temperature_pos, device=safe_advantages.device),
                torch.tensor(self.sapo_temperature_neg, device=safe_advantages.device)
            )
            soft_coef_1 = torch.sigmoid(temperatures * (coef_1 - 1)) * 4 / temperatures
            per_token_loss = -soft_coef_1 * safe_advantages

        elif self.loss_type == "vespo":
            phi_seq = self.get_gamma_weights(
                advantages=safe_advantages,
                log_ratio_per_token=log_ratio,
                mask=completion_mask,
                k_pos=self.vespo_k_pos,
                lambda_pos=self.vespo_lambda_pos,
                k_neg=self.vespo_k_neg,
                lambda_neg=self.vespo_lambda_neg
            )
            per_token_loss = -phi_seq * safe_advantages * safe_log_probs

        elif self.loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
            coef_2 = torch.clamp(raw_coef, 1 - self.clip_eps_low, 1 + self.clip_eps_high)
            if self.delta is not None:
                coef_1 = torch.clamp(raw_coef, max=self.delta)
            else:
                coef_1 = raw_coef

            per_token_loss1 = coef_1 * safe_advantages
            per_token_loss2 = coef_2 * safe_advantages
            per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        if self.beta != 0.0 and per_token_kl is not None:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        masked_loss = torch.where(valid_bool, per_token_loss, torch.zeros_like(completion_mask))

        seq_token_counts = completion_mask.sum(-1)

        if self.loss_type in ["grpo", "sapo"]:
            valid_seq_denom = _get_global_valid_token_denom((seq_token_counts > 0).float().sum())
            loss = (masked_loss.sum(-1) / seq_token_counts.clamp(min=1.0)).sum() / valid_seq_denom
        elif self.loss_type in ["bnpo", "cispo", "dapo", "vespo"]:
            # 无论 token 级还是 sequence 级 IS，per_token_loss 均可能因 log_probs、per_token_kl 或 2D advantages 具有 [B, T] 维度，必须屏蔽 Padding
            if avg_tokens_per_micro_batch is not None and avg_tokens_per_micro_batch > 0:
                loss = masked_loss.sum() / avg_tokens_per_micro_batch
            else:
                loss = masked_loss.sum() / _get_global_valid_token_denom(completion_mask.sum())
        elif self.loss_type == "dr_grpo":
            completion_len = max(completion_len, 1)
            loss = masked_loss.sum() / max(masked_loss.size(0) * completion_len, 1)
        elif self.loss_type == "luspo":
            valid_seq_denom = _get_global_valid_token_denom((seq_token_counts > 0).float().sum())
            loss = masked_loss.sum(dim=-1).sum() / valid_seq_denom
        else:
            valid_seq_denom = _get_global_valid_token_denom((seq_token_counts > 0).float().sum())
            loss = (masked_loss.sum(-1) / seq_token_counts.clamp(min=1.0)).sum() / valid_seq_denom

        with torch.no_grad():
            if self.loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
                is_clipped = (
                    ((safe_advantages > 0) & (raw_coef > 1 + self.clip_eps_high)) |
                    ((safe_advantages < 0) & (raw_coef < 1 - self.clip_eps_low))
                )
                if self.delta is not None:
                    is_clipped = is_clipped | ((safe_advantages != 0) & (raw_coef > self.delta))
            elif self.loss_type == "cispo":
                is_clipped = (raw_coef > self.clip_eps_high) & (safe_advantages != 0)
            else:
                # sapo / vespo 使用软门控而非硬截断，此处统计比率越界比例作为 off-policy 漂移监控指标
                is_clipped = (
                    ((safe_advantages > 0) & (raw_coef > 1 + self.clip_eps_high)) |
                    ((safe_advantages < 0) & (raw_coef < 1 - self.clip_eps_low))
                )
            clip_frac = (is_clipped.float() * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)

        return loss, clip_frac


class MOPDLoss(nn.Module):
    """
    多教师在线策略蒸馏 (Multi-Teacher On-Policy Distillation, MOPD) 损失函数。

    支持三种核心在线蒸馏目标，并原生兼容可选混合 RL 优势与参考模型 KL 正则：
    1. 'reverse_kl': MiMo-V2-Flash / NeMo-RL 标准 Token 级蒸馏优势 + PPO/GRPO 截断替代目标；
    2. 'k3_kl': 非负 Schulman K3 散度目标（直接反传不含分数函数项，期望梯度等价于方差缩减后的前向 KL，受 forward_kl_max_ratio 上界保护）；
    3. 'forward_kl': 基于学生在线采样的截断重要性加权前向 KL (Weighted NLL)。
    """
    _SUPPORTED_DISTILL_TYPES = ('reverse_kl', 'k3_kl', 'forward_kl')

    def __init__(
            self,
            distill_loss_type: str = 'reverse_kl',
            distill_coef: float = 1.0,
            clip_eps_low: float = 0.2,
            clip_eps_high: Optional[float] = 0.28,
            importance_sampling_level: str = 'token',
            loss_agg_mode: str = 'token_mean',
            forward_kl_max_ratio: float = 5.0,
            ref_kl_beta: float = 0.0,
            use_bias_correction_kl: bool = True,
    ):
        super().__init__()
        if distill_loss_type not in self._SUPPORTED_DISTILL_TYPES:
            raise ValueError(
                f"Unsupported MOPDLoss distill_loss_type: '{distill_loss_type}'. "
                f"Expected one of {self._SUPPORTED_DISTILL_TYPES}."
            )
        if importance_sampling_level not in ('token', 'sequence'):
            raise ValueError(
                f"Unsupported importance_sampling_level: '{importance_sampling_level}'. "
                "Expected 'token' or 'sequence'."
            )
        if loss_agg_mode not in ('token_mean', 'seq_mean_token_mean'):
            raise ValueError(
                f"Unsupported loss_agg_mode: '{loss_agg_mode}'. "
                "Expected 'token_mean' or 'seq_mean_token_mean'."
            )
        if clip_eps_low < 0:
            raise ValueError(f"clip_eps_low must be >= 0, got {clip_eps_low}")
        if clip_eps_high is not None and clip_eps_high < 0:
            raise ValueError(f"clip_eps_high must be >= 0, got {clip_eps_high}")
        if forward_kl_max_ratio <= 0:
            raise ValueError(f"forward_kl_max_ratio must be > 0, got {forward_kl_max_ratio}")
        if ref_kl_beta < 0:
            raise ValueError(f"ref_kl_beta must be >= 0, got {ref_kl_beta}")

        self.distill_loss_type = distill_loss_type
        self.distill_coef = distill_coef
        self.clip_eps_low = clip_eps_low
        self.clip_eps_high = clip_eps_high if clip_eps_high is not None else clip_eps_low
        self.importance_sampling_level = importance_sampling_level
        self.loss_agg_mode = loss_agg_mode
        self.forward_kl_max_ratio = forward_kl_max_ratio
        self.ref_kl_beta = ref_kl_beta
        self.use_bias_correction_kl = use_bias_correction_kl

    def forward(
            self,
            log_probs: torch.Tensor,
            old_log_probs: torch.Tensor,
            teacher_log_probs: torch.Tensor,
            completion_mask: torch.Tensor,
            distill_advantages: Optional[torch.Tensor] = None,
            rl_advantages: Optional[torch.Tensor] = None,
            sample_weights: Optional[torch.Tensor] = None,
            ref_log_probs: Optional[torch.Tensor] = None,
            avg_tokens_per_micro_batch: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_probs = log_probs.float()
        old_log_probs = old_log_probs.float()
        teacher_log_probs = teacher_log_probs.float()
        completion_mask = completion_mask.float()
        if ref_log_probs is not None:
            ref_log_probs = ref_log_probs.float()

        valid_bool = completion_mask.bool()
        teacher_valid = valid_bool & torch.isfinite(teacher_log_probs)
        safe_teacher_log_probs = torch.where(teacher_valid, teacher_log_probs, torch.zeros_like(teacher_log_probs))
        safe_log_probs = torch.where(valid_bool, log_probs, torch.zeros_like(log_probs))
        log_ratio = torch.where(valid_bool, log_probs - old_log_probs, torch.zeros_like(log_probs))
        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)

        if self.importance_sampling_level == 'sequence':
            seq_log_iw = log_ratio.sum(-1, keepdim=True) / completion_mask.sum(-1, keepdim=True).clamp(min=1.0)
            seq_log_iw = torch.clamp(seq_log_iw, min=-20.0, max=20.0)
            # GSPO-token 直通写法：前向值与截断保持序列级比率 s_b，反向梯度仍沿各 Token 自身 log_probs 回传，
            # 防止逐 Token 蒸馏/PRM 优势在 sequence IS 下坍缩为序列均值
            log_iw = torch.where(
                valid_bool,
                (safe_log_probs - safe_log_probs.detach()) + seq_log_iw.detach(),
                torch.zeros_like(log_probs),
            )
        else:
            log_iw = log_ratio

        raw_coef = torch.exp(log_iw)
        use_clip = (self.clip_eps_low > 0.0) or (self.clip_eps_high > 0.0)
        coef_clipped = (
            torch.clamp(raw_coef, 1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)
            if use_clip
            else raw_coef
        )

        if sample_weights is None:
            w_sample = torch.ones((log_probs.size(0), 1), dtype=torch.float32, device=log_probs.device)
        else:
            w_sample = sample_weights.float().view(-1, 1)

        if rl_advantages is not None:
            rl_adv = rl_advantages.float()
            if rl_adv.dim() == 1:
                rl_adv = rl_adv.unsqueeze(-1)
        else:
            rl_adv = None

        pg_adv_for_clip: Optional[torch.Tensor] = None

        if self.distill_loss_type == 'reverse_kl':
            if distill_advantages is None:
                raw_diff = torch.where(teacher_valid, safe_teacher_log_probs - old_log_probs, torch.zeros_like(log_probs))
                d_adv = raw_diff.detach() * w_sample * self.distill_coef
            else:
                d_adv = distill_advantages.float()
                if d_adv.dim() == 1:
                    d_adv = d_adv.unsqueeze(-1)

            total_adv = d_adv + rl_adv if rl_adv is not None else d_adv
            safe_adv = torch.where(valid_bool, total_adv, torch.zeros_like(log_probs))
            if use_clip:
                per_token_loss = -torch.min(raw_coef * safe_adv, coef_clipped * safe_adv)
            else:
                per_token_loss = -(raw_coef * safe_adv)
            pg_adv_for_clip = safe_adv

        elif self.distill_loss_type == 'k3_kl':
            k3_max_ratio = max(self.forward_kl_max_ratio, 1.0)
            k3_max_log_ratio = math.log(k3_max_ratio)
            teacher_log_ratio = torch.where(
                teacher_valid,
                safe_teacher_log_probs - log_probs,
                torch.zeros_like(log_probs),
            )
            teacher_log_ratio = torch.clamp(teacher_log_ratio, min=-20.0, max=100.0)
            # 对 r > r_max 做 C^1 连续线性延拓：非负、凸且处处可导，既防止 exp 爆炸又保留封顶梯度 (k3_max_ratio - 1)
            r_clamped = torch.clamp(teacher_log_ratio, max=k3_max_log_ratio)
            r_excess = (teacher_log_ratio - k3_max_log_ratio).clamp(min=0.0)
            k3_val = (torch.exp(r_clamped) - r_clamped - 1.0) + (k3_max_ratio - 1.0) * r_excess
            per_token_teacher_k3 = torch.where(
                teacher_valid,
                k3_val,
                torch.zeros_like(log_probs),
            )
            if self.use_bias_correction_kl:
                kl_upper = 1.0 + self.clip_eps_high if use_clip else 5.0
                per_token_teacher_k3 = per_token_teacher_k3 * torch.clamp(raw_coef.detach(), max=kl_upper)
            per_token_loss = self.distill_coef * w_sample * per_token_teacher_k3

            if rl_adv is not None:
                safe_rl_adv = torch.where(valid_bool, rl_adv, torch.zeros_like(log_probs))
                rl_loss = -torch.min(raw_coef * safe_rl_adv, coef_clipped * safe_rl_adv) if use_clip else -(raw_coef * safe_rl_adv)
                per_token_loss = per_token_loss + rl_loss
                pg_adv_for_clip = safe_rl_adv

        elif self.distill_loss_type == 'forward_kl':
            iw_teacher_log = torch.where(
                teacher_valid,
                safe_teacher_log_probs - old_log_probs,
                torch.zeros_like(log_probs),
            )
            iw_teacher_log = torch.clamp(iw_teacher_log, min=-20.0, max=20.0)
            iw_teacher = torch.where(
                teacher_valid,
                torch.clamp(torch.exp(iw_teacher_log), max=self.forward_kl_max_ratio),
                torch.zeros_like(log_probs),
            ).detach()
            per_token_loss = -self.distill_coef * w_sample * iw_teacher * safe_log_probs

            if rl_adv is not None:
                safe_rl_adv = torch.where(valid_bool, rl_adv, torch.zeros_like(log_probs))
                rl_loss = -torch.min(raw_coef * safe_rl_adv, coef_clipped * safe_rl_adv) if use_clip else -(raw_coef * safe_rl_adv)
                per_token_loss = per_token_loss + rl_loss
                pg_adv_for_clip = safe_rl_adv
        else:
            raise ValueError(f"Unknown distill_loss_type: {self.distill_loss_type}")

        if self.ref_kl_beta != 0.0 and ref_log_probs is not None:
            ref_log_ratio = torch.where(valid_bool, ref_log_probs - log_probs, torch.zeros_like(log_probs))
            ref_log_ratio = torch.clamp(ref_log_ratio, min=-20.0, max=20.0)
            per_token_ref_kl = torch.where(
                valid_bool,
                torch.exp(ref_log_ratio) - ref_log_ratio - 1.0,
                torch.zeros_like(log_probs),
            )
            if self.use_bias_correction_kl:
                kl_upper = 1.0 + self.clip_eps_high if use_clip else 5.0
                per_token_ref_kl = per_token_ref_kl * torch.clamp(raw_coef.detach(), max=kl_upper)
            per_token_loss = per_token_loss + self.ref_kl_beta * per_token_ref_kl

        masked_loss = torch.where(valid_bool, per_token_loss, torch.zeros_like(completion_mask))
        seq_token_counts = completion_mask.sum(-1)

        if self.loss_agg_mode == 'seq_mean_token_mean':
            valid_seq_denom = _get_global_valid_token_denom((seq_token_counts > 0).float().sum())
            loss = (masked_loss.sum(-1) / seq_token_counts.clamp(min=1.0)).sum() / valid_seq_denom
        else:
            if avg_tokens_per_micro_batch is not None and avg_tokens_per_micro_batch > 0:
                loss = masked_loss.sum() / avg_tokens_per_micro_batch
            else:
                loss = masked_loss.sum() / _get_global_valid_token_denom(completion_mask.sum())

        # 保持计算图与 log_probs 连通，防止单卡全空 mask 导致 ZeRO-3 反向梯度断连
        loss = loss + log_probs.reshape(-1)[:0].sum().to(loss.dtype)

        with torch.no_grad():
            mask_denom = completion_mask.sum().clamp(min=1.0)
            teacher_denom = teacher_valid.float().sum().clamp(min=1.0)
            t_log_ratio = torch.where(teacher_valid, safe_teacher_log_probs - log_probs, torch.zeros_like(log_probs))
            t_log_ratio = torch.clamp(t_log_ratio, min=-20.0, max=20.0)
            teacher_kl_per_token = torch.where(
                teacher_valid,
                torch.exp(t_log_ratio) - t_log_ratio - 1.0,
                torch.zeros_like(log_probs),
            )
            teacher_kl = teacher_kl_per_token.sum() / teacher_denom

            if pg_adv_for_clip is not None and use_clip:
                is_clipped = (
                    ((pg_adv_for_clip > 0) & (raw_coef > 1.0 + self.clip_eps_high)) |
                    ((pg_adv_for_clip < 0) & (raw_coef < 1.0 - self.clip_eps_low))
                )
                clip_frac = (is_clipped.float() * completion_mask).sum() / mask_denom
            else:
                clip_frac = torch.zeros((), device=log_probs.device, dtype=torch.float32)

        return loss, clip_frac, teacher_kl