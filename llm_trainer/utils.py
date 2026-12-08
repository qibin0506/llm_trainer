from typing import Union, List, Optional, Tuple, Dict, Any
from dataclasses import asdict
from contextlib import nullcontext
import random

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

from .tools import TrainerTools
from .log import Logger
from .train_configs import DsConfig, DsZeROConfig, DataLoaderConfig


default_seed = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device_type = TrainerTools().parallel.device_type

    if device_type == 'mlu':
        torch.mlu.manual_seed(seed)
        torch.mlu.manual_seed_all(seed)
    elif device_type == 'npu':
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)
    elif device_type == 'mps':
        torch.mps.manual_seed(seed)


def _resolve_pad_token_id() -> int:
    tokenizer = TrainerTools().tokenizer
    if tokenizer.pad is not None:
        return tokenizer.pad
    if tokenizer.end is not None:
        return tokenizer.end
    return 0


def autocast(device_type):
    if device_type == 'cpu':
        return nullcontext()
    if TrainerTools().use_amp:
        return torch.autocast(
            device_type=device_type,
            dtype=get_dtype(),
            enabled=True,
            cache_enabled=None
        )
    else:
        return nullcontext()


def get_dtype():
    compute_dtype = TrainerTools().compute_dtype
    if compute_dtype == 'bf16':
        dtype = torch.bfloat16
    elif compute_dtype == 'fp16':
        dtype = torch.float16
    elif compute_dtype == 'fp32':
        dtype = torch.float32
    elif is_bf16_supported():
        dtype = torch.bfloat16
    elif is_fp16_supported():
        dtype = torch.float16
    else:
        dtype = torch.float32

    return dtype


def is_bf16_supported(device: Optional[Union[str, torch.device, torch.Tensor]] = None):
    if device is not None:
        if isinstance(device, torch.Tensor):
            device_type = device.device.type
        elif isinstance(device, torch.device):
            device_type = device.type
        else:
            device_type = str(device).split(':')[0]
    else:
        try:
            device_type = TrainerTools().parallel.device_type
        except Exception:
            if torch.cuda.is_available():
                device_type = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device_type = 'mps'
            elif hasattr(torch, 'mlu') and torch.mlu.is_available():
                device_type = 'mlu'
            elif hasattr(torch, 'npu') and torch.npu.is_available():
                device_type = 'npu'
            else:
                device_type = 'cpu'

    if device_type == 'cuda':
        if hasattr(torch.cuda, 'is_bf16_supported'):
            try:
                return torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                try:
                    return torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
                except Exception:
                    return False
        else:
            try:
                device_cap = torch.cuda.get_device_capability()
                return device_cap[0] >= 8
            except Exception:
                return False

    if device_type == 'mlu':
        if hasattr(torch, 'mlu') and hasattr(torch.mlu, 'is_bf16_supported'):
            return torch.mlu.is_bf16_supported()
        return False

    if device_type == 'npu':
        return True

    if device_type == 'mps':
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return True

    return False


def is_fp16_supported():
    device_type = TrainerTools().parallel.device_type

    if device_type == 'cuda':
        return True

    if device_type == 'mlu':
        return True

    if device_type == 'npu':
        return True

    if device_type == 'mps':
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return True

    return False


def empty_cache(device: Optional[Union[str, torch.device]] = None):
    if device is not None:
        dev = torch.device(device) if isinstance(device, str) else device
        device_type = dev.type
    else:
        dev = None
        device_type = TrainerTools().parallel.device_type

    if device_type == 'npu' and hasattr(torch, 'npu') and torch.npu.is_available():
        if dev is not None and dev.index is not None:
            with torch.npu.device(dev):
                torch.npu.empty_cache()
        else:
            torch.npu.empty_cache()
    elif device_type == 'mlu' and hasattr(torch, 'mlu') and torch.mlu.is_available():
        if dev is not None and dev.index is not None:
            with torch.mlu.device(dev):
                torch.mlu.empty_cache()
        else:
            torch.mlu.empty_cache()
    elif device_type == 'mps' and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device_type == 'cuda' and torch.cuda.is_available():
        if dev is not None and dev.index is not None:
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()


def create_doc_boundary_mask(
        input_ids: torch.Tensor,
        dtype: torch.dtype
) -> torch.Tensor:
    """
    根据文档结束符 (eot) 的位置，创建一个 attention mask 来阻止跨文档的注意力。

    这个函数生成的 mask 会阻止一个 token 关注 (attend to) 属于前面文档的 tokens。
    例如，对于输入 `[[1, 2, eot, 3, 4, eot]]`，
    tokens `3` 和 `4` 将无法关注 `1`, `2`, 和第一个 `eot`。

    Args:
        input_ids (torch.Tensor): 输入的 token ID 张量，形状为 (bsz, seq_len)。
        dtype (torch.dtype): 数据类型。

    Returns:
        torch.Tensor: 符合 attention 机制要求的 mask 张量，
                      形状为 (bsz, 1, seq_len, seq_len)。
                      值为 -inf 的位置表示被屏蔽，值为 0 的位置表示允许注意力。
    """
    # 获取 batch size 和 sequence length
    bsz, seq_len = input_ids.shape
    if seq_len == 0:
        return torch.empty((bsz, 1, 0, 0), device=input_ids.device, dtype=dtype)

    # 1. 确定每个 eot_token 的位置
    # is_eot 是一个布尔张量，形状为 (bsz, seq_len)
    end_id = TrainerTools().tokenizer.end
    if end_id is None:
        is_eot = torch.zeros_like(input_ids, dtype=torch.bool)
    else:
        is_eot = (input_ids == end_id)

    # 2. 为每个 token 分配一个文档 ID
    # 我们使用 cumsum (累加和) 来创建递增的文档 ID。一个 token 所属的文档 ID，
    # 取决于它前面有多少个 eot。
    # 示例:
    # input_ids:        [[1, 2, 3, eot, 4, 5, eot]]
    # is_eot:           [F, F, F, T, F, F, T] -> [0, 0, 0, 1, 0, 0, 1]
    # doc_ids_ending:   [0, 0, 0, 1, 1, 1, 2] (cumsum 的结果)
    # doc_ids:          [0, 0, 0, 0, 1, 1, 1] (向右移位后的结果)
    # 这个结果正确地将文档 0 分配给了前四个 token，将文档 1 分配给了后三个 token。
    doc_ids_ending = torch.cumsum(is_eot, dim=-1)
    doc_ids = F.pad(doc_ids_ending[:, :-1], (1, 0), value=0)

    # 3. 通过比较 query 和 key 的文档 ID 来创建 mask
    # 我们的目标是：当 query token 所在的文档 ID 大于 key token 所在的文档 ID 时，进行屏蔽。
    # query_doc_ids 形状: (bsz, seq_len, 1)
    # key_doc_ids 形状:   (bsz, 1, seq_len)
    query_doc_ids = doc_ids.unsqueeze(2)
    key_doc_ids = doc_ids.unsqueeze(1)
    doc_mask = (query_doc_ids != key_doc_ids)

    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), device=input_ids.device, dtype=torch.bool),
        diagonal=1
    ).unsqueeze(0)  # (1, seq_len, seq_len)

    # 利用 PyTorch 的广播机制，`query_doc_ids > key_doc_ids` 会创建一个
    # 形状为 (bsz, seq_len, seq_len) 的布尔张量。
    # 当 query 的文档 ID 大于 key 的文档 ID 时，值为 True，这正是我们需要屏蔽的位置。
    boundary_mask = doc_mask | causal_mask

    # 4. 将布尔 mask 转换为 attention 机制所需的浮点数 mask (-inf 和 0)
    final_mask = torch.zeros((bsz, seq_len, seq_len), device=input_ids.device, dtype=dtype)
    final_mask.masked_fill_(boundary_mask, torch.finfo(dtype).min)

    # 5. 增加一个维度以匹配 attention head 的输入要求 (bsz, num_heads, seq_len, seq_len)
    #    这里我们只生成一个 mask，它可以被广播到所有的 head。
    return final_mask.unsqueeze(1)


def generate_position_ids(input_ids: torch.Tensor):
    """
    为打包序列生成 position_ids 张量。

    参数:
      input_ids (torch.Tensor): 输入的 token ID 张量 (batch_size, sequence_length)。
      end_of_text_id (int): 代表文本结束的特殊 token ID。

    返回:
      torch.Tensor: 生成的 position_ids 张量。
    """
    # 获取输入张量的形状
    batch_size, seq_length = input_ids.shape
    if seq_length == 0:
        return torch.empty_like(input_ids, dtype=torch.long)

    indices = torch.arange(seq_length, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    reset_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    reset_mask[:, 0] = True
    end_id = TrainerTools().tokenizer.end
    if seq_length > 1 and end_id is not None:
        reset_mask[:, 1:] = (input_ids[:, :-1] == end_id)

    last_reset_idx = torch.cummax(torch.where(reset_mask, indices, 0), dim=1).values
    return indices - last_reset_idx


def calc_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """
    根据 attention_mask 计算 position_ids，主要用于 Left Padding 场景。
    mask: [0, 0, 1, 1, 1] -> position_ids: [0, 0, 0, 1, 2]
    """
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    return position_ids


def repeat_image_tok(
        tokens: torch.Tensor,
        tokens_per_image: Optional[int],
        attention_mask: Optional[torch.Tensor] = None,
        image_tok: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    # tokens_per_image=3 -> <image>...xxxx -> <image><image><image>...xxx
    if image_tok is None:
        image_tok = TrainerTools().tokenizer.image
    if image_tok is None or tokens_per_image is None or tokens_per_image <= 1:
        return tokens, attention_mask
    mask = (tokens == image_tok)
    if not mask.any():
        return tokens, attention_mask

    # 计算每个位置的重复次数：默认为1，image token 位置为 tokens_per_image
    repeats = torch.ones_like(tokens, dtype=torch.long)
    repeats[mask] = tokens_per_image

    # 使用 repeat_interleave 进行高效扩展
    new_tokens = torch.repeat_interleave(tokens, repeats, dim=0)

    if attention_mask is not None:
        # 对 mask 做同样的操作
        new_mask = torch.repeat_interleave(attention_mask, repeats, dim=0)
        return new_tokens, new_mask

    return new_tokens, None


def batch_repeat_image_tok(
        tokens: torch.Tensor,
        tokens_per_image: int,
        attention_mask: Optional[torch.Tensor] = None,
        image_tok: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if len(tokens) == 0:
        return tokens, attention_mask

    new_tokens_list = []
    new_masks_list = []
    has_mask = attention_mask is not None
    pad_id = _resolve_pad_token_id()

    for i in range(len(tokens)):
        token_seq = tokens[i]
        mask_seq = attention_mask[i] if has_mask else None

        if has_mask:
            new_tok, new_mask = repeat_image_tok(token_seq, tokens_per_image, mask_seq, image_tok=image_tok)
            new_tokens_list.append(new_tok)
            new_masks_list.append(new_mask)
        else:
            new_tok, _ = repeat_image_tok(token_seq, tokens_per_image, image_tok=image_tok)
            new_tokens_list.append(new_tok)

    max_len = max(t.size(0) for t in new_tokens_list)
    padded_tokens = []
    padded_masks = []

    for i, t in enumerate(new_tokens_list):
        pad_size = max_len - t.size(0)
        if pad_size > 0:
            padded_tokens.append(F.pad(t, (pad_size, 0), value=pad_id))
            if has_mask:
                padded_masks.append(F.pad(new_masks_list[i], (pad_size, 0), value=0))
        else:
            padded_tokens.append(t)
            if has_mask:
                padded_masks.append(new_masks_list[i])

    ret_tokens = torch.stack(padded_tokens, dim=0)
    if has_mask:
        ret_masks = torch.stack(padded_masks, dim=0)
        return ret_tokens, ret_masks

    return ret_tokens, None


def build_left_pad_attention_mask(tokens: torch.Tensor, pad_token_id: Optional[int]) -> torch.Tensor:
    if pad_token_id is None:
        return torch.ones_like(tokens, dtype=torch.long)
    mask = ((tokens != pad_token_id).cumsum(dim=1) > 0).long()
    if mask.shape[1] > 0:
        all_zero = (mask == 0).all(dim=1)
        if all_zero.any():
            mask[all_zero, -1] = 1
    return mask


def pretrain_collate_fn(batch_data):
    # [[x,x,x], [y,y,y]]
    pad_id = _resolve_pad_token_id()
    lengths = torch.tensor([len(x) for x in batch_data], dtype=torch.long)
    inputs = pad_sequence(batch_data, batch_first=True, padding_value=pad_id)
    # crossEntropy默认的ignore_index是-100
    labels = pad_sequence(batch_data, batch_first=True, padding_value=-100)
    max_len = inputs.size(1)
    attention_mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
    has_padding = bool((lengths < max_len).any().item())

    return {
        'inputs': inputs,
        'labels': labels,
        'attention_mask': attention_mask,
        'has_padding': has_padding
    }


def get_sft_collate_fn(mask_prompt: bool):
    def sft_collate_fn(batch_data):
        batch_train_data = []
        image_tags = []
        for item in batch_data:
            batch_train_data.append(item['inputs'])
            image_tags.append(item.get('image_tag'))

        pad_id = _resolve_pad_token_id()
        lengths = torch.tensor([len(x) for x in batch_train_data], dtype=torch.long)
        inputs = pad_sequence(batch_train_data, batch_first=True, padding_value=pad_id)
        labels = pad_sequence(batch_train_data, batch_first=True, padding_value=-100)
        max_len = inputs.size(1)
        attention_mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
        has_padding = bool((lengths < max_len).any().item())

        if mask_prompt:
            labels = _mask_prompt(labels)

        return {
            'inputs': inputs,
            'labels': labels,
            'attention_mask': attention_mask,
            'image_tags': image_tags,
            'has_padding': has_padding
        }

    return sft_collate_fn


def get_dpo_collate_fn(mask_prompt: bool):
    def dpo_collate_fn(batch_data):
        chosen_inputs = []
        chosen_labels = []
        rejected_inputs = []
        rejected_labels = []
        chosen_lengths = []
        rejected_lengths = []

        max_len = 0
        for key in ['chosen', 'rejected']:
            max_len = max(max(len(item[key]) for item in batch_data), max_len)

        pad_id = _resolve_pad_token_id()
        for item in batch_data:
            chosen_sequence = item['chosen']
            chosen_lengths.append(len(chosen_sequence))
            chosen_inputs.append(chosen_sequence + [pad_id] * (max_len - len(chosen_sequence)))
            chosen_labels.append(chosen_sequence + [-100] * (max_len - len(chosen_sequence)))

            rejected_sequence = item['rejected']
            rejected_lengths.append(len(rejected_sequence))
            rejected_inputs.append(rejected_sequence + [pad_id] * (max_len - len(rejected_sequence)))
            rejected_labels.append(rejected_sequence + [-100] * (max_len - len(rejected_sequence)))

        chosen_inputs = torch.tensor(chosen_inputs).long()
        chosen_labels = torch.tensor(chosen_labels).long()
        if mask_prompt:
            chosen_labels = _mask_dpo_prompt(chosen_labels)

        rejected_inputs = torch.tensor(rejected_inputs).long()
        rejected_labels = torch.tensor(rejected_labels).long()
        if mask_prompt:
            rejected_labels = _mask_dpo_prompt(rejected_labels)

        chosen_lens_t = torch.tensor(chosen_lengths, dtype=torch.long)
        rejected_lens_t = torch.tensor(rejected_lengths, dtype=torch.long)
        pos = torch.arange(max_len).unsqueeze(0)
        chosen_attention_mask = pos < chosen_lens_t.unsqueeze(1)
        rejected_attention_mask = pos < rejected_lens_t.unsqueeze(1)
        has_padding = bool(((chosen_lens_t < max_len).any() or (rejected_lens_t < max_len).any()).item())

        return {
            'chosen_inputs': chosen_inputs,
            'chosen_labels': chosen_labels,
            'chosen_attention_mask': chosen_attention_mask,
            'rejected_inputs': rejected_inputs,
            'rejected_labels': rejected_labels,
            'rejected_attention_mask': rejected_attention_mask,
            'has_padding': has_padding
        }

    return dpo_collate_fn


# 默认使用torch提供的pad_sequence
# 如果pad_sequence不支持padding_side参数，则将改参数置为False，使用反转的方式
_use_origin_pad_sequence = True
def left_pad_sequence(
        sequences: Union[torch.Tensor, List[torch.Tensor], List[List[int]]],
        padding_value: float,
) -> torch.Tensor:
    global _use_origin_pad_sequence

    if isinstance(sequences, list) and len(sequences) > 0 and isinstance(sequences[0], list):
        sequences = [torch.tensor(seq, dtype=torch.long) for seq in sequences]

    if _use_origin_pad_sequence:
        try:
            return pad_sequence(sequences, batch_first=True, padding_value=padding_value, padding_side='left')
        except TypeError:
            _use_origin_pad_sequence = False
            return left_pad_sequence(sequences, padding_value)
    else:
        # 反转每个序列的顺序（如 [1,2,3] → [3,2,1]）
        reversed_sequences = [seq.flip(dims=(0,)) for seq in sequences]
        # 使用默认的右侧填充
        padded_reversed = pad_sequence(reversed_sequences, batch_first=True, padding_value=padding_value)
        # 再次反转序列顺序，恢复原始方向（填充在左侧）
        return padded_reversed.flip(dims=(1,))


_log_softmax_method = 2
def log_softmax(logits, index) -> torch.Tensor:
    if _log_softmax_method == 2:
        original_shape = index.shape
        vocab_size = logits.shape[-1]
        flat_index = index.reshape(-1)
        safe_index = torch.where(
            (flat_index >= 0) & (flat_index < vocab_size),
            flat_index,
            torch.full_like(flat_index, -100)
        )
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size).float(),
            safe_index,
            ignore_index=-100,
            reduction='none'
        )

        return -loss.view(original_shape)

    if _log_softmax_method == 1:
        return _selective_log_softmax(logits, index)

    # Convert raw logits into log probabilities along the vocabulary axis.
    # [batch_size, seq_len, vocab_size]
    log_probs = F.log_softmax(logits, dim=-1)

    # Reshape input_ids from (batch_size, seq_len) to (batch_size, seq_len, 1) for gathering.
    # Then, gather the log probability for each token in input_ids.
    selected_log_probs = log_probs.gather(dim=-1, index=index.unsqueeze(-1))

    # Remove the extra last dimension to get back to shape (batch_size, seq_len).
    return selected_log_probs.squeeze(-1)


def masked_whiten(
        values: torch.Tensor,
        mask: torch.Tensor,
        shift_mean: bool = True,
        distributed: bool = True
) -> torch.Tensor:
    """Whiten values with masked values across distributed ranks."""
    values = values.float()
    mask = mask.float()

    mean, var = _masked_mean_and_var(values, mask, unbiased=True, distributed=distributed)
    var = torch.nan_to_num(var, nan=0.0)
    var = torch.clamp(var, min=0.0)
    whitened = (values - mean) * torch.rsqrt(var + 1e-8)
    if not shift_mean:
        whitened += mean
    return whitened


def truncate_sequences_at_eos(
        sequences: torch.Tensor,
        eos_token_id: int,
        pad_token_id: int
) -> torch.Tensor:
    """
    高效地将批处理中的序列在第一个EOS标记处截断。
    第一个EOS标记之后的所有内容（不包括EOS自身）将被替换为pad_token_id。

    这是一个向量化的实现，以确保在GPU上的性能。
    它使用 torch.where，因此不依赖于 pad_token_id 必须为0。

    Args:
        sequences (torch.Tensor): 批处理序列, 形状为 (batch_size, seq_len)。
        eos_token_id (int): 句子结束标记的ID。
        pad_token_id (int): 填充标记的ID。

    Returns:
        torch.Tensor: 截断后的序列，形状与输入相同。
    """
    if sequences.shape[1] == 0 or eos_token_id is None:
        return sequences.clone()

    # 创建一个布尔掩码，标记所有EOS token的位置
    eos_mask = (sequences == eos_token_id)

    # 找到每行中第一个True（即第一个EOS token）的索引
    # .int() 是为了兼容旧版torch，argmax需要非布尔类型
    first_eos_indices = torch.argmax(eos_mask.int(), dim=1)

    # 检查哪些序列确实包含了EOS token。
    # 如果某一行完全没有EOS, argmax会返回0, 这会产生歧义。
    has_eos = eos_mask.any(dim=1)

    # 对于没有EOS token的序列，将截断索引设置为序列最大长度，以防错误截断
    first_eos_indices[~has_eos] = sequences.shape[1]

    # 创建一个 [0, 1, 2, ..., seq_len-1] 的索引张量
    indices_mask = torch.arange(sequences.shape[1], device=sequences.device)

    # 利用广播机制创建一个掩码，标记所有应保留的token
    # 对于每个序列，当 token_index < first_eos_index 时为True
    keep_mask = indices_mask <= first_eos_indices.unsqueeze(1)

    # 使用 torch.where 进行安全替换
    # 如果 keep_mask 为 True，则保留原始序列的token，否则替换为 pad_token_id
    truncated_sequences = torch.where(
        keep_mask,
        sequences,
        pad_token_id
    )

    return truncated_sequences


def disable_dropout_in_model(model: torch.nn.Module) -> None:
    seen_configs = set()
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None and id(cfg) not in seen_configs:
            seen_configs.add(id(cfg))
            if hasattr(cfg, "attention_dropout"):
                cfg.attention_dropout = 0.0
            moe_cfg = getattr(cfg, "moe_config", None)
            if moe_cfg is not None:
                if hasattr(moe_cfg, "router_jitter_noise"):
                    moe_cfg.router_jitter_noise = 0.0
                if hasattr(moe_cfg, "drop_tokens"):
                    moe_cfg.drop_tokens = False

        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "drop_rate"):
            module.drop_rate = 0.0


def _masked_mean_and_var(
        values: torch.Tensor,
        mask: torch.Tensor,
        unbiased: bool = True,
        distributed: bool = True,
        compute_var: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute mean and variance of tensor with masked values, supporting distributed all_reduce."""
    values_fp32 = values.float()
    mask_fp32 = mask.float()
    valid_mask = mask_fp32 > 0
    val_sum = torch.where(valid_mask, values_fp32 * mask_fp32, torch.zeros_like(values_fp32)).sum()
    mask_sum = torch.where(valid_mask, mask_fp32, torch.zeros_like(mask_fp32)).sum()

    is_distributed = (
            distributed
            and TrainerTools().parallel.world_size > 1
            and dist.is_available()
            and dist.is_initialized()
    )

    target_device = None
    if is_distributed:
        stats = torch.stack([val_sum, mask_sum])
        needs_device_transfer = (
            stats.device.type == 'cpu'
            and dist.get_backend() in ('nccl', 'hccl', 'cncl')
            and TrainerTools().parallel.device_type != 'cpu'
        )
        if needs_device_transfer:
            target_device = torch.device(TrainerTools().parallel.device)
            stats_dev = stats.to(target_device)
            dist.all_reduce(stats_dev, op=dist.ReduceOp.SUM)
            stats = stats_dev.to(stats.device)
        else:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        val_sum, mask_sum = stats[0], stats[1]

    mean = val_sum / mask_sum.clamp(min=1.0)
    if not compute_var:
        return mean, torch.tensor(0.0, device=values.device, dtype=torch.float32)
    centered = torch.where(valid_mask, values_fp32 - mean, torch.zeros_like(values_fp32))
    var_sum = torch.where(valid_mask, (centered**2) * mask_fp32, torch.zeros_like(values_fp32)).sum()

    if is_distributed:
        var_stats = torch.stack([var_sum])
        if target_device is not None:
            var_stats_dev = var_stats.to(target_device)
            dist.all_reduce(var_stats_dev, op=dist.ReduceOp.SUM)
            var_stats = var_stats_dev.to(var_stats.device)
        else:
            dist.all_reduce(var_stats, op=dist.ReduceOp.SUM)
        var_sum = var_stats[0]

    variance = var_sum / mask_sum.clamp(min=1.0)
    if unbiased:
        if mask_sum <= 1.0:
            variance = torch.tensor(0.0, device=values.device, dtype=torch.float32)
        else:
            bessel_correction = mask_sum / (mask_sum - 1.0)
            variance = variance * bessel_correction

    return mean, variance


def _masked_mean(
        values: torch.Tensor,
        mask: torch.Tensor,
        axis: Optional[int] = None,
        distributed: bool = True
) -> torch.Tensor:
    """Compute mean of tensor with masked values."""
    if axis is not None:
        values_fp32 = values.float()
        mask_fp32 = mask.float()
        valid_mask = mask_fp32 > 0
        val_sum = torch.where(valid_mask, values_fp32 * mask_fp32, torch.zeros_like(values_fp32)).sum(axis=axis)
        mask_sum = torch.where(valid_mask, mask_fp32, torch.zeros_like(mask_fp32)).sum(axis=axis)
        return val_sum / mask_sum.clamp(min=1.0)
    else:
        mean, _ = _masked_mean_and_var(values, mask, distributed=distributed, compute_var=False)
        return mean


def _masked_var(
        values: torch.Tensor,
        mask: torch.Tensor,
        unbiased: bool = True,
        distributed: bool = True
) -> torch.Tensor:
    """Compute variance of tensor with masked values."""
    _, variance = _masked_mean_and_var(values, mask, unbiased=unbiased, distributed=distributed)
    return variance


def _selective_log_softmax(logits, index) -> torch.Tensor:
    if logits.dtype in [torch.float32, torch.float64]:
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = selected_logits - logsumexp_values
    else:
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index):
            row_logps = F.log_softmax(row_logits, dim=-1)
            row_per_token_logps = row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1)
            per_token_logps.append(row_per_token_logps)
        per_token_logps = torch.stack(per_token_logps)
    return per_token_logps


def _mask_prompt(sequences: torch.Tensor) -> torch.Tensor:
    """
    Mask 掉 Prompt 部分以及固定的模版标签，只保留模型需要生成的真正内容。
    策略：
    1. <system>/<user> 到 </s> 之间：全部 Mask。
    2. </s> 后的 <assistant>：Mask
    3. <assistant> 后的 <answer>：保留
    4. <assistant> 后的 <think>：保留
    例如：
    1. 原始: <system>system</s><user>user</s><assistant>content</s>
       mask: mask mask mask mask mask mask mask content</s>
    2. 原始: <system>system</s><user>user</s><assistant><answer>content</answer></s>
       mask: mask mask mask mask mask mask mask <answer> content</answer></s>
    3. 原始：<system>system</s><user>user</s><assistant><think>think</think><answer>content</answer></s>
       mask: mask mask mask mask mask mask mask <think>think</think><answer>content</answer></s>
    """
    tokenizer = TrainerTools().tokenizer
    system_id = tokenizer.system
    user_id = tokenizer.user
    end_id = tokenizer.end
    assistant_id = tokenizer.assistant
    ignore_index = -100

    cpu_seqs = sequences.cpu().tolist()

    for i in range(len(cpu_seqs)):
        row = cpu_seqs[i]
        seq_len = len(row)

        starts = [idx for idx, val in enumerate(row) if val == system_id or val == user_id]
        ends = [idx for idx, val in enumerate(row) if val == end_id]

        if not starts:
            for idx, val in enumerate(row):
                if val == assistant_id:
                    sequences[i, idx] = ignore_index
            continue

        start_idx_ptr = 0
        while start_idx_ptr < len(starts):
            s_pos = starts[start_idx_ptr]
            e_pos = -1

            for e in ends:
                if e > s_pos:
                    e_pos = e
                    break

            if e_pos == -1:
                sequences[i, s_pos:] = ignore_index
                break

            mask_end = e_pos
            if e_pos + 1 < seq_len and row[e_pos + 1] == assistant_id:
                mask_end = e_pos + 1

            sequences[i, s_pos: mask_end + 1] = ignore_index
            next_s_idx = start_idx_ptr + 1

            while next_s_idx < len(starts) and starts[next_s_idx] <= mask_end:
                next_s_idx += 1

            start_idx_ptr = next_s_idx

        for idx in range(seq_len):
            if row[idx] == assistant_id and sequences[i, idx] != ignore_index:
                sequences[i, idx] = ignore_index

    return sequences


def _mask_dpo_prompt(sequences: torch.Tensor) -> torch.Tensor:
    """
    DPO 专用 Prompt Mask
    在多轮对话偏好对齐中，历史轮次（包括历史的 <assistant> 回复）均属于给定的 Context/Prompt，
    仅最后一轮评估的候选回答才是 Completion。
    策略：仅保留最后一个 <assistant> 之后的 Token，将其余前缀（含最后一个 <assistant> 自身）全部 Mask 为 -100。
    例如：
    1. 单轮: <system>system</s><user>user</s><assistant>content</s>
       mask: mask mask mask mask mask mask mask content</s>
    2. 多轮: <system>system</s><user>u1</s><assistant>a1</s><user>u2</s><assistant>a2</s>
       mask: mask mask mask mask mask mask mask mask mask mask mask mask mask a2</s>
    """
    tokenizer = TrainerTools().tokenizer
    system_id = tokenizer.system
    user_id = tokenizer.user
    assistant_id = tokenizer.assistant
    ignore_index = -100

    cpu_seqs = sequences.cpu().tolist()

    for i in range(len(cpu_seqs)):
        row = cpu_seqs[i]
        last_assistant_idx = -1
        for idx in range(len(row) - 1, -1, -1):
            if row[idx] == assistant_id:
                last_assistant_idx = idx
                break

        if last_assistant_idx != -1:
            sequences[i, :last_assistant_idx + 1] = ignore_index
        elif any(val == system_id or val == user_id for val in row):
            sequences[i, :] = ignore_index

    return sequences


def _zero_pad_sequences(sequences: list[torch.Tensor], side: str = "left") -> torch.Tensor:
    assert side in ("left", "right")
    max_len = max(seq.size(0) for seq in sequences)
    padded_sequences = []
    for seq in sequences:
        pad_len = max_len - seq.size(0)
        dim0_pad = (pad_len, 0) if side == "left" else (0, pad_len)
        padding = (0, 0) * (seq.dim() - 1) + dim0_pad
        padded_sequences.append(F.pad(seq, padding))
    return torch.stack(padded_sequences, dim=0)


def _build_deepspeed_kwargs(
        ds_config: DsConfig,
        gradient_accumulation_steps,
        batch_size,
        optim_type,
        gradient_clipping: float
) -> Dict[str, Any]:
    clip_float = float(gradient_clipping) if (gradient_clipping is not None and gradient_clipping > 0) else 0.0

    kwargs: Dict[str, Any] = {
        'gradient_accumulation_steps': gradient_accumulation_steps,
        'gradient_clipping': clip_float,
        'train_micro_batch_size_per_gpu': batch_size
    }

    if ds_config.wall_clock_breakdown:
        kwargs['wall_clock_breakdown'] = True

    if ds_config.zero_allow_untested_optimizer is not None:
        kwargs['zero_allow_untested_optimizer'] = ds_config.zero_allow_untested_optimizer

    if ds_config.flops_profiler and ds_config.flops_profiler.enabled:
        kwargs['flops_profiler'] = {k: v for k, v in asdict(ds_config.flops_profiler).items() if v is not None}

    if ds_config.zero_config:
        zero_opt = _build_zero_config(ds_config.zero_config)
        kwargs['zero_optimization'] = zero_opt

        if optim_type == 'muon':
            if kwargs.get('zero_allow_untested_optimizer') is None:
                kwargs['zero_allow_untested_optimizer'] = True

            if ds_config.zero_config.stage == 3 and zero_opt.get('reduce_scatter', False):
                zero_opt['reduce_scatter'] = False
                if TrainerTools().parallel.is_main_process:
                    Logger.std_log("[ZeRO-3 + Muon] Automatically disabled reduce_scatter.")

            is_cpu_offload = zero_opt.get('offload_optimizer', {}).get('device') == 'cpu'
            if ds_config.zero_config.stage in (1, 2) and is_cpu_offload and zero_opt.get('reduce_scatter', False):
                zero_opt['reduce_scatter'] = False
                if TrainerTools().parallel.is_main_process:
                    Logger.std_log("[ZeRO-1/2 CPU Offload + Muon] Automatically disabled reduce_scatter.")

    compute_dtype = TrainerTools().compute_dtype
    enable_bf16 = False
    enable_fp16 = False

    if compute_dtype == 'bf16':
        enable_bf16 = True
    elif compute_dtype == 'fp16':
        enable_fp16 = True
    elif compute_dtype == 'fp32':
        ...
    elif ds_config.bf16_config and ds_config.bf16_config.enabled and is_bf16_supported():
        enable_bf16 = True
    elif ds_config.fp16_config and ds_config.fp16_config.enabled and is_fp16_supported():
        enable_fp16 = True

    if enable_bf16:
        kwargs['bf16'] = {'enabled': True}
    elif enable_fp16:
        fp16_dict = {'enabled': True}
        if ds_config.fp16_config is not None:
            fp16_dict.update({
                k: v for k, v in asdict(ds_config.fp16_config).items()
                if v is not None and k not in ('enabled', 'fp16_opt_level')
            })
        kwargs['fp16'] = fp16_dict

    if ds_config.activation_checkpointing:
        kwargs['activation_checkpointing'] = {
            k: v for k, v in asdict(ds_config.activation_checkpointing).items() if v is not None
        }

    return kwargs


def _build_zero_config(zero_config: DsZeROConfig) -> Dict[str, Any]:
    zero_opt = {k: v for k, v in asdict(zero_config).items() if v is not None}
    if zero_opt.get("stage3_prefetch_bucket_size") == "auto":
        zero_opt["stage3_prefetch_bucket_size"] = int(5e8)
    if zero_opt.get("stage3_param_persistence_threshold") == "auto":
        zero_opt["stage3_param_persistence_threshold"] = int(1e5)

    for offload_key in ('offload_optimizer', 'offload_param'):
        offload_cfg = getattr(zero_config, offload_key, None)
        if offload_cfg is not None:
            offload_dict = {
                "device": offload_cfg.device,
                "pin_memory": offload_cfg.pin_memory
            }

            if offload_cfg.device == 'nvme':
                if offload_cfg.nvme_path is not None:
                    offload_dict["nvme_path"] = offload_cfg.nvme_path
                if offload_cfg.buffer_count is not None:
                    offload_dict["buffer_count"] = offload_cfg.buffer_count
                if offload_key == 'offload_param':
                    if offload_cfg.buffer_size is not None:
                        offload_dict["buffer_size"] = offload_cfg.buffer_size
                    if offload_cfg.max_in_cpu is not None:
                        offload_dict["max_in_cpu"] = offload_cfg.max_in_cpu

            zero_opt[offload_key] = offload_dict

    return zero_opt


def _build_data_loader_config(dataloader_args: DataLoaderConfig, batch_size):
    data_loader_kwargs = {
        "batch_size": batch_size,
        "pin_memory": dataloader_args.pin_memory,
        "num_workers": dataloader_args.num_workers,
        "shuffle": dataloader_args.shuffle,
        "drop_last": True,
    }

    sampler_kwargs = {
        "shuffle": dataloader_args.shuffle,
        "drop_last": True,
    }

    return data_loader_kwargs, sampler_kwargs


class RunningMeanStd(nn.Module):
    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1e-5):
        super().__init__()
        self.shape = shape
        self.epsilon = epsilon

        init_dtype = torch.float32 if TrainerTools().parallel.device_type == 'mps' else torch.float64
        self.register_buffer("mean", torch.zeros(shape, dtype=init_dtype))
        self.register_buffer("var", torch.ones(shape, dtype=init_dtype))
        self.register_buffer("count", torch.tensor(1e-4, dtype=init_dtype))

    @staticmethod
    def _stat_dtype(device: torch.device) -> torch.dtype:
        return torch.float32 if device.type == 'mps' else torch.float64

    def update(self, x: torch.Tensor):
        device = x.device
        stat_dtype = self._stat_dtype(device)
        x = x.to(dtype=stat_dtype)

        if len(self.shape) == 0:
            count = x.numel()
            # 兼容空 Tensor 输入，防止多卡通信死锁
            if count > 0:
                batch_sum = x.sum()
                batch_sum_sq = (x ** 2).sum()
            else:
                batch_sum = torch.tensor(0.0, device=device, dtype=stat_dtype)
                batch_sum_sq = torch.tensor(0.0, device=device, dtype=stat_dtype)
        else:
            feature_ndim = len(self.shape)
            if x.dim() < feature_ndim or tuple(x.shape[-feature_ndim:]) != tuple(self.shape):
                raise ValueError(f"Expected trailing shape {self.shape}, got {tuple(x.shape)}")
            reduce_dims = tuple(range(x.dim() - feature_ndim))
            feature_numel = 1
            for s in self.shape:
                feature_numel *= s
            count = (x.numel() // feature_numel) if feature_numel > 0 else 0
            if count > 0:
                batch_sum = x.sum(dim=reduce_dims) if reduce_dims else x
                batch_sum_sq = (x ** 2).sum(dim=reduce_dims) if reduce_dims else (x ** 2)
            else:
                batch_sum = torch.zeros(self.shape, device=device, dtype=stat_dtype)
                batch_sum_sq = torch.zeros(self.shape, device=device, dtype=stat_dtype)

        batch_count = torch.tensor(count, device=device, dtype=stat_dtype)

        if TrainerTools().parallel.parallel_train and dist.is_available() and dist.is_initialized():
            if len(self.shape) == 0:
                stats = torch.stack([batch_count, batch_sum, batch_sum_sq])
                if (
                    stats.device.type == 'cpu'
                    and dist.get_backend() in ('nccl', 'hccl', 'cncl')
                    and TrainerTools().parallel.device_type != 'cpu'
                ):
                    stats_dev = stats.to(TrainerTools().parallel.device)
                    dist.all_reduce(stats_dev, op=dist.ReduceOp.SUM)
                    stats = stats_dev.to(stats.device)
                else:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                batch_count, batch_sum, batch_sum_sq = stats[0], stats[1], stats[2]
            else:
                flat_stats = torch.cat([batch_count.reshape(1), batch_sum.reshape(-1), batch_sum_sq.reshape(-1)])
                if (
                    flat_stats.device.type == 'cpu'
                    and dist.get_backend() in ('nccl', 'hccl', 'cncl')
                    and TrainerTools().parallel.device_type != 'cpu'
                ):
                    flat_stats_dev = flat_stats.to(TrainerTools().parallel.device)
                    dist.all_reduce(flat_stats_dev, op=dist.ReduceOp.SUM)
                    flat_stats = flat_stats_dev.to(flat_stats.device)
                else:
                    dist.all_reduce(flat_stats, op=dist.ReduceOp.SUM)
                n_feat = batch_sum.numel()
                batch_count = flat_stats[0]
                batch_sum = flat_stats[1: 1 + n_feat].reshape(self.shape)
                batch_sum_sq = flat_stats[1 + n_feat:].reshape(self.shape)

        if batch_count.item() == 0:
            return

        buf_device = self.mean.device
        batch_count = batch_count.to(device=buf_device, dtype=self.count.dtype)
        batch_sum = batch_sum.to(device=buf_device, dtype=self.mean.dtype)
        batch_sum_sq = batch_sum_sq.to(device=buf_device, dtype=self.var.dtype)

        batch_mean = batch_sum / batch_count
        batch_mean_sq = batch_sum_sq / batch_count
        batch_var = torch.clamp(batch_mean_sq - batch_mean ** 2, min=0.0)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count)

        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)

        new_var = M2 / tot_count

        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor, shift_mean: bool = True) -> torch.Tensor:
        target_dtype = x.dtype
        stat_dtype = self._stat_dtype(x.device)
        x_high = x.to(dtype=stat_dtype)
        mean = self.mean.to(device=x.device, dtype=stat_dtype)
        var = self.var.to(device=x.device, dtype=stat_dtype)

        if shift_mean:
            out = (x_high - mean) / torch.sqrt(var + self.epsilon)
        else:
            out = x_high / torch.sqrt(var + self.epsilon)

        return out.to(target_dtype)


def fold_rewards_to_preceding_action(
        rewards_tensor: torch.Tensor,
        action_mask: torch.Tensor,
        context_desc: str = "RL"
) -> torch.Tensor:
    """
    检查 2D 奖励中是否存在标注在非 Action Token（如多轮环境反馈 Feedback、Observation 或 Padding）上的奖励。
    如果存在，打印 Warning 提示用户，并自动将这些奖励沿因果时序折叠/累加到紧邻的前序 Action 连续段的最后一个 Token 上。

    :param rewards_tensor: 形状为 [batch_size, seq_len] 的 2D 奖励张量
    :param action_mask: 形状为 [batch_size, seq_len] 的布尔掩码，True 表示模型 Action 生成 Token
    :param context_desc: 上下文描述（例如 "PPO" 或 "GRPO"），用于日志提示
    :return: 折叠处理后的 2D 奖励张量
    """
    if rewards_tensor.dim() != 2 or rewards_tensor.size(1) == 0:
        return rewards_tensor

    device = rewards_tensor.device
    action_mask = action_mask.bool()
    non_action_rewards = (rewards_tensor != 0) & (~torch.isnan(rewards_tensor)) & (~action_mask)

    if not non_action_rewards.any():
        if (torch.isnan(rewards_tensor) & (~action_mask)).any():
            return torch.where(action_mask, rewards_tensor, torch.zeros_like(rewards_tensor))
        return rewards_tensor

    if TrainerTools().parallel.is_main_process:
        Logger.std_log(
            f"[Warning] [{context_desc}] Detected non-zero 2D env rewards on non-action tokens "
            f"(e.g. environment feedback/observation). In multi-turn Action-level Bridge credit assignment, "
            f"step rewards must belong to action tokens. Auto-folding and accumulating these rewards "
            f"into the last token of the immediately preceding Action."
        )

    out_rewards = rewards_tensor.clone()
    batch_size, seq_len = rewards_tensor.shape

    # is_action_end: 标记每个 Action 连续段的最后一个 Token
    is_action_end = action_mask & torch.cat(
        [~action_mask[:, 1:], action_mask.new_ones(batch_size, 1)],
        dim=1
    )
    seq_indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    action_end_indices = torch.where(is_action_end, seq_indices, torch.tensor(-1, device=device))
    # 沿时序向前传播最近的 action_end 索引
    preceding_action_end = action_end_indices.cummax(dim=1).values

    # 兜底：若奖励异常出现在序列中第一个 Action 之前，将其折叠至该样本的第一个 Action 结束处
    first_action_end = torch.where(
        is_action_end,
        seq_indices,
        torch.tensor(seq_len, device=device)
    ).cummin(dim=1).values[:, -1:]
    first_action_end = torch.where(first_action_end < seq_len, first_action_end, torch.tensor(-1, device=device))
    target_indices = torch.where(preceding_action_end >= 0, preceding_action_end, first_action_end)

    valid_fold_mask = non_action_rewards & (target_indices >= 0) & (target_indices < seq_len)
    if valid_fold_mask.any():
        fold_b, fold_t = torch.where(valid_fold_mask)
        target_t = target_indices[fold_b, fold_t]
        rewards_to_fold = out_rewards[fold_b, fold_t]
        # 累加到紧邻的前序 Action 最后一个 Token 上
        out_rewards.index_put_((fold_b, target_t), rewards_to_fold, accumulate=True)
        # 将非 Action 位置的奖励清零
        out_rewards[fold_b, fold_t] = 0.0

    # 确保所有非 Action 位置（含整行无任何 Action Token 的样本）均严格清零
    out_rewards = torch.where(action_mask, out_rewards, torch.zeros_like(out_rewards))

    return out_rewards


def build_completion_mask(
        completion_ids: torch.Tensor,
        eos_token_id: int,
        pad_token_id: int
) -> torch.Tensor:
    """
    构造精确的 Completion Mask：
    1. 首个 EOS 之后的所有 Token 严格截断（置为 False）。
    2. 当 pad_token_id == eos_token_id 时，首个 EOS 本身必须被保留为 True（保障结束符策略学习）。
    """
    device = completion_ids.device
    seq_len = completion_ids.size(1)
    if seq_len == 0:
        return torch.empty_like(completion_ids, dtype=torch.bool)

    if eos_token_id is None:
        return (completion_ids != pad_token_id) if pad_token_id is not None else torch.ones_like(completion_ids, dtype=torch.bool)

    is_eos = (completion_ids == eos_token_id)
    # 找到每行第一个 EOS 出现的位置，若无 EOS 则指向 seq_len
    has_eos = is_eos.any(dim=1)
    first_eos_idx = torch.where(
        has_eos,
        is_eos.int().argmax(dim=1),
        torch.full((completion_ids.size(0),), seq_len, dtype=torch.long, device=device)
    )

    seq_indices = torch.arange(seq_len, device=device).unsqueeze(0)
    # 必须在第一个 EOS 或之前
    before_or_at_eos = seq_indices <= first_eos_idx.unsqueeze(1)

    if pad_token_id == eos_token_id:
        # 当 pad == eos 时，在第一个 EOS 处强制为 True，而其前必须非 pad，其后全为 False
        is_first_eos = (seq_indices == first_eos_idx.unsqueeze(1)) & has_eos.unsqueeze(1)
        valid_non_pad = (completion_ids != pad_token_id) & (seq_indices < first_eos_idx.unsqueeze(1))
        return valid_non_pad | is_first_eos
    else:
        # 常规情况：在 EOS 之前且不是 padding
        return before_or_at_eos & (completion_ids != pad_token_id)
