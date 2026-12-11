from typing import Union, Optional, List

import torch
from llm_model import LlmModel, KVCache

from .tools import TrainerTools
from .utils import autocast, calc_position_ids, build_left_pad_attention_mask


def _find_longest_common_prefix(tokens: torch.Tensor) -> int:
    if tokens.shape[0] <= 1:
        return tokens.shape[1]

    first_row = tokens[0]
    match_mask = (tokens == first_row)
    all_match = match_mask.all(dim=0)

    if all_match.all():
        return tokens.shape[1]

    return (~all_match).long().argmax().item()


def _resolve_device_type(device: Union[str, torch.device, int, None]) -> str:
    if device is None or (isinstance(device, str) and not device):
        return TrainerTools().parallel.device_type
    return torch.device(device).type


def _filter_valid_token_ids(token_ids: Optional[List[Optional[int]]], vocab_size: int) -> List[int]:
    if not token_ids:
        return []
    return [
        t for t in token_ids
        if isinstance(t, int) and not isinstance(t, bool) and 0 <= t < vocab_size
    ]


def _repetition_penalty_warper(
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        penalty: float,
        exclude_tokens: Optional[List[Optional[int]]] = None
) -> torch.Tensor:
    if penalty is None or penalty <= 0 or penalty == 1.0:
        return logits

    logits = logits.clone()
    valid_exclude = _filter_valid_token_ids(exclude_tokens, logits.shape[-1])

    # 暂存需要排除惩罚的特殊 token 的原始 logits
    if valid_exclude:
        saved_logits = logits[:, valid_exclude].clone()

    score = torch.gather(logits, 1, input_ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    logits.scatter_(1, input_ids, score)

    if valid_exclude:
        logits[:, valid_exclude] = saved_logits

    return logits


def _suppress_warper(
        logits: torch.Tensor,
        suppress_tokens: Optional[List[Optional[int]]]
) -> torch.Tensor:
    """
    抑制特殊token输出
    :param logits:
    :param suppress_tokens:
    :return:
    """
    valid_suppress = _filter_valid_token_ids(suppress_tokens, logits.shape[-1])
    if valid_suppress:
        logits[..., valid_suppress] = -float("inf")

    return logits


def _temperature_warper(
        logits: torch.Tensor,
        temperature: float
) -> torch.Tensor:
    """
    应用temperature
    :param logits:
    :param temperature:
    :return:
    """
    logits = logits / temperature
    return logits


def _top_k_warper(
        logits: torch.Tensor,
        top_k: int,
) -> torch.Tensor:
    """
    top k采样
    :param logits:
    :param top_k:
    :return:
    """
    if top_k is None or top_k <= 0:
        return logits

    # [batch, top_k]
    top_k = min(top_k, logits.shape[-1])
    topk_logits, _ = torch.topk(logits, k=top_k)
    # []
    min_val: torch.Tensor = topk_logits[:, -1]
    logits.masked_fill_(logits < min_val.unsqueeze(-1), -float("inf"))

    return logits


def _top_p_warper(
        logits: torch.Tensor,
        top_p: float,
        min_tokens_to_keep: int = 1
) -> torch.Tensor:
    """
    top p 核采样
    :param logits:
    :param top_p:
    :param min_tokens_to_keep:
    :return:
    """
    if top_p is None or top_p >= 1.0:
        return logits

    # 正序排列 eg: [0.1, 0.2, 0.3]
    sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=False)
    # cumsum求和, 每一个元素的值都是与之前元素的求和
    # 例如：torch.cumsum(torch.tensor([[0.1, 0.2, 0.3]]), dim=-1) 结果是: [0.1, 0.3, 0.6]
    cumulative_probs = sorted_logits.float().softmax(dim=-1).cumsum(dim=-1)
    # 删除累积概率<=1-top_p的部分, 因为cumulative_probs是正序排列的，所以要用1-top_p
    # 例如：
    #   假设 top_p=0.9，并且经过排序和计算后，我们有以下的 cumulative_probs
    #       cumulative_probs = [0.1, 0.3, 0.7, 0.92, 0.98]
    #       那么 (1 - top_p) 就是 0.1
    #       执行 cumulative_probs <= (1 - top_p) 后，得到的 sorted_indices_to_remove 就是
    #       sorted_indices_to_remove = [True, False, False, False, False]
    #       这意味着，累积概率小于等于 0.1 的词（也就是第一个词）应该被移除
    #   为什么是 (1 - top_p)？
    #       这里使用 (1 - top_p) 的原因是为了方便后续的处理。在实际的代码中，
    #       通常会将 sorted_indices_to_remove 向右移动一位，并将第一个元素设置为 False。
    #       这样做是为了保留至少一个词，即使第一个词的概率非常小。
    #       通过使用 (1 - top_p)，我们可以直接使用 cumulative_probs 进行比较，而不需要额外的步骤来处理第一个词
    sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
    # 保证至少有min_tokens_to_keep个token保留
    # 例如:
    #   sorted_indices_to_remove=[True, True, True]，min_tokens_to_keep=1时
    #   该操作后sorted_indices_to_remove=[True, True, False]
    sorted_indices_to_remove[..., -min_tokens_to_keep:] = 0
    # 下面步骤是将排序后确定要删除的元素index映射回非排序的元素index
    #  scatter函数根据 index 中提供的索引，将 src 中的值复制到 tensor 中。
    # 举例说明, 假设我们有一个 batch，词汇表大小为 5，并且有以下数据
    #   sorted_indices = [[2, 0, 4, 1, 3]] (排序后的索引)
    #   sorted_indices_to_remove = [[False, True, False, True, False]] (排序后的移除掩码)
    # 执行sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove) 后，得到的 indices_to_remove 将是
    #   indices_to_remove = [[True, True, False, False, False]]
    indices_to_remove = sorted_indices_to_remove.scatter(1, index=sorted_indices, src=sorted_indices_to_remove)

    # 将需要移除的元素的值设置为-inf
    scores_processed = logits.masked_fill(indices_to_remove, -float("Inf"))

    return scores_processed


def _safe_multinomial_sample(logits: torch.Tensor) -> torch.Tensor:
    """
    无分支安全多项式采样：
    避免每步 `isnan(prob).any()` 触发 GPU-CPU 阻塞同步，同时兜底 NaN/Inf 及全零概率行，
    防止 torch.multinomial 触发 CUDA device-side assert。
    """
    prob = logits.float().softmax(dim=-1)
    invalid_rows = (~torch.isfinite(prob)).any(dim=-1) | (prob.sum(dim=-1) <= 0)
    safe_prob = torch.nan_to_num(prob, nan=0.0, posinf=0.0, neginf=0.0)
    safe_prob = torch.where(invalid_rows.unsqueeze(-1), torch.ones_like(safe_prob), safe_prob)
    sampled_tokens = torch.multinomial(safe_prob, num_samples=1)
    greedy_tokens = torch.nan_to_num(logits, nan=-float("inf")).argmax(dim=-1, keepdim=True)
    return torch.where(invalid_rows.unsqueeze(-1), greedy_tokens, sampled_tokens)


def _generate(
        model: torch.nn.Module,
        *,
        tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: Optional[float],
        top_k: Optional[int],
        top_p: Optional[float],
        repetition_penalty: Optional[float] = 1.0,
        exclude_penalty_tokens: Optional[List[int]] = None,
        suppress_tokens: Optional[List[int]] = None,
        device: Union[str, torch.device, int]
):
    """
    :param model:
    :param tokens:
    :param max_new_tokens:
    :param temperature: 设置None不不生效temperature
    :param top_k: top k参数，设置为None或者0不生效top k
    :param top_p: top p参数，设置为None不生效top p
    :param repetition_penalty: 重复惩罚参数，设置为1.0或者None不生效
    :param suppress_tokens: 要抑制的tokens
    :param device:
    """
    if temperature is not None and temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    special_tokens = [
        t for t in TrainerTools().tokenizer.get_special_tokens_dict().values()
        if t is not None
    ]
    if exclude_penalty_tokens is not None:
        special_tokens.extend(t for t in exclude_penalty_tokens if t is not None)
    special_tokens = list(set(special_tokens))

    # 确保输入维度是 [Batch, Seq] 且位于目标 device
    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
    if tokens.shape[1] == 0:
        raise ValueError("generate requires non-empty prompt tokens (seq_len > 0)")
    tokens = tokens.to(device=device, dtype=torch.long)

    assert tokens.shape[0] == 1

    pad_token_id = TrainerTools().tokenizer.pad
    end_token_id = TrainerTools().tokenizer.end
    fill_pad_id = pad_token_id if pad_token_id is not None else (end_token_id if end_token_id is not None else 0)
    attention_mask = build_left_pad_attention_mask(tokens, pad_token_id).to(device=device, dtype=torch.long)
    prompt_position_ids = calc_position_ids(attention_mask)

    batch_size = tokens.shape[0]
    prompt_len = tokens.shape[1]

    # Prompt Length + Max Generation Length
    total_capacity = prompt_len + max_new_tokens
    kv_cache = KVCache(max_capacity=total_capacity)

    # 提前分配流式生成的全局大 Buffer
    full_sequence_buffer = torch.full(
        (batch_size, prompt_len + max_new_tokens),
        fill_pad_id,
        dtype=torch.long,
        device=device
    )
    full_sequence_buffer[:, :prompt_len] = tokens

    full_attention_mask = torch.zeros(
        (batch_size, prompt_len + max_new_tokens),
        dtype=attention_mask.dtype,
        device=device
    )
    full_attention_mask[:, :prompt_len] = attention_mask

    gen_device_type = _resolve_device_type(device)
    has_prompt_padding = (attention_mask == 0).any().item()
    is_llm_model = isinstance(model, LlmModel)
    current_tokens = tokens
    actual_gen_len = 0

    with torch.inference_mode():
        for i in range(max_new_tokens):
            actual_gen_len = i + 1
            current_attention_mask = full_attention_mask[:, :prompt_len + i]
            current_position_ids = prompt_position_ids if i == 0 else (prompt_position_ids[:, -1:] + i)

            forward_kwargs = {
                'attention_mask': current_attention_mask,
                'position_ids': current_position_ids,
                'past_key_values': kv_cache,
                'use_cache': True,
            }
            if is_llm_model:
                forward_kwargs['logits_to_keep'] = 1
                if not has_prompt_padding:
                    forward_kwargs['has_padding'] = False

            with autocast(gen_device_type):
                result = model(current_tokens, **forward_kwargs)
                # logits (batch, seq_len, vocab_size)
                logits = result['logits']

            # (batch, vocab_size)，升至 FP32 避免半精度下温度缩放/重复惩罚溢出为 +inf
            logits = logits[:, -1, :].float()

            # 抑制特殊token输出
            if suppress_tokens and len(suppress_tokens) != 0:
                logits = _suppress_warper(logits, suppress_tokens)

            # 重复性惩罚
            if repetition_penalty and repetition_penalty != 1.0:
                current_context = full_sequence_buffer[:, prompt_len:prompt_len + i]
                logits = _repetition_penalty_warper(
                    logits,
                    current_context,
                    repetition_penalty,
                    exclude_tokens=special_tokens
                )

            has_temp = (temperature is not None and temperature > 0)
            has_top_k = (top_k is not None and top_k > 0)
            has_top_p = (top_p is not None and 0 < top_p < 1)
            multinomial = (temperature != 0) and (has_temp or has_top_k or has_top_p)
            if multinomial:
                if has_temp:
                    logits = _temperature_warper(logits, temperature)

                if has_top_k:
                    logits = _top_k_warper(logits, top_k)

                if top_p is not None and 0 < top_p <= 1:
                    logits = _top_p_warper(logits, top_p)

            if multinomial:
                next_token = _safe_multinomial_sample(logits)
            else:
                # 返回下标
                next_token = logits.argmax(dim=-1, keepdim=True)

            # token, is_full_result
            yield next_token, False

            full_sequence_buffer[:, prompt_len + i] = next_token.squeeze(-1)
            current_tokens = next_token

            full_attention_mask[:, prompt_len + i] = 1
            if next_token.item() == TrainerTools().tokenizer.end:
                break

    final_full_sequences = full_sequence_buffer[:, :prompt_len + actual_gen_len]
    yield final_full_sequences, True


def _streaming_generate(
        model: torch.nn.Module,
        *,
        prompt: Union[str, torch.Tensor],
        max_new_tokens: int,
        temperature: Optional[float] = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = 1.0,
        exclude_penalty_tokens: Optional[List[int]] = None,
        suppress_tokens: Optional[List[int]] = None,
        device: Union[str, torch.device, int] = None
):
    device = TrainerTools().parallel.device if (device is None or (isinstance(device, str) and not device)) else device

    if isinstance(prompt, torch.Tensor):
        encoded_tokens = prompt.to(device)
    else:
        encoded_tokens = torch.tensor(TrainerTools().tokenizer.encode(prompt),
                                      dtype=torch.long, device=device).unsqueeze(0)

    generate_text_iterator = _generate(
        model=model,
        tokens=encoded_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        exclude_penalty_tokens=exclude_penalty_tokens,
        suppress_tokens=suppress_tokens,
        device=device
    )

    for (token, is_full_result) in generate_text_iterator:
        yield token, is_full_result


def streaming_generate(
        model: torch.nn.Module,
        *,
        prompt: Union[str, torch.Tensor],
        max_new_tokens: int,
        temperature: Optional[float] = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = 1.0,
        exclude_penalty_tokens: Optional[List[int]] = None,
        suppress_tokens: Optional[List[int]] = None,
        device: Union[str, torch.device, int] = None,
        return_token: bool = False
):
    text_iterator = _streaming_generate(
        model=model,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        exclude_penalty_tokens=exclude_penalty_tokens,
        suppress_tokens=suppress_tokens,
        device=device
    )

    for (token, is_full_result) in text_iterator:
        if not is_full_result:
            if return_token:
                yield token.squeeze(0)
            else:
                yield TrainerTools().tokenizer.decode(token.squeeze(0))


def generate(
        model: torch.nn.Module,
        *,
        prompt: Union[str, torch.Tensor],
        max_new_tokens: int,
        temperature: Optional[float] = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = 1.0,
        exclude_penalty_tokens: Optional[List[int]] = None,
        suppress_tokens: Optional[List[int]] = None,
        device: Union[str, torch.device, int] = None,
        return_token: bool = False
):
    text_iterator = _streaming_generate(
        model=model,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        exclude_penalty_tokens=exclude_penalty_tokens,
        suppress_tokens=suppress_tokens,
        device=device
    )

    for (token, is_full_result) in text_iterator:
        if is_full_result:
            if return_token:
                return token.squeeze(0)
            else:
                return TrainerTools().tokenizer.decode(token.squeeze(0))

    return None


def batch_generate(
        model: torch.nn.Module,
        *,
        tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = 1.0,
        exclude_penalty_tokens: Optional[List[int]] = None,
        suppress_tokens: Optional[List[int]] = None,
        suppress_pad_token: bool = True,
        device: Union[str, torch.device, int],
        return_logits: bool = False,
        auto_prefix_cache: bool = False,
        done_check_interval: int = 16,
        dynamic_batch_compaction: bool = True,
        compaction_ratio: float = 0.75,
        compaction_min_remaining_steps: int = 32
):
    if temperature is not None and temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    end_token = TrainerTools().tokenizer.end
    pad_token_id = TrainerTools().tokenizer.pad
    fill_pad_id = pad_token_id if pad_token_id is not None else (end_token if end_token is not None else 0)

    if suppress_pad_token and pad_token_id is not None and pad_token_id != end_token:
        if suppress_tokens is None:
            suppress_tokens = [pad_token_id]
        elif pad_token_id not in suppress_tokens:
            suppress_tokens = list(suppress_tokens) + [pad_token_id]

    special_tokens = [
        t for t in TrainerTools().tokenizer.get_special_tokens_dict().values()
        if t is not None
    ]
    if exclude_penalty_tokens is not None:
        special_tokens.extend(t for t in exclude_penalty_tokens if t is not None)
    special_tokens = list(set(special_tokens))

    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
    if tokens.shape[1] == 0:
        raise ValueError("batch_generate requires non-empty prompt tokens (seq_len > 0)")

    if tokens.dtype != torch.long:
        tokens = tokens.long()
    tokens = tokens.to(device)
    attention_mask = attention_mask.to(device)

    orig_tokens = tokens.clone()
    full_attention_mask = attention_mask.clone()

    # 初始化 position_ids，处理 left padding
    position_ids = calc_position_ids(full_attention_mask)

    batch_size = tokens.shape[0]
    prompt_len = orig_tokens.shape[1]

    group_size = 1
    if batch_size > 1:
        for i in range(1, batch_size):
            if torch.equal(orig_tokens[0], orig_tokens[i]) and torch.equal(full_attention_mask[0], full_attention_mask[i]):
                group_size += 1
            else:
                break

        if batch_size % group_size != 0:
            group_size = 1
        elif group_size > 1:
            unique_t = orig_tokens[::group_size]
            unique_m = full_attention_mask[::group_size]
            if not (
                torch.equal(unique_t.repeat_interleave(group_size, dim=0), orig_tokens)
                and torch.equal(unique_m.repeat_interleave(group_size, dim=0), full_attention_mask)
            ):
                group_size = 1

    # Prompt Length + Max Generation Length
    total_capacity = prompt_len + max_new_tokens
    kv_cache = KVCache(max_capacity=total_capacity)

    # 直接分配一个涵盖 全局 (Prompt + Generate) 的终极 Buffer
    full_sequence_buffer = torch.full(
        (batch_size, prompt_len + max_new_tokens),
        fill_pad_id,
        dtype=torch.long,
        device=device
    )
    # 预先将 prompt 写入 Buffer 的开头
    full_sequence_buffer[:, :prompt_len] = orig_tokens

    full_attention_mask_buffer = torch.zeros(
        (batch_size, prompt_len + max_new_tokens),
        dtype=attention_mask.dtype,
        device=device
    )

    full_attention_mask_buffer[:, :prompt_len] = attention_mask
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)

    gen_device_type = _resolve_device_type(device)
    prefilled_len = 0
    has_prompt_padding = (full_attention_mask_buffer[:, :prompt_len] == 0).any().item()

    if auto_prefix_cache and max_new_tokens > 0 and (not has_prompt_padding) and batch_size > 1:
        common_len = _find_longest_common_prefix(orig_tokens)
        common_len = min(common_len, prompt_len - 1)

        if common_len > 0:
            prefix_tokens = orig_tokens[0:1, :common_len]
            prefix_mask = full_attention_mask_buffer[0:1, :common_len]
            prefix_pos = position_ids[0:1, :common_len]

            prefix_kwargs = {
                'attention_mask': prefix_mask,
                'position_ids': prefix_pos,
                'past_key_values': kv_cache,
                'use_cache': True,
            }
            if isinstance(model, LlmModel):
                prefix_kwargs['return_logits'] = False
                prefix_kwargs['has_padding'] = False
            with torch.inference_mode(), autocast(gen_device_type):
                model(prefix_tokens, **prefix_kwargs)
            prefilled_len = common_len

    current_tokens = tokens
    padded_logits = None
    actual_gen_len = 0
    pad_token_tensor = torch.tensor(fill_pad_id, device=device, dtype=torch.long)
    is_llm_model = isinstance(model, LlmModel)
    effective_check_interval = 1 if return_logits else max(1, done_check_interval)
    can_compact = (
        dynamic_batch_compaction
        and (not return_logits)
        and batch_size > 1
        and end_token is not None
    )
    active_attention_mask_buffer = full_attention_mask_buffer
    active_orig_idx: Optional[torch.Tensor] = None
    # 维护每条样本当前累计有效 token 数，避免 decode 每步对整段 attention_mask 做 O(B*L) 求和
    valid_token_counts = active_attention_mask_buffer[:, :prompt_len].long().sum(dim=-1, keepdim=True)

    with torch.inference_mode():
        for i in range(max_new_tokens):
            if i > 0 and (i % effective_check_interval == 0):
                if can_compact:
                    active_count = int((~done).sum().item())
                    if active_count == 0:
                        break
                    cur_batch = done.shape[0]
                    if (
                        (i >= 2 or group_size == 1)
                        and cur_batch > 1
                        and active_count < cur_batch
                        and active_count <= int(cur_batch * compaction_ratio)
                        and (max_new_tokens - i) >= compaction_min_remaining_steps
                    ):
                        active_idx = (~done).nonzero(as_tuple=True)[0]
                        kv_cache.select_batch(active_idx)
                        current_tokens = current_tokens.index_select(0, active_idx)
                        active_attention_mask_buffer = active_attention_mask_buffer.index_select(0, active_idx)
                        valid_token_counts = valid_token_counts.index_select(0, active_idx)
                        done = torch.zeros(active_count, dtype=torch.bool, device=device)
                        active_orig_idx = (
                            active_idx
                            if active_orig_idx is None
                            else active_orig_idx.index_select(0, active_idx)
                        )
                elif done.all():
                    break
            actual_gen_len = i + 1

            if i == 0:
                current_tokens = orig_tokens[:, prefilled_len:]
                current_position_ids = position_ids[:, prefilled_len:prompt_len]
                current_attention_mask = active_attention_mask_buffer[:, :prompt_len]
            else:
                current_attention_mask = active_attention_mask_buffer[:, :prompt_len + i]
                current_position_ids = (valid_token_counts - 1).clamp(min=0)

            # 无 prompt 左 padding 时：
            # - prefill (i == 0) 严格无 padding，可直接跳过 4D 掩码构造；
            # - decode (i > 0) 在不返回 logits 时，活跃样本全程无 padding，已结束样本输出会被覆盖丢弃，
            #   传 has_padding=False 可跳过每步 4D 掩码构造并走最快 SDPA 路径。
            skip_padding_mask = (
                is_llm_model
                and (not has_prompt_padding)
                and (i == 0 or not return_logits)
            )

            with autocast(gen_device_type):
                if i == 0 and group_size > 1:
                    unique_tokens = current_tokens[::group_size]
                    unique_attention_mask = current_attention_mask[::group_size]
                    unique_position_ids = current_position_ids[::group_size]

                    step_kwargs = {
                        'attention_mask': unique_attention_mask,
                        'position_ids': unique_position_ids,
                        'past_key_values': kv_cache,
                        'use_cache': True,
                    }
                    if is_llm_model:
                        step_kwargs['logits_to_keep'] = 1
                        if skip_padding_mask:
                            step_kwargs['has_padding'] = False

                    result = model(unique_tokens, **step_kwargs)
                    logits = result['logits'][:, -1:, :].repeat_interleave(group_size, dim=0)
                else:
                    step_kwargs = {
                        'attention_mask': current_attention_mask,
                        'position_ids': current_position_ids,
                        'past_key_values': kv_cache,
                        'use_cache': True,
                    }
                    if is_llm_model:
                        step_kwargs['logits_to_keep'] = 1
                        if skip_padding_mask:
                            step_kwargs['has_padding'] = False

                    result = model(current_tokens, **step_kwargs)
                    logits = result['logits']

            logits = logits[:, -1, :]

            if return_logits:
                if padded_logits is None:
                    vocab_size = logits.shape[-1]
                    padded_logits = torch.zeros(
                        (batch_size, max_new_tokens, vocab_size),
                        dtype=logits.dtype,
                        device=device
                    )
                padded_logits[:, i, :] = logits

            # 升至 FP32 再进入采样 warper，避免半精度下温度缩放/重复惩罚溢出为 +inf
            logits = logits.float()

            if suppress_tokens:
                logits = _suppress_warper(logits, suppress_tokens)

            if repetition_penalty and repetition_penalty != 1.0:
                if active_orig_idx is None:
                    current_context = full_sequence_buffer[:, prompt_len:prompt_len + i]
                else:
                    current_context = full_sequence_buffer[active_orig_idx, prompt_len:prompt_len + i]
                logits = _repetition_penalty_warper(
                    logits,
                    current_context,
                    repetition_penalty,
                    exclude_tokens=special_tokens
                )

            has_temp = (temperature is not None and temperature > 0)
            has_top_k = (top_k is not None and top_k > 0)
            has_top_p = (top_p is not None and 0 < top_p < 1)
            multinomial = (temperature != 0) and (has_temp or has_top_k or has_top_p)
            if multinomial:
                if has_temp:
                    logits = _temperature_warper(logits, temperature)

                if has_top_k:
                    logits = _top_k_warper(logits, top_k)

                if top_p is not None and 0 < top_p <= 1:
                    logits = _top_p_warper(logits, top_p)

            if multinomial:
                next_token_active = _safe_multinomial_sample(logits)
            else:
                next_token_active = logits.argmax(dim=-1, keepdim=True)

            next_token = torch.where(
                done.unsqueeze(1),
                pad_token_tensor,
                next_token_active
            )

            if active_orig_idx is None:
                full_sequence_buffer[:, prompt_len + i] = next_token.squeeze(-1)
            else:
                full_sequence_buffer[active_orig_idx, prompt_len + i] = next_token.squeeze(-1)
            current_tokens = next_token

            active_mask = (~done).long()
            active_attention_mask_buffer[:, prompt_len + i] = active_mask.to(active_attention_mask_buffer.dtype)
            valid_token_counts = valid_token_counts + active_mask.unsqueeze(-1)

            if end_token is not None:
                new_done = (next_token.squeeze(-1) == end_token)
                done = done | new_done

    # 降频检查 done.all() 时可能多跑数步全 pad 尾巴，循环结束后用单次规约精确裁齐长度
    if actual_gen_len > 0 and effective_check_interval > 1:
        gen_mask = active_attention_mask_buffer[:, prompt_len:prompt_len + actual_gen_len]
        actual_gen_len = int(gen_mask.any(dim=0).long().sum().item())

    final_full_sequences = full_sequence_buffer[:, :prompt_len + actual_gen_len]

    if padded_logits is not None:
        final_padded_logits = padded_logits[:, :actual_gen_len, :]
    else:
        final_padded_logits = None

    return final_full_sequences, final_padded_logits