"""KV-cached autoregressive SQL generation compatible with Prefix-Tuning, MAM, LoRA, & QLoRA."""

from __future__ import annotations

import re
from typing import Any
import torch
from torch import Tensor

from peft_qlora.data.text2sql import SQLExample, format_sql_prompt
from peft_qlora.peft.unified import UnifiedPEFTModel


_STOP_MARKERS = ("###", "<|endoftext|>", "<|im_end|>", "\n\n")


def extract_clean_sql(raw_completion: str) -> str:
    """Strip markdown fences, trailing chat markers, and extra lines from generated SQL."""
    text = raw_completion.strip()

    # Handle optional ```sql ... ``` fences emitted by untuned base models
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    for marker in _STOP_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[0].strip()

    # Keep first statement up to semicolon or single logical SQL query
    if ";" in text:
        text = text.split(";", 1)[0].strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if re.match(r"^(SELECT|WITH|INSERT|UPDATE|DELETE)\b", ln, flags=re.IGNORECASE):
            lines = lines[i:]
            break

    joined = " ".join(lines).strip()
    return joined


@torch.no_grad()
def greedy_decode_batch(
    model: UnifiedPEFTModel,
    prompts: list[str],
    tokenizer: Any,
    max_new_tokens: int = 128,
    device: torch.device | None = None,
) -> list[str]:
    """Left-padded batched greedy KV-cached decoding across all Unified PEFT & Prefix models."""
    if not prompts:
        return []

    was_training = model.training
    model.eval()
    target_device = device or model._backbone_device()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    encoded = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    bsz = len(encoded)
    max_prompt_len = max(len(ids) for ids in encoded)

    # Left-pad so the final column (:-1) is the last real prompt token for every item in the batch
    input_ids = torch.full((bsz, max_prompt_len), fill_value=pad_id, dtype=torch.long, device=target_device)
    attn_mask = torch.zeros((bsz, max_prompt_len), dtype=torch.long, device=target_device)
    for i, ids in enumerate(encoded):
        L = len(ids)
        input_ids[i, max_prompt_len - L :] = torch.tensor(ids, dtype=torch.long, device=target_device)
        attn_mask[i, max_prompt_len - L :] = 1

    # 1. Prefill pass (injects virtual prefix KV states automatically when model.has_prefix)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        past_cache=None,
        use_cache=True,
    )
    past_cache = model.extract_cache(outputs)

    # Account for virtual prefix tokens in subsequent decode attention masks
    if model.has_prefix:
        prefix_ones = torch.ones(
            (bsz, model.prefix_length), dtype=attn_mask.dtype, device=target_device
        )
        running_mask = torch.cat([prefix_ones, attn_mask], dim=1)
    else:
        running_mask = attn_mask

    next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)  # (B,)
    finished = torch.zeros(bsz, dtype=torch.bool, device=target_device)
    if eos_id is not None:
        finished |= next_tokens == eos_id

    generated_cols: list[Tensor] = [next_tokens]

    # 2. Autoregressive single-token KV-cached decode steps
    for _ in range(max_new_tokens - 1):
        if bool(finished.all()):
            break

        step_input = next_tokens.unsqueeze(1)  # (B, 1)
        ones_col = torch.ones((bsz, 1), dtype=running_mask.dtype, device=target_device)
        running_mask = torch.cat([running_mask, ones_col], dim=1)

        outputs = model(
            input_ids=step_input,
            attention_mask=running_mask,
            past_cache=past_cache,
            use_cache=True,
        )
        past_cache = model.extract_cache(outputs)
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)

        if eos_id is not None:
            next_tokens = torch.where(
                finished, torch.full_like(next_tokens, eos_id), next_tokens
            )
            finished |= next_tokens == eos_id

        generated_cols.append(next_tokens)

    gen_matrix = torch.stack(generated_cols, dim=1).cpu().tolist()  # (B, T_gen)
    predictions: list[str] = []
    for seq in gen_matrix:
        if eos_id is not None and eos_id in seq:
            seq = seq[: seq.index(eos_id)]
        raw_text = tokenizer.decode(seq, skip_special_tokens=True)
        predictions.append(extract_clean_sql(raw_text))

    if was_training:
        model.train()
    return predictions


def generate_sql_for_examples(
    model: UnifiedPEFTModel,
    examples: list[SQLExample],
    tokenizer: Any,
    batch_size: int = 16,
    max_new_tokens: int = 128,
    device: torch.device | None = None,
) -> list[str]:
    """Generate clean SQL strings for a list of `SQLExample` instances in mini-batches."""
    all_preds: list[str] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        prompts = [format_sql_prompt(ex.schema, ex.question) for ex in chunk]
        preds = greedy_decode_batch(
            model=model,
            prompts=prompts,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        all_preds.extend(preds)
    return all_preds
