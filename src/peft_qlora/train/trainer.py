"""Hardware-aware Mixed-Precision Trainer for Unified PEFT (He 2021) & 4-bit NF4 QLoRA.

Specifically engineered for Kaggle's free GPU accelerators via `krun` (`kaggle-compute`):
  - NVIDIA Tesla P100 (16 GB, Pascal SM 6.0) & Dual Tesla T4 (2x 16 GB, Turing SM 7.5):
    Neither architecture supports native hardware BF16. This trainer automatically keeps frozen
    backbone weights in FP16 (or bit-packed 4-bit NF4) while maintaining trainable PEFT adapter
    weights in FP32 master precision under `torch.amp.autocast('cuda', dtype=torch.float16)` +
    `GradScaler`, eliminating FP16 gradient underflow/overflow (`NaN`s).
"""

from __future__ import annotations

import copy
import csv
from functools import partial
import json
import math
from pathlib import Path
import random
import time
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from peft_qlora.config import ExperimentConfig
from peft_qlora.data.text2sql import (
    SQLExample,
    Text2SQLSFTDataset,
    collate_sft_batch,
    load_text2sql_splits,
)
from peft_qlora.eval.sql_metrics import SQLEvalReport, evaluate_sql_predictions
from peft_qlora.generation import generate_sql_for_examples
from peft_qlora.peft.unified import UnifiedPEFTModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WordLevelSmokeTokenizer:
    """Deterministic offline SQL/English word-level tokenizer for zero-network `--smoke-test` runs."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<|endoftext|>"
        base_tokens = [
            "<pad>", "<|endoftext|>", "<unk>", "\n", "###", "System:", "Schema:", "Question:", "SQL:",
            "SELECT", "FROM", "WHERE", "GROUP", "BY", "ORDER", "ASC", "DESC", "COUNT(*)", "COUNT",
            "AVG", "SUM", "MIN", "MAX", "DISTINCT", "JOIN", "AS", "ON", "AND", "OR", "CREATE", "TABLE",
            "INTEGER", "VARCHAR", "REAL", "(", ")", ",", ";", "=", ">", "<", "*", "T1", "T2",
            "department", "dept_id", "name", "budget", "building", "student", "id", "major", "gpa",
            "age", "orders", "order_id", "customer", "city", "amount", "status", "employee", "emp_id",
            "full_name", "role", "salary", "project", "proj_id", "lead_id", "title",
        ]
        self.tok2id: dict[str, int] = {tok: i for i, tok in enumerate(base_tokens)}
        self.id2tok: dict[int, str] = {i: tok for tok, i in self.tok2id.items()}

    def _hash_token(self, tok: str) -> int:
        if tok in self.tok2id:
            return self.tok2id[tok]
        # Deterministic bucket in [len(tok2id), vocab_size)
        base = len(self.tok2id)
        span = max(1, self.vocab_size - base)
        idx = base + (sum(ord(c) * (i + 1) for i, c in enumerate(tok)) % span)
        if idx not in self.id2tok:
            self.id2tok[idx] = tok
        return idx

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        spaced = text
        for ch in ("(", ")", ",", ";", "\n"):
            spaced = spaced.replace(ch, f" {ch} ")
        tokens = [t for t in spaced.split(" ") if t != ""]
        ids = [self._hash_token(t) for t in tokens]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_token_id, self.eos_token_id} if skip_special_tokens else set()
        words = [self.id2tok.get(int(i), "?") for i in token_ids if int(i) not in special]
        out = " ".join(words)
        for ch in ("(", ")", ",", ";"):
            out = out.replace(f" {ch}", ch)
        out = out.replace("( ", "(")
        return out.strip()


def resolve_device_and_precision(requested: str = "auto") -> tuple[torch.device, str, torch.dtype]:
    """Select `(device, amp_mode, backbone_dtype)` tailored to P100/T4, Ampere+, MPS, or CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        major, _ = torch.cuda.get_device_capability(0)
        if requested == "auto":
            # Pascal (P100 = 6.0) and Turing (T4 = 7.5) lack native BF16 tensor cores -> use FP16 AMP
            amp_mode = "bf16" if major >= 8 else "fp16"
        else:
            amp_mode = requested
        backbone_dtype = (
            torch.bfloat16
            if amp_mode == "bf16"
            else (torch.float16 if amp_mode == "fp16" else torch.float32)
        )
        return device, amp_mode, backbone_dtype

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "fp32", torch.float32

    return torch.device("cpu"), "fp32", torch.float32


def load_backbone_and_tokenizer(
    model_name: str,
    backbone_dtype: torch.dtype,
    device: torch.device,
    is_full_ft: bool = False,
    smoke_test: bool = False,
) -> tuple[nn.Module, Any]:
    """Load HuggingFace CausalLM + Tokenizer (or tiny offline Qwen2 model in `--smoke-test` mode)."""
    if smoke_test:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tokenizer = WordLevelSmokeTokenizer(vocab_size=512)
        tiny_cfg = Qwen2Config(
            vocab_size=tokenizer.vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        load_dtype = torch.float32 if (is_full_ft or device.type != "cuda") else backbone_dtype
        model = Qwen2ForCausalLM(tiny_cfg).to(device=device, dtype=load_dtype)
        return model, tokenizer

    from transformers import AutoModelForCausalLM, AutoTokenizer

    import transformers
    from packaging.version import Version

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, local_files_only=True
        )
        local_only = True
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        local_only = False

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # For Full Fine-Tuning under FP16 GradScaler, master weights MUST stay FP32;
    # for frozen PEFT / QLoRA, loading the backbone directly in FP16 halves VRAM immediately!
    load_dtype = (
        torch.float32
        if (is_full_ft and backbone_dtype == torch.float16)
        else backbone_dtype
    )
    dtype_kwarg = (
        {"dtype": load_dtype}
        if Version(transformers.__version__) >= Version("5.0.0")
        else {"torch_dtype": load_dtype}
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_only,
        **dtype_kwarg,
    )
    model.to(device)
    return model, tokenizer


def build_optimizer_and_scheduler(
    model: UnifiedPEFTModel,
    lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_ratio: float,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Build decoupled AdamW (no decay on 1D/bias/embedding tensors) + Cosine Warmup LR."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "embedding" in name or "norm" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


@torch.no_grad()
def evaluate_loss(
    model: UnifiedPEFTModel,
    loader: DataLoader,
    device: torch.device,
    amp_mode: str,
) -> float:
    """Compute average token-level validation cross-entropy loss on SQL completions."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_batches = 0
    use_autocast = device.type == "cuda" and amp_mode in {"fp16", "bf16"}
    amp_dtype = torch.float16 if amp_mode == "fp16" else torch.bfloat16

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        if use_autocast:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        if out.loss is not None and torch.isfinite(out.loss):
            total_loss += float(out.loss.item())
            total_batches += 1

    if was_training:
        model.train()
    return total_loss / max(total_batches, 1)


def _write_before_after_markdown(
    path: Path,
    run_name: str,
    method: str,
    before_report: SQLEvalReport,
    after_report: SQLEvalReport,
) -> None:
    """Render a side-by-side Before vs. After Text-to-SQL qualitative Markdown comparison."""
    lines = [
        f"# Qualitative text-to-SQL comparison — `{run_name}` (`{method}`)",
        "",
        "## Aggregate test metrics (before vs. after fine-tuning)",
        "",
        "| Stage | Exact match (%) | Schema executable (%) | SQLite syntax valid (%) | SQL token F1 (%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        (
            f"| **Before (untuned base)** | {before_report.exact_match * 100:.2f}% | "
            f"{before_report.schema_exec_rate * 100:.2f}% | "
            f"{before_report.syntax_valid_rate * 100:.2f}% | "
            f"{before_report.token_f1 * 100:.2f}% |"
        ),
        (
            f"| **After (`{method}`)** | **{after_report.exact_match * 100:.2f}%** | "
            f"**{after_report.schema_exec_rate * 100:.2f}%** | "
            f"**{after_report.syntax_valid_rate * 100:.2f}%** | "
            f"**{after_report.token_f1 * 100:.2f}%** |"
        ),
        "",
        "## Sample predictions on held-out test queries",
        "",
    ]

    n_show = min(8, len(before_report.samples), len(after_report.samples))
    for i in range(n_show):
        b = before_report.samples[i]
        a = after_report.samples[i]
        lines.extend(
            [
                f"### Example {i + 1}",
                f"- **Schema**: `{a['schema']}`",
                f"- **Question**: {a['question']}",
                f"- **Gold SQL**: `{a['gold_sql']}`",
                f"- **Before (Base Zero-Shot)**: `{b['pred_sql']}` *(Schema-Exec: {b['schema_executable']}, EM: {b['exact_match']})*",
                f"- **After (`{method}`)**: `{a['pred_sql']}` *(Schema-Exec: {a['schema_executable']}, EM: {a['exact_match']})*",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(cfg: ExperimentConfig, smoke_test: bool = False) -> dict[str, Any]:
    """Execute end-to-end Text-to-SQL preparation, Before-eval, Unified PEFT training, & After-eval."""
    if smoke_test:
        cfg = copy.deepcopy(cfg)
        cfg.data.dataset_name = "synthetic"
        cfg.data.train_size = 24
        cfg.data.val_size = 8
        cfg.data.test_size = 8
        cfg.data.max_seq_len = 128
        cfg.data.max_new_tokens = 24
        cfg.train.epochs = 1
        cfg.train.batch_size = 4
        cfg.train.eval_batch_size = 4
        cfg.train.grad_accum_steps = 1
        cfg.train.eval_gen_samples = 6
        cfg.train.final_test_samples = 8
        cfg.train.log_every = 2

    seed_everything(cfg.train.seed)
    device, amp_mode, backbone_dtype = resolve_device_and_precision(cfg.train.precision)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type.upper()
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0

    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(run_dir / "config.yaml")

    print(
        f"[peft-sql] Run `{cfg.run_name}` | Method: `{cfg.peft.method}` | "
        f"Model: `{cfg.model_name if not smoke_test else 'tiny-qwen2-smoke'}` | "
        f"Device: {gpu_name} (count={gpu_count}, amp={amp_mode})"
    )

    # 1. Load Text-to-SQL splits
    train_ex, val_ex, test_ex = load_text2sql_splits(cfg.data)
    print(
        f"[peft-sql] Loaded `{cfg.data.dataset_name}` splits -> "
        f"train={len(train_ex)}, val={len(val_ex)}, test={len(test_ex)}"
    )

    # 2. Load backbone & wrap in UnifiedPEFTModel (He et al., 2021 + NF4 QLoRA)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    base_model, tokenizer = load_backbone_and_tokenizer(
        model_name=cfg.model_name,
        backbone_dtype=backbone_dtype,
        device=device,
        is_full_ft=(cfg.peft.method == "full_ft"),
        smoke_test=smoke_test,
    )
    if cfg.train.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()

    peft_model = UnifiedPEFTModel(base_model=base_model, peft_config=cfg.peft)
    param_summary = peft_model.parameter_summary()
    print(
        f"[peft-sql] Parameters -> trainable={param_summary.trainable_params:,} "
        f"({param_summary.trainable_ratio_pct:.3f}%), "
        f"effective_inference={param_summary.effective_inference_trainable_params:,}, "
        f"storage={param_summary.model_storage_mb:.1f} MB"
    )

    # 3. Evaluate BEFORE fine-tuning on the held-out test slice!
    #    Note: because LoRA (B=0) and BottleneckAdapter (up_proj=0) initialize to exact 0 delta,
    #    evaluating at step 0 gives the exact untuned base model predictions (and near-zero
    #    perturbation for Prefix-Tuning).
    eval_test_slice = test_ex[: min(cfg.train.final_test_samples, len(test_ex))]
    print(f"[peft-sql] Running BEFORE fine-tuning evaluation on {len(eval_test_slice)} test queries...")
    t_eval0 = time.time()
    before_preds = generate_sql_for_examples(
        model=peft_model,
        examples=eval_test_slice,
        tokenizer=tokenizer,
        batch_size=cfg.train.eval_batch_size,
        max_new_tokens=cfg.data.max_new_tokens,
        device=device,
    )
    before_report = evaluate_sql_predictions(eval_test_slice, before_preds)
    print(
        f"[peft-sql] BEFORE -> EM={before_report.exact_match * 100:.2f}% | "
        f"Schema-Exec={before_report.schema_exec_rate * 100:.2f}% | "
        f"Syntax-Valid={before_report.syntax_valid_rate * 100:.2f}% | "
        f"Token-F1={before_report.token_f1 * 100:.2f}% ({time.time() - t_eval0:.1f}s)"
    )

    # Build dataloaders
    collate_fn = partial(collate_sft_batch, pad_token_id=int(tokenizer.pad_token_id))
    train_ds = Text2SQLSFTDataset(train_ex, tokenizer, max_seq_len=cfg.data.max_seq_len)
    val_ds = Text2SQLSFTDataset(val_ex, tokenizer, max_seq_len=cfg.data.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    initial_val_loss = evaluate_loss(peft_model, val_loader, device=device, amp_mode=amp_mode)
    history_rows: list[dict[str, Any]] = [
        {
            "step": 0,
            "epoch": 0.0,
            "train_loss": round(initial_val_loss, 5),
            "val_loss": round(initial_val_loss, 5),
            "val_exact_match": round(before_report.exact_match, 4),
            "val_schema_exec": round(before_report.schema_exec_rate, 4),
            "lr": 0.0,
            "tokens_per_sec": 0.0,
            "peak_vram_mb": round(
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
            )
            if device.type == "cuda"
            else 0.0,
        }
    ]

    train_wall_sec = 0.0
    avg_tokens_per_sec = 0.0
    best_val_loss = initial_val_loss

    # 4. Supervised Fine-Tuning loop (skipped only for `zero_shot`)
    if cfg.peft.method != "zero_shot" and param_summary.trainable_params > 0:
        steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.train.grad_accum_steps))
        total_opt_steps = max(1, steps_per_epoch * cfg.train.epochs)
        optimizer, scheduler = build_optimizer_and_scheduler(
            model=peft_model,
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            total_steps=total_opt_steps,
            warmup_ratio=cfg.train.warmup_ratio,
        )

        use_fp16_scaler = device.type == "cuda" and amp_mode == "fp16"
        use_autocast = device.type == "cuda" and amp_mode in {"fp16", "bf16"}
        amp_dtype = torch.float16 if amp_mode == "fp16" else torch.bfloat16
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        global_step = 0
        total_tokens_processed = 0
        t_train_start = time.time()
        window_loss = 0.0
        window_micro_steps = 0
        best_adapter_snapshot: dict[str, torch.Tensor] | None = None

        for epoch in range(1, cfg.train.epochs + 1):
            peft_model.train()
            optimizer.zero_grad(set_to_none=True)

            for micro_idx, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                non_pad_tokens = int(attention_mask.sum().item())
                total_tokens_processed += non_pad_tokens

                if use_autocast:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        outputs = peft_model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                        loss = outputs.loss / cfg.train.grad_accum_steps
                else:
                    outputs = peft_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss / cfg.train.grad_accum_steps

                if use_fp16_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                window_loss += float(outputs.loss.item())
                window_micro_steps += 1

                is_step_boundary = (
                    micro_idx % cfg.train.grad_accum_steps == 0
                    or micro_idx == len(train_loader)
                )
                if is_step_boundary:
                    if use_fp16_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        peft_model.trainable_parameters(), cfg.train.max_grad_norm
                    )
                    if use_fp16_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if global_step % cfg.train.log_every == 0 or global_step == total_opt_steps:
                        elapsed = max(1e-6, time.time() - t_train_start)
                        tps = total_tokens_processed / elapsed
                        cur_lr = scheduler.get_last_lr()[0]
                        avg_tr_loss = window_loss / max(1, window_micro_steps)
                        vram_mb = (
                            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                            if device.type == "cuda"
                            else 0.0
                        )
                        print(
                            f"  [epoch {epoch}/{cfg.train.epochs} | step {global_step}/{total_opt_steps}] "
                            f"train_loss={avg_tr_loss:.4f} | lr={cur_lr:.2e} | "
                            f"tok/s={tps:,.0f} | peak_vram={vram_mb:.0f} MB"
                        )

            # End-of-epoch validation
            val_loss = evaluate_loss(peft_model, val_loader, device=device, amp_mode=amp_mode)
            val_gen_slice = val_ex[: min(cfg.train.eval_gen_samples, len(val_ex))]
            val_preds = generate_sql_for_examples(
                model=peft_model,
                examples=val_gen_slice,
                tokenizer=tokenizer,
                batch_size=cfg.train.eval_batch_size,
                max_new_tokens=cfg.data.max_new_tokens,
                device=device,
            )
            val_report = evaluate_sql_predictions(val_gen_slice, val_preds, max_saved_samples=0)
            elapsed = max(1e-6, time.time() - t_train_start)
            tps = total_tokens_processed / elapsed
            vram_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            )
            avg_tr_loss = window_loss / max(1, window_micro_steps)
            window_loss = 0.0
            window_micro_steps = 0

            print(
                f"[peft-sql] Epoch {epoch} Val -> val_loss={val_loss:.4f} | "
                f"Val EM={val_report.exact_match * 100:.2f}% | "
                f"Val Schema-Exec={val_report.schema_exec_rate * 100:.2f}%"
            )

            history_rows.append(
                {
                    "step": global_step,
                    "epoch": float(epoch),
                    "train_loss": round(avg_tr_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "val_exact_match": round(val_report.exact_match, 4),
                    "val_schema_exec": round(val_report.schema_exec_rate, 4),
                    "lr": scheduler.get_last_lr()[0],
                    "tokens_per_sec": round(tps, 1),
                    "peak_vram_mb": round(vram_mb, 2),
                }
            )

            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                if cfg.peft.method != "full_ft":
                    best_adapter_snapshot = peft_model.adapter_state_dict()

        train_wall_sec = time.time() - t_train_start
        avg_tokens_per_sec = total_tokens_processed / max(train_wall_sec, 1e-6)

        # Restore best epoch adapter weights if applicable
        if best_adapter_snapshot is not None:
            current_params = dict(peft_model.named_parameters())
            for name, cpu_tensor in best_adapter_snapshot.items():
                if name in current_params and current_params[name].requires_grad:
                    current_params[name].data.copy_(
                        cpu_tensor.to(
                            device=current_params[name].device,
                            dtype=current_params[name].dtype,
                        )
                    )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    # 5. Final AFTER fine-tuning evaluation on the exact same held-out test queries
    if cfg.peft.method == "zero_shot":
        after_report = before_report
        final_val_loss = initial_val_loss
    else:
        final_val_loss = evaluate_loss(peft_model, val_loader, device=device, amp_mode=amp_mode)
        print(
            f"[peft-sql] Running AFTER fine-tuning evaluation on {len(eval_test_slice)} test queries..."
        )
        after_preds = generate_sql_for_examples(
            model=peft_model,
            examples=eval_test_slice,
            tokenizer=tokenizer,
            batch_size=cfg.train.eval_batch_size,
            max_new_tokens=cfg.data.max_new_tokens,
            device=device,
        )
        after_report = evaluate_sql_predictions(eval_test_slice, after_preds)

    print(
        f"[peft-sql] AFTER  -> EM={after_report.exact_match * 100:.2f}% "
        f"({(after_report.exact_match - before_report.exact_match) * 100:+.2f}%) | "
        f"Schema-Exec={after_report.schema_exec_rate * 100:.2f}% "
        f"({(after_report.schema_exec_rate - before_report.schema_exec_rate) * 100:+.2f}%) | "
        f"Token-F1={after_report.token_f1 * 100:.2f}%"
    )

    # 6. Persist artifacts (automatically synced back from Kaggle by `krun`)
    saved_checkpoint_path = ""
    if cfg.train.save_adapter and cfg.peft.method not in {"zero_shot", "full_ft"}:
        ckpt_file = peft_model.save_adapter(run_dir / "adapter_weights.pt")
        saved_checkpoint_path = str(ckpt_file)
    elif cfg.peft.method == "full_ft" and cfg.train.save_full_weights:
        ckpt_file = run_dir / "full_model_weights.pt"
        torch.save(peft_model.base_model.state_dict(), ckpt_file)
        saved_checkpoint_path = str(ckpt_file)

    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    _write_before_after_markdown(
        run_dir / "before_vs_after_sql.md",
        run_name=cfg.run_name,
        method=cfg.peft.method,
        before_report=before_report,
        after_report=after_report,
    )

    metrics_payload: dict[str, Any] = {
        "run_name": cfg.run_name,
        "model_name": cfg.model_name if not smoke_test else "tiny-qwen2-smoke",
        "method": cfg.peft.method,
        "he2021_taxonomy": cfg.peft.he2021_taxonomy(),
        "parameters": param_summary.to_dict(),
        "hardware": {
            "device": gpu_name,
            "gpu_count": gpu_count,
            "amp_precision": amp_mode,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "train_wall_sec": round(train_wall_sec, 2),
            "tokens_per_sec": round(avg_tokens_per_sec, 1),
        },
        "loss": {
            "initial_val_loss": round(initial_val_loss, 5),
            "final_val_loss": round(final_val_loss, 5),
            "best_val_loss": round(best_val_loss, 5),
        },
        "before_finetuning": {
            k: v for k, v in before_report.to_dict().items() if k != "samples"
        },
        "after_finetuning": {
            k: v for k, v in after_report.to_dict().items() if k != "samples"
        },
        "improvement": {
            "exact_match_delta": round(after_report.exact_match - before_report.exact_match, 4),
            "schema_exec_delta": round(
                after_report.schema_exec_rate - before_report.schema_exec_rate, 4
            ),
            "token_f1_delta": round(after_report.token_f1 - before_report.token_f1, 4),
        },
        "checkpoint_path": saved_checkpoint_path,
    }

    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "predictions_samples.json").write_text(
        json.dumps(
            {
                "before_samples": before_report.samples,
                "after_samples": after_report.samples,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return metrics_payload
