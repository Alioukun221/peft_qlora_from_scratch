"""Publication-grade result aggregation, Markdown tables, and Matplotlib figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from peft_qlora.peft.budget import (
    BackboneDims,
    analytical_adapter_params,
    analytical_lora_params,
    analytical_prefix_params,
)
from peft_qlora.quantization.nf4 import build_nf4_codebook, dequantize_nf4, quantize_nf4


def discover_run_metrics(search_roots: list[str | Path]) -> list[dict[str, Any]]:
    """Collect `metrics.json` payloads across local `artifacts/` and `krun` `outputs/` directories."""
    seen_runs: dict[str, dict[str, Any]] = {}
    for root in search_roots:
        p = Path(root)
        if not p.exists():
            continue
        for metrics_file in sorted(p.rglob("metrics.json")):
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            run_name = str(data.get("run_name") or metrics_file.parent.name)
            data["_run_dir"] = str(metrics_file.parent)
            seen_runs[run_name] = data
    return list(seen_runs.values())


def generate_empirical_report(
    search_roots: list[str | Path],
    report_dir: str | Path = "report",
) -> dict[str, Path]:
    """Aggregate completed experiment runs into Markdown/CSV tables and Pareto plots."""
    out_root = Path(report_dir)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    runs = discover_run_metrics(search_roots)
    if not runs:
        return generated

    # Order runs nicely from zero-shot -> PEFT -> QLoRA -> Full FT
    method_order = {
        "zero_shot": 0,
        "prefix_tuning": 1,
        "sequential_adapter": 2,
        "parallel_adapter": 3,
        "lora": 4,
        "mam_adapter": 5,
        "qlora": 6,
        "qmam": 7,
        "full_ft": 8,
    }
    runs.sort(key=lambda r: (method_order.get(str(r.get("method", "")), 99), str(r.get("run_name", ""))))

    # 1. Write CSV summary
    csv_path = out_root / "empirical_results.csv"
    csv_rows: list[dict[str, Any]] = []
    for r in runs:
        p = r.get("parameters", {})
        hw = r.get("hardware", {})
        b = r.get("before_finetuning", {})
        a = r.get("after_finetuning", {})
        loss = r.get("loss", {})
        csv_rows.append(
            {
                "run_name": r.get("run_name", ""),
                "method": r.get("method", ""),
                "trainable_params": p.get("trainable_params", 0),
                "trainable_pct": p.get("trainable_ratio_pct", 0.0),
                "effective_inference_params": p.get("effective_inference_trainable_params", 0),
                "model_storage_mb": p.get("model_storage_mb", 0.0),
                "peak_vram_mb": hw.get("peak_vram_mb", 0.0),
                "tokens_per_sec": hw.get("tokens_per_sec", 0.0),
                "val_loss": loss.get("best_val_loss", 0.0),
                "before_em_pct": round(100.0 * float(b.get("exact_match", 0.0)), 2),
                "after_em_pct": round(100.0 * float(a.get("exact_match", 0.0)), 2),
                "after_schema_exec_pct": round(100.0 * float(a.get("schema_exec_rate", 0.0)), 2),
                "after_syntax_valid_pct": round(100.0 * float(a.get("syntax_valid_rate", 0.0)), 2),
                "after_token_f1_pct": round(100.0 * float(a.get("token_f1", 0.0)), 2),
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    generated["csv"] = csv_path

    # 2. Write Markdown summary table
    md_path = out_root / "empirical_summary.md"
    md_lines = [
        "# Text-to-SQL unified PEFT (He et al., 2021) and QLoRA ablation results",
        "",
        "| Method | He 2021 insertion & target | Trainable params (%) | Backbone storage | Peak VRAM | Best val loss | Exact match (before -> after) | Schema-exec (%) | Token F1 (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r, row in zip(runs, csv_rows, strict=True):
        tax = r.get("he2021_taxonomy", {})
        tax_desc = f"{tax.get('insertion_form', '-')} @ `{tax.get('modified_representation', '-')}`"
        md_lines.append(
            f"| **`{row['method']}`** | {tax_desc} | "
            f"{row['trainable_params']:,} ({row['trainable_pct']:.3f}%) | "
            f"{row['model_storage_mb']:.1f} MB | "
            f"{row['peak_vram_mb']:.0f} MB | "
            f"{row['val_loss']:.4f} | "
            f"{row['before_em_pct']:.1f}% -> **{row['after_em_pct']:.1f}%** | "
            f"**{row['after_schema_exec_pct']:.1f}%** | "
            f"{row['after_token_f1_pct']:.1f}% |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    generated["markdown"] = md_path

    # 3. Empirical 3-panel publication figure (Val Loss Convergence, Test EM/Exec, Storage MB)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=180)
    methods = [row["method"] for row in csv_rows]
    em_before = [row["before_em_pct"] for row in csv_rows]
    em_after = [row["after_em_pct"] for row in csv_rows]
    exec_after = [row["after_schema_exec_pct"] for row in csv_rows]
    storage_mb = [row["model_storage_mb"] for row in csv_rows]

    # Panel A: Epoch-by-Epoch Validation Loss (Epochs 1..N) from history.csv
    palette = {
        "prefix_tuning": "#64748b",
        "sequential_adapter": "#f97316",
        "parallel_adapter": "#10b981",
        "lora": "#2563eb",
        "mam_adapter": "#eab308",
        "qlora": "#7c3aed",
        "qmam": "#db2777",
        "full_ft": "#ef4444",
    }
    plotted_history = False
    for r in runs:
        m_name = str(r.get("method", ""))
        hist_file = Path(str(r.get("_run_dir", ""))) / "history.csv"
        if not hist_file.is_file():
            continue
        epochs_x: list[float] = []
        vloss_y: list[float] = []
        with hist_file.open("r", encoding="utf-8") as hf:
            for hrow in csv.DictReader(hf):
                ep = float(hrow.get("epoch", 0.0))
                if ep >= 1.0:
                    epochs_x.append(ep)
                    vloss_y.append(float(hrow.get("val_loss", 0.0)))
        if epochs_x:
            ls = "--" if m_name in {"qlora", "qmam"} else "-"
            axes[0].plot(
                epochs_x,
                vloss_y,
                marker="o",
                lw=2.1,
                ls=ls,
                color=palette.get(m_name, "#334155"),
                label=m_name,
            )
            plotted_history = True

    if plotted_history:
        axes[0].set_xlabel("Training epoch")
        axes[0].set_ylabel("Validation cross-entropy loss")
        axes[0].set_title("Validation loss convergence (epochs 1–3)")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(fontsize=8.0)
    else:
        val_losses = [row["val_loss"] for row in csv_rows]
        axes[0].bar(np.arange(len(methods)), val_losses, color="#3b82f6")
        axes[0].set_xticks(np.arange(len(methods)))
        axes[0].set_xticklabels(methods, rotation=25, ha="right")
        axes[0].set_title("Best validation loss")

    # Panel B: Test exact match (before -> after) & schema executability
    x = np.arange(len(methods))
    w = 0.27
    axes[1].bar(x - w, em_before, width=w, label="Before FT (step-0 EM %)", color="#94a3b8")
    axes[1].bar(x, em_after, width=w, label="After FT (exact match %)", color="#2563eb")
    axes[1].bar(x + w, exec_after, width=w, label="After FT (schema-exec %)", color="#10b981")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=25, ha="right")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Held-out test score (%, N=500)")
    axes[1].set_title("Text-to-SQL test performance (Qwen2.5-0.5B)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="lower right")

    # Panel C: Physical model storage footprint (FP16 vs 4-bit NF4 + double quantization)
    colors = [
        "#7c3aed" if m in {"qlora", "qmam"} else ("#ef4444" if m == "full_ft" else "#3b82f6")
        for m in methods
    ]
    bars = axes[2].bar(x, storage_mb, width=0.55, color=colors)
    for bar, val in zip(bars, storage_mb, strict=True):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 16,
            f"{val:.0f} MB",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
        )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(methods, rotation=25, ha="right")
    axes[2].set_ylim(0, max(storage_mb) * 1.16)
    axes[2].set_ylabel("Physical model storage (MB)")
    axes[2].set_title("Backbone storage (FP16 vs. 4-bit NF4 + DQ)")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    emp_fig_path = fig_dir / "empirical_ablation_overview.png"
    fig.savefig(emp_fig_path)
    plt.close(fig)
    generated["empirical_plot"] = emp_fig_path

    return generated


def generate_analytical_figures(report_dir: str | Path = "report") -> dict[str, Path]:
    """Generate publication-grade analytical figures for `Qwen2.5-0.5B` & NF4 Double Quantization."""
    out_root = Path(report_dir)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Exact Qwen2.5-0.5B structural dimensions (L=24, d=896, d_ff=4864, n_h=14, n_kv=2, V=151936)
    qwen_dims = BackboneDims(
        num_layers=24,
        hidden_size=896,
        intermediate_size=4864,
        num_attention_heads=14,
        num_key_value_heads=2,
        vocab_size=151936,
    )
    total_qwen_params = 494_032_768

    # Figure 1: He et al. (2021) Trainable Parameter Scaling & Backbone Memory Footprint
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    ranks = np.array([4, 8, 16, 32, 64, 128])
    lora_attn_m = [
        analytical_lora_params(qwen_dims, int(r), ["q_proj", "k_proj", "v_proj", "o_proj"]) / 1e6
        for r in ranks
    ]
    lora_all_m = [
        analytical_lora_params(
            qwen_dims,
            int(r),
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        / 1e6
        for r in ranks
    ]
    par_ffn_m = [analytical_adapter_params(qwen_dims, int(r), "ffn") / 1e6 for r in ranks]
    mam_m = [
        (
            analytical_prefix_params(qwen_dims, prefix_length=16, use_mlp=False)
            + analytical_adapter_params(qwen_dims, int(r), "ffn")
        )
        / 1e6
        for r in ranks
    ]

    axes[0].plot(ranks, lora_attn_m, "o-", lw=2.2, label="LoRA (attn: q,k,v,o)", color="#2563eb")
    axes[0].plot(ranks, par_ffn_m, "s-", lw=2.2, label="Parallel adapter (FFN)", color="#10b981")
    axes[0].plot(ranks, mam_m, "^-", lw=2.2, label="MAM adapter (prefix l=16 + FFN)", color="#f59e0b")
    axes[0].plot(ranks, lora_all_m, "d--", lw=2.0, label="LoRA (all 7 linear projs)", color="#7c3aed")
    axes[0].set_xlabel("Rank r / bottleneck dimension")
    axes[0].set_ylabel("Effective inference trainable params (millions)")
    axes[0].set_title("He et al. (2021) parameter scaling on Qwen2.5-0.5B")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # Panel B: Backbone + optimizer state VRAM breakdown for 0.5B across training regimes
    regimes = ["Full FT\n(FP32 master + AdamW)", "Unified PEFT\n(FP16 + MAM r=64)", "QLoRA / Q-MAM\n(4-bit NF4 + DQ)"]
    # Non-embedding linear weights ~357.8M, embeddings ~136.1M (tied)
    weights_gb = [
        (total_qwen_params * 4) / (1024**3),
        (total_qwen_params * 2) / (1024**3),
        ((357_826_560 * 4.127 / 8.0) + (136_206_208 * 2)) / (1024**3),
    ]
    opt_grad_gb = [
        (total_qwen_params * 12) / (1024**3),  # grad(4B) + m(4B) + v(4B)
        (3_500_000 * 12) / (1024**3),
        (3_500_000 * 12) / (1024**3),
    ]
    x_pos = np.arange(len(regimes))
    axes[1].bar(x_pos, weights_gb, width=0.5, label="Backbone weights (GB)", color="#3b82f6")
    axes[1].bar(
        x_pos,
        opt_grad_gb,
        width=0.5,
        bottom=weights_gb,
        label="Gradients + AdamW states (GB)",
        color="#f97316",
    )
    for i, (w_val, o_val) in enumerate(zip(weights_gb, opt_grad_gb, strict=True)):
        axes[1].text(
            i,
            w_val + o_val + 0.12,
            f"{w_val + o_val:.2f} GB",
            ha="center",
            fontweight="bold",
            fontsize=9.5,
        )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(regimes)
    axes[1].set_ylim(0, max(w + o for w, o in zip(weights_gb, opt_grad_gb, strict=True)) * 1.18)
    axes[1].set_ylabel("Static memory footprint (GB)")
    axes[1].set_title("Static memory reduction (weights + gradients + AdamW)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    scaling_fig = fig_dir / "he2021_scaling_and_memory.png"
    fig.savefig(scaling_fig)
    plt.close(fig)

    # Figure 2: Empirical NF4 Quantile Codebook vs Uniform INT4 on Gaussian Pretrained Weights
    torch.manual_seed(42)
    w_gauss = torch.randn(1024, 1024, dtype=torch.float32) * 0.02
    codebook = build_nf4_codebook().numpy()

    block_sizes = [32, 64, 128, 256, 512]
    nf4_sq_rmse: list[float] = []
    nf4_dq_rmse: list[float] = []
    int4_uniform_rmse: list[float] = []

    for bsz in block_sizes:
        p_sq, s_sq = quantize_nf4(w_gauss, block_size=bsz, double_quant=False)
        rec_sq = dequantize_nf4(p_sq, s_sq, target_dtype=torch.float32)
        nf4_sq_rmse.append(float((w_gauss - rec_sq).pow(2).mean().sqrt() / w_gauss.std()))

        p_dq, s_dq = quantize_nf4(w_gauss, block_size=bsz, double_quant=True)
        rec_dq = dequantize_nf4(p_dq, s_dq, target_dtype=torch.float32)
        nf4_dq_rmse.append(float((w_gauss - rec_dq).pow(2).mean().sqrt() / w_gauss.std()))

        # Compare against uniform 16-level symmetric INT4 [-1, 1] blockwise quantization
        blocks = w_gauss.reshape(-1, bsz)
        c1 = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        u_grid = torch.linspace(-1.0, 1.0, steps=16)
        u_mids = 0.5 * (u_grid[:-1] + u_grid[1:])
        u_idx = torch.bucketize((blocks / c1).contiguous(), u_mids)
        rec_u = (u_grid[u_idx] * c1).reshape_as(w_gauss)
        int4_uniform_rmse.append(float((w_gauss - rec_u).pow(2).mean().sqrt() / w_gauss.std()))

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.6), dpi=180)
    z_grid = np.linspace(-3.2, 3.2, 400)
    pdf = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z_grid**2)
    axes2[0].plot(z_grid, pdf, color="#1e293b", lw=2.0, label="Standard normal density N(0, 1)")
    # Scale codebook by typical block max (~2.5 sigma for B=64) to illustrate quantile concentration
    scaled_cb = codebook * 2.5
    for idx_c, val in enumerate(scaled_cb):
        axes2[0].axvline(
            val,
            color="#2563eb",
            alpha=0.65,
            ls="--",
            lw=1.1,
            label="NF4 quantile bins (16 levels)" if idx_c == 0 else None,
        )
    axes2[0].axvline(0.0, color="#ef4444", lw=1.8, label="Exact zero bin (0.0)")
    axes2[0].set_xlabel("Normalized weight value")
    axes2[0].set_ylabel("Probability density")
    axes2[0].set_title("Information-theoretic NF4 quantiles (dense near zero)")
    axes2[0].grid(True, alpha=0.2)
    axes2[0].legend(fontsize=8.5)

    axes2[1].plot(block_sizes, int4_uniform_rmse, "s--", lw=2.0, color="#ef4444", label="Uniform 4-bit (symmetric grid)")
    axes2[1].plot(block_sizes, nf4_sq_rmse, "o-", lw=2.2, color="#2563eb", label="NF4 (FP32 block scales)")
    axes2[1].plot(block_sizes, nf4_dq_rmse, "^-", lw=2.0, color="#10b981", label="NF4 + double quantization (INT8 scales)")
    axes2[1].set_xscale("log", base=2)
    axes2[1].set_xticks(block_sizes)
    axes2[1].set_xticklabels([str(b) for b in block_sizes])
    axes2[1].set_xlabel("Quantization block size B1")
    axes2[1].set_ylabel("Normalized reconstruction RMSE (||W - W_hat||_2 / ||W||_2)")
    axes2[1].set_title("4-bit reconstruction error: uniform INT4 vs. NF4 + DQ")
    axes2[1].grid(True, alpha=0.25)
    axes2[1].legend(fontsize=8.5)

    fig2.tight_layout()
    nf4_fig = fig_dir / "nf4_quantization_analysis.png"
    fig2.savefig(nf4_fig)
    plt.close(fig2)

    return {"he2021_scaling": scaling_fig, "nf4_analysis": nf4_fig}
