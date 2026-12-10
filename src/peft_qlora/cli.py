"""Command-line entrypoints for preparing Text-to-SQL data, training, sweeping, and plotting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence
import torch

from peft_qlora.config import DataConfig, ExperimentConfig
from peft_qlora.data.text2sql import load_text2sql_splits, save_splits_jsonl
from peft_qlora.eval.sql_metrics import check_sqlite_schema_execution, evaluate_sql_predictions
from peft_qlora.generation import generate_sql_for_examples
from peft_qlora.peft.unified import UnifiedPEFTModel
from peft_qlora.reporting import generate_analytical_figures, generate_empirical_report
from peft_qlora.train.trainer import (
    load_backbone_and_tokenizer,
    resolve_device_and_precision,
    run_experiment,
)


def prepare_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download, verify against SQLite3, and export Text-to-SQL JSONL splits."
    )
    parser.add_argument("--dataset", default="b-mc2/sql-create-context", help="HF dataset ID or 'synthetic'.")
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="dataset_cache/text2sql_splits")
    args = parser.parse_args(argv)

    data_cfg = DataConfig(
        dataset_name=args.dataset,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    splits = load_text2sql_splits(data_cfg)
    paths = save_splits_jsonl(splits, args.out_dir)

    # Verify schema executability of a sample of gold queries
    sample_test = splits[2][: min(200, len(splits[2]))]
    exec_ok = sum(
        1 for ex in sample_test if check_sqlite_schema_execution(ex.schema, ex.sql)[1]
    )
    rate = 100.0 * exec_ok / max(len(sample_test), 1)
    print(f"[prepare] Saved Text-to-SQL splits to `{args.out_dir}`:")
    for split_name, p in paths.items():
        print(f"  - {split_name:5s}: {p}")
    print(f"[prepare] Gold SQLite schema-executability check: {rate:.1f}% ({exec_ok}/{len(sample_test)})")
    return 0


def train_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train & evaluate a Unified PEFT (He 2021) or 4-bit NF4 QLoRA Text-to-SQL model."
    )
    parser.add_argument("--config", type=str, default="", help="Path to YAML experiment config.")
    parser.add_argument(
        "--method",
        type=str,
        default="",
        choices=[
            "",
            "zero_shot",
            "full_ft",
            "lora",
            "sequential_adapter",
            "parallel_adapter",
            "prefix_tuning",
            "mam_adapter",
            "qlora",
            "qmam",
        ],
        help="Override PEFT method.",
    )
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--train-size", type=int, default=0)
    parser.add_argument("--val-size", type=int, default=0)
    parser.add_argument("--test-size", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--rank", type=int, default=0, help="Override LoRA rank.")
    parser.add_argument("--bottleneck-dim", type=int, default=0, help="Override Adapter bottleneck.")
    parser.add_argument("--prefix-length", type=int, default=0, help="Override Prefix length.")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 3-second offline smoke test using a tiny Qwen2 model & synthetic SQL.",
    )
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
    if args.method:
        cfg.peft.method = args.method  # type: ignore[assignment]
        if not args.config and not args.run_name:
            cfg.run_name = f"qwen25_05b_{args.method}"
        if args.method in {"qlora", "qmam"}:
            cfg.peft.quantize_4bit = True
    if args.run_name:
        cfg.run_name = args.run_name
    if args.model_name:
        cfg.model_name = args.model_name
    if args.dataset:
        cfg.data.dataset_name = args.dataset
    if args.train_size > 0:
        cfg.data.train_size = args.train_size
    if args.val_size > 0:
        cfg.data.val_size = args.val_size
    if args.test_size > 0:
        cfg.data.test_size = args.test_size
    if args.epochs > 0:
        cfg.train.epochs = args.epochs
    if args.batch_size > 0:
        cfg.train.batch_size = args.batch_size
    if args.grad_accum > 0:
        cfg.train.grad_accum_steps = args.grad_accum
    if args.lr > 0.0:
        cfg.train.lr = args.lr
    if args.rank > 0:
        cfg.peft.rank = args.rank
        cfg.peft.lora_alpha = float(2 * args.rank)
    if args.bottleneck_dim > 0:
        cfg.peft.bottleneck_dim = args.bottleneck_dim
    if args.prefix_length > 0:
        cfg.peft.prefix_length = args.prefix_length
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.seed > 0:
        cfg.train.seed = args.seed
        cfg.data.seed = args.seed

    run_experiment(cfg, smoke_test=args.smoke_test)
    generate_empirical_report([cfg.output_dir, "outputs/artifacts"], report_dir="report")
    return 0


def eval_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved Unified PEFT / QLoRA adapter checkpoint on Text-to-SQL."
    )
    parser.add_argument("--config", required=True, help="Path to run config.yaml.")
    parser.add_argument("--adapter", default="", help="Path to adapter_weights.pt.")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--schema", default="", help="Optional interactive SQLite schema DDL.")
    parser.add_argument("--question", default="", help="Optional interactive natural-language question.")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.from_yaml(args.config)
    device, _, backbone_dtype = resolve_device_and_precision(cfg.train.precision)
    base_model, tokenizer = load_backbone_and_tokenizer(
        model_name=cfg.model_name,
        backbone_dtype=backbone_dtype,
        device=device,
        is_full_ft=(cfg.peft.method == "full_ft"),
        smoke_test=args.smoke_test,
    )
    peft_model = UnifiedPEFTModel(base_model=base_model, peft_config=cfg.peft)
    if args.adapter:
        peft_model.load_adapter(args.adapter)

    if args.schema and args.question:
        from peft_qlora.data.text2sql import SQLExample

        ex = SQLExample(schema=args.schema, question=args.question, sql="")
        pred = generate_sql_for_examples(
            peft_model, [ex], tokenizer, batch_size=1, max_new_tokens=cfg.data.max_new_tokens, device=device
        )[0]
        syntax_ok, exec_ok, err = check_sqlite_schema_execution(args.schema, pred)
        print(f"Predicted SQL     : {pred}")
        print(f"Syntax Valid      : {syntax_ok}")
        print(f"Schema Executable : {exec_ok}" + (f" ({err})" if err else ""))
        return 0

    _, _, test_ex = load_text2sql_splits(cfg.data)
    test_slice = test_ex[: min(args.num_samples, len(test_ex))]
    preds = generate_sql_for_examples(
        peft_model,
        test_slice,
        tokenizer,
        batch_size=cfg.train.eval_batch_size,
        max_new_tokens=cfg.data.max_new_tokens,
        device=device,
    )
    report = evaluate_sql_predictions(test_slice, preds)
    print(json.dumps({k: v for k, v in report.to_dict().items() if k != "samples"}, indent=2))
    return 0


DEFAULT_SWEEP_CONFIGS = [
    "configs/lora.yaml",
    "configs/sequential_adapter.yaml",
    "configs/parallel_adapter.yaml",
    "configs/prefix_tuning.yaml",
    "configs/mam_adapter.yaml",
    "configs/qlora.yaml",
    "configs/qmam.yaml",
]


def sweep_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the complete He et al. (2021) + QLoRA ablation suite (supports Dual-GPU 2xT4 parallelism!)."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_SWEEP_CONFIGS,
        help="List of YAML experiment configs to run.",
    )
    parser.add_argument("--include-full-ft", action="store_true", help="Also run configs/full_ft.yaml.")
    parser.add_argument("--epochs", type=int, default=0, help="Optional epoch override across all runs.")
    parser.add_argument("--train-size", type=int, default=0, help="Optional train_size override across all runs.")
    parser.add_argument(
        "--parallel-gpus",
        action="store_true",
        help="When running on Kaggle 2xT4 (2 GPUs), dispatch 2 configs concurrently (1 per GPU).",
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    config_paths = list(args.configs)
    if args.include_full_ft and "configs/full_ft.yaml" not in config_paths:
        config_paths.append("configs/full_ft.yaml")

    extra_flags: list[str] = []
    if args.epochs > 0:
        extra_flags.extend(["--epochs", str(args.epochs)])
    if args.train_size > 0:
        extra_flags.extend(["--train-size", str(args.train_size)])
    if args.smoke_test:
        extra_flags.append("--smoke-test")

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.parallel_gpus and gpu_count >= 2:
        print(f"[sweep] Detected {gpu_count} GPUs! Scheduling {len(config_paths)} runs across {gpu_count} workers...")
        queue = list(config_paths)
        active: list[tuple[int, str, subprocess.Popen]] = []
        free_gpus = list(range(gpu_count))
        failures: list[str] = []

        while queue or active:
            while queue and free_gpus:
                gpu_id = free_gpus.pop(0)
                cfg_path = queue.pop(0)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                cmd = [sys.executable, "-u", "train.py", "--config", cfg_path, *extra_flags]
                print(f"[sweep][GPU {gpu_id}] Launching `{cfg_path}`...")
                proc = subprocess.Popen(cmd, env=env)
                active.append((gpu_id, cfg_path, proc))

            still_running: list[tuple[int, str, subprocess.Popen]] = []
            for gpu_id, cfg_path, proc in active:
                ret = proc.poll()
                if ret is None:
                    still_running.append((gpu_id, cfg_path, proc))
                else:
                    free_gpus.append(gpu_id)
                    if ret != 0:
                        failures.append(f"{cfg_path} (exit={ret})")
                    else:
                        print(f"[sweep][GPU {gpu_id}] Completed `{cfg_path}`.")
            active = still_running
            if active:
                import time

                time.sleep(1.0)

        if failures:
            raise RuntimeError(f"Sweep failed on configs: {failures}")
    else:
        for idx, cfg_path in enumerate(config_paths, start=1):
            print(f"\n{'=' * 72}\n[sweep] ({idx}/{len(config_paths)}) Running `{cfg_path}`\n{'=' * 72}")
            rc = train_main(["--config", cfg_path, *extra_flags])
            if rc != 0:
                return rc

    generated = generate_empirical_report(["artifacts", "outputs/artifacts"], report_dir="report")
    print(f"[sweep] Generated unified ablation summary: { {k: str(v) for k, v in generated.items()} }")
    return 0


def plot_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate analytical He 2021 / NF4 figures and aggregate empirical run tables."
    )
    parser.add_argument(
        "--search-dirs",
        nargs="+",
        default=["artifacts", "outputs/artifacts"],
        help="Directories scanned for run `metrics.json` files.",
    )
    parser.add_argument("--report-dir", default="report")
    parser.add_argument("--analytical", action="store_true", help="Also build analytical architecture figures.")
    args = parser.parse_args(argv)

    out: dict[str, Path] = {}
    if args.analytical:
        out.update(generate_analytical_figures(args.report_dir))
    out.update(generate_empirical_report(args.search_dirs, report_dir=args.report_dir))
    for k, v in out.items():
        print(f"[plot] {k}: {v}")
    return 0
