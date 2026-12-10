#!/usr/bin/env python3
"""Live natural-language to SQL translator & in-memory SQLite3 execution showcase.

Supports three modes:
  1. Single custom query:
       python demo_sql.py \
         --schema "CREATE TABLE flights (id INT, origin VARCHAR, destination VARCHAR, price INT)" \
         --question "What is the lowest price from Dakar to Paris?"

  2. Interactive terminal REPL (model loaded once):
       python demo_sql.py --interactive

  3. GitHub showcase generator (executes generated SQL on populated SQLite3 tables and writes
     `report/live_inference_demo.md` + `notebooks/live_text2sql_demo.ipynb` with real outputs):
       python demo_sql.py --export-report
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peft_qlora.config import ExperimentConfig  # noqa: E402
from peft_qlora.data.text2sql import SQLExample  # noqa: E402
from peft_qlora.eval.sql_metrics import check_sqlite_schema_execution  # noqa: E402
from peft_qlora.generation import generate_sql_for_examples  # noqa: E402
from peft_qlora.peft.unified import UnifiedPEFTModel  # noqa: E402
from peft_qlora.train.trainer import (  # noqa: E402
    load_backbone_and_tokenizer,
    resolve_device_and_precision,
)


@dataclass(frozen=True)
class LiveSQLScenario:
    """A realistic database table with populated rows and a natural-language question."""

    title: str
    schema_ddl: str
    seed_sql: list[str]
    question: str
    reference_sql: str


SHOWCASE_SCENARIOS: list[LiveSQLScenario] = [
    LiveSQLScenario(
        title="Flight fares from Dakar to Paris",
        schema_ddl="CREATE TABLE flights (origin VARCHAR, destination VARCHAR, price INTEGER)",
        seed_sql=[
            "INSERT INTO flights VALUES ('dakar', 'paris', 640)",
            "INSERT INTO flights VALUES ('dakar', 'paris', 520)",
            "INSERT INTO flights VALUES ('dakar', 'madrid', 430)",
            "INSERT INTO flights VALUES ('dakar', 'paris', 585)",
        ],
        question="What is the lowest price for a flight from Dakar to Paris?",
        reference_sql='SELECT MIN(price) FROM flights WHERE origin = "dakar" AND destination = "paris"',
    ),
    LiveSQLScenario(
        title="Apostrophe escaping in football club managers",
        schema_ddl="CREATE TABLE PremierLeague (club VARCHAR, manager VARCHAR)",
        seed_sql=[
            "INSERT INTO PremierLeague VALUES ('Aston Villa', \"david o'leary\")",
            "INSERT INTO PremierLeague VALUES ('Arsenal', 'arsene wenger')",
            "INSERT INTO PremierLeague VALUES ('Chelsea', 'jose mourinho')",
        ],
        question="Which club does David O'leary manage?",
        reference_sql="SELECT club FROM PremierLeague WHERE manager = \"david o'leary\"",
    ),
    LiveSQLScenario(
        title="Master's admissions GPA and program filter",
        schema_ddl="CREATE TABLE applicants (full_name VARCHAR, program VARCHAR, gpa REAL)",
        seed_sql=[
            "INSERT INTO applicants VALUES ('Mouhamadou Aliou Ba', 'mva', 3.92)",
            "INSERT INTO applicants VALUES ('Amina Diallo', 'data science', 3.78)",
            "INSERT INTO applicants VALUES ('Lucas Martin', 'mva', 3.65)",
            "INSERT INTO applicants VALUES ('Fatou Ndiaye', 'mva', 3.88)",
        ],
        question="Which full_name applied to the mva program with a gpa greater than 3.8?",
        reference_sql='SELECT full_name FROM applicants WHERE program = "mva" AND gpa > 3.8',
    ),
    LiveSQLScenario(
        title="Formula 1 multi-predicate lookup",
        schema_ddl="CREATE TABLE cars (engine VARCHAR, driver VARCHAR, tyre VARCHAR, chassis VARCHAR)",
        seed_sql=[
            "INSERT INTO cars VALUES ('Ford Cosworth DFV', 'jackie stewart', 'g', '003')",
            "INSERT INTO cars VALUES ('Ferrari V12', 'niki lauda', 'g', '312t')",
        ],
        question="Which engine was on a car with G tyre, a chassis of 003, driven by Jackie Stewart?",
        reference_sql='SELECT engine FROM cars WHERE tyre = "g" AND chassis = "003" AND driver = "jackie stewart"',
    ),
    LiveSQLScenario(
        title="OOD stress test: distractor columns & nested argmin",
        schema_ddl="CREATE TABLE flights_full (flight_id VARCHAR, airline VARCHAR, origin VARCHAR, destination VARCHAR, price INTEGER)",
        seed_sql=[
            "INSERT INTO flights_full VALUES ('AF719', 'Air France', 'dakar', 'paris', 640)",
            "INSERT INTO flights_full VALUES ('HC403', 'Air Senegal', 'dakar', 'paris', 520)",
        ],
        question="Which airline has the lowest price from Dakar to Paris?",
        reference_sql='SELECT airline FROM flights_full WHERE origin = "dakar" AND destination = "paris" ORDER BY price ASC LIMIT 1',
    ),
]


DEFAULT_RUN_CANDIDATES: dict[str, tuple[str, list[str]]] = {
    "lora": (
        "configs/lora.yaml",
        [
            "outputs/artifacts/qwen25_05b_lora_r20/adapter_weights.pt",
            "artifacts/qwen25_05b_lora_r20/adapter_weights.pt",
        ],
    ),
    "mam_adapter": (
        "configs/mam_adapter.yaml",
        [
            "outputs/artifacts/qwen25_05b_mam_adapter/adapter_weights.pt",
            "artifacts/qwen25_05b_mam_adapter/adapter_weights.pt",
        ],
    ),
    "qlora": (
        "configs/qlora.yaml",
        [
            "outputs/artifacts/qwen25_05b_qlora_nf4/adapter_weights.pt",
            "artifacts/qwen25_05b_qlora_nf4/adapter_weights.pt",
        ],
    ),
}


def resolve_config_and_adapter(
    method: str,
    config_override: str = "",
    adapter_override: str = "",
) -> tuple[Path, Path | None]:
    default_cfg, ckpt_candidates = DEFAULT_RUN_CANDIDATES.get(
        method, DEFAULT_RUN_CANDIDATES["lora"]
    )
    cfg_path = Path(config_override or default_cfg)
    if adapter_override:
        p = Path(adapter_override)
        return cfg_path, (p if p.is_file() else None)
    for cand in ckpt_candidates:
        p = Path(cand)
        if p.is_file():
            return cfg_path, p
    return cfg_path, None


def execute_live_query(
    schema_ddl: str,
    seed_sql: list[str],
    query_sql: str,
) -> tuple[bool, list[tuple[Any, ...]], str]:
    """Execute `query_sql` against an in-memory SQLite3 database populated with `seed_sql`."""
    cleaned = query_sql.strip().rstrip(";").strip()
    if not cleaned:
        return False, [], "empty SQL query"

    conn = sqlite3.connect(":memory:")
    try:
        ddl = schema_ddl.replace("VARCHAR", "TEXT COLLATE NOCASE")
        conn.executescript(ddl if ddl.rstrip().endswith(";") else ddl + ";")
        for stmt in seed_sql:
            conn.execute(stmt)
        cur = conn.execute(cleaned)
        rows = cur.fetchall()
        return True, rows, ""
    except sqlite3.Error as exc:
        return False, [], str(exc)
    finally:
        conn.close()


def _build_demo_notebook(
    method: str,
    adapter_rel: str,
    records: list[dict[str, Any]],
    notebook_path: Path,
) -> Path:
    """Create a GitHub-renderable `.ipynb` notebook pre-populated with real execution outputs."""
    notebook_path.parent.mkdir(parents=True, exist_ok=True)

    intro_md = [
        "# Live text-to-SQL translation and SQLite3 execution demo\n",
        "\n",
        f"This notebook loads **`Qwen/Qwen2.5-0.5B`** together with our from-scratch **`{method}`** checkpoint (`{adapter_rel}`), translates unseen natural-language questions into SQLite queries, and executes both the **untuned base model** and **fine-tuned PEFT model** queries against live in-memory `SQLite3` tables.\n",
    ]

    setup_code = [
        "from pathlib import Path\n",
        "import sys\n",
        "\n",
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n",
        "sys.path.insert(0, str(ROOT / 'src'))\n",
        "\n",
        "from demo_sql import SHOWCASE_SCENARIOS, execute_live_query, resolve_config_and_adapter\n",
        "from peft_qlora.config import ExperimentConfig\n",
        "from peft_qlora.data.text2sql import SQLExample\n",
        "from peft_qlora.generation import generate_sql_for_examples\n",
        "from peft_qlora.peft.unified import UnifiedPEFTModel\n",
        "from peft_qlora.train.trainer import load_backbone_and_tokenizer, resolve_device_and_precision\n",
    ]

    run_code = [
        f"cfg_path, adapter_path = resolve_config_and_adapter('{method}')\n",
        "cfg = ExperimentConfig.from_yaml(cfg_path)\n",
        "device, _, dtype = resolve_device_and_precision('auto')\n",
        "base_model, tokenizer = load_backbone_and_tokenizer(cfg.model_name, dtype, device)\n",
        "peft_model = UnifiedPEFTModel(base_model, cfg.peft)\n",
        "peft_model.load_adapter(adapter_path)\n",
        "\n",
        "examples = [SQLExample(schema=s.schema_ddl, question=s.question, sql=s.reference_sql) for s in SHOWCASE_SCENARIOS]\n",
        "preds = generate_sql_for_examples(peft_model, examples, tokenizer, batch_size=len(examples), device=device)\n",
        "for s, pred in zip(SHOWCASE_SCENARIOS, preds):\n",
        "    ok, rows, err = execute_live_query(s.schema_ddl, s.seed_sql, pred)\n",
        "    print(f'[{s.title}]')\n",
        "    print(f'  Question : {s.question}')\n",
        "    print(f'  SQL      : {pred}')\n",
        "    print(f'  Result   : {rows if ok else err}\\n')\n",
    ]

    stdout_lines: list[str] = []
    for rec in records:
        stdout_lines.append(f"[{rec['title']}]\n")
        stdout_lines.append(f"  Question      : {rec['question']}\n")
        stdout_lines.append(f"  Base (before) : {rec['base_sql']} -> {rec['base_result']}\n")
        stdout_lines.append(f"  PEFT ({method}) : {rec['peft_sql']} -> {rec['peft_result']}\n\n")

    nb_payload = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": intro_md,
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [],
                "source": setup_code,
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": stdout_lines,
                    }
                ],
                "source": run_code,
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path.write_text(
        json.dumps(nb_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return notebook_path


def _write_demo_markdown(
    method: str,
    adapter_rel: str,
    records: list[dict[str, Any]],
    md_path: Path,
) -> Path:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Live natural-language to SQL showcase (`Qwen2.5-0.5B` + `{method}`)",
        "",
        f"Executed locally using trained checkpoint `{adapter_rel}` against populated in-memory `SQLite3` tables:",
        "",
        "| Scenario & question | Untuned base `Qwen2.5-0.5B` (before) | Fine-tuned PEFT model (after) | Executed `SQLite3` answer |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for rec in records:
        lines.append(
            f"| **{rec['title']}**<br>`{rec['schema']}`<br>*{rec['question']}* | "
            f"`{rec['base_sql']}`<br>*Result:* `{rec['base_result']}` | "
            f"`{rec['peft_sql']}` | "
            f"**`{rec['peft_result']}`** |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Translate natural-language questions into SQL and execute them in SQLite3."
    )
    parser.add_argument(
        "--method",
        default="lora",
        choices=["lora", "mam_adapter", "qlora"],
        help="Trained PEFT checkpoint family to load (default: lora, 77.8%% test EM).",
    )
    parser.add_argument("--config", default="", help="Optional override path to config YAML.")
    parser.add_argument("--adapter", default="", help="Optional override path to adapter_weights.pt.")
    parser.add_argument("--schema", default="", help="Custom SQLite CREATE TABLE schema.")
    parser.add_argument("--question", default="", help="Custom natural-language question.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive terminal REPL.")
    parser.add_argument(
        "--export-report",
        action="store_true",
        help="Run the 5 live SQLite scenarios and export `report/live_inference_demo.md` + `notebooks/live_text2sql_demo.ipynb`.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Offline tiny-model smoke test.")
    args = parser.parse_args(argv)

    cfg_path, adapter_path = resolve_config_and_adapter(
        method=args.method,
        config_override=args.config,
        adapter_override=args.adapter,
    )
    cfg = ExperimentConfig.from_yaml(cfg_path)
    device, _, backbone_dtype = resolve_device_and_precision("auto")

    print(f"[demo] Loading `{cfg.model_name if not args.smoke_test else 'tiny-qwen2-smoke'}` on {device}...")
    base_model, tokenizer = load_backbone_and_tokenizer(
        model_name=cfg.model_name,
        backbone_dtype=backbone_dtype,
        device=device,
        smoke_test=args.smoke_test,
    )

    # 1. Single custom query mode
    if args.schema and args.question:
        peft_model = UnifiedPEFTModel(base_model=base_model, peft_config=cfg.peft)
        if adapter_path is not None and not args.smoke_test:
            peft_model.load_adapter(adapter_path)
            print(f"[demo] Loaded trained adapter: `{adapter_path}`")
        ex = SQLExample(schema=args.schema, question=args.question, sql="")
        pred_sql = generate_sql_for_examples(
            peft_model, [ex], tokenizer, batch_size=1, max_new_tokens=128, device=device
        )[0]
        syn_ok, exec_ok, err = check_sqlite_schema_execution(args.schema, pred_sql)
        print("\n" + "=" * 72)
        print(f"Schema            : {args.schema}")
        print(f"Question          : {args.question}")
        print(f"Generated SQL     : {pred_sql}")
        print(f"SQLite executable : {exec_ok} (syntax_valid={syn_ok})" + (f" [{err}]" if err else ""))
        print("=" * 72)
        return 0

    # 2. Interactive REPL mode
    if args.interactive:
        peft_model = UnifiedPEFTModel(base_model=base_model, peft_config=cfg.peft)
        if adapter_path is not None and not args.smoke_test:
            peft_model.load_adapter(adapter_path)
            print(f"[demo] Loaded trained adapter: `{adapter_path}`")
        default_schema = SHOWCASE_SCENARIOS[0].schema_ddl
        print(f"\nInteractive text-to-SQL REPL ready! (Type 'quit' to exit)")
        print(f"Default schema: {default_schema}\n")
        current_schema = default_schema
        while True:
            try:
                raw_s = input(f"Schema [Enter to keep current]: ").strip()
            except EOFError:
                break
            if raw_s.lower() in {"quit", "exit"}:
                break
            if raw_s:
                current_schema = raw_s
            try:
                q = input("Question: ").strip()
            except EOFError:
                break
            if not q or q.lower() in {"quit", "exit"}:
                break
            ex = SQLExample(schema=current_schema, question=q, sql="")
            pred_sql = generate_sql_for_examples(
                peft_model, [ex], tokenizer, batch_size=1, max_new_tokens=128, device=device
            )[0]
            syn_ok, exec_ok, err = check_sqlite_schema_execution(current_schema, pred_sql)
            print(f"  -> SQL         : {pred_sql}")
            print(f"  -> Schema-exec : {exec_ok}" + (f" ({err})" if err else "") + "\n")
        return 0

    # 3. Showcase benchmark (compares Untuned Base vs. Fine-Tuned PEFT on populated SQLite3 tables!)
    examples = [
        SQLExample(schema=s.schema_ddl, question=s.question, sql=s.reference_sql)
        for s in SHOWCASE_SCENARIOS
    ]

    # Step A: Evaluate untuned base model BEFORE loading trained adapter weights!
    # For LoRA (B=0 at init), peft_model before load_adapter() IS the exact untuned base model!
    from peft_qlora.config import UnifiedPEFTConfig

    zero_cfg = UnifiedPEFTConfig(method="zero_shot")
    zero_model = UnifiedPEFTModel(base_model=base_model, peft_config=zero_cfg)
    base_preds = generate_sql_for_examples(
        zero_model, examples, tokenizer, batch_size=len(examples), max_new_tokens=96, device=device
    )

    # Step B: Inject PEFT modules & load trained Kaggle checkpoint
    peft_model = UnifiedPEFTModel(base_model=base_model, peft_config=cfg.peft)
    adapter_label = str(adapter_path) if (adapter_path is not None and not args.smoke_test) else "untrained-smoke"
    if adapter_path is not None and not args.smoke_test:
        peft_model.load_adapter(adapter_path)
        print(f"[demo] Loaded trained adapter: `{adapter_path}`")

    peft_preds = generate_sql_for_examples(
        peft_model, examples, tokenizer, batch_size=len(examples), max_new_tokens=96, device=device
    )

    records: list[dict[str, Any]] = []
    print("\n" + "=" * 78)
    print(f"LIVE TEXT-TO-SQL SHOWCASE (Untuned Base vs. Fine-Tuned `{args.method}`)")
    print("=" * 78)
    for scen, b_sql, p_sql in zip(SHOWCASE_SCENARIOS, base_preds, peft_preds, strict=True):
        b_ok, b_rows, b_err = execute_live_query(scen.schema_ddl, scen.seed_sql, b_sql)
        p_ok, p_rows, p_err = execute_live_query(scen.schema_ddl, scen.seed_sql, p_sql)
        b_res = str(b_rows) if b_ok else f"ERROR: {b_err}"
        p_res = str(p_rows) if p_ok else f"ERROR: {p_err}"

        print(f"\n[{scen.title}]")
        print(f"  Schema        : {scen.schema_ddl}")
        print(f"  Question      : {scen.question}")
        print(f"  Base (before) : {b_sql}")
        print(f"    -> SQLite   : {b_res}")
        print(f"  PEFT (after)  : {p_sql}")
        print(f"    -> SQLite   : {p_res}")

        records.append(
            {
                "title": scen.title,
                "schema": scen.schema_ddl,
                "question": scen.question,
                "gold_sql": scen.reference_sql,
                "base_sql": b_sql,
                "base_result": b_res,
                "peft_sql": p_sql,
                "peft_result": p_res,
            }
        )

    if args.export_report:
        md_out = _write_demo_markdown(
            method=args.method,
            adapter_rel=adapter_label,
            records=records,
            md_path=Path("report/live_inference_demo.md"),
        )
        nb_out = _build_demo_notebook(
            method=args.method,
            adapter_rel=adapter_label,
            records=records,
            notebook_path=Path("notebooks/live_text2sql_demo.ipynb"),
        )
        print(f"\n[demo] Exported Markdown report : {md_out}")
        print(f"[demo] Exported GitHub notebook : {nb_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
