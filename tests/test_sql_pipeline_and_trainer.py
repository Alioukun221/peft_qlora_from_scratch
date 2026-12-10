"""End-to-end tests for Text-to-SQL collation, SQLite schema evaluator, and Unified PEFT trainer."""

from __future__ import annotations

from pathlib import Path
import pytest

from peft_qlora.config import ExperimentConfig, UnifiedPEFTConfig
from peft_qlora.data.text2sql import (
    SQLExample,
    Text2SQLSFTDataset,
    collate_sft_batch,
)
from peft_qlora.eval.sql_metrics import (
    check_sqlite_schema_execution,
    evaluate_sql_predictions,
    normalize_sql,
)
from peft_qlora.train.trainer import WordLevelSmokeTokenizer, run_experiment


def test_sqlite_schema_grounded_evaluator() -> None:
    schema = "CREATE TABLE head (head_id INTEGER, name VARCHAR, age INTEGER)"

    # 1. Valid & schema-grounded query
    syn_ok, exec_ok, err = check_sqlite_schema_execution(
        schema, "SELECT COUNT(*) FROM head WHERE age > 56;"
    )
    assert syn_ok is True and exec_ok is True and err == ""

    # 2. Syntactically valid SQL, but hallucinates nonexistent column `salary`
    syn_ok2, exec_ok2, err2 = check_sqlite_schema_execution(
        schema, "SELECT AVG(salary) FROM head"
    )
    assert syn_ok2 is True and exec_ok2 is False and "no such column" in err2.lower()

    # 3. Broken SQL syntax
    syn_ok3, exec_ok3, _ = check_sqlite_schema_execution(
        schema, "SELECT FROM WHERE ???"
    )
    assert syn_ok3 is False and exec_ok3 is False

    # 4. Canonical normalization equates quote styles, case, and trailing semicolon
    assert normalize_sql('select Name from head where name = "Alice";') == normalize_sql(
        "SELECT name FROM head WHERE name='alice'"
    )

    ex = SQLExample(schema=schema, question="Count older heads", sql="SELECT COUNT(*) FROM head WHERE age > 56")
    rep = evaluate_sql_predictions([ex], ["select count(*) from head where age>56;"])
    assert rep.exact_match == 1.0
    assert rep.schema_exec_rate == 1.0


def test_completion_loss_masking() -> None:
    tok = WordLevelSmokeTokenizer(vocab_size=256)
    ex = SQLExample(
        schema="CREATE TABLE department (dept_id INTEGER, budget INTEGER)",
        question="What is the max budget?",
        sql="SELECT MAX(budget) FROM department",
    )
    ds = Text2SQLSFTDataset([ex], tokenizer=tok, max_seq_len=128)
    item = ds[0]
    labels = item["labels"].tolist()

    # Prompt prefix must be masked with -100; completion suffix + EOS must be supervised
    assert labels[0] == -100
    supervised = [x for x in labels if x != -100]
    assert len(supervised) >= 4
    assert supervised[-1] == tok.eos_token_id

    batch = collate_sft_batch([item], pad_token_id=tok.pad_token_id)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape


@pytest.mark.parametrize("method", ["mam_adapter", "qmam"])
def test_end_to_end_smoke_training_and_artifacts(tmp_path: Path, method: str) -> None:
    cfg = ExperimentConfig(
        run_name=f"smoke_{method}",
        output_dir=str(tmp_path),
        peft=UnifiedPEFTConfig(
            method=method,  # type: ignore[arg-type]
            prefix_length=4,
            prefix_mid_dim=32,
            bottleneck_dim=8,
            quantize_4bit=(method == "qmam"),
        ),
    )
    metrics = run_experiment(cfg, smoke_test=True)

    run_dir = tmp_path / f"smoke_{method}"
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "history.csv").is_file()
    assert (run_dir / "before_vs_after_sql.md").is_file()
    assert (run_dir / "adapter_weights.pt").is_file()
    assert metrics["parameters"]["trainable_params"] > 0
    if method == "qmam":
        assert metrics["parameters"]["frozen_nf4_weights"] > 0
