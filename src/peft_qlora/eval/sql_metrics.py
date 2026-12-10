"""Schema-grounded SQLite execution & canonical SQL evaluation suite for Text-to-SQL.

Evaluates generated SQL queries across four complementary dimensions:
  1. `exact_match`       : Canonical normalized SQL string match (quotes, case, operator spacing).
  2. `syntax_valid_rate` : Fraction of predictions free of SQLite parser syntax errors.
  3. `schema_exec_rate`  : Fraction of predictions passing `EXPLAIN QUERY PLAN` inside an ephemeral
                           in-memory `sqlite3` database initialized with the ground-truth `CREATE TABLE`
                           schema (verifying real table & column grounding, zero hallucinated fields!).
  4. `token_f1`          : Macro-averaged bag-of-SQL-tokens F1 score.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
import sqlite3
from typing import Any

from peft_qlora.data.text2sql import SQLExample


_SQL_TOKEN_RE = re.compile(
    r"'[^']*'|\"[^\"]*\"|<=|>=|<>|!=|[(),;=<>+*\/-]|[A-Za-z_][A-Za-z0-9_.]*|\d+(?:\.\d+)?"
)


def tokenize_sql(sql: str) -> list[str]:
    """Lex a SQL query into normalized lowercase tokens (normalizing single/double quotes)."""
    cleaned = sql.strip().rstrip(";").strip()
    raw_tokens = _SQL_TOKEN_RE.findall(cleaned)
    norm: list[str] = []
    for tok in raw_tokens:
        if (tok.startswith('"') and tok.endswith('"')) or (
            tok.startswith("'") and tok.endswith("'")
        ):
            inner = tok[1:-1].strip().lower()
            norm.append(f"'{inner}'")
        else:
            norm.append(tok.lower())
    return norm


def normalize_sql(sql: str) -> str:
    """Canonicalize a SQL string for deterministic Exact Match comparison."""
    return " ".join(tokenize_sql(sql))


def sql_token_f1(pred_sql: str, gold_sql: str) -> float:
    """Compute multiset token-level F1 between predicted and reference SQL queries."""
    pred_toks = tokenize_sql(pred_sql)
    gold_toks = tokenize_sql(gold_sql)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0

    overlap = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return 2.0 * precision * recall / (precision + recall)


def check_sqlite_schema_execution(schema_ddl: str, pred_sql: str) -> tuple[bool, bool, str]:
    """Validate `pred_sql` against `schema_ddl` in an isolated in-memory SQLite3 engine.

    Returns:
        `(syntax_valid, schema_executable, error_message)`
    """
    query = pred_sql.strip().rstrip(";").strip()
    if not query:
        return False, False, "empty_prediction"

    conn = sqlite3.connect(":memory:")
    try:
        # Load the schema DDL (may contain multiple CREATE TABLE statements)
        try:
            conn.executescript(schema_ddl if schema_ddl.rstrip().endswith(";") else schema_ddl + ";")
        except sqlite3.Error:
            # Even if an exotic DDL type causes an error, still test query syntax below
            pass

        conn.execute(f"EXPLAIN QUERY PLAN {query}")
        return True, True, ""
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "syntax error" in msg or "incomplete input" in msg or "unrecognized token" in msg:
            return False, False, str(exc)
        # Parsed cleanly as valid SQL syntax, but referenced nonexistent table/column or ambiguous join
        return True, False, str(exc)
    except sqlite3.Error as exc:
        return False, False, str(exc)
    finally:
        conn.close()


@dataclass
class SQLEvalReport:
    """Aggregated Text-to-SQL benchmark report with qualitative sample records."""

    num_examples: int
    exact_match: float
    schema_exec_rate: float
    syntax_valid_rate: float
    token_f1: float
    samples: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["exact_match"] = round(self.exact_match, 4)
        data["schema_exec_rate"] = round(self.schema_exec_rate, 4)
        data["syntax_valid_rate"] = round(self.syntax_valid_rate, 4)
        data["token_f1"] = round(self.token_f1, 4)
        return data


def evaluate_sql_predictions(
    examples: list[SQLExample],
    predictions: list[str],
    max_saved_samples: int = 15,
) -> SQLEvalReport:
    """Evaluate generated SQL strings against ground-truth `SQLExample` references."""
    if len(examples) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(examples)} examples vs {len(predictions)} predictions."
        )
    if not examples:
        return SQLEvalReport(0, 0.0, 0.0, 0.0, 0.0, [])

    em_hits = 0
    syntax_hits = 0
    exec_hits = 0
    f1_sum = 0.0
    sample_records: list[dict[str, Any]] = []

    for i, (ex, pred) in enumerate(zip(examples, predictions, strict=True)):
        is_em = normalize_sql(pred) == normalize_sql(ex.sql)
        syntax_ok, exec_ok, err = check_sqlite_schema_execution(ex.schema, pred)
        f1 = sql_token_f1(pred, ex.sql)

        em_hits += int(is_em)
        syntax_hits += int(syntax_ok)
        exec_hits += int(exec_ok)
        f1_sum += f1

        if i < max_saved_samples:
            sample_records.append(
                {
                    "schema": ex.schema,
                    "question": ex.question,
                    "gold_sql": ex.sql,
                    "pred_sql": pred,
                    "exact_match": is_em,
                    "schema_executable": exec_ok,
                    "syntax_valid": syntax_ok,
                    "token_f1": round(f1, 4),
                    "sqlite_error": err,
                }
            )

    n = float(len(examples))
    return SQLEvalReport(
        num_examples=len(examples),
        exact_match=em_hits / n,
        schema_exec_rate=exec_hits / n,
        syntax_valid_rate=syntax_hits / n,
        token_f1=f1_sum / n,
        samples=sample_records,
    )
