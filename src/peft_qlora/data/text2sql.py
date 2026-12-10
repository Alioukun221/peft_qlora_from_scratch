"""Text-to-SQL dataset loading, deterministic splitting, and completion-masked SFT collation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any
import torch
from torch import Tensor
from torch.utils.data import Dataset

from peft_qlora.config import DataConfig


SYSTEM_INSTRUCTION = (
    "You are a SQL expert. Given a SQLite database schema and a user question, "
    "write a valid SQL query that answers the question. Output only the SQL query."
)


@dataclass(frozen=True)
class SQLExample:
    """Single schema-grounded Text-to-SQL example."""

    schema: str
    question: str
    sql: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def format_sql_prompt(schema: str, question: str) -> str:
    """Render the instruction prompt up to the `### SQL:\\n` completion boundary."""
    clean_schema = schema.strip()
    clean_question = question.strip()
    return (
        f"### System:\n{SYSTEM_INSTRUCTION}\n\n"
        f"### Schema:\n{clean_schema}\n\n"
        f"### Question:\n{clean_question}\n\n"
        f"### SQL:\n"
    )


def generate_synthetic_sql_examples(n: int = 300, seed: int = 42) -> list[SQLExample]:
    """Generate a rich offline multi-schema SQLite dataset for deterministic local smoke tests."""
    rng = random.Random(seed)
    catalog = [
        (
            "CREATE TABLE department (dept_id INTEGER, name VARCHAR, budget INTEGER, building VARCHAR)",
            [
                ("How many departments have a budget greater than {val}?", "SELECT COUNT(*) FROM department WHERE budget > {val}"),
                ("List the names of departments located in {bld}.", "SELECT name FROM department WHERE building = '{bld}'"),
                ("What is the average budget across all departments?", "SELECT AVG(budget) FROM department"),
                ("Show the maximum budget for each building.", "SELECT building, MAX(budget) FROM department GROUP BY building"),
            ],
        ),
        (
            "CREATE TABLE student (id INTEGER, name VARCHAR, major VARCHAR, gpa REAL, age INTEGER)",
            [
                ("Find the names of students majoring in {maj} with GPA above 3.5.", "SELECT name FROM student WHERE major = '{maj}' AND gpa > 3.5"),
                ("What is the minimum age of students in {maj}?", "SELECT MIN(age) FROM student WHERE major = '{maj}'"),
                ("Count the number of students per major ordered by count descending.", "SELECT major, COUNT(*) FROM student GROUP BY major ORDER BY COUNT(*) DESC"),
                ("List all distinct majors offered.", "SELECT DISTINCT major FROM student"),
            ],
        ),
        (
            "CREATE TABLE orders (order_id INTEGER, customer VARCHAR, city VARCHAR, amount INTEGER, status VARCHAR)",
            [
                ("What is the total order amount from {city}?", "SELECT SUM(amount) FROM orders WHERE city = '{city}'"),
                ("How many orders have status {status}?", "SELECT COUNT(*) FROM orders WHERE status = '{status}'"),
                ("List customers with orders larger than {val} sorted by amount descending.", "SELECT customer FROM orders WHERE amount > {val} ORDER BY amount DESC"),
                ("Find the average order amount for each city.", "SELECT city, AVG(amount) FROM orders GROUP BY city"),
            ],
        ),
        (
            "CREATE TABLE employee (emp_id INTEGER, full_name VARCHAR, role VARCHAR, salary INTEGER); "
            "CREATE TABLE project (proj_id INTEGER, lead_id INTEGER, title VARCHAR)",
            [
                ("List project titles and the full names of their project leads.", "SELECT T1.title, T2.full_name FROM project AS T1 JOIN employee AS T2 ON T1.lead_id = T2.emp_id"),
                ("What is the maximum salary for employees with role {role}?", "SELECT MAX(salary) FROM employee WHERE role = '{role}'"),
                ("How many employees earn less than {val}?", "SELECT COUNT(*) FROM employee WHERE salary < {val}"),
            ],
        ),
    ]
    buildings = ["Taylor", "Gates", " Packard", "Watson"]
    majors = ["Computer Science", "Mathematics", "Physics", "Statistics"]
    cities = ["Paris", "Dakar", "Montreal", "London"]
    statuses = ["shipped", "pending", "delivered"]
    roles = ["Engineer", "Researcher", "Analyst"]

    examples: list[SQLExample] = []
    for _ in range(n):
        schema, templates = rng.choice(catalog)
        q_tmpl, sql_tmpl = rng.choice(templates)
        params = {
            "val": rng.choice([500, 1000, 2500, 50000, 75000, 100000]),
            "bld": rng.choice(buildings).strip(),
            "maj": rng.choice(majors),
            "city": rng.choice(cities),
            "status": rng.choice(statuses),
            "role": rng.choice(roles),
        }
        examples.append(
            SQLExample(
                schema=schema,
                question=q_tmpl.format(**params),
                sql=sql_tmpl.format(**params),
            )
        )
    return examples


def _extract_fields(row: dict[str, Any]) -> SQLExample | None:
    schema = str(row.get("context") or row.get("schema") or "").strip()
    question = str(row.get("question") or "").strip()
    sql = str(row.get("answer") or row.get("sql") or row.get("query") or "").strip()
    if not schema or not question or not sql:
        return None
    return SQLExample(schema=schema, question=question, sql=sql)


def load_text2sql_splits(
    data_cfg: DataConfig,
) -> tuple[list[SQLExample], list[SQLExample], list[SQLExample]]:
    """Load and deterministically partition Text-to-SQL examples into `(train, val, test)`."""
    total_needed = data_cfg.train_size + data_cfg.val_size + data_cfg.test_size

    if data_cfg.dataset_name.lower() == "synthetic":
        pool = generate_synthetic_sql_examples(n=max(total_needed, 60), seed=data_cfg.seed)
        return (
            pool[: data_cfg.train_size],
            pool[data_cfg.train_size : data_cfg.train_size + data_cfg.val_size],
            pool[
                data_cfg.train_size + data_cfg.val_size : total_needed
            ],
        )

    local_jsonl = Path(data_cfg.dataset_name)
    if local_jsonl.is_file() and local_jsonl.suffix == ".jsonl":
        raw_rows = [
            json.loads(line)
            for line in local_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        from datasets import load_dataset

        cache_kwargs = {"cache_dir": data_cfg.cache_dir} if data_cfg.cache_dir else {}
        ds = load_dataset(data_cfg.dataset_name, split="train", **cache_kwargs)
        raw_rows = list(ds)

    examples: list[SQLExample] = []
    for row in raw_rows:
        parsed = _extract_fields(row)
        if parsed is not None:
            examples.append(parsed)

    rng = random.Random(data_cfg.seed)
    rng.shuffle(examples)

    if len(examples) < total_needed:
        # Proportionally scale splits if a smaller custom dataset was supplied
        n = len(examples)
        n_val = min(data_cfg.val_size, max(1, n // 10))
        n_test = min(data_cfg.test_size, max(1, n // 10))
        n_train = max(1, n - n_val - n_test)
    else:
        n_train = data_cfg.train_size
        n_val = data_cfg.val_size
        n_test = data_cfg.test_size

    train_split = examples[:n_train]
    val_split = examples[n_train : n_train + n_val]
    test_split = examples[n_train + n_val : n_train + n_val + n_test]
    return train_split, val_split, test_split


def save_splits_jsonl(
    splits: tuple[list[SQLExample], list[SQLExample], list[SQLExample]],
    out_dir: str | Path,
) -> dict[str, Path]:
    """Persist `(train, val, test)` splits as inspectable JSONL artifacts."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, items in zip(("train", "val", "test"), splits, strict=True):
        target = root / f"{name}.jsonl"
        with target.open("w", encoding="utf-8") as f:
            for ex in items:
                f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
        paths[name] = target
    return paths


class Text2SQLSFTDataset(Dataset):
    """Supervised Fine-Tuning dataset masking prompt tokens (`labels = -100`) for SQL completion."""

    def __init__(
        self,
        examples: list[SQLExample],
        tokenizer: Any,
        max_seq_len: int = 384,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.eos_token_id = tokenizer.eos_token_id
        if self.eos_token_id is None:
            raise ValueError("Tokenizer must define `eos_token_id`.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        ex = self.examples[idx]
        prompt_text = format_sql_prompt(ex.schema, ex.question)
        sql_text = ex.sql.strip()

        prompt_ids: list[int] = self.tokenizer.encode(prompt_text, add_special_tokens=True)
        answer_ids: list[int] = self.tokenizer.encode(sql_text, add_special_tokens=False) + [
            int(self.eos_token_id)
        ]

        # Ensure at least the target SQL tokens fit inside max_seq_len so loss is never all -100
        if len(answer_ids) >= self.max_seq_len:
            answer_ids = answer_ids[: self.max_seq_len - 1] + [int(self.eos_token_id)]
            prompt_ids = prompt_ids[:1]
        elif len(prompt_ids) + len(answer_ids) > self.max_seq_len:
            keep_prompt = self.max_seq_len - len(answer_ids)
            prompt_ids = prompt_ids[:keep_prompt]

        input_ids = prompt_ids + answer_ids
        labels = ([-100] * len(prompt_ids)) + answer_ids

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_sft_batch(batch: list[dict[str, Tensor]], pad_token_id: int) -> dict[str, Tensor]:
    """Right-pad variable-length SFT sequences and mask padded label positions with `-100`."""
    max_len = max(item["input_ids"].numel() for item in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), fill_value=pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), fill_value=-100, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["input_ids"].numel()
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = 1
        labels[i, :seq_len] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
