# Unified PEFT (He et al., 2021) and 4-bit NF4 QLoRA from scratch: schema-grounded text-to-SQL

A pure-PyTorch, zero-black-box implementation and empirical study of **He et al. (2021)'s unified parameter-efficient transfer learning framework** (**LoRA**, **sequential and parallel bottleneck adapters**, **GQA prefix-tuning**, and **mix-and-match `MAM` adapter**) combined with **from-scratch 4-bit NormalFloat (`NF4`) + double quantization (`QLoRA` and `Q-MAM`, Dettmers et al., 2023)**, evaluated on **schema-grounded text-to-SQL** (`b-mc2/sql-create-context`).

![He et al. (2021) scaling and static memory footprint](report/figures/he2021_scaling_and_memory.png)

---

## Highlights

- **Zero `peft` / zero `bitsandbytes` dependencies**: every adaptation layer and 4-bit quantizer is implemented directly from PyTorch tensor primitives in [`src/peft_qlora/`](src/peft_qlora/):
  - **`LoRALinear`**: parallel low-rank projection update $\Delta h(x) = \frac{\alpha}{r} (\text{Dropout}(x) A^\top) B^\top$ supporting both dense `FP16`/`FP32` and frozen `4-bit NF4` base layers, plus exact zero-latency weight folding (`merge_weights()`).
  - **`SequentialAdapterWrapper` & `ParallelAdapterWrapper`**: non-linear bottleneck adapters $\Delta h(z) = s \cdot \phi(z W_{\text{down}}) W_{\text{up}}$ contrasting Houlsby et al. (2019) sequential output insertion against He et al. (2021) parallel input insertion.
  - **`PrefixEncoder` (GQA-ready)**: prepends $l$ virtual $(P_K, P_V)$ key-value pairs per layer via `DynamicCache` (compatible with both `transformers` 4.x and 5.x), using a 2-layer `tanh` MLP reparameterization during optimization that folds algebraically (`export_folded_kv()`) into $2 L l n_{kv} d_h$ static floats at inference.
  - **`MAM` adapter (*mix-and-match*, He et al., 2021)**: allocates parameter budget jointly across **attention** (via prefix-tuning) and **FFN** (via parallel bottleneck adapters).
  - **`NF4Linear` + double quantization (`QLoRA` & `Q-MAM`)**: information-theoretically optimal 16-level normal-quantile `NF4` codebook ($\Phi^{-1}(p_i)$ with exact `0.0` bin), bit-packed `uint8` nibble storage (`2 weights/byte`), and `INT8` double quantization of blockwise `absmax` scales ($B_1=64, B_2=256 \implies \mathbf{4.127\text{ bits/weight}}$).
- **Algebraic and numerical invariants proven by `pytest` ([`tests/`](tests/))**:
  - **He et al. (2021) Eq. (5) prefix-gated equivalence**: proves $\text{Attn}(Q, [P_K; K], [P_V; V]) = (1 - \lambda(x))\text{Attn}(Q, K, V) + \lambda(x)\text{Attn}(Q, P_K, P_V)$ with causal masking to $< 10^{-10}$ in `float64` (`test_he2021_eq5_prefix_gated_attention_equivalence`).
  - **Step-0 identity preservation**: `LoRALinear`, `SequentialAdapterWrapper`, and `ParallelAdapterWrapper` satisfy $\|f_{\text{PEFT}}(x) - f_{\text{base}}(x)\|_\infty = 0$ at $t=0$.
  - **Padding-invariant batched KV-cache + prefix RoPE decoding**: left-padded batched autoregressive decoding with `MAM` adapter matches unpadded single-sequence logits to $< 10^{-5}$.
  - **Information-theoretic NF4 optimality**: verifies `NF4` + double quantization achieves strictly lower reconstruction RMSE than uniform symmetric `INT4` on Gaussian weights while matching the theoretical $4.127\text{ bits/weight}$ footprint.
- **Schema-grounded in-memory `SQLite3` evaluation**:
  - Beyond normalized string **exact match** and **SQL token F1**, [`sql_metrics.py`](src/peft_qlora/eval/sql_metrics.py) executes every example's `CREATE TABLE` DDL inside an isolated `:memory:` `sqlite3` engine and runs `EXPLAIN QUERY PLAN <predicted_sql>`, separating **SQLite syntax validity** from true **schema-grounded executability** (detecting hallucinated tables, columns, or invalid joins) and automatically generating **before vs. after** reports (`before_vs_after_sql.md`).
- **One-command remote GPU execution via [`kaggle-compute` (`krun`)](https://github.com/Alioukun221/kaggle-compute)**:
  - Hardware-aware mixed precision designed for Kaggle's free **NVIDIA Tesla P100 (`SM 6.0`, 16 GB)** and **dual Tesla T4 (`SM 7.5`, 2×16 GB)**: frozen `FP16`/`NF4` backbone + `FP32` master adapter weights under `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`, plus dual-GPU parallel ablation scheduling (`sweep.py --parallel-gpus`).

---

## Theoretical framework

### 1. He et al. (2021) unified taxonomy

Every method implemented in [`UnifiedPEFTModel`](src/peft_qlora/peft/unified.py) instantiates $h \leftarrow (1 - g(x)) h + s \cdot \Delta h(x)$ along four design dimensions:

| Method | Functional form $\Delta h$ | Modified representation | Insertion geometry | Composition / scaling $s$ |
| :--- | :--- | :---: | :---: | :---: |
| **Prefix-tuning** | $\text{Attn}(Q, P_K, P_V)$ | Attention $(K, V)$ | Parallel | Data-dependent gate $\lambda(x) \in (0, 1)$ |
| **Sequential adapter** | $\phi(h W_{\text{down}}) W_{\text{up}}$ | FFN (or attention) | Sequential (output) | Constant $s = 1.0$ |
| **Parallel adapter** | $\phi(x W_{\text{down}}) W_{\text{up}}$ | FFN | Parallel (input) | Constant $s = 4.0$ |
| **LoRA** | $x W_{\text{down}} W_{\text{up}}$ | Attention $(W_q, W_k, W_v, W_o)$ | Parallel (input) | Constant $s = \alpha / r$ |
| **MAM adapter** | $\text{Attn}(Q, P_K, P_V) \oplus \phi(x W_{\text{down}}) W_{\text{up}}$ | **Attention $(K,V)$ + FFN** | **Parallel + parallel** | $\lambda(x)$ (attn) & $s = 4.0$ (FFN) |
| **QLoRA (`NF4` + DQ)** | $x W_{\text{down}} W_{\text{up}}$ over 4-bit `NF4` $W_0$ | Attention $(W_q, W_k, W_v, W_o)$ | Parallel (input) | Constant $s = \alpha / r$ |
| **Q-MAM (`NF4` + DQ)** | `MAM` adapter over 4-bit `NF4` $W_0$ | **Attention $(K,V)$ + FFN** | **Parallel + parallel** | $\lambda(x)$ (attn) & $s = 4.0$ (FFN) |

Full algebraic proofs and GQA parameter-count equations are detailed in [`report/unified_peft_derivations.md`](report/unified_peft_derivations.md).

### 2. 4-bit NormalFloat (`NF4`) and double quantization analysis

![NF4 quantile codebook and reconstruction error](report/figures/nf4_quantization_analysis.png)

---

## Iso-parameter experimental protocol (`Qwen/Qwen2.5-0.5B`)

To isolate **architectural placement and functional form** from raw parameter count (mirroring He et al., 2021, Table 3), all primary PEFT configurations in [`configs/`](configs/) are matched to an **iso-parameter inference budget of $\approx 2.70\text{M} - 2.76\text{M}$ parameters ($\approx 0.55\%$ of `Qwen2.5-0.5B`)**:

| Config file | Method | Backbone precision | Hyperparameters | Effective inference params | % of backbone |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *(auto before-eval)* | `zero_shot` | `FP16` | Untuned pretrained baseline | $0$ | $0.000\%$ |
| [`configs/prefix_tuning.yaml`](configs/prefix_tuning.yaml) | `prefix_tuning` | `FP16` | $l = 32$ (`tanh` MLP $\to$ folded GQA KV) | $196{,}608$ | $0.040\%$ |
| [`configs/lora.yaml`](configs/lora.yaml) | `lora` | `FP16` | $r = 20, \alpha = 40$ (`q,k,v,o`) | $2{,}703{,}360$ | $0.547\%$ |
| [`configs/sequential_adapter.yaml`](configs/sequential_adapter.yaml) | `sequential_adapter` | `FP16` | $b = 64, s = 1.0$ (FFN output) | $2{,}752{,}512$ | $0.557\%$ |
| [`configs/parallel_adapter.yaml`](configs/parallel_adapter.yaml) | `parallel_adapter` | `FP16` | $b = 64, s = 4.0$ (FFN input) | $2{,}752{,}512$ | $0.557\%$ |
| [`configs/mam_adapter.yaml`](configs/mam_adapter.yaml) | **`mam_adapter`** | `FP16` | **$l = 16$ (attn) + $b = 62, s = 4.0$ (FFN)** | **$2{,}764{,}800$** | **$0.560\%$** |
| [`configs/qlora.yaml`](configs/qlora.yaml) | **`qlora`** | **`4-bit NF4 + DQ`** | $r = 20, \alpha = 40$ (`B1=64, B2=256`) | **$2{,}703{,}360$** | **$0.547\%$** |
| [`configs/qmam.yaml`](configs/qmam.yaml) | **`qmam`** | **`4-bit NF4 + DQ`** | **$l = 16$ (attn) + $b = 62$ (`B1=64, B2=256`)** | **$2{,}764{,}800$** | **$0.560\%$** |
| [`configs/full_ft.yaml`](configs/full_ft.yaml) | `full_ft` | `FP32` master / `FP16` AMP | All backbone weights (`lr = 2e-5`) | $494{,}032{,}768$ | $100.00\%$ |

Every run evaluates the model **both before and after fine-tuning** on held-out test queries from `b-mc2/sql-create-context` (completion-only cross-entropy loss with prompt tokens masked to `-100`), automatically exporting:
- `artifacts/<run_name>/metrics.json` (parameter breakdown, peak VRAM, tokens/sec, before vs. after exact match, schema executability, syntax validity, token F1)
- `artifacts/<run_name>/before_vs_after_sql.md` (side-by-side qualitative SQL comparison on held-out schemas)
- `artifacts/<run_name>/adapter_weights.pt` (~10 MB lightweight trainable adapter checkpoint)
- `report/empirical_summary.md` & `report/figures/empirical_ablation_overview.png`

---

## Empirical results (`Qwen/Qwen2.5-0.5B` on `b-mc2/sql-create-context`, Kaggle `2× Tesla T4`)

Trained for **3 epochs** (`10,000` train / `1,000` val / `500` held-out test queries, `max_seq_len = 384`, effective batch size `32`, `FP16` AMP + `FP32` master adapter weights) via `krun run --gpu 2xT4 --no-wait sweep.py --parallel-gpus` (`84.5 min` total wall-clock time across all 7 experiments):

| Method | He 2021 insertion & target | Effective inference params | Model storage | Peak VRAM | Throughput | Best val loss | Test exact match | Schema-exec | Syntax-valid | Token F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Untuned base (`FP16`)** | Zero-shot baseline ($\Delta h \equiv 0$) | $0$ ($0.00\%$) | $942.3\text{ MB}$ | $5766\text{ MB}$ | — | $0.3139$ | $47.60\%$ | $94.00\%$ | $96.80\%$ | $89.87\%$ |
| **Untuned base (`4-bit NF4`)** | Post-training `NF4 + DQ` ($\Delta h \equiv 0$) | $0$ ($0.00\%$) | **$435.8\text{ MB}$** | $5950\text{ MB}$ | — | $0.3858$ | $31.20\%$ | $91.20\%$ | $97.80\%$ | $85.00\%$ |
| **`prefix_tuning`** ($l=32$) | Parallel gated @ `attention_kv` | **$0.20\text{M}$ ($0.04\%$)** | $949.3\text{ MB}$ | **$6665\text{ MB}$** | **$3{,}838\text{ tok/s}$** | $0.0772$ | $68.40\%$ | $94.60\%$ | $97.60\%$ | $94.95\%$ |
| **`sequential_adapter`** ($b=64$) | Sequential (output) @ `ffn` | $2.75\text{M}$ ($0.55\%$) | $952.8\text{ MB}$ | $6685\text{ MB}$ | $3{,}595\text{ tok/s}$ | $0.0500$ | $75.40\%$ | $95.20\%$ | $97.80\%$ | $96.66\%$ |
| **`parallel_adapter`** ($b=64$) | Parallel (input) @ `ffn` | $2.75\text{M}$ ($0.55\%$) | $952.8\text{ MB}$ | $6685\text{ MB}$ | $3{,}604\text{ tok/s}$ | $0.0427$ | $77.60\%$ | $95.60\%$ | $98.00\%$ | $96.96\%$ |
| **`lora`** ($r=20$) | Parallel @ `q,k,v,o` | $2.70\text{M}$ ($0.54\%$) | $952.6\text{ MB}$ | $7089\text{ MB}$ | $3{,}363\text{ tok/s}$ | $0.0447$ | **$77.80\%$** | $95.60\%$ | $97.80\%$ | **$97.18\%$** |
| **`mam_adapter`** ($l=16, b=62$) | **Parallel + parallel @ `attn_kv + ffn`** | $2.76\text{M}$ ($0.56\%$) | $959.4\text{ MB}$ | $6823\text{ MB}$ | $3{,}490\text{ tok/s}$ | **$0.0425$** | $77.40\%$ | **$95.80\%$** | **$98.20\%$** | $96.96\%$ |
| **`qlora`** (`NF4 + DQ`, $r=20$) | Parallel @ `q,k,v,o` (4-bit base) | $2.70\text{M}$ ($0.54\%$) | **$446.2\text{ MB}$** | $7273\text{ MB}$ | $2{,}395\text{ tok/s}$ | $0.0468$ | $76.60\%$ | $95.00\%$ | $97.80\%$ | $96.99\%$ |
| **`qmam`** (`NF4 + DQ`, $l=16, b=62$) | **Parallel + parallel (4-bit base)** | $2.76\text{M}$ ($0.56\%$) | **$453.0\text{ MB}$** | $7014\text{ MB}$ | $2{,}524\text{ tok/s}$ | $0.0452$ | $76.60\%$ | $95.00\%$ | $97.80\%$ | $96.57\%$ |

![Empirical Kaggle dual-T4 ablation overview](report/figures/empirical_ablation_overview.png)

### Key scientific takeaways

1. **Parallel insertion strictly outperforms sequential insertion (He et al., 2021, Sec. 4.2)**:
   at the **exact same `2,752,512` (`0.554%`) trainable parameter count**, switching FFN bottleneck adapters from Houlsby sequential output insertion (`sequential_adapter`) to He et al. (2021) parallel input insertion (`parallel_adapter`) lowers validation loss from `0.0500` $\to$ `0.0427` and boosts held-out exact match by **`+2.20` percentage points (`75.40%` $\to$ `77.60%`)** with zero added memory or latency.
2. **Mix-and-match (`MAM` adapter) achieves best validation loss and schema grounding**:
   splitting the `~2.76M` inference parameter budget across **attention** (`prefix_tuning`, $l=16$) and **FFN** (`parallel_adapter`, $b=62$) achieves the **lowest validation cross-entropy loss across all methods (`0.04255`)**, the **highest schema-grounded SQLite executability (`95.80%`)**, and **`98.20%` SQLite syntax validity** (`+29.80` pts exact match over the `47.60%` untuned `FP16` base model).
3. **`QLoRA` and `Q-MAM` fully absorb small-model 4-bit quantization degradation at `-53%` storage**:
   applying raw post-training 4-bit `NF4` + double quantization to `Qwen2.5-0.5B` without fine-tuning drops zero-shot exact match from `47.60%` to `31.20%` (`-16.40` pts). Fine-tuning only `0.544%` `FP32` adapter parameters surges **`+45.40` pts to `76.60%` exact match** — recovering **`98.5%` of `FP16` PEFT performance** while cutting physical model storage from **`952.6 MB` down to `446.2 MB`** (`3.88×` compression on all `357.8M` decoder linear weights; the remaining `~260 MB` is the unquantized `151,936 × 896` `FP16` tied token embedding table). Notably, **`Q-MAM` (`0.0452` val loss) outperforms `QLoRA` (`0.0468` val loss)**, confirming that He et al. (2021)'s MAM synergy holds in 4-bit precision as well.

### Qualitative before vs. after examples (held-out test set)

Full qualitative comparisons are available in [`report/qualitative_before_vs_after_mam.md`](report/qualitative_before_vs_after_mam.md):

| Schema & question | Untuned `Qwen2.5-0.5B` (zero-shot) | Fine-tuned `MAM` adapter (`0.56%` params) |
| :--- | :--- | :--- |
| `CREATE TABLE table_name_28 (team VARCHAR, manager VARCHAR)`<br>*Which team does David O'leary manage?* | `SELECT team, manager FROM table_name_28 WHERE manager = 'David O'Leary'`<br>**SQLite crash** (`schema-exec: False` — unescaped apostrophe `'David O'Leary'` + extra projected column) | `SELECT team FROM table_name_28 WHERE manager = "david o'leary"`<br>**`schema-exec: True`, `exact match: True`** |
| `CREATE TABLE table_name_98 (engine VARCHAR, driver VARCHAR, tyre VARCHAR, chassis VARCHAR)`<br>*Which engine was on a car with G tires, a chassis model of 003 002 004 005 006, driven by Jackie Stewart?* | `SELECT * FROM table_name_98 WHERE engine = 'G' AND tyre = '002' AND chassis = '004' AND driver = '005'...`<br>**Degenerate repetition and scrambled column bindings** (`EM: False`) | `SELECT engine FROM table_name_98 WHERE tyre = "g" AND chassis = "003 002 004 005 006" AND driver = "jackie stewart"`<br>**`schema-exec: True`, `exact match: True`** |
| `CREATE TABLE table_name_22 (losing_bonus VARCHAR, drawn VARCHAR, lost VARCHAR)`<br>*What is the losing bonus with 1 draw and 13 losses?* | `SELECT losing_bonus, drawn, lost FROM table_name_22 WHERE drawn = 13 AND lost = 1`<br>**Swapped numeric predicates (`13` vs `1`)** (`EM: False`) | `SELECT losing_bonus FROM table_name_22 WHERE drawn = "1" AND lost = "13"`<br>**`schema-exec: True`, `exact match: True`** |

### Error analysis and dataset shortcut limitations

Interactive out-of-distribution testing via [`demo_sql.py`](demo_sql.py) (see full outputs in [`notebooks/live_text2sql_demo.ipynb`](notebooks/live_text2sql_demo.ipynb) and [`report/live_inference_demo.md`](report/live_inference_demo.md)) highlights two concrete dataset-induced limitations on a `0.5B` backbone:

1. **Pre-pruned schema shortcut (*column-exhaustion bias*)**: in `b-mc2/sql-create-context`, `CREATE TABLE` statements are constructed by retaining almost exclusively the columns referenced in the gold SQL query. Fine-tuned adapters internalize this correlation: given a pruned table `CREATE TABLE flights (origin VARCHAR, destination VARCHAR, price INTEGER)`, the model generates the exact query `SELECT MIN(price) FROM flights WHERE origin = "Dakar" AND destination = "Paris"`, whereas injecting unreferenced distractor columns (`flight_id`, `airline`) triggers spurious predicates on unused columns (e.g., `AND airline = "Air France"`). Mitigating this shortcut requires augmenting training prompts with randomly sampled distractor columns.
2. **Nested subquery scarcity (`~94%` WikiSQL vs. `~6%` Spider)**: because `b-mc2/sql-create-context` is dominated by flat single-table WikiSQL aggregations without nested subqueries or `ORDER BY ... LIMIT 1`, the `0.5B` model reliably solves flat aggregations and quote-escaping edge cases (`77.80%` EM) but occasionally misbinds inner `WHERE` clauses when attempting nested `argmin`/`argmax` subqueries (*"Which airline has the lowest price..."*).

---

## Repository structure

```text
peft_qlora_from_scratch/
├── configs/                          # Iso-parameter (~0.55%) YAML configs for Qwen2.5-0.5B
│   ├── lora.yaml
│   ├── sequential_adapter.yaml
│   ├── parallel_adapter.yaml
│   ├── prefix_tuning.yaml
│   ├── mam_adapter.yaml              # He et al. (2021) mix-and-match (prefix + parallel FFN)
│   ├── qlora.yaml                    # 4-bit NF4 + double quantization + LoRA
│   ├── qmam.yaml                     # 4-bit NF4 + double quantization + MAM adapter
│   └── full_ft.yaml                  # 100% parameter upper-bound baseline
├── notebooks/
│   └── live_text2sql_demo.ipynb      # GitHub-rendered live SQL translation & SQLite3 outputs
├── report/
│   ├── unified_peft_derivations.md   # Mathematical proofs (He 2021 Eq. 5, GQA budgets, NF4 DQ)
│   ├── empirical_summary.md          # Aggregated Kaggle 2xT4 ablation summary table
│   ├── empirical_results.csv         # Raw empirical metrics table
│   ├── live_inference_demo.md        # Live SQLite3 execution showcase & OOD stress test
│   └── figures/                      # Analytical & empirical ablation plots
├── src/peft_qlora/
│   ├── config.py                     # Typed dataclass configs & He 2021 4-axis taxonomy
│   ├── quantization/
│   │   └── nf4.py                    # NormalFloat4 codebook, 4-bit packing, double quant, NF4Linear
│   ├── peft/
│   │   ├── lora.py                   # LoRALinear (dense & NF4 base) + weight merging
│   │   ├── adapters.py               # BottleneckAdapter (sequential Houlsby & parallel He 2021)
│   │   ├── prefix_tuning.py          # GQA PrefixEncoder, MLP folding, Eq. (5) gated decomposition
│   │   ├── budget.py                 # Analytical parameter formulas & iso-budget solver
│   │   └── unified.py                # UnifiedPEFTModel wrapper (transformers 4.x & 5.x compatible)
│   ├── data/
│   │   └── text2sql.py               # sql-create-context loader, splits, & completion-masked SFT
│   ├── generation.py                 # Padding-invariant RoPE + prefix KV-cached SQL decoding
│   ├── eval/
│   │   └── sql_metrics.py            # In-memory SQLite3 EXPLAIN QUERY PLAN schema validator & EM/F1
│   ├── train/
│   │   └── trainer.py                # P100/T4 FP16 AMP + FP32 master-adapter trainer
│   ├── reporting.py                  # Automated CSV/Markdown tables & Matplotlib Pareto plots
│   └── cli.py                        # CLI entrypoints
├── tests/                            # 17 unit, algebraic-invariant, NF4, & end-to-end smoke tests
├── prepare_data.py                   # Top-level data preparation & SQLite verification script
├── train.py                          # Top-level single-run training entrypoint (`krun` ready)
├── sweep.py                          # Top-level full ablation runner (supports dual-GPU 2xT4)
├── demo_sql.py                       # Interactive natural-language to SQL & live SQLite3 runner
├── evaluate.py                       # Standalone checkpoint evaluation CLI
├── requirements.txt                  # Kaggle remote worker dependencies
└── .krcignore                        # Bundle exclusion rules for `kaggle-compute` (`krun`)
```

---

## Quickstart

### 1. Local environment and unit tests

Using [`uv`](https://docs.astral.sh/uv/) (Python $\ge 3.10$):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run all 17 algebraic invariant, NF4 quantization, SQLite execution, & trainer tests
pytest -v
```

### 2. Prepare and inspect the text-to-SQL dataset locally (optional)

`train.py` downloads and splits `b-mc2/sql-create-context` automatically on the fly, or you can materialize and verify the JSONL splits locally:

```bash
python prepare_data.py --dataset b-mc2/sql-create-context --train-size 10000 --val-size 1000 --test-size 1000
```

### 3. Remote GPU training on Kaggle via [`kaggle-compute` (`krun`)](https://github.com/Alioukun221/kaggle-compute)

This repository is pre-configured (`.krcignore`, `requirements.txt`, top-level `train.py` and `sweep.py`) for one-command execution on Kaggle's free **P100 (16 GB)** and **2×T4 (32 GB)** GPUs:

```bash
# 1. Verify the multi-file Kaggle bundle locally in ~15s (0 GPU quota consumed)
krun check train.py --smoke-test

# 2. Train He et al. (2021) MAM adapter on a free NVIDIA Tesla P100 (16 GB VRAM)
krun run --gpu P100 train.py --config configs/mam_adapter.yaml

# 3. Train 4-bit NF4 + double quantization QLoRA on Tesla P100
krun run --gpu P100 train.py --config configs/qlora.yaml

# 4. Run the full 7-method He et al. (2021) + QLoRA ablation suite in parallel across dual Tesla T4 GPUs
#    `sweep.py --parallel-gpus` automatically schedules 2 concurrent experiments (1 per T4 GPU)
#    and generates `report/empirical_summary.md` + `report/figures/empirical_ablation_overview.png`.
krun run --gpu 2xT4 sweep.py --parallel-gpus

# 5. Or launch detached in the background and pull trained adapters + metrics later:
krun run --gpu 2xT4 --no-wait sweep.py --parallel-gpus
krun status --watch
krun pull --print-logs
```

Once `krun` pulls remote artifacts into `./outputs/`, regenerate or refresh all local summary tables and plots at any time with:

```bash
peft-sql-plot --analytical
```

### 4. Interactive schema-grounded text-to-SQL inference

Browse the pre-executed notebook directly on GitHub in [`notebooks/live_text2sql_demo.ipynb`](notebooks/live_text2sql_demo.ipynb) (and [`report/live_inference_demo.md`](report/live_inference_demo.md)), or run [`demo_sql.py`](demo_sql.py) locally against your trained adapters:

```bash
# Run the 5-scenario live SQLite3 execution showcase and refresh the GitHub notebook/report
python demo_sql.py --method mam_adapter --export-report

# Launch an interactive REPL in your terminal to test custom questions live
python demo_sql.py --method mam_adapter --interactive

# Translate and validate a single custom query
python demo_sql.py \
  --method mam_adapter \
  --schema "CREATE TABLE flights (origin VARCHAR, destination VARCHAR, price INTEGER)" \
  --question "What is the lowest price for a flight from Dakar to Paris?"
```

---

## References

| Paper | Authors | Venue |
| :--- | :--- | :---: |
| [Towards a unified view of parameter-efficient transfer learning](https://arxiv.org/abs/2110.04366) | Junxian He, Chunting Zhou, Xuezhe Ma, Taylor Berg-Kirkpatrick, Graham Neubig | ICLR 2022 |
| [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314) | Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer | NeurIPS 2023 |
| [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685) | Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen | ICLR 2022 |
| [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190) | Xiang Lisa Li, Percy Liang | ACL 2021 |
| [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751) | Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin De Laroussilhe, Andrea Gesmundo, Mona Attariyan, Sylvain Gelly | ICML 2019 |
