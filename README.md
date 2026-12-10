# Unified PEFT (He et al., 2021) & 4-Bit NF4 QLoRA From Scratch: Schema-Grounded Text-to-SQL

A pure-PyTorch, zero-black-box implementation and empirical study of **He et al. (2021)'s Unified Parameter-Efficient Transfer Learning Framework** (**LoRA**, **Sequential & Parallel Bottleneck Adapters**, **GQA Prefix-Tuning**, and **Mix-and-Match `MAM` Adapter**) combined with **from-scratch 4-bit NormalFloat (`NF4`) + Double Quantization (`QLoRA` & `Q-MAM`, Dettmers et al., 2023)**, evaluated on **Schema-Grounded Text-to-SQL** (`b-mc2/sql-create-context`).

![He et al. (2021) Scaling & Static Memory Footprint](report/figures/he2021_scaling_and_memory.png)

---

## Highlights

- **Zero `peft` / Zero `bitsandbytes` Dependencies**: Every adaptation layer and 4-bit quantizer is implemented directly from PyTorch tensor primitives in [`src/peft_qlora/`](src/peft_qlora/):
  - **`LoRALinear`**: Parallel low-rank projection update $\Delta h(x) = \frac{\alpha}{r} (\text{Dropout}(x) A^\top) B^\top$ supporting both dense `FP16`/`FP32` and frozen `4-bit NF4` base layers, plus exact zero-latency weight folding (`merge_weights()`).
  - **`SequentialAdapterWrapper` & `ParallelAdapterWrapper`**: Non-linear bottleneck adapters $\Delta h(z) = s \cdot \phi(z W_{\text{down}}) W_{\text{up}}$ contrasting Houlsby et al. (2019) sequential output insertion against He et al. (2021) parallel input insertion.
  - **`PrefixEncoder` (Grouped-Query Attention Ready)**: Prepends $l$ virtual $(P_K, P_V)$ key-value pairs per layer via `DynamicCache` (compatible with both `transformers` 4.x and 5.x), using a 2-layer `tanh` MLP reparameterization during optimization that folds algebraically (`export_folded_kv()`) into $2 L l n_{kv} d_h$ static floats at inference.
  - **`MAM Adapter` (*Mix-and-Match*, He et al., 2021)**: Allocates parameter budget jointly across **Attention** (via Prefix-Tuning) and **FFN** (via Parallel Bottleneck Adapters).
  - **`NF4Linear` + Double Quantization (`QLoRA` & `Q-MAM`)**: Information-theoretically optimal 16-level normal-quantile `NF4` codebook ($\Phi^{-1}(p_i)$ with exact `0.0` bin), bit-packed `uint8` nibble storage (`2 weights/byte`), and `INT8` Double Quantization of blockwise `absmax` scales ($B_1=64, B_2=256 \implies \mathbf{4.127\text{ bits/weight}}$).
- **Algebraic & Numerical Invariants Proven by `pytest` ([`tests/`](tests/))**:
  - **He et al. (2021) Eq. (5) Prefix-Gated Equivalence**: proves $\text{Attn}(Q, [P_K; K], [P_V; V]) = (1 - \lambda(x))\text{Attn}(Q, K, V) + \lambda(x)\text{Attn}(Q, P_K, P_V)$ with causal masking to $< 10^{-10}$ in `float64` (`test_he2021_eq5_prefix_gated_attention_equivalence`).
  - **Step-0 Identity Preservation**: `LoRALinear`, `SequentialAdapterWrapper`, and `ParallelAdapterWrapper` satisfy $\|f_{\text{PEFT}}(x) - f_{\text{base}}(x)\|_\infty = 0$ at $t=0$.
  - **Padding-Invariant Batched KV-Cache + Prefix RoPE Decoding**: left-padded batched autoregressive decoding with `MAM Adapter` matches unpadded single-sequence logits to $< 10^{-5}$.
  - **Information-Theoretic NF4 Optimality**: verifies `NF4 + Double Quantization` achieves strictly lower reconstruction RMSE than uniform symmetric `INT4` on Gaussian weights while matching the theoretical $4.127\text{ bits/weight}$ footprint.
- **Schema-Grounded In-Memory `SQLite3` Evaluation**:
  - Beyond normalized string **Exact Match** and **SQL Token F1**, [`sql_metrics.py`](src/peft_qlora/eval/sql_metrics.py) executes every example's `CREATE TABLE` DDL inside an isolated `:memory:` `sqlite3` engine and runs `EXPLAIN QUERY PLAN <predicted_sql>`, separating **SQLite Syntax Validity** from true **Schema-Grounded Executability** (detecting hallucinated tables, columns, or invalid joins) and automatically generating **Before vs. After** reports (`before_vs_after_sql.md`).
- **One-Command Remote GPU Execution via [`kaggle-compute` (`krun`)](https://github.com/Alioukun221/kaggle-compute)**:
  - Hardware-aware mixed precision designed for Kaggle's free **NVIDIA Tesla P100 (`SM 6.0`, 16 GB)** and **Dual Tesla T4 (`SM 7.5`, 2×16 GB)**: frozen `FP16`/`NF4` backbone + `FP32` master adapter weights under `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`, plus dual-GPU parallel ablation scheduling (`sweep.py --parallel-gpus`).

---

## Theoretical Framework

### 1. He et al. (2021) Unified Taxonomy

Every method implemented in [`UnifiedPEFTModel`](src/peft_qlora/peft/unified.py) instantiates $h \leftarrow (1 - g(x)) h + s \cdot \Delta h(x)$ along four design dimensions:

| Method | Functional Form $\Delta h$ | Modified Representation | Insertion Geometry | Composition / Scaling $s$ |
| :--- | :--- | :---: | :---: | :---: |
| **Prefix-Tuning** | $\text{Attn}(Q, P_K, P_V)$ | Attention $(K, V)$ | Parallel | Data-dependent gate $\lambda(x) \in (0, 1)$ |
| **Sequential Adapter** | $\phi(h W_{\text{down}}) W_{\text{up}}$ | FFN (or Attn) | Sequential (output) | Constant $s = 1.0$ |
| **Parallel Adapter** | $\phi(x W_{\text{down}}) W_{\text{up}}$ | FFN | Parallel (input) | Constant $s = 4.0$ |
| **LoRA** | $x W_{\text{down}} W_{\text{up}}$ | Attention $(W_q, W_k, W_v, W_o)$ | Parallel (input) | Constant $s = \alpha / r$ |
| **MAM Adapter** | $\text{Attn}(Q, P_K, P_V) \oplus \phi(x W_{\text{down}}) W_{\text{up}}$ | **Attention $(K,V)$ + FFN** | **Parallel + Parallel** | $\lambda(x)$ (Attn) & $s = 4.0$ (FFN) |
| **QLoRA (`NF4` + DQ)** | $x W_{\text{down}} W_{\text{up}}$ over 4-bit `NF4` $W_0$ | Attention $(W_q, W_k, W_v, W_o)$ | Parallel (input) | Constant $s = \alpha / r$ |
| **Q-MAM (`NF4` + DQ)** | `MAM Adapter` over 4-bit `NF4` $W_0$ | **Attention $(K,V)$ + FFN** | **Parallel + Parallel** | $\lambda(x)$ (Attn) & $s = 4.0$ (FFN) |

Full algebraic proofs and GQA parameter-count equations are detailed in [`report/unified_peft_derivations.md`](report/unified_peft_derivations.md).

### 2. 4-Bit NormalFloat (`NF4`) & Double Quantization Analysis

![NF4 Quantile Codebook & Reconstruction Error](report/figures/nf4_quantization_analysis.png)

---

## Iso-Parameter Experimental Protocol (`Qwen/Qwen2.5-0.5B`)

To isolate **architectural placement and functional form** from raw parameter count (mirroring He et al., 2021, Table 3), all primary PEFT configurations in [`configs/`](configs/) are matched to an **iso-parameter inference budget of $\approx 2.70\text{M} - 2.76\text{M}$ parameters ($\approx 0.55\%$ of `Qwen2.5-0.5B`)**:

| Config File | Method | Backbone Precision | Hyperparameters | Effective Inference Params | % of Backbone |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *(auto Before-eval)* | `zero_shot` | `FP16` | Untuned pretrained baseline | $0$ | $0.000\%$ |
| [`configs/prefix_tuning.yaml`](configs/prefix_tuning.yaml) | `prefix_tuning` | `FP16` | $l = 32$ (`tanh` MLP $\to$ folded GQA KV) | $196{,}608$ | $0.040\%$ |
| [`configs/lora.yaml`](configs/lora.yaml) | `lora` | `FP16` | $r = 20, \alpha = 40$ (`q,k,v,o`) | $2{,}703{,}360$ | $0.547\%$ |
| [`configs/sequential_adapter.yaml`](configs/sequential_adapter.yaml) | `sequential_adapter` | `FP16` | $b = 64, s = 1.0$ (FFN output) | $2{,}752{,}512$ | $0.557\%$ |
| [`configs/parallel_adapter.yaml`](configs/parallel_adapter.yaml) | `parallel_adapter` | `FP16` | $b = 64, s = 4.0$ (FFN input) | $2{,}752{,}512$ | $0.557\%$ |
| [`configs/mam_adapter.yaml`](configs/mam_adapter.yaml) | **`mam_adapter`** | `FP16` | **$l = 16$ (Attn) + $b = 62, s = 4.0$ (FFN)** | **$2{,}764{,}800$** | **$0.560\%$** |
| [`configs/qlora.yaml`](configs/qlora.yaml) | **`qlora`** | **`4-bit NF4 + DQ`** | $r = 20, \alpha = 40$ (`B1=64, B2=256`) | **$2{,}703{,}360$** | **$0.547\%$** |
| [`configs/qmam.yaml`](configs/qmam.yaml) | **`qmam`** | **`4-bit NF4 + DQ`** | **$l = 16$ (Attn) + $b = 62$ (`B1=64, B2=256`)** | **$2{,}764{,}800$** | **$0.560\%$** |
| [`configs/full_ft.yaml`](configs/full_ft.yaml) | `full_ft` | `FP32` master / `FP16` AMP | All backbone weights (`lr = 2e-5`) | $494{,}032{,}768$ | $100.00\%$ |

Every run evaluates the model **both before and after fine-tuning** on held-out test queries from `b-mc2/sql-create-context` (completion-only cross-entropy loss with prompt tokens masked to `-100`), automatically exporting:
- `artifacts/<run_name>/metrics.json` (parameter breakdown, peak VRAM, tokens/sec, Before vs. After Exact Match, Schema Executability, Syntax Validity, Token F1)
- `artifacts/<run_name>/before_vs_after_sql.md` (side-by-side qualitative SQL comparison on held-out schemas)
- `artifacts/<run_name>/adapter_weights.pt` (~10 MB lightweight trainable adapter checkpoint)
- `report/empirical_summary.md` & `report/figures/empirical_ablation_overview.png`

---

## Repository Structure

```text
peft_qlora_from_scratch/
├── configs/                          # Iso-parameter (~0.55%) YAML configs for Qwen2.5-0.5B
│   ├── lora.yaml
│   ├── sequential_adapter.yaml
│   ├── parallel_adapter.yaml
│   ├── prefix_tuning.yaml
│   ├── mam_adapter.yaml              # He et al. (2021) Mix-and-Match (Prefix + Parallel FFN)
│   ├── qlora.yaml                    # 4-bit NF4 + Double Quantization + LoRA
│   ├── qmam.yaml                     # 4-bit NF4 + Double Quantization + MAM Adapter
│   └── full_ft.yaml                  # 100% parameter upper-bound baseline
├── report/
│   ├── unified_peft_derivations.md   # Mathematical proofs (He 2021 Eq. 5, GQA budgets, NF4 DQ)
│   └── figures/                      # Analytical & empirical ablation plots
├── src/peft_qlora/
│   ├── config.py                     # Typed dataclass configs & He 2021 4-axis taxonomy
│   ├── quantization/
│   │   └── nf4.py                    # NormalFloat4 codebook, 4-bit packing, Double Quant, NF4Linear
│   ├── peft/
│   │   ├── lora.py                   # LoRALinear (Dense & NF4 base) + weight merging
│   │   ├── adapters.py               # BottleneckAdapter (Sequential Houlsby & Parallel He 2021)
│   │   ├── prefix_tuning.py          # GQA PrefixEncoder, MLP folding, Eq. (5) gated decomposition
│   │   ├── budget.py                 # Analytical parameter formulas & iso-budget solver
│   │   └── unified.py                # UnifiedPEFTModel wrapper (transformers 4.x & 5.x compatible)
│   ├── data/
│   │   └── text2sql.py               # sql-create-context loader, splits, & completion-masked SFT
│   ├── generation.py                 # Padding-invariant RoPE + Prefix KV-cached SQL decoding
│   ├── eval/
│   │   └── sql_metrics.py            # In-memory SQLite3 EXPLAIN QUERY PLAN schema validator & EM/F1
│   ├── train/
│   │   └── trainer.py                # P100/T4 FP16 AMP + FP32 master-adapter trainer
│   ├── reporting.py                  # Automated CSV/Markdown tables & Matplotlib Pareto plots
│   └── cli.py                        # CLI entrypoints
├── tests/                            # 17 unit, algebraic-invariant, NF4, & end-to-end smoke tests
├── prepare_data.py                   # Top-level data preparation & SQLite verification script
├── train.py                          # Top-level single-run training entrypoint (`krun` ready)
├── sweep.py                          # Top-level full ablation runner (supports Dual-GPU 2xT4)
├── evaluate.py                       # Standalone checkpoint evaluation & interactive SQL inference
├── requirements.txt                  # Kaggle remote worker dependencies
└── .krcignore                        # Bundle exclusion rules for `kaggle-compute` (`krun`)
```

---

## Quickstart

### 1. Local Environment & Unit Tests

Using [`uv`](https://docs.astral.sh/uv/) (Python $\ge 3.10$):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run all 17 algebraic invariant, NF4 quantization, SQLite execution, & trainer tests
pytest -v
```

### 2. Prepare & Inspect the Text-to-SQL Dataset Locally (Optional)

`train.py` downloads and splits `b-mc2/sql-create-context` automatically on the fly, or you can materialize and verify the JSONL splits locally:

```bash
python prepare_data.py --dataset b-mc2/sql-create-context --train-size 10000 --val-size 1000 --test-size 1000
```

### 3. Remote GPU Training on Kaggle via [`kaggle-compute` (`krun`)](https://github.com/Alioukun221/kaggle-compute)

This repository is pre-configured (`.krcignore`, `requirements.txt`, top-level `train.py` and `sweep.py`) for one-command execution on Kaggle's free **P100 (16 GB)** and **2×T4 (32 GB)** GPUs:

```bash
# 1. Verify the multi-file Kaggle bundle locally in ~15s (0 GPU quota consumed)
krun check train.py --smoke-test

# 2. Train He et al. (2021) MAM Adapter on a free NVIDIA Tesla P100 (16 GB VRAM)
krun run --gpu P100 train.py --config configs/mam_adapter.yaml

# 3. Train 4-bit NF4 + Double Quantization QLoRA on Tesla P100
krun run --gpu P100 train.py --config configs/qlora.yaml

# 4. Run the FULL 7-method He et al. (2021) + QLoRA ablation suite in parallel across Dual Tesla T4 GPUs!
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

### 4. Interactive Schema-Grounded Text-to-SQL Inference

Test any trained adapter checkpoint (e.g. pulled into `outputs/artifacts/qwen25_05b_mam_adapter/adapter_weights.pt`) on custom SQLite schemas:

```bash
python evaluate.py \
  --config configs/mam_adapter.yaml \
  --adapter outputs/artifacts/qwen25_05b_mam_adapter/adapter_weights.pt \
  --schema "CREATE TABLE flights (flight_id INTEGER, origin VARCHAR, destination VARCHAR, price REAL)" \
  --question "What is the lowest flight price from Dakar to Paris?"
```

---

## References

1. **Junxian He, Chunting Zhou, Xuezhe Ma, Taylor Berg-Kirkpatrick, & Graham Neubig** (2021). *Towards a Unified View of Parameter-Efficient Transfer Learning*. ICLR 2022 (`arXiv:2110.04366`).
2. **Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, & Luke Zettlemoyer** (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023 (`arXiv:2305.14314`).
3. **Edward J. Hu et al.** (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022 (`arXiv:2106.09685`).
4. **Xiang Lisa Li & Percy Liang** (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation*. ACL 2021 (`arXiv:2101.00190`).
5. **Neil Houlsby et al.** (2019). *Parameter-Efficient Transfer Learning for NLP*. ICML 2019 (`arXiv:1902.00751`).
