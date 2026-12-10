# Mathematical derivations: unified PEFT (He et al., 2021) and 4-bit NF4 QLoRA

This technical note accompanies the from-scratch implementations in [`src/peft_qlora/`](../src/peft_qlora/) and derives the exact algebraic identities verified by [`tests/test_he2021_algebraic.py`](../tests/test_he2021_algebraic.py) and [`tests/test_nf4_quantization.py`](../tests/test_nf4_quantization.py).

---

## 1. The unified view of parameter-efficient transfer learning (He et al., 2021)

He et al. (*Towards a Unified View of Parameter-Efficient Transfer Learning*, ICLR 2022) demonstrate that **bottleneck adapters** (Houlsby et al., 2019), **prefix-tuning** (Li & Liang, 2021), and **LoRA** (Hu et al., 2021) are all instances of modifying a hidden representation $h \in \mathbb{R}^d$ via an additive delta $\Delta h(x)$:

$$h \leftarrow (1 - g(x))\, h + s \cdot \Delta h(x)$$

along four orthogonal axes: **(i) functional form**, **(ii) modified representation**, **(iii) insertion form (sequential vs. parallel)**, and **(iv) composition / scaling function**.

### Theorem 1 — Prefix-tuning as a softmax-gated parallel adapter

Let $Q \in \mathbb{R}^{S \times d_h}$ and $K, V \in \mathbb{R}^{S \times d_h}$ denote single-head (or per-GQA-head) query, key, and value projections. Prefix-tuning prepends $l$ learnable prefix vectors $P_K, P_V \in \mathbb{R}^{l \times d_h}$ to $K$ and $V$:

$$\text{Attn}\!\left(Q, [P_K; K], [P_V; V]\right) = \text{softmax}\!\left(\frac{Q [P_K^\top,\, K^\top]}{\sqrt{d_h}}\right) \begin{bmatrix} P_V \\ V \end{bmatrix}$$

Expanding the denominator over the prefix indices $1 \dots l$ and causal content indices $1 \dots t$:

$$Z_t = \underbrace{\sum_{i=1}^{l} \exp\!\left(\frac{q_t p_{K,i}^\top}{\sqrt{d_h}}\right)}_{Z_{t,\text{prefix}}} + \underbrace{\sum_{j=1}^{t} \exp\!\left(\frac{q_t k_j^\top}{\sqrt{d_h}}\right)}_{Z_{t,\text{content}}}$$

Define the token-dependent scalar gate $\lambda(q_t) = \frac{Z_{t,\text{prefix}}}{Z_{t,\text{prefix}} + Z_{t,\text{content}}} \in (0, 1)$. Factoring $Z_{t,\text{prefix}}$ and $Z_{t,\text{content}}$ yields:

$$\text{Attn}\!\left(q_t, [P_K; K_{\le t}], [P_V; V_{\le t}]\right) = \bigl(1 - \lambda(q_t)\bigr)\underbrace{\text{Attn}(q_t, K_{\le t}, V_{\le t})}_{h_t\text{ (frozen attention)}} + \lambda(q_t)\underbrace{\text{Attn}(q_t, P_K, P_V)}_{\Delta h(q_t)\text{ (parallel adapter)}}$$

Notice that $\Delta h(q_t) = \text{softmax}(q_t P_K^\top / \sqrt{d_h}) P_V$ depends **only on the sublayer input** $x_t$ (via $q_t = x_t W_Q$) and is therefore a **parallel non-linear bottleneck adapter** of rank $l$ with softmax activation and convex gating $g(x_t) = s(x_t) = \lambda(q_t)$.

> **Verified numerically** to $< 10^{-10}$ in IEEE-754 `float64` (including causal masking) in `test_he2021_eq5_prefix_gated_attention_equivalence`.

---

## 2. Iso-parameter budget equations on grouped-query attention (GQA)

For a modern GQA + SwiGLU decoder LM such as **`Qwen/Qwen2.5-0.5B`** ($L = 24$, $d = 896$, $d_{\text{ff}} = 4864$, $n_h = 14$, $n_{kv} = 2 \implies d_h = 64$, $d_{kv} = n_{kv} d_h = 128$):

1. **LoRA on attention (`q_proj, k_proj, v_proj, o_proj`)** of rank $r$:
   $$N_{\text{LoRA-Attn}}(r) = L \cdot r \cdot \bigl[(d + d) + (d + d_{kv}) + (d + d_{kv}) + (d + d)\bigr] = L \cdot r \cdot (6d + 2d_{kv})$$
   For `Qwen2.5-0.5B`: $24 \cdot r \cdot (5376 + 256) = 135{,}168 \, r$. At $r = 20$: **$2{,}703{,}360$ params ($0.547\%$)**.

2. **Sequential or parallel bottleneck adapter on FFN** of bottleneck $b$:
   $$N_{\text{Adapter-FFN}}(b) = L \cdot (2 d b)$$
   For `Qwen2.5-0.5B`: $24 \cdot 1792 \, b = 43{,}008 \, b$. At $b = 64$: **$2{,}752{,}512$ params ($0.557\%$)**.

3. **Prefix-tuning (folded inference footprint)** of prefix length $l$:
   During optimization, the 2-layer `tanh` MLP reparameterization $E \in \mathbb{R}^{l \times d} \to \mathbb{R}^{d_{\text{mid}}} \to \mathbb{R}^{2 L d_{kv}}$ accelerates gradient flow across layers; at inference (`PrefixEncoder.export_folded_kv()`), the MLP collapses algebraically into static $(P_K, P_V)$ tensors:
   $$N_{\text{Prefix-Folded}}(l) = 2 \cdot L \cdot l \cdot d_{kv}$$
   For `Qwen2.5-0.5B` at $l = 16$: $2 \cdot 24 \cdot 16 \cdot 128 = \mathbf{98{,}304}$ **params**.

4. **Mix-and-match (`MAM` adapter, He et al., 2021)**:
   Allocating $l = 16$ prefix vectors to GQA attention ($98{,}304$ folded params) and $b = 62$ to a parallel FFN adapter ($2{,}666{,}496$ params) yields **$2{,}764{,}800$ effective inference params ($0.560\%$)** — matching `LoRA (r=20)` and `parallel_adapter (b=64)` within $2\%$.

---

## 3. 4-bit NormalFloat (`NF4`) and double quantization (Dettmers et al., 2023)

### 3.1 Information-theoretic quantile codebook
Pretrained neural network weights within each contiguous block of $B_1 = 64$ elements follow a zero-mean Gaussian distribution $W \sim \mathcal{N}(0, \sigma^2)$. Unlike uniform `INT4` grids (which waste bins in the sparse tails), `NF4` places $2^4 = 16$ reconstruction levels at equal-probability quantiles via the standard normal probit function $\Phi^{-1}(p) = \sqrt{2}\,\text{erf}^{-1}(2p - 1)$ normalized to $[-1, 1]$, allocating 7 negative quantiles, **an exact $0.0$ bin** (zero error on zero/padded elements), and 8 positive quantiles.

### 3.2 Double quantization bit-budget proof
- **Raw 4-bit weights**: two 4-bit indices $q_{2i}, q_{2i+1} \in \{0, \dots, 15\}$ are bit-packed into one `uint8` byte (`(q_even << 4) | q_odd`) $\implies \mathbf{4.000\text{ bits/weight}}$.
- **Single blockwise quantization ($B_1 = 64$)**: storing one `FP32` absmax scale $c_1$ per 64 weights adds $32 / 64 = 0.500\text{ bits/weight} \implies \mathbf{4.500\text{ bits/weight}}$.
- **Double quantization ($B_1 = 64, B_2 = 256$)**: centering $c_1 - \mu_{c_1}$ and quantizing into signed `INT8` over super-blocks of $B_2 = 256$ scales with `FP32` super-scales $c_2$ reduces metadata overhead to:
  $$\text{Overhead}_{\text{DQ}} = \frac{8}{B_1} + \frac{32}{B_1 \cdot B_2} = \frac{8}{64} + \frac{32}{16{,}384} = 0.125 + 0.001953 = \mathbf{0.127\text{ bits/weight}}$$
  yielding **$4.127\text{ effective bits/weight}$** ($3.88\times$ compression vs. `FP16`, $7.75\times$ vs. `FP32`).

---

## 4. Hardware mixed-precision design for NVIDIA Pascal (`P100`) and Turing (`T4`)

Kaggle's free GPU tier provides **Tesla P100 (`SM 6.0`)** and **dual Tesla T4 (`SM 7.5`)**. Neither architecture supports native hardware `bfloat16` (`SM >= 8.0`). Pure `FP16` fine-tuning of modern LLMs suffers from two failure modes:
1. `torch.amp.GradScaler.unscale_()` raises a runtime error if trainable parameters themselves carry `FP16` gradients.
2. Small low-rank updates ($\Delta W = \frac{\alpha}{r} B A$) underflow `FP16`'s narrow dynamic range ($6 \times 10^{-8}$ subnormal floor).

Our `UnifiedPEFTModel` resolves both by keeping **frozen base weights in `FP16` (or bit-packed `NF4`)** while storing **trainable PEFT parameters (`lora_A/B`, `BottleneckAdapter`, `PrefixEncoder`) in `FP32` master precision** under `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`.
