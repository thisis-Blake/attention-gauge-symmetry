# Part A Results: Zero-Training Public Checkpoint Audit (`EleutherAI/pythia-160m`)

## 1. Setup & Verification

- **Model & Trajectory:** `EleutherAI/pythia-160m` (`12` layers, `d_model = 768`, `12` heads, `head_dim = 64`, partial RoPE `rotary_pct = 0.25` $\Rightarrow$ `rotary_ndims = 16` = `8` 2D frequency planes + `48` non-RoPE dims), audited across **15 log-spaced revisions** from `step0` to `step143000`.
- **Execution:** 100% CPU-only (`CUDA_VISIBLE_DEVICES=""`, `device="cpu"`, `float32` forward passes, `float64` symmetry & moment calculations). Temporary Hugging Face cache (`/tmp/routh-hf-cache`) cleaned after every checkpoint.
- **Fixed Probe Batch:** `32 × 256` tokens from `Salesforce/wikitext` (`wikitext-2-raw-v1`, `validation` split), auto-cached locally at `data/probe_batch_32x256.pt` on first run.
- **Pre-Audit Math Verification:** All `7/7` unit tests in [tests/test_metrics.py](../tests/test_metrics.py) passed before downloading any checkpoints, proving:
  1. Extracted per-head `(Q, K, V, O)` from `query_key_value` (`[num_heads, 3 * head_dim, hidden]`) and `dense` reproduce `GPTNeoXAttention`'s real forward pass to `< 1e-5` on both small and Pythia-160M (`768 / 12`) dimensions.
  2. GPT-NeoX `rotate_half` pairs head dims `(p, p + rotary_ndims // 2)` (`(p, p+8)`), verified invariant under per-plane scaling $(\alpha_p, \alpha_p^{-1})$ and $\mathrm{SO}(2)$ rotations to `< 1e-10`.
  3. Balanced matrices yield `0.0` imbalance (`< 1e-11`); orthogonal transforms leave QK, non-RoPE QK, VO, and per-plane RoPE charges invariant (`< 1e-11`).
- **Artifacts:**
  - Raw measurements: [pythia_160m_part_a.json](pythia_160m_part_a.json), [pythia_160m_part_a.csv](pythia_160m_part_a.csv)
  - Plots: [imbalance_vs_step.png](imbalance_vs_step.png), [imbalance_vs_kurtosis.png](imbalance_vs_kurtosis.png), [lead_lag.png](lead_lag.png)

---

## 2. Headline Measurements Across Pretraining

Layer-averaged metrics across all 12 layers (plus layer-max residual kurtosis, outlier ratio, and max pre-softmax attention logit):

| Revision | Probe Loss | RoPE $\|c_p\|$ (norm) | RoPE $16{\times}16$ (norm) | Non-RoPE QK (norm) | Full QK (norm) | VO (norm) | RoPE Drift from `step0` | Non-RoPE Drift from `step0` | VO Drift from `step0` | Excess Kurtosis (mean / max) | Outlier Ratio (mean / max) | Max Attn Logit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `step0` | 11.068 | 0.0208 | 0.0261 | 0.0258 | 0.0257 | 0.1140 | 0.0000 | 0.0000 | 0.0000 | 0.0 / 0.0 | 8.0 / 9.3 | 2.5 |
| `step1` | 11.068 | 0.0208 | 0.0261 | 0.0258 | 0.0257 | 0.1140 | 0.0000 | 0.0000 | 0.0000 | 0.0 / 0.0 | 8.0 / 9.3 | 2.5 |
| `step16` | 10.391 | 0.0208 | 0.0261 | 0.0258 | 0.0257 | 0.1140 | 0.0000 | 0.0000 | 0.0001 | -0.1 / 0.0 | 6.9 / 8.1 | 2.5 |
| `step64` | 9.312 | 0.0208 | 0.0261 | 0.0258 | 0.0257 | 0.1140 | 0.0002 | 0.0003 | 0.0004 | -0.1 / 0.1 | 7.0 / 8.3 | 2.6 |
| `step256` | 7.439 | 0.0213 | 0.0293 | 0.0256 | 0.0259 | 0.1138 | 0.0066 | 0.0013 | 0.0015 | -0.1 / 0.0 | 7.4 / 8.2 | 22.8 |
| `step512` | 6.424 | 0.0308 | 0.0431 | 0.0251 | 0.0277 | 0.1129 | 0.0229 | 0.0030 | 0.0036 | 0.0 / 0.1 | 7.7 / 8.3 | 26.4 |
| `step1000` | 5.062 | 0.0479 | 0.0757 | 0.0243 | 0.0348 | 0.1062 | 0.0438 | 0.0078 | 0.0110 | 0.1 / 0.2 | 8.8 / 11.7 | 38.3 |
| `step2000` | 4.300 | 0.0777 | 0.1536 | 0.0338 | 0.0612 | 0.0725 | 0.0769 | 0.0290 | 0.0309 | 1.7 / 8.7 | 20.8 / 41.8 | 98.5 |
| `step4000` | 3.923 | 0.1006 | 0.2064 | 0.0708 | 0.0958 | 0.0345 | 0.1000 | 0.0710 | 0.0474 | 111.6 / 310.8 | 71.8 / 125.6 | 411.4 |
| `step8000` | 3.707 | **0.1112** | **0.2313** | 0.0558 | 0.0837 | **0.0252** | **0.1109** | 0.0571 | 0.0471 | 1,541.9 / 3,800.9 | 185.3 / 319.7 | 378.7 |
| `step16000` | 3.573 | 0.1089 | 0.2275 | 0.0697 | 0.0932 | 0.0264 | 0.1091 | 0.0709 | 0.0425 | 5,394.4 / 12,246.2 | 341.1 / 587.0 | 4,666.3 |
| `step32000` | 3.485 | 0.1048 | 0.2210 | 0.1216 | 0.1392 | 0.0270 | 0.1050 | 0.1226 | 0.0405 | 10,230.6 / 21,337.8 | 520.8 / 880.0 | 14,717.5 |
| `step64000` | 3.456 | 0.1010 | 0.2139 | 0.1581 | 0.1713 | 0.0279 | 0.1014 | 0.1592 | 0.0434 | 13,989.1 / 28,387.6 | **632.4 / 1,045.7** | 45,301.0 |
| `step100000` | **3.435** | 0.1029 | 0.2076 | 0.2574 | 0.2592 | 0.0346 | 0.1033 | 0.2587 | 0.0624 | **15,347.4 / 33,649.0** | 577.4 / 1,000.2 | 96,352.3 |
| `step143000` | 3.496 | 0.1084 | 0.2093 | **0.3183** | **0.3177** | 0.0400 | 0.1092 | **0.3202** | **0.0887** | 14,770.5 / 33,262.3 | 548.9 / 958.1 | **138,662.7** |

---

## 3. Key Findings

### A. RoPE Planes vs. Non-RoPE Sub-Block Diverge Sharply
Pythia-160M's partial RoPE (`16` rotated dims + `48` non-RoPE dims per head) produces a clean natural ablation inside every head ([imbalance_vs_step.png](imbalance_vs_step.png)):

1. **RoPE-plane scalar charges ($c_p$) break symmetry EARLY and then plateau:**
   - Normalized scalar imbalance $|c_p|/(\|Q_{(p)}\|_F^2 + \|K_{(p)}\|_F^2)$ rises from its random-init Wishart baseline of `0.0208` starting at `step256–512`, jumps **2.3× by `step1000`** (`0.0479`), **peaks at `step8000` (`0.1112`)**, and remains on a `0.101–0.109` plateau from `step16000` through `step143000` (with late spikes only in `L10–L11`, reaching `0.151–0.196`).
   - As expected from RoPE breaking off-diagonal $\mathrm{GL}(16)$ symmetry down to per-plane $\mathbb{R}_{>0} \times \mathrm{SO}(2)$, the full $16\times 16$ RoPE-block matrix imbalance (`0.2313` at `step8000`) grows to **~2.1×** the conserved per-plane scalar imbalance (`0.1112`).
   - **Frequency dependence across the 8 planes (`p=0` highest freq $\rightarrow$ `p=7` lowest freq):** Mid-to-low frequency planes (`p=4, 5, 6`) accumulate roughly **2× larger** imbalance at `step143000` (`0.127, 0.158, 0.148`) than high-frequency planes (`p=0, 1`: `0.078, 0.073`).

2. **Non-RoPE QK ($48\times 48$ full $\mathrm{GL}(48)$ block) stays flat early, then EXPLODES in deep layers late in training:**
   - Remains completely flat (even dipping slightly from `0.0258` $\rightarrow$ `0.0243`) through `step1000`.
   - From `step16000` to `step143000`, layer-mean normalized imbalance surges **4.6×** (`0.0697` $\rightarrow$ `0.3183`).
   - **Extreme layer localization & Q-dominance:** At `step143000`, early layers `L0–L2` stay *more balanced than initialization* (`0.0155–0.0223`, $\|Q_{\text{nr}}\|/\|K_{\text{nr}}\| \approx 1.01\text{–}1.05$), whereas deep layers `L6–L11` explode to **`0.390–0.681`** (peaking at `0.6808` in `L7` and `0.6560` in `L8`), driven by a massive one-sided growth of $Q_{\text{no-rope}}$ over $K_{\text{no-rope}}$:
     - $\|Q_{\text{nr}}\|_F / \|K_{\text{nr}}\|_F$ at `step143000`: `L0: 1.01`, `L4: 1.63`, `L6: 3.76`, `L7: 5.79`, `L8: 9.39`, `L9: 9.77`, `L10: 11.13`, `L11: 10.08`.
     - Raw $\|C_{\text{nr}}\|_F$ grows from `0.99` at `step0` to `911.3` in `L10` (**920×**), tracking an explosion in max pre-softmax attention logits up to **`138,663`** in `L11`.

### B. Surprise #1: VO Imbalance Starts High and *Drops* 4.5× Before Rising Late
Unlike QK, VO starts out heavily imbalanced at `step0`: normalized VO imbalance is `0.1140` across every layer with $\|W_V\|_F / \|W_O\|_F = 3.795$. This is an exact consequence of GPT-NeoX's residual-output initialization ($\sigma_{\text{QKV}} = \sqrt{2/(5 d_{\text{model}})} = 0.02282$, $\sigma_{\text{dense}} = 2/(N_{\text{layers}}\sqrt{d_{\text{model}}}) = 0.006014$, theoretical ratio $= \mathbf{3.7947}$).

Between `step512` and `step8000`, AdamW + weight decay **restores** VO balance: layer-wise $\|W_V\|_F / \|W_O\|_F$ drops from `3.795` into `0.91–1.10`, reducing layer-mean normalized VO imbalance **4.5×** (`0.1140` $\rightarrow$ `0.0252`). Only *after* `step64000` does VO imbalance turn back upward (`0.0279` $\rightarrow$ `0.0400`, with upper-layer `L7–L11` ratios drifting up to `1.20–1.47`).

### C. Lead-Lag Verdict: Does Symmetry Drift Precede Activation Outliers?
The empirical answer is **split by symmetry channel and requires careful statistical and architectural caveats** ([imbalance_vs_kurtosis.png](imbalance_vs_kurtosis.png), [lead_lag.png](lead_lag.png); note that `15` checkpoints yield `14` log-spaced increment intervals, so lagged correlations at $|\tau| \le 5$ rest on `9` to `14` increment pairs—`10` pairs at $\tau^* = +4$):

| Signal | 25% Peak-Rise Step ($t_{25\%}$) | 50% Peak-Rise Step ($t_{50\%}$) | Peak Increment Lag $\tau^*$ vs. Kurtosis ($\tau > 0$: signal leads) | Peak Lag Pearson $r$ | Final Layer-wise Spearman $\rho_s$ vs. Kurtosis |
|---|---:|---:|---:|---:|---:|
| **RoPE plane drift (`rDrift`)** | `~598` | `~1,277` | **`+4` intervals** | `+0.968` | `-0.63` |
| **VO drift (`voDrift`)** *(early init-rebalancing)* | `~1,476` | `~3,514` | `+4` intervals | `+0.919` | `-0.50` |
| **Outlier ratio (layer mean)** | `~7,028` | `~14,578` | — | — | — |
| **Excess kurtosis (layer mean)** | `~12,090` | `~22,182` | `0` (reference) | `1.000` | `1.00` |
| **Non-RoPE QK drift (`nrDrift`)** | `~18,088` | `~64,263` | **`-2` intervals (lags)** | `+0.829` | `+0.20` |

1. **RoPE-plane drift clearly precedes activation kurtosis on the global timeline:** Residual excess kurtosis stays Gaussian (`0.0–0.1`) through `step1000`, shows its first faint onset at `step2000` (`mean = 1.7, max = 8.7`), and erupts between `step4000` (`111.6`) and `step100000` (`15,347`). By `step1000`—before kurtosis moves at all—RoPE-plane imbalance has already jumped 2.3× (`0.0208` $\rightarrow$ `0.0479`) and reaches 50% of its total drift by `step ~1,277`, leading mean kurtosis (`t_50% ≈ 22,182`) by over an order of magnitude in training steps ($\tau^* = +4, r = +0.968$).
2. **Non-RoPE QK drift *lags* activation kurtosis:** The giant Non-RoPE QK imbalance (`0.3183`, $t_{50\%} \approx 64,263$) develops *after* middle-layer activation outliers have already formed ($\tau^* = -2, r = +0.829$).
3. **VO early drift is NOT symmetry breaking:** Although $\|C_{\text{VO}}(t) - C_{\text{VO}}(0)\|_F$ has $t_{50\%} \approx 3,514$ and $\tau^* = +4$, that early movement is AdamW *erasing* the 3.8× residual-init imbalance (`0.1140` $\rightarrow$ `0.0252`). Genuine post-balance VO drift (`step64k` $\rightarrow$ `143k`) lags kurtosis.
4. **Surprise #2 — Spatial (layer-wise) mismatch between kurtosis and late imbalance:** Across the 12 layers at `step143000`, residual-stream outliers are **not** located where QK/VO imbalance is highest:
   - Residual excess kurtosis erupts in **middle layers `L3–L6`** (`32,533`, `33,262`, `29,555`, `27,754`), decays through `L7–L10`, and collapses to **`-1.6` in `L11`** (outlier ratio drops from `958` in `L4` to `4.5` in `L11`, while `residual_rms` jumps from `1.18` to `4.26` right before `final_layer_norm`, whose excess kurtosis also drops from `31.0` at `step32k` to `-1.79` at `step143k`).
   - Meanwhile, the largest final QK and VO imbalances live in **deep layers `L7–L11`**, yielding negative or weak cross-layer Spearman correlations with final kurtosis (`-0.63` RoPE, `-0.50` VO, `+0.20` Non-RoPE).

---

## 4. Honest Takeaway for Part B

Part A confirms two real phenomena in public AdamW pretraining:
1. AdamW substantially violates QK Noether conservation in both RoPE and Non-RoPE subspaces—with RoPE scalar charges drifting early (`step256–4000`, well ahead of kurtosis) and Non-RoPE deep-layer QK norms diverging up to `11×` late in training (`step16k–143k`).
2. However, **observational checkpoints alone cannot confirm causality** for the early-warning hypothesis:
   - RoPE drift coincides with the steepest early loss drop (`11.07` $\rightarrow$ `4.30`), plateaus before kurtosis does most of its growth (`step8k` $\rightarrow$ `100k`), rests on `14` log-spaced checkpoint intervals, and does not co-localize spatially with the middle-layer (`L3–L6`) residual kurtosis peak.
   - Because Fisher excess kurtosis is computed over the entire flattened `(32, 256, 768)` residual tensor (`6.29M` entries), extreme values such as `33,262` indicate a small fraction of entries dominating the fourth moment—consistent with the input-invariant initial-token / delimiter **"massive activations"** documented by Sun et al. (2024) (token-position breakdowns were not logged separately in `pythia_160m_part_a.json`).
   - `Pythia-160M` includes non-zero `Q/K/V/O` linear biases (`query_key_value.bias`, `dense.bias`), which our homogeneous weight-matrix charges omit; exact $\mathrm{GL}(d_{\text{head}})$ Noether conservation strictly requires zero attention biases.

This makes **Part B (controlled SGD-momentum vs. AdamW vs. Muon on a zero-bias, balanced-init Transformer)** the right next test.
