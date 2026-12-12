# Measuring and Fixing Weight Imbalance in Transformers: Gauge Diagnostics, Optimizer Drift, and `llama.cpp` GGUF Quantization

An empirical, reproducible five-part audit testing how continuous reparameterization ("gauge") symmetries in Transformer attention behave during pretraining, how optimizer choice (**SGD-momentum vs. AdamW vs. Muon**) shapes heavy-tailed residual activations across layers, what actually moves the **`llama.cpp` GGUF quantization** Pareto frontier, and why **outlier-free Muon models win on datacenter activation quantization (`W4A4` / `W8A8`) while losing `1.5×–6.9×` on local `llama.cpp` `+imatrix` GGUFs** (also published standalone at [thisis-Blake/muon-quantization-flip](https://github.com/thisis-Blake/muon-quantization-flip)).

Every table metric and plotted value in this repository comes directly from the committed JSON, CSV, and `llama.cpp` log files under [`results/`](results/). Positive findings, falsified hypotheses, and negative results are reported on equal footing.

---

## Plain-English Executive Summary

Inside every Transformer attention head, weights appear in paired bilinear products: **Query–Key ($Q, K$)** compute attention logits, and **Value–Output ($V, O$)** project attended values back into the residual stream. Because only their product enters the forward pass, rescaling or rotating $Q$ against $K$ (or $V$ against $O$) leaves every output logit unchanged.

In continuous-time gradient flow (**Noether's theorem** applied to neural mechanics; Du et al., 2018; Kunin et al., 2021; Tanaka & Kunin, 2021), continuous symmetries induce **conserved quantities ("Noether charges")**: $Q$ and $K$ remain balanced ($Q^\top Q - K^\top K = \text{const}$), and weights do not drift tangentially along redundant gauge orbits ($S_k = 0$). Discrete optimizers with finite learning rates break those conservation laws to very different degrees.

We ran five experiment tracks to test how optimizer symmetry breaking relates to heavy-tailed **activation outliers** and low-bit post-training quantization:

1. **Part A — Observational Pretraining Audit (`EleutherAI/pythia-160m`, 15 checkpoints, CPU-only):**
   - Pythia's partial RoPE (`16` rotated dims + `48` unrotated dims per `64`-dim head) splits each head into two symmetry regimes. Per-plane RoPE scalar imbalance rises early (`step 256–8,000`, reaching 50% of peak drift by `step ~1,277`, then holding on a `0.101–0.109` plateau through `step143000`), preceding global residual excess kurtosis (`t_50% ≈ 22,182`) across the `14` log-spaced checkpoint intervals.
   - **Observational lead-lag is neither uniform nor causal proof:** non-RoPE $Q/K$ imbalance grows late (`step 16k–143k`, up to `11.13×` $Q/K$ norm ratio in `L10`), *lagging* kurtosis; final weight imbalance peaks in deep layers (`L7–L11`) whereas residual kurtosis peaks in middle layers (`L3–L6`, `33,262` max excess kurtosis over flattened tensors, consistent with massive activations per Sun et al., 2024); and Pythia's `3.795×` initial $V/O$ imbalance is *reduced* `4.5×` by AdamW + weight decay early in training (`0.91–1.10` layer-wise $V/O$ ratio by `step 8,000`).

2. **Part B — Controlled Optimizer Comparison (`44.75M` `ExactSymmetryGPT`, SGD-Momentum vs. AdamW vs. Muon):**
   - **Discrete conservation & step-size checks:** Heavy-ball `fp32` SGD-momentum ($\beta = 0.9$) keeps discrete gauge angular momentum $S_k$ at floating-point zero ($\max \|S_k\|_F = 1.525 \times 10^{-8}$) and damps injected gauge velocity geometrically as $\beta^k$ (fitted $\beta = 0.89999998$, the discrete counterpart of Tanaka & Kunin 2021's damped Noether charge). At `lr = 3e-3`, single-step QK charge drift in `AdamW` and `Muon` exceeds `SGD` by **`2.0 × 10^5` to `6.8 × 10^8×`** (with `fp64` step-1 slopes separating at `2.000` SGD vs. `1.001` Muon and `1.217` [`1.07` low-2 LRs] AdamW, while 10-step and 6,000-step slopes overlap).
   - **Cumulative gauge spin $\sum \|S_j\|_F$ did not predict kurtosis in these runs:** At matched validation loss (`5.20` on the fixed `16,384`-token probe), `muon_lr1e-02` accumulates **`2.6×` more** cumulative spin than best AdamW (`3e-4`) yet produces **`3.6×` lower** mean excess kurtosis (`3.23` vs. `11.50`); after `6,000` steps, `muon_lr3e-03` accumulates **`2.1×` more** spin than `adamw_lr3e-04` with **`3.8×` lower** kurtosis (`3.43` vs. `13.02`).
   - **Per-layer kurtosis profile (constant LR, no warmup, grad clip `1.0`):** Best AdamW (`3e-4`, still improving at step `6,000`) develops heavy tails across all 6 blocks (`4.94–23.47` excess kurtosis across `L0–L5`; `36.5–50.4` in no-warmup `adamw_lr1e-03`) and raises QK imbalance `2–4×`. **Muon (`3e-3` and `1e-2`) lowers QK (`0.0314 → 0.0227–0.0234`) and VO (`0.0316 → 0.0228–0.0279`) imbalance below random initialization, reaches lower validation loss (`4.723` vs. `5.182`), and keeps internal blocks `L0–L3` near SGD levels (`0.13–1.02` kurtosis)**, consistent with Elhage et al. (2023), He et al. (2024), and Park et al. (2025). Kurtosis in low/mid-LR Muon rises mainly at `L5` and `final_ln`; whether that boundary rise stems from output-head geometry or auxiliary-AdamW coupling remains an **untested hypothesis** (pure `fp32` SGD with no AdamW also reaches `12.97` at `final_ln`, beside Muon `3e-3`'s `13.61`).

3. **Part C — `llama.cpp` GGUF Quantization Audit & Pareto Falsification (`Qwen2.5-7B`, `Llama-3.1-8B` & `Qwen4-35B-A3B`, `16,320` scored tokens/corpus):**
   - **Track 2a (Null result on post-hoc attention QK/VO rebalancing):** Because GGUF k-quants assign independent scales to `16`- or `32`-element row sub-blocks, scalar head/plane rescaling is absorbed almost completely. On `Qwen2.5-7B`, exact GQA rebalancing reduced QK/VO imbalance to `~2e-9` (`fp32` KL `8.85e-12`), yet `Q4_K_M` and `Q2_K` showed **no detectable effect** (`-1.05%` to `+0.54%`, `0.2–0.7 SE`).
   - **Track 2b & G3 (SwiGLU `down_l2_eq` vs. per-layer ablation & single-layer `q6_K` bump):** Equalizing `down_proj` column L2 norms cut `Q3_K_S` Mean KLD across all `8/8` comparisons (`-7.42%` to `-39.95%`), but per-layer ablations isolated the cause: **`99.4%–103.1%`** (Qwen) and **`107.8%–175.9%`** (Llama, beating full `down_l2_eq` `4/4`) came from just the **last 5 layers**, while rescaling Llama's Layer-1 super weight caused `Q4_K_M`'s `+2.39%–5.15%` regression (skipping `blk.1` eliminated it). Simply promoting **one tensor** (`blk.last.ffn_down=q6_K`, `+21.9–25.3 MiB`) beat full `down_l2_eq` **`8/8`** on `Q3_K_S` (first-layer control `blk.0`: only `0.1%–15.2%`), and `down_l2_eq` did not stack on top (`0/8`).
   - **Track 2d (Offline Hadamard rotation `R1` fails `48/48` on weight-only GGUF k-quants):** Exact global residual rotation (`H_4096` / Paley–Sylvester `H_3584`; `fp32` KL `< 1e-11`, residual excess kurtosis `21–358 → ~0`, Llama Layer-1 super weight `59×` smaller) **worsened Mean KLD in `48/48` cells** (`+11.5%` to `+199.1%`) by blinding `imatrix` (collapsing Qwen `ffn_gate/up` anisotropy `42,994 → 8.4`), folding FP32 `RMSNorm`, and smearing Llama Layer-1's super weight across all `4,096` rows (`8.95×` MSE).
   - **Track 2e (Hessian-weighted SVD-LoRA falsification & true Pareto frontier):** On `Llama Q3_K_S + imat`, a `3.38 MiB` (`+0.10%`) `l1_last5 r=16` Hessian-weighted `--lora` cut KLD by **`-30.39%` Wiki / `-29.18%` Code** (`64/64` chunks), while unweighted SVD gave `-1.42% / -0.84%`. **However**, strict falsification showed SVD-LoRA does **not** advance the true `llama.cpp` Pareto frontier: (1) storing just the **top-16 exact raw columns** (`sparse_col16`, `0.11%` of `14,336`) matched full SVD to `99.4%–99.7%` (`0.1359` vs `0.1357` Wiki, `0.0917` vs `0.0915` Code); (2) on **`IQ3_S + imat`**, the non-linear codebook already shrinks that column defect by **`14.8×`** (leaving SVD flat/worse on Llama and `-0.8%` on Qwen); (3) on **`Llama Q4_K_M`**, stock `llama-quantize --target-size` at equal bytes (`4.940 GB`) cut KLD **`-20.96% / -23.02%`** vs. SVD's `-3.28% / -3.33%`; and (4) CUDA `--lora` incurs a fixed `~2.2–2.9 ms/tok` overhead (`tg128` **`-12.3%` to `-19.2%`**, `pp512` **`-24.3%` to `-47.0%`** even for 6 layers).
   - **Three surviving actionable discoveries:** (1) On **`IQ3_S`**, diagnostic-guided promotion of just `1–3` high-error `ffn_down` layers to `q4_K` (`+7.4–22.3 MiB`, `0%` GPU overhead) **beats `IQ3_M` (`+71–98 MiB`) on both models at `4–8×` fewer bytes** (e.g., Qwen `L27/26=q4_K`: `-4.83%` Wiki / `-10.95%` Code vs. `IQ3_M`'s `-1.80% / +3.19%`); (2) an **upstream `llama-quantize` `i_ffn_down % 3` counter-shift bug** on `Q4_K_M` silently demotes downstream `Q6_K` layers when `--tensor-type` overrides a single `ffn_down` layer unless all `ffn_down` tensors are pinned; and (3) **Track 1 (`Qwen4-35B-A3B`)** demonstrates why perplexity alone misleads (`UD-Q2_K_XL` scores *lower* `WikiText-2` PPL `6.9497` than `BF16` `7.4062` via probability flattening while Top-1 drops to `86.04%` and KLD rises to `0.1223` nats).

4. **Part D — Causal Gauge Interventions, Two-Key $O(d)$ Exit Cascade & KV-Cache Quantization (`45M` + `Qwen2.5-7B`):**
   - **Exp 1 (Horizontal AdamW falsification):** Projecting out non-compact attention and SwiGLU vertical gauge drift across `18` controlled runs did not lower activation kurtosis (`GELU` or `SwiGLU`), confirming vertical bilinear drift is passive optimizer exhaust rather than the cause of outliers.
   - **Exp 2 ($O(d)$ exit-spike solution):** Untying embeddings and training `lm_head` with Muon completely eliminated the Part B exit kurtosis spike (`L5: 18.12 → 0.15`, `final_ln: 12.88 → 0.05`, pure Gaussian everywhere) while dropping validation loss `-0.145` nats (`4.723 → 4.578`).
   - **Exp 3 (`Qwen2.5-7B` KV-cache rebalancing backfire):** Despite `12.6×` (max `84×`) 32-channel Key RMS spread, exact QK gauge equalization worsened `q4_0` KV cache by `+26%` to `+51%` and `q8_0` KV cache by `+20%` to `+546%`.

5. **Part E — The Muon Quantization Flip (`dmis-lab/OSP-1.4B` at `100B` & `1T` Tokens + `45M` / `185M` Scale-Up; standalone repo: [muon-quantization-flip](https://github.com/thisis-Blake/muon-quantization-flip)):**
   - Auditing all five public `1.4B` `LlamaForCausalLM` checkpoints (`100B` isolated `Adam` / `Muon` / `Muon-Only`; `1T` `Adam` vs. `Muon-SSNorm-EmbProj`) in unmodified `llama.cpp` and an 8-scheme PyTorch W/A matrix confirmed a universal **180° quantization sign flip** across `30×` model scale (`45M` dense → `185M` MoE → `1.4B`).
   - **Home GPU (`llama.cpp` weight-only GGUF + `--imatrix`):** Adam beats `1T-Muon-OSP` by **`2.7×–6.9×`** across `Q4_K_M`, `IQ3_S`, `Q3_K_S`, and `Q2_K` (`Q2_K` PPL `13.25` vs. `32.68`), and beats even the strictly isolated `100B-Muon` (`+21%` to `+49%`) and `100B-Muon-Only` (`+14%` to `+155%`) once `--imatrix` is enabled — because Muon flattens both weight spectra (`+12–13%` `erank`) and input-channel anisotropy (`107×–763×` flatter), **blinding `--imatrix`** (`-43%` vs. `-10%` on `100B Q2_K`; `-60%` vs. `-9%` on `1T Q4_K_M`).
   - **Datacenter (`W8A8_tok` / `W4A4_tok` / `W16A4_tok`):** Winner flips 180° — `1T-Adam` collapses into gibberish on `W4A4_tok` (`PPL 90,647`), while `1T-Muon-OSP` survives (`PPL 74.6`, **`4.6×` lower KLD / `1,214×` better PPL**), and isolated `100B-Muon` crushes `100B-Adam` **`3.5×–4.3×`** on `W8A8_tok`.

---

## Mathematical Definitions (Compact Reference)

Using row-vector convention ($q = x Q + b_Q$, $k = x K + b_K$, $v = x V + b_V$, $o = v O + b_O$, with $Q, K, V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{head}}}$ and $O \in \mathbb{R}^{d_{\text{head}} \times d_{\text{model}}}$ per head):

- **Full / Non-RoPE QK Noether charge:** $C_{\text{QK}} = Q^\top Q - K^\top K$, normalized imbalance $\|C_{\text{QK}}\|_F / (\|Q\|_F^2 + \|K\|_F^2)$.
- **Per-RoPE-plane scalar QK charge** (for 2D `rotate_half` plane $p = (j, j + d_{\text{rot}}/2)$): $c_p = \|Q_{(p)}\|_F^2 - \|K_{(p)}\|_F^2$, normalized $|c_p| / (\|Q_{(p)}\|_F^2 + \|K_{(p)}\|_F^2)$.
- **VO Noether charge:** $C_{\text{VO}} = V^\top V - O O^\top$, normalized imbalance $\|C_{\text{VO}}\|_F / (\|V\|_F^2 + \|O\|_F^2)$.
- **Discrete gauge angular momentum** *(referred to in our code/plots as "Routhian gauge angular momentum" / "Routh barrier" — our terminology)*: $S_k = \mathrm{skew}(Q_k^\top Q_{k+1} + K_k^\top K_{k+1}) = \frac{1}{2}\big((Q_k^\top Q_{k+1} + K_k^\top K_{k+1}) - (Q_{k+1}^\top Q_k + K_{k+1}^\top K_k)\big)$, which vanishes under continuous gradient flow and zero-init heavy-ball SGD-momentum, and decays as $\beta^k$ when gauge velocity is injected (the discrete form of Tanaka & Kunin 2021's damped Noether charge).
- **Residual-stream activation outlier metrics** (`float64` over full fixed probe tensors): Fisher excess kurtosis $\mathbb{E}[(x-\mu)^4]/\mathrm{Var}(x)^2 - 3$ (`0` for Gaussian) and outlier ratio $\max(|x|)/\mathrm{median}(|x|)$.

---

## Part A: Public Checkpoint Trajectory Audit (`EleutherAI/pythia-160m`)

Full write-up: **[results/RESULTS.md](results/RESULTS.md)** | Raw data: [`results/pythia_160m_part_a.json`](results/pythia_160m_part_a.json), [`results/pythia_160m_part_a.csv`](results/pythia_160m_part_a.csv)

Audited `15` log-spaced checkpoints (`step0` $\rightarrow$ `step143000`) of `EleutherAI/pythia-160m` (`12` layers, `12` heads, `head_dim = 64`, partial RoPE `rotary_ndims = 16` = `8` 2D planes + `48` non-RoPE dims) on CPU over a fixed `32 × 256` `WikiText-2` validation probe batch.

### Selected Trajectory Milestones (12-Layer Means / Layer Maxima)

| Revision | Probe Loss | RoPE $\|c_p\|$ (norm) | Non-RoPE QK (norm) | Full QK (norm) | VO (norm) | Excess Kurtosis (mean / max) | Outlier Ratio (mean / max) | Max Attn Logit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `step0` | `11.068` | `0.0208` | `0.0258` | `0.0257` | `0.1140` | `0.0 / 0.0` | `8.0 / 9.3` | `2.5` |
| `step1000` | `5.062` | `0.0479` | `0.0243` | `0.0348` | `0.1062` | `0.1 / 0.2` | `8.8 / 11.7` | `38.3` |
| `step4000` | `3.923` | `0.1006` | `0.0708` | `0.0958` | `0.0345` | `111.6 / 310.8` | `71.8 / 125.6` | `411.4` |
| `step8000` | `3.707` | **`0.1112`** | `0.0558` | `0.0837` | **`0.0252`** | `1,541.9 / 3,800.9` | `185.3 / 319.7` | `378.7` |
| `step32000` | `3.485` | `0.1048` | `0.1216` | `0.1392` | `0.0270` | `10,230.6 / 21,337.8` | `520.8 / 880.0` | `14,717.5` |
| `step100000` | **`3.435`** | `0.1029` | `0.2574` | `0.2592` | `0.0346` | **`15,347.4 / 33,649.0`** | `577.4 / 1,000.2` | `96,352.3` |
| `step143000` | `3.496` | `0.1084` | **`0.3183`** | **`0.3177`** | `0.0400` | `14,770.5 / 33,262.3` | `548.9 / 958.1` | **`138,662.7`** |

### Part A Lead-Lag Summary (`14` Log-Spaced Intervals; `9–14` Pairs per Lag)

| Signal | 25% Peak-Rise Step ($t_{25\%}$) | 50% Peak-Rise Step ($t_{50\%}$) | Peak Increment Lag $\tau^*$ vs. Kurtosis ($\tau > 0$: signal leads) | Peak Lag Pearson $r$ | Final Layer-wise Spearman $\rho_s$ vs. Kurtosis |
|---|---:|---:|---:|---:|---:|
| **RoPE plane drift (`rDrift`)** | `~598` | `~1,277` | **`+4` intervals (leads, 10 pairs)** | `+0.968` | `-0.63` |
| **VO drift (`voDrift`)** *(init-rebalancing)* | `~1,476` | `~3,514` | `+4` intervals (10 pairs) | `+0.919` | `-0.50` |
| **Outlier ratio (layer mean)** | `~7,028` | `~14,578` | — | — | — |
| **Excess kurtosis (layer mean)** | `~12,090` | `~22,182` | `0` (reference, 14 pairs) | `1.000` | `1.00` |
| **Non-RoPE QK drift (`nrDrift`)** | `~18,088` | `~64,263` | **`-2` intervals (lags, 12 pairs)** | `+0.829` | `+0.20` |

![Part A Imbalance vs Step](results/imbalance_vs_step.png)
![Part A Imbalance vs Kurtosis](results/imbalance_vs_kurtosis.png)
![Part A Lead-Lag Analysis](results/lead_lag.png)

---

## Part B: Controlled Optimizer Comparison (SGD-Momentum vs. AdamW vs. Muon)

Full write-up: **[results/PART_B_RESULTS.md](results/PART_B_RESULTS.md)** | Raw data: [`results/part_b_runs.json`](results/part_b_runs.json), [`results/part_b_runs.csv`](results/part_b_runs.csv)

Trained `9` controlled trajectories (`3` optimizers $\times$ `3` learning rates, `6,000` steps = `49.15M` `FineWeb-Edu` tokens each; `71.6 min` total training wall time) on `ExactSymmetryGPT` (`44.75M` parameters, `6` layers, `d_model = 512`, `8` heads, `d_head = 64`, zero QKVO biases, balanced `init_std = 0.02`, step-0 `C_qk_norm = 0.0314` / `C_vo_norm = 0.0316`, identical `seed = 1337` weights and batch order).

**Protocol disclosures:** All runs used a **constant learning rate with no warmup**, **gradient clipping at `1.0`**, and evaluation on a **fixed `64 × 256 = 16,384`-token validation probe**. Nominal decoupled weight decay was `0.01` for AdamW/Muon (`0.0` for SGD), meaning cumulative per-step decay $(1 - \eta\lambda)^{6000}$ ranged from `0.982` (`adamw_lr3e-04`) to `0.835, 0.549, 0.165` (`muon` `3e-3, 1e-2, 3e-2`). Both `adamw_lr3e-04` and `muon_lr3e-03` sit at the bottom of their 3-point grids, and `adamw_lr3e-04` was still improving at step `6,000` (`5.280 → 5.214 → 5.182` over steps `5,000–6,000`).

### 1. Discrete Physics & Step-Size Probe Checks

| Check | Theoretical Expectation | Measured Result on `44.75M` `ExactSymmetryGPT` | Outcome |
|---|---|---|---|
| **Zero-Momentum Exactness** (`50` steps `fp32` SGD, $\beta=0.9$, `wd=1e-2`) | $S_k = 0$ identically (`tol < 1e-5`) | `max \|\|S_k\|\|_F = 1.525e-08`, `max \|\|S_k^VO\|\|_F = 1.533e-08` (`1.44e-08 – 1.45e-08` across all `6,000` steps) | **Pass** (`655×` below tol) |
| **Damped Spin Decay** (`50` steps `fp32` SGD, injected $S_0 = 2.248 \times 10^{-3}$) | $\|S_k\|_F / \|S_0\|_F = \beta^k = 0.9^k$ | **`fitted_beta = 0.89999998`**, `max \|ratio - 0.9^k\| = 1.200e-07` (steps `0..34`) | **Pass** |
| **Fixed-State LR Probe** (`fp64`, `wd=0`, $\log \|\Delta C_k\|_F$ vs. $\log \eta$) | Step-1 $O(\eta^2)$ (`2.0`) for SGD vs. $O(\eta)$ (`1.0`) for AdamW / Muon | **Step 1:** SGD **`2.000`**, Muon **`1.001`**, AdamW **`1.217`** (`1.07` low-2 LRs). **10-step:** SGD `1.560`, AdamW `1.678`, Muon `1.045`. **Magnitude gap at `3e-3`:** **`2.0e5` to `6.8e8×`** | Step-1 separates; multi-step slopes overlap |

![Part B LR Scaling](results/part_b_lr_scaling.png)
![Part B Gauge Angular Momentum](results/part_b_routh_spin.png)

### 2. All 9 Controlled Runs (6,000 Steps Each)

| Run | Precision | Final Val Loss (Best) | Mean $\|\Delta C_k\|_F$ | Mean $\|S_k\|_F$ | Final $\sum \|S_j\|_F$ | Final $C_{\text{QK}}$ (norm) | Final $C_{\text{VO}}$ (norm) | Final Excess Kurtosis (mean / max) | Final Outlier Ratio (mean / max) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sgd_lr1e-03` | `fp32` | `7.363` (`7.363`) | `3.04e-08` | `1.44e-08` | `0.0001` | `0.0314` | `0.0317` | `0.22 / 0.53` | `7.9 / 9.6` |
| `sgd_lr3e-03` | `fp32` | `6.870` (`6.866`) | `3.80e-08` | `1.45e-08` | `0.0001` | `0.0314` | `0.0318` | `0.55 / 1.23` | `9.3 / 10.1` |
| `sgd_lr1e-02` | `fp32` | `6.290` (`6.290`) | `4.87e-07` | `1.45e-08` | `0.0001` | `0.0313` | `0.0317` | `0.84 / 2.31` | `12.5 / 15.3` |
| `adamw_lr3e-04` | `bf16` | `5.182` (`5.182`) | `3.84e-03` | `1.76e-03` | `10.5536` | `0.0656` | `0.0327` | `13.02 / 23.47` | `41.7 / 71.3` |
| `adamw_lr1e-03` | `bf16` | `5.295` (`5.283`) | `3.45e-02` | `1.39e-02` | `83.4503` | `0.1296` | `0.0698` | `42.83 / 50.35` | `58.8 / 67.5` |
| `adamw_lr3e-03` | `bf16` | `6.894` (`6.730`) | `5.13e-01` | `2.10e-01` | `1259.9905` | `0.0982` | `0.0761` | `15.95 / 31.19` *(peak 76.7 / 99.7)* | `27.2 / 45.6` |
| **`muon_lr3e-03`** | `bf16` | **`4.723` (`4.718`)** | `7.63e-03` | `3.74e-03` | `22.4219` | **`0.0234`** | **`0.0279`** | **`3.43 / 18.07`** | **`16.4 / 37.7`** |
| `muon_lr1e-02` | `bf16` | `4.752` (`4.734`) | `5.71e-02` | `2.80e-02` | `168.2188` | `0.0227` | `0.0228` | `13.30 / 67.71` | `24.3 / 65.7` |
| `muon_lr3e-02` | `bf16` | `4.895` (`4.880`) | `4.08e-01` | `2.00e-01` | `1197.6717` | `0.0210` | `0.0210` | `22.66 / 92.61` | `47.5 / 65.0` |

### 3. Loss-Matched Comparison (`val_loss = 6.30` and `val_loss = 5.20`)

| Target Val Loss | Run | Step Reached | Norm $C_{\text{QK}}$ | Norm $C_{\text{VO}}$ | Cumulative $\sum \|S_j\|_F$ | Excess Kurtosis (mean / max) | Outlier Ratio (mean / max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`6.30`** | **`muon_lr3e-03`** | `375` | **`0.0266`** | **`0.0262`** | `0.813` | **`-0.02 / 0.12`** | **`7.9 / 8.8`** |
| **`6.30`** | **`sgd_lr1e-02`** | `5,789` | `0.0313` | `0.0317` | **`0.0001`** | **`0.81 / 2.21`** | **`12.6 / 15.5`** |
| **`6.30`** | `adamw_lr3e-04` (best AdamW) | `961` | `0.0331` | `0.0295` | `1.378` | `2.55 / 2.88` *(3.2× SGD)* | `17.5 / 18.3` |
| **`6.30`** | `adamw_lr1e-03` (no warmup) | `1,223` | `0.0687` | `0.0700` | `13.445` | `44.93 / 55.15` *(56× SGD)* | `55.7 / 63.0` |
| **`5.20`** | **`muon_lr3e-03`** | `2,086` | **`0.0236`** | **`0.0235`** | `6.019` | **`0.83 / 3.75`** | **`12.5 / 23.8`** |
| **`5.20`** | `muon_lr1e-02` | `1,539` | `0.0223` | `0.0221` | `26.630` | `3.23 / 13.77` | `17.2 / 35.2` |
| **`5.20`** | `adamw_lr3e-04` (best AdamW) | `5,753` | `0.0650` | `0.0325` | `10.083` | `11.50 / 19.38` *(13.8× Muon 3e-3)* | `36.8 / 59.6` *(3.0× Muon 3e-3)* |
| **`5.20`** | `muon_lr3e-02` (high LR) | `2,724` | `0.0199` | `0.0198` | `453.274` | `15.17 / 57.98` | `35.8 / 59.1` |

![Part B Matched-Loss Comparison](results/part_b_symmetry_vs_outliers.png)

### 4. Per-Layer Excess Kurtosis at Step 6,000

| Run | Final Val Loss | `embed` | `L0` | `L1` | `L2` | `L3` | `L4` | `L5` | `final_ln` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sgd_lr1e-02` | `6.290` | `0.48` | **`0.18`** | **`0.26`** | **`0.36`** | **`0.66`** | `1.28` | `2.31` | `12.97` |
| `adamw_lr3e-04` (best AdamW) | `5.182` | `7.37` | `10.68` | `10.81` | `7.83` | `4.94` | `20.42` | `23.47` | `15.15` |
| `adamw_lr1e-03` (no warmup) | `5.295` | `31.77` | `50.35` | `47.52` | `45.96` | `38.96` | `37.65` | `36.55` | `50.33` |
| `adamw_lr3e-03` (high LR) | `6.894` | `7.68` | `7.23` | `12.08` | `13.08` | `14.30` | `17.86` | `31.19` | `159.38` |
| **`muon_lr3e-03`** | **`4.723`** | `3.65` | **`0.21`** | **`0.13`** | **`0.38`** | **`0.40`** | **`1.39`** | `18.07` | `13.61` |
| `muon_lr1e-02` | `4.752` | `3.46` | **`0.18`** | **`0.21`** | **`0.50`** | **`1.02`** | `10.18` | `67.71` | `77.37` |
| `muon_lr3e-02` (high LR) | `4.895` | `2.66` | `11.50` | `8.14` | `5.52` | `4.47` | `13.73` | `92.61` | `128.87` |

*(Note: Why `muon_lr3e-03` and `muon_lr1e-02` remain near-Gaussian across `L0–L3` [`0.13–1.02`] yet rise at `L5 / final_ln` is an **untested hypothesis**. Coupling with the output LayerNorm and tied `wte`/`lm_head` trained by auxiliary AdamW is one possibility [cf. Park et al., 2025], but pure `sgd_lr1e-02` with no AdamW anywhere also reaches `12.97` at `final_ln`, and auxiliary AdamW also trains `embed` and every block's LayerNorms.)*

![Part B Per-Layer Kurtosis](results/part_b_per_layer_kurtosis.png)

---

## Part C: `llama.cpp` GGUF Quantization KL-Divergence & Gauge Rebalancing

Full write-up: **[results/PART_C_RESULTS.md](results/PART_C_RESULTS.md)** | Raw data: [`results/part_c_results.json`](results/part_c_results.json), [`results/part_c_qwen25_7b_rebalance_audit.json`](results/part_c_qwen25_7b_rebalance_audit.json), Track 2b: [`results/part_c_swiglu_ab.json`](results/part_c_swiglu_ab.json), [`results/part_c_g2_imatrix_perm.json`](results/part_c_g2_imatrix_perm.json), [`results/part_c_g2_multimodel.json`](results/part_c_g2_multimodel.json), logs: [`results/part_c_logs/`](results/part_c_logs/)

Evaluated using `llama.cpp` (`server-cuda-v1.1.1`) `llama-perplexity --chunks 64 -c 512 --kl-divergence`. Because `llama-perplexity` scores only the second half of each `512`-token chunk (`255` predictions/chunk), every run covers **`64 × 255 = 16,320` scored tokens** per corpus (`WikiText-2` test prose + production Python code) against exact `BF16` reference logits.

### Track 2a: `Qwen/Qwen2.5-7B` Zero-Loss QK/VO Gauge Rebalancing A/B (Null Result)

**Format expectation:** GGUF k-quants quantize weights in `256`-element super-blocks subdivided into `16`- or `32`-element row sub-blocks (`Q2_K` uses `16 × 16` sub-blocks with 4-bit scales; `Q4_K` uses `8 × 32` sub-blocks with 6-bit scales; `Q4_K_M` mixes `Q4_K` and `Q6_K`), predicting that scalar head/plane rescaling should be absorbed almost entirely by block scales.
- **Pre/post gauge imbalance:** Group-mean per-RoPE-plane QK normalized imbalance dropped from **`0.1817` $\rightarrow$ `1.77e-09`**; per-KV-group VO normalized imbalance dropped from **`0.1293` $\rightarrow$ `2.18e-09`**.
- **Forward equivalence:** PyTorch `fp32` (`41`-token sanity probe): `max |Δlogit| = 6.44e-05`, `mean KL = 8.85e-12` nats, `Top-1 = 100.0%`. Exported `BF16` GGUF (`16,320` scored tokens/corpus): `Mean KLD = 0.000042` nats (`99.632 ± 0.047%` Top-1) on Code, `0.000104` nats (`99.442 ± 0.058%` Top-1) on `WikiText-2`.

| Corpus | Quant (`GB`) | Variant | PPL ($\pm$ SE) | Mean KLD ($\pm$ SE, nats) | Median KLD | p99 KLD | Max KLD | Same Top-1 ($\pm$ SE) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Python Code** | `BF16` (`15.24`) | `orig` / `rebal` | `4.2563` / `4.2568` | `0` / `0.000042 ± 0.000001` | `0` / `0.000011` | `0` / `0.000359` | `0` / `0.003306` | `100%` / `99.632 ± 0.047%` |
| **Python Code** | `Q4_K_M` (`4.68`) | `orig` | `4.3018 ± 0.0825` | `0.011511 ± 0.000159` | `0.003693` | `0.089536` | `0.572627` | `94.553 ± 0.178%` |
| **Python Code** | `Q4_K_M` (`4.68`) | `rebal` | `4.3046 ± 0.0826` | `0.011545 ± 0.000163` *(`+0.30%`)* | `0.003698` | `0.088373` | `0.544973` *(`-4.8%`)* | `94.589 ± 0.177%` |
| **Python Code** | `Q2_K` (`3.02`) | `orig` | `5.3156 ± 0.1056` | `0.229707 ± 0.003310` | `0.090948` | `2.024062` | `7.320659` | `80.576 ± 0.310%` |
| **Python Code** | `Q2_K` (`3.02`) | `rebal` | `5.3101 ± 0.1056` | `0.227303 ± 0.003255` *(`-1.05%`)* | `0.089988` | `1.971956` | `6.752533` *(`-7.8%`)* | `80.741 ± 0.309%` |
| **WikiText-2** | `BF16` (`15.24`) | `orig` / `rebal` | `6.6263` / `6.6265` | `0` / `0.000104 ± 0.000002` | `0` / `0.000048` | `0` / `0.000997` | `0` / `0.013203` | `100%` / `99.442 ± 0.058%` |
| **WikiText-2** | `Q4_K_M` (`4.68`) | `orig` | `6.7836 ± 0.1303` | `0.032641 ± 0.000535` | `0.014884` | `0.312804` | `2.500469` | `91.446 ± 0.219%` |
| **WikiText-2** | `Q4_K_M` (`4.68`) | `rebal` | `6.7875 ± 0.1303` | `0.032787 ± 0.000520` *(`+0.45%`)* | `0.015173` | `0.315459` | `2.258313` *(`-9.7%`)* | `91.562 ± 0.218%` |
| **WikiText-2** | `Q2_K` (`3.02`) | `orig` | `9.5344 ± 0.1864` | `0.429940 ± 0.004413` | `0.264343` | `2.755496` | `8.880634` | `70.717 ± 0.356%` |
| **WikiText-2** | `Q2_K` (`3.02`) | `rebal` | `9.5366 ± 0.1865` | `0.432263 ± 0.004463` *(`+0.54%`)* | `0.263185` | `2.778741` | `9.242883` *(`+4.1%`)* | `70.668 ± 0.356%` |

**Result:** No detectable effect—Mean KLD differences are `0.2–0.7` of one per-run standard error (with 3 of 4 slightly higher KLD). In addition to `16`-/`32`-element sub-block scale absorption, attention `q/k/v/o` projections account for only `10.79%` of `Qwen2.5-7B`'s parameters (`12.60%` of non-embedding block weights vs. `87.40%` in SwiGLU MLP), and scalar attention weight rescaling leaves residual-stream activation tails untouched.

![Part C Track 2a Rebalance A/B](results/part_c_rebalance_ab.png)

### Track 2b: Exact SwiGLU `down_proj` Column Equalization (`Qwen2.5-7B`, `Llama-3.1-8B`)

**Why SwiGLU behaves differently from attention:** in a SwiGLU MLP, `silu` acts only on the `gate_proj` branch, so multiplying row $i$ of `up_proj` by $s_i > 0$ and dividing column $i$ of `down_proj` by $s_i$ leaves the model's function unchanged. GGUF quantizes every matrix along its rows. The `up_proj` side is a whole-row scale, which block scales absorb (as in Track 2a), but `down_proj`'s rows run across the intermediate channels, so its columns sit *inside* the `16`- or `32`-element sub-blocks of every row. Rescaling them changes what each sub-block holds, so the choice of $s_i$ can help or hurt.

**Transform (`down_l2_eq`, no data, closed form):** per layer, $s_i = \lVert W_{\text{down}}[:, i]\rVert_2 \,/\, \mathrm{geomean}_j \lVert W_{\text{down}}[:, j]\rVert_2$, then $W_{\text{up}}[i, :] \leftarrow s_i W_{\text{up}}[i, :]$ and $W_{\text{down}}[:, i] \leftarrow W_{\text{down}}[:, i] / s_i$ ([rebalance_swiglu_ab.py](rebalance_swiglu_ab.py)). Every `down_proj` column of a layer ends up with the same L2 norm. In `FP32` the rebalanced models reproduce the original logits (mean KL `2.43e-12` nats for `Qwen2.5-7B` and `3.35e-12` for `Llama-3.1-8B` on the script's probe, `100%` top-1 agreement). After conversion, the rebalanced `BF16` GGUF differs from the original only in its `ffn_up` and `ffn_down` tensors, and its Mean KLD against the original `BF16` logits is `0.000033` to `0.000071` nats.

**Results** (both models through one pipeline: `llama.cpp`'s `convert_hf_to_gguf.py`, one imatrix per model variant from `WikiText-2` train text, `llama-quantize`, and `llama-perplexity --kl-divergence` against the original `BF16` logits on one `RTX 3090`; Δ is the change in Mean KLD from `orig` to `down_l2_eq` at the same quant type and imatrix setting, and z is unpaired; full tables with medians, top-1 agreement, and a paired per-chunk test are in [PART_C_RESULTS.md §4F](results/PART_C_RESULTS.md)):

| Model | imatrix | Quant | `ffn_down` stored as | Python code: Mean KLD `orig -> down_l2_eq` | Δ (z) | WikiText-2: Mean KLD `orig -> down_l2_eq` | Δ (z) |
|---|---|---|---|---:|---:|---:|---:|
| Qwen2.5-7B | no | `Q2_K` | 28 q3_K | `0.230050 -> 0.210501` | `-8.50%` (`-4.21`) | `0.430459 -> 0.380254` | `-11.66%` (`-8.13`) |
| Qwen2.5-7B | no | `Q3_K_S` | 28 q3_K | `0.086801 -> 0.066817` | `-23.02%` (`-11.40`) | `0.194693 -> 0.153576` | `-21.12%` (`-13.14`) |
| Qwen2.5-7B | no | `Q3_K_M` | 27 q4_K + 1 q5_K | `0.042270 -> 0.039301` | `-7.02%` (`-2.80`) | `0.104015 -> 0.101267` | `-2.64%` (`-1.29`) |
| Qwen2.5-7B | no | `Q4_K_M` | 14 q6_K + 14 q4_K | `0.011539 -> 0.011663` | `+1.07%` (`+0.52`) | `0.032553 -> 0.032483` | `-0.22%` (`-0.09`) |
| Qwen2.5-7B | yes | `Q2_K` | 28 q3_K | `0.122346 -> 0.100187` | `-18.11%` (`-9.02`) | `0.261229 -> 0.215159` | `-17.64%` (`-10.53`) |
| Qwen2.5-7B | yes | `IQ2_M` | 25 iq2_s + 3 iq3_s | `0.144369 -> 0.139094` | `-3.65%` (`-1.84`) | `0.263506 -> 0.259357` | `-1.57%` (`-0.92`) |
| Qwen2.5-7B | yes | `Q3_K_S` | 28 q3_K | `0.084400 -> 0.050681` | `-39.95%` (`-20.62`) | `0.176486 -> 0.120609` | `-31.66%` (`-19.22`) |
| Qwen2.5-7B | yes | `Q3_K_M` | 27 q4_K + 1 q5_K | `0.030025 -> 0.029964` | `-0.20%` (`-0.06`) | `0.075647 -> 0.075742` | `+0.13%` (`+0.06`) |
| Qwen2.5-7B | yes | `Q4_K_M` | 14 q6_K + 14 q4_K | `0.008527 -> 0.008663` | `+1.59%` (`+0.78`) | `0.024430 -> 0.024492` | `+0.25%` (`+0.10`) |
| Llama-3.1-8B | no | `Q2_K` | 32 q3_K | `0.329494 -> 0.327859` | `-0.50%` (`-0.23`) | `0.400943 -> 0.393515` | `-1.85%` (`-1.14`) |
| Llama-3.1-8B | no | `Q3_K_S` | 32 q3_K | `0.139145 -> 0.128819` | `-7.42%` (`-3.83`) | `0.209635 -> 0.184991` | `-11.76%` (`-6.57`) |
| Llama-3.1-8B | no | `Q3_K_M` | 30 q4_K + 2 q5_K | `0.056193 -> 0.057692` | `+2.67%` (`+1.25`) | `0.096797 -> 0.096427` | `-0.38%` (`-0.14`) |
| Llama-3.1-8B | no | `Q4_K_M` | 16 q6_K + 16 q4_K | `0.016739 -> 0.017542` | `+4.80%` (`+1.87`) | `0.028119 -> 0.029158` | `+3.70%` (`+1.21`) |
| Llama-3.1-8B | yes | `Q2_K` | 32 q3_K | `0.244385 -> 0.242114` | `-0.93%` (`-0.39`) | `0.317469 -> 0.292436` | `-7.89%` (`-4.49`) |
| Llama-3.1-8B | yes | `IQ2_M` | 28 iq2_s + 4 iq3_s | `0.234218 -> 0.229617` | `-1.96%` (`-0.90`) | `0.296435 -> 0.287639` | `-2.97%` (`-1.56`) |
| Llama-3.1-8B | yes | `Q3_K_S` | 32 q3_K | `0.129182 -> 0.115050` | `-10.94%` (`-4.47`) | `0.194994 -> 0.158284` | `-18.83%` (`-9.97`) |
| Llama-3.1-8B | yes | `Q3_K_M` | 30 q4_K + 2 q5_K | `0.045693 -> 0.046300` | `+1.33%` (`+0.56`) | `0.077970 -> 0.077349` | `-0.80%` (`-0.27`) |
| Llama-3.1-8B | yes | `Q4_K_M` | 16 q6_K + 16 q4_K | `0.014600 -> 0.014949` | `+2.39%` (`+1.06`) | `0.024814 -> 0.026091` | `+5.15%` (`+1.36`) |

- **`Q3_K_S`:** lower on both models in all eight comparisons, by `21.12%` to `39.95%` on `Qwen2.5-7B` and `7.42%` to `18.83%` on `Llama-3.1-8B`.
- **`Q2_K`:** `-8.50%` to `-18.11%` on `Qwen2.5-7B`. On `Llama-3.1-8B`, small without imatrix (`-0.50%` and `-1.85%`), and `-0.93%` (code) and `-7.89%` (`WikiText-2`) with it. In both models the `Q2_K` and `Q3_K_S` files store byte-identical `ffn_down` tensors (`q3_K`), so the size of the effect also depends on how the rest of the model is quantized.
- **`Q4_K_M`:** no gain on either model: `-0.22%` to `+1.59%` on `Qwen2.5-7B` (unpaired z `-0.09` to `+0.78`), and `+2.39%` to `+5.15%` on `Llama-3.1-8B` (unpaired z `+1.06` to `+1.87`; the paired 64-chunk test gives `+2.16` to `+2.76`).
- **`IQ2_M` and `Q3_K_M`:** small or mixed changes (`IQ2_M`: `-1.57%` to `-3.65%`; `Q3_K_M`: `-7.02%` to `+2.67%`).
- **With `--imatrix`:** the two stack. At `Q2_K` and `Q3_K_S`, `down_l2_eq`'s relative reduction was larger with imatrix than without in all eight comparisons. On `Qwen2.5-7B` `Q2_K` (2026-12-07 run), the imatrix alone lowered Mean KLD by `46.74%` (code) and `39.24%` (`WikiText-2`), `down_l2_eq` alone by `8.36%` and `11.56%`, and both together by `56.38%` and `49.96%`.

**Controls on `Qwen2.5-7B` (2026-12-07 run, [PART_C_RESULTS.md §4](results/PART_C_RESULTS.md)):**
- A symmetric choice, $s_i = \sqrt{\lVert W_{\text{down}}[:, i]\rVert_2 / \lVert W_{\text{up}}[i, :]\rVert_2}$ (`swiglu_l2`), lowered plain `Q2_K` Mean KLD by about as much as `down_l2_eq` (`-8.32%` vs. `-8.36%` on code, `-11.16%` vs. `-11.56%` on `WikiText-2`). Adding Track 2a's attention rebalancing on top (`full_l2`) changed nothing measurable.
- The same symmetric choice with max-abs norms (`swiglu_linf`), equally exact in `FP32`, raised `Q2_K` Mean KLD by `61.28%` (code) and `53.20%` (`WikiText-2`).
- Sorting channels after equalization, so that similar columns share sub-blocks, gave higher Mean KLD than `down_l2_eq` alone in 9 of 10 comparisons (`+0.02%` to `+7.79%`).
- The simple per-block weight statistics we recorded do not predict these results (`swiglu_l2` hardly changes them yet matches `down_l2_eq` at `Q2_K`; the channel sort improves the within-group max-abs spread and the simulated 2-bit error yet does worse); Tracks 2c and 2e below isolate the layer concentration, Layer-1 super-weight effect, and sparse-column mechanism.

![Part C Track 2b SwiGLU equalization](results/part_c_swiglu_imatrix.png)

### Track 2c (G3): Per-Layer Ablation & Single-Layer `q6_K` Control

Raw data: [`results/part_c_g3_layer_ablation.json`](results/part_c_g3_layer_ablation.json) | Script: [`part_c_g3_layer_ablation.py`](part_c_g3_layer_ablation.py)

To test *where* `down_l2_eq`'s `Q3_K_S` gain comes from — and whether a simpler native precision bump beats it — we grafted `down_l2_eq` onto layer subsets (verified 100% byte-identical on all untouched tensors) and compared against promoting a single `ffn_down` tensor to `q6_K`:

| Finding (`Llama-3.1-8B` & `Qwen2.5-7B`, `16,320` tokens/corpus) | Evidence | Verdict |
|---|---|---|
| **Last-layer `blk.last.ffn_down=q6_K` vs. full `down_l2_eq` (`Q3_K_S`)** | Beats `down_l2_eq` in **`8/8`** comparisons (**`108%–216%`** of `down_l2_eq`'s $\Delta$KLD; `-16.0%` to `-44.0%` vs. `orig`, `64/64` chunks) for `+21.88 MiB (+0.63%)` Llama / `+25.29 MiB (+0.76%)` Qwen | **Native 1-layer bump wins `8/8`** |
| **First-layer control `blk.0.ffn_down=q6_K` (`Q3_K_S`, identical bytes)** | Recovers only **`0.1%–15.2%`** of `blk.last`'s $\Delta$KLD (`-0.04%` to `-2.58%` vs. `orig`) | **Depth concentration confirmed** |
| **Stacking `down_l2_eq` + `blk.last=q6_K` (`Q3_K_S`)** | **`0/8`** beat `blk.last=q6_K` alone by $\ge 2\text{ SE}$ (tied within `0.44 SE` on Qwen; **worse** in `4/4` Llama runs by `+1.7%` to `+6.5%`) | **No additive gain** |
| **Last-5-layers-only `down_l2_eq` (`0.00 MiB`, `Q3_K_S`)** | Recovers **`99.4%–103.1%`** on Qwen (`blk.23..27`) and **`107.8%–175.9%`** on Llama (`blk.27..31`, beating full `down_l2_eq` `4/4` and removing Llama's `imat` `p99.9` tail jump) | **Nearly all effect is in last 5 layers** |
| **Skipping Llama `blk.1` super weight (`Q4_K_M` & `Q2_K`)** | Cuts `Q4_K_M` regression (`+3.70%/+4.80%/+2.39%` → `+0.77%/+0.18%/-0.84%`, all within `0.82 SE` of `orig`) and improves `Q2_K` by `+3.0–3.7 pp` in `3/4` runs | **Super weight explains `Q4_K_M` harm** |

### Track 2d (Part 2): Offline Residual-Stream Hadamard Rotation (`R1`) Fails `48/48` on Weight-Only GGUF k-Quants

Raw data: [`results/part_c_part2_linalg.json`](results/part_c_part2_linalg.json) | Script: [`part_c_part2_hadamard.py`](part_c_part2_hadamard.py)

We folded all `RMSNorm` scales into downstream weights and applied exact global orthogonal residual rotations (`H_4096` Walsh–Hadamard on `Llama-3.1-8B`; Paley–Sylvester `(H_28 ⊗ H_128)/√3584` on `Qwen2.5-7B`; `FP32` KL `5.5e-12` to `9.2e-12`, `100.0%` Top-1, `BF16` GGUF KLD `0.00011`). Despite collapsing residual excess kurtosis from `21–358` down to `~0.0` and shrinking Llama Layer 1's super weight `W_down[788, 2427]` by **`59.3×`** (`-0.6055 → -0.0102`), **`R1` increased Mean KLD in `48/48` quantized cells** across `Q2_K`, `Q3_K_S`, and `Q4_K_M` (plain and `imatrix`, with and without `down_l2_eq`):
- **`Llama-3.1-8B`:** `R1` raised Mean KLD by **`+11.5%` to `+199.1%`** (`z_pair = +5.9` to `+26.9`).
- **`Qwen2.5-7B`:** `R1` raised Mean KLD by **`+13.8%` to `+115.0%`** (`z_pair = +4.0` to `+22.1`), completely erasing `imatrix`'s `Q4_K_M` gain (`R1 plain 0.0478` vs. `R1 imat 0.0483`, `+97.8%` Wiki / `+115.0%` Code vs. `orig + imat`).
- **Root cause ("Gaussian Noise-Floor Trap"):** In weight-only `W2/3/4A16` with per-sub-block scales and diagonal `imatrix`, rotating `x → Q x` (1) collapses `imatrix` diagonal anisotropy (e.g., Qwen `ffn_gate/up` `max/med` drops **`42,994 → 8.4`**, CV `8.69 → 0.38`), pushing every reader tensor onto the white-Gaussian k-quant error floor; (2) folds lossless FP32 `RMSNorm` scales into quantized weights (`1.31–1.91×` higher noise energy); and (3) smears Llama Layer 1's localized super weight out of one row sub-block into all `4,096` rows (`8.95×` higher weighted MSE).

### Track 2e (Part 2B & Part 3): Hessian-Weighted SVD-LoRA Falsification, True Frontier (`IQ3_S` / `Q4_K_M`), & Throughput

Raw data: [`results/part_c_part2_linalg.json`](results/part_c_part2_linalg.json), [`results/part_c_part3_pareto.json`](results/part_c_part3_pareto.json) | Scripts: [`part_c_part2_svd_lora.py`](part_c_part2_svd_lora.py), [`part_c_part3_pareto.py`](part_c_part3_pareto.py)

On `Llama-3.1-8B Q3_K_S + imatrix`, extracting a division-free activation-weighted rank-16 residual (`B = U_r^T E`, `A = U_r`, `l1_last5 r=16`, `+3.38 MiB`) and loading it via unmodified `llama.cpp --lora` cut KLD by **`-30.39%` Wiki (`0.1950 → 0.1357`)** and **`-29.18%` Code (`0.1292 → 0.0915`)** across `64/64` chunks (`51×` higher nats/GB than `Q3_K_M`). Rigorous falsification on the true frontier then overturned the initial hypothesis and revealed three cleaner findings:

1. **Ablations expose sparse-column dominance on `Q3_K_S`:** Unweighted SVD collapsed to **`-1.42%` Wiki / `-0.84%` Code** (confirming diagonal Hessian weighting drives a `21–35×` effect), while storing just the **top-16 raw input columns** (`sparse_col16`, `0.11%` of `14,336`) matched full weighted SVD to **`99.4%–99.7%`** (`0.1359` vs. `0.1357` Wiki; `0.0917` vs. `0.0915` Code).
2. **`IQ3_S` and `Q4_K_M` defeat SVD-LoRA on bytes, and GPU `--lora` fails on speed** (`10,000`-resample paired bootstrap 95% CIs; `IQ3_S` dequantizer verified bit-for-bit against `libggml-base.so`, `max_abs = 0.0`):

| Model & Base Quant | Method | Total MiB ($\Delta$ MiB) | Wiki KLD ($\Delta$ vs. Base) | Code KLD ($\Delta$ vs. Base) | GPU `tg128` $\Delta$ |
|---|---|---:|---:|---:|---:|
| **`Llama` `IQ3_S`** | Base `IQ3_S` | `3511.7` (`+0.0`) | `0.09733` | `0.06906` | `0.0%` (`64.1 t/s`) |
| | `SVD-B1 top6 / all32 (r=16)` | `+3.4 / +18.0` | `+0.02% / +3.10%` | `+0.03% / +3.31%` | **`-15.9% / -19.2%`** |
| | **`native_top3_q4k` (`L31/30/29=q4_K`)** | **`3534.1` (`+22.3`)** | **`0.09320` (`-4.25%`)** | **`0.06533` (`-5.41%`)** | **`0.0%`** |
| | `native_target_size` *(global DP)* | `3530.0` (`+18.2`) | `0.09461` (`-2.80%`) | **`0.05894` (`-14.66%`)** | `0.0%` |
| | `IQ3_M` *(native ref)* | `3609.5` (`+97.8`) | `0.09379` (`-3.64%`) | `0.06367` (`-7.81%`) | `0.0%` |
| **`Qwen` `IQ3_S`** | Base `IQ3_S` | `3337.1` (`+0.0`) | `0.09856` | `0.03593` | `0.0%` |
| | `SVD-B1 top6 / all28 (r=16)` | `+4.1 / +19.3` | `-0.80% / -0.19%` | `-0.89% / -0.71%` | *(CUDA tax)* |
| | **`native_top2_q4k` (`L27/26=q4_K`)** | **`3354.3` (`+17.2`)** | **`0.09380` (`-4.83%`)** | **`0.03199` (`-10.95%`)** | **`0.0%`** |
| | `native_target_size` *(global DP)* | `3356.0` (`+18.9`) | `0.09650` (`-2.09%`) | `0.03879` (`+7.98%` OOD) | `0.0%` |
| | `IQ3_M` *(native ref)* | `3408.4` (`+71.4`) | `0.09679` (`-1.80%`) | `0.03707` (`+3.19%`) | `0.0%` |
| **`Llama` `Q4_K_M`** | Base `Q4_K_M` | `4692.8` (`+0.0`) | `0.02481` | `0.01460` | `0.0%` (`63.7 t/s`) |
| | `SVD-B1 all32 (r=16)` | `4710.8` (`+18.0`) | `0.02400` (`-3.28%`) | `0.01411` (`-3.33%`) | **`-12.0%`** (`pp512 -47%`) |
| | **`native_target_size` *(global DP)*** | **`4710.9` (`+18.1`)** | **`0.01961` (`-20.96%`)** | **`0.01124` (`-23.02%`)** | **`0.0%`** |

3. **Key practical takeaways:**
   - **`IQ3_S` already solves `Q3_K_S`'s outlier-column shrinkage:** On `Llama L31 col 13336`, `IQ3_S`'s non-linear codebook cuts squared quantization error **`14.8×`** vs. `Q3_K_S` (`||E||` `0.0788 → 0.0205`, shrinkage bias `+5.47% → +0.06%`), leaving no low-rank residual for LoRA to fix.
   - **Genuine native Pareto win on `IQ3_S`:** Promoting just `1–3` diagnostic-selected `ffn_down` layers (`iq3_s → q4_K`, `+7.4–22.3 MiB`) **beats `IQ3_M` (`+71–98 MiB`) on both models at `4–8×` fewer bytes**, with zero GPU LoRA dispatch tax and without `--target-size`'s `+8.0%` OOD Code regression on Qwen.
   - **Upstream `llama-quantize` `Q4_K_M` counter-shift bug:** Passing `--tensor-type blk.26.ffn_down=q6_K` skips incrementing `llama-quantize`'s internal `i_ffn_down % 3` counter, silently demoting downstream `Q6_K` layers (`blk.27/28/29`) back to `Q4_K` unless all `ffn_down` tensors are pinned.
   - **GPU `--lora` fixed dispatch tax:** On RTX 3090, `0 → 6` LoRA layers (`3.38 MiB`) adds `+2.2–2.9 ms/tok` (`-12.3%` to `-15.9%` `tg128`, `-24.3%` to `-33.1%` `pp512`), whereas `6 → 32` layers adds almost nothing (`0.0–0.8 ms/tok`). On CPU (`-ngl 0 -t 16`), `IQ3_S top6 r=16` overhead is only `-1.2%` `tg128` / `-2.6%` `pp512`.

### Track 1: `Qwen4-35B-A3B` Quantization Ladder vs. `BF16` (`16,320` Scored Tokens/Corpus)

| Corpus | Variant | GGUF Disk (`GB`) | PPL ($\pm$ SE) | Paired $\Delta$PPL | Mean KLD ($\pm$ SE, nats) | Median KLD | p99 KLD | Max KLD | Same Top-1 ($\pm$ SE) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python Code** | **`BF16` (Base)** | `112.81` | `2.8011 ± 0.0461` | `0.0000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000%` |
| **Python Code** | **`UD-Q6_K_XL`** | `52.21` | `2.8004 ± 0.0460` | `+0.0008` | `0.015263 ± 0.000373` | `0.001002` | `0.159231` | `2.687136` | `95.729 ± 0.158%` |
| **Python Code** | **`UD-Q4_K_XL`** | `36.24` | `2.8021 ± 0.0461` | `+0.0024` | `0.020763 ± 0.000434` | `0.001421` | `0.231997` | `1.984876` | `94.908 ± 0.172%` |
| **Python Code** | `UD-Q2_K_XL` | `27.68` | `2.7658 ± 0.0445` | `-0.0339` | `0.043313 ± 0.000969` | `0.003737` | `0.443854` | `7.900399` | `93.039 ± 0.199%` |
| **WikiText-2** | **`BF16` (Base)** | `112.81` | `7.4062 ± 0.1576` | `0.0000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000%` |
| **WikiText-2** | **`UD-Q6_K_XL`** | `52.21` | `7.3511 ± 0.1557` | `-0.0437` | `0.032115 ± 0.000744` | `0.010459` | `0.372514` | `3.202896` | `93.058 ± 0.199%` |
| **WikiText-2** | **`UD-Q4_K_XL`** | `36.24` | `7.3958 ± 0.1568` | `+0.0010` | `0.048411 ± 0.001116` | `0.016319` | `0.539962` | `4.928908` | `91.330 ± 0.220%` |
| **WikiText-2** | `UD-Q2_K_XL` | `27.68` | `6.9497 ± 0.1395` | `-0.4451` | `0.122339 ± 0.002224` | `0.045695` | `1.374576` | `6.337176` | `86.036 ± 0.271%` |

![Part C Track 1 Qwen4 Quant Ladder](results/part_c_qwen4_quant_ladder.png)

---

## Part E: The Muon Quantization Flip (`dmis-lab/OSP-1.4B`, `100B` & `1T` Scale)

Standalone focused repo: **[thisis-Blake/muon-quantization-flip](https://github.com/thisis-Blake/muon-quantization-flip)** | Full technical report: **[results/PART_E_OSP14B_MUON_QUANT.md](results/PART_E_OSP14B_MUON_QUANT.md)** | Raw data: [`results/part_e_osp14b_results.json`](results/part_e_osp14b_results.json), [`results/part_e_dense45m_flip.json`](results/part_e_dense45m_flip.json), [`results/part_e_moe185m_flip.json`](results/part_e_moe185m_flip.json)

Auditing all five real `1.4B` `LlamaForCausalLM` checkpoints from Park et al. (2025) (`100B` isolated optimizer trio: `100B-Adam`, `100B-Muon`, `100B-Muon-Only`; `1T` pair: `1T-Adam` vs. `1T-Muon-SSNorm-EmbProj`) in unmodified `llama.cpp` (`16,320` scored tokens each on `WikiText-2` + Python code) plus an 8-scheme PyTorch W/A matrix confirms the exact **180° optimizer–quantization sign flip** observed at `45M` dense and `185M` MoE scale:

- **Home GPU (`llama.cpp` weight-only GGUF + `--imatrix`):** Adam beats `1T-Muon-SSNorm-EmbProj` by **`2.7×–6.9×`** across all four GGUF tiers (`Q4_K_M`, `IQ3_S`, `Q3_K_S`, `Q2_K`) and beats strictly isolated `100B-Muon` (`+21%` to `+49%`) and `100B-Muon-Only` (`+14%` to `+155%`) once `--imatrix` is turned on. Smooth Muon activations erase the channel anisotropy `--imatrix` relies on (`qkv_in` `max/med` drops `107×–763×`), cutting `--imatrix` leverage `4.4×–5.2×` at `100B` and up to `7×–38×` at `1T` (compounded at `1T` by `SSNorm`/`EmbProj` folding large range onto `lm_head` and `embed_tokens`).
- **Datacenter (`W8A8_tok` / `W4A4_tok` / `W16A4_tok`):** The winner flips 180°. On `W4A4_tok`, `1T-Adam` collapses (`PPL = 90,647`), whereas `1T-Muon-SSNorm-EmbProj` holds together (`PPL = 74.6`, **`4.6×` lower KLD / `1,214×` better PPL**), and isolated `100B-Muon` beats `100B-Adam` **`3.5×–4.3×`** on `W8A8_tok`.

![Part E Muon Quantization Sign Flip](results/part_e_muon_quant_sign_flip.png)
![Part E Muon Quantization Across Scales and PPL](results/part_e_muon_quant_scales_and_ppl.png)

Regenerate both Part E figures on CPU directly from the committed JSONs:
```bash
CUDA_VISIBLE_DEVICES="" uv run python plot_part_e.py
```

---

## Prior Art & Contribution Scope

We do **not** claim to invent neural conservation laws, orthogonalized momentum, or cross-layer weight equalization:

- **Neural Mechanics & Conservation Laws:** Bilinear gradient-flow conservation laws ($W_1^\top W_1 - W_2 W_2^\top$) were established by Du, Hu, & Lee (NeurIPS 2018) and developed via Noether's theorem, discretization drift, and kinetic symmetry breaking by Kunin et al. (*Neural Mechanics*, ICLR 2021), Tanaka & Kunin (*Noether's Learning Dynamics*, NeurIPS 2021), and Marcotte, Gribonval, & Peyré (*Abide by the Law and Follow the Flow*, NeurIPS 2023; *Keep the Momentum*, 2024). Effective angular update rates under weight decay relate to Kosson, Messmer, & Jaggi (*Rotational Equilibrium*, ICML 2024).
- **Activation Outliers, Massive Activations & Muon:** Privileged-basis residual outliers and their connection to Adam's diagonal preconditioning and Pre-Norm signal propagation were analyzed by Elhage et al. (*Privileged Bases in the Transformer Residual Stream*, 2023) and He et al. (*Understanding and Minimising Outlier Features in Neural Network Training*, NeurIPS 2024), while Sun et al. (*Massive Activations in Large Language Models*, COLM 2024) showed that extreme spikes often act as input-invariant delimiter/initial-token bias anchors. Muon was introduced by Keller Jordan et al. (2024), and Park et al. (*Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models*, 2025) showed at 1.4B/1T-token scale that Muon suppresses internal outliers while leaving embedding/norm boundary effects unless paired with single-scale norms and decoupled embeddings.
- **Post-Training Equalization, Migration & Rotations:** Data-free cross-layer equalization (CLE) was introduced by Nagel et al. (*Data-Free Quantization Through Weight Equalization and Bias Correction*, ICCV 2019), which uses the positive scaling of ReLU to equalize the per-channel ranges of two consecutive layers for per-tensor quantization. Xiao et al. (*SmoothQuant*, ICML 2023) migrate activation outliers into the weights with calibration-derived per-channel scales for W8A8, and Lin et al. (*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, MLSys 2024) choose per-channel scales from calibration activations to protect salient weight channels. Ashkboos et al. (*QuaRot*, NeurIPS 2024) and Liu et al. (*SpinQuant*, ICLR 2025) generalize to orthogonal/Hadamard rotations.
- **The scaling fold used in Track 2b is not new:** AWQ's reference code (`llm-awq`, `awq/quantize/auto_scale.py`) applies the same exact `up_proj` $\rightarrow$ `down_proj` scaling pair in Llama/Qwen2 MLPs, with scales chosen from calibration activations by a grid search; AutoAWQ documents exporting AWQ-scaled weights to GGUF; and `llama.cpp` itself carried an AWQ path (`awq-py`, PR #4593, merged 2023-12-27) until PR #5768 removed it (merged 2024-02-28). Closest of all, Müller et al. (*SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights*, arXiv:2509.22944) fold calibration-free, Sinkhorn-normalized scales into the same `up_proj`/`down_proj` pair before GGUF quantization and report lower `WikiText-2` perplexity for Qwen3 models at `Q4_0` and `Q3_K_S` (their Appendix A.7). What Track 2b adds is narrow: a closed-form, one-sided L2 choice of the scales, measured with full-logit KL divergence on two corpora and two model families across 2- to 4-bit quants with and without imatrix, next to controls (attention-only, symmetric L2, max-abs, channel sorting). We did not compare against AWQ or SINQ scales on these models. We found no equalization option in `convert_hf_to_gguf.py`, `llama-quantize`, or `ik_llama.cpp` (checked 2026-12-08).

---

## Limitations & Open Follow-Ups

1. **Part A Biases & Flattened Kurtosis:** `Pythia-160M` has non-zero `Q/K/V/O` linear biases omitted from homogeneous matrix charges, lead-lag correlations rest on `9–14` log-spaced intervals, and flattened-tensor kurtosis may be dominated by massive activations at specific token positions (Sun et al., 2024).
2. **Part B Schedule & Scale:** Part B uses one seed (`1337`) at `44.75M` parameters (`6` layers, constant LR, no warmup, grad clip `1.0`, nominal `wd = 0.01` with `lr × wd` shrinkage differing across LRs), without a random-rotation test of axis alignment or an ablation isolating the `L5 / final_ln` kurtosis rise.
3. **Part C GQA Charge Convention & No-Imatrix Baseline:** For `7:1` GQA, [`rebalance_quant_ab.py`](rebalance_quant_ab.py) matches the **average** squared norm of the `7` query heads to their shared KV head; the strict gradient-flow conserved charge uses their **sum** (a constant $\sqrt{7}$ factor also absorbed by row block scales). Track 2a's `Qwen2.5-7B` `Q4_K_M` and `Q2_K` were quantized without `--imatrix` (Track 2b used both).
4. **Part C Quantization Scope:** two dense 7–8B base models (`Qwen2.5-7B`, `Llama-3.1-8B`) plus `Qwen4-35B-A3B` (Track 1), two corpora (`WikiText-2` test + Python code), one imatrix calibration set (`WikiText-2` train, so `WikiText-2` is in-domain while Python code tests OOD transfer), and full-logit KL divergence + real `llama.cpp` throughput (no downstream task evals).
5. **Open Follow-Ups:**
   - **Upstream `llama-quantize`:** report/fix the `i_ffn_down % 3` counter-shift bug when overriding a single `ffn_down` tensor with `--tensor-type` on `Q4_K_M`, and investigate why `IQ3_S` with `1–3` promoted `ffn_down=q4_K` layers beats `IQ3_M` across both families.
   - **Quantized KV cache (`-ctk q4_0`):** under `(j, j + 64)` `rotate_half` pairing (`head_dim = 128`), a `32`-channel `q4_0` KV-cache block shares one runtime scale across one half of each of `32` distinct RoPE planes, where `Qwen2.5-7B`'s `6.52×` per-plane Q/K norm skew could matter when `LLAMA_ATTN_ROT_DISABLE` turns off `llama.cpp` PR #21038's runtime Hadamard KV rotation.
   - **Pre-quantization training-time exit fix (Part D Exp 2 → Quantization loop):** Once Part D Experiment 2 isolates what suppresses the `L5 / final_ln` exit kurtosis spike during pretraining (e.g., Muon + frozen `RMSNorm` + untied symmetric `lm_head` vs. baseline AdamW/Muon), quantize the resulting checkpoints (3-bit / 4-bit) to test whether fixing exit spikiness *during training* eliminates the last-layer `ffn_down` quantization KLD cliff observed in Part C.
   - **Muon vs. AdamW `W2A16` vs. `W4A4` + weight effective-rank check (`head-census` Move #2B):** Test Carbon's "training-time Gaussian noise-floor trap" hypothesis on the saved `185M` Muon vs. AdamW checkpoints — compare weight singular-value entropy / effective rank and `W4A4` (weight + activation quant) vs. `W2A16` (weight-only) KLD to see if Muon's `250×` lower kurtosis crushes AdamW on `W4A4` even if flat-spectrum weights hurt `W2A16`.
   - **Higher-bit per-expert vs. per-layer mixed precision (`head-census` Move #4 follow-up, ~2 min):** Compare per-layer `INT6/INT4` and `INT8/INT4` against per-expert `INT6/INT4` and `INT8/INT4` (and uniform `INT5/INT6`) on `OLMoE-1B-7B` to verify whether avoiding the `INT2` cliff changes the Move #4 verdict or confirms that `91%` between-layer `INT4` variance makes per-layer allocation sufficient.

---

## Step-by-Step Reproduction

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).
*(Platform note: [`pyproject.toml`](pyproject.toml) pins `torch` to the `pytorch-cu128` index for Linux/Windows CUDA 12.8 reproducibility; on macOS, remove `[tool.uv.sources]` before running `uv sync`.)*

```bash
# 1. Install dependencies and run the 53 CPU unit tests (~7s, no GPU needed)
uv sync
CUDA_VISIBLE_DEVICES="" uv run pytest -v

# 2. Regenerate all 10 plots from the committed raw JSON results (100% CPU)
CUDA_VISIBLE_DEVICES="" uv run python plot_results.py
CUDA_VISIBLE_DEVICES="" uv run python plot_part_b.py
CUDA_VISIBLE_DEVICES="" uv run python plot_part_c.py
CUDA_VISIBLE_DEVICES="" uv run python plot_part_c_g2.py

# 3. Re-run Part A from scratch (downloads 15 Pythia-160M checkpoints on CPU)
CUDA_VISIBLE_DEVICES="" uv run python part_a_audit.py

# 4. Re-run Part B controlled training (1x 24 GB CUDA GPU, ~72 min for 9 runs)
uv run python part_b_train.py --prepare-data-only
CUDA_VISIBLE_DEVICES=0 uv run python part_b_train.py --allow-non-4090

# 5. Re-run Part C Track 2a zero-loss gauge rebalance + GGUF conversion & quantization
uv run python rebalance_quant_ab.py \
  --model-dir ./models/Qwen2.5-7B \
  --output-dir ./models/Qwen2.5-7B-rebalanced \
  --report-json results/part_c_qwen25_7b_rebalance_audit.json \
  --verify-fp32

# Convert both HF checkpoints to BF16 GGUF (using llama.cpp convert_hf_to_gguf.py) and quantize:
python convert_hf_to_gguf.py ./models/Qwen2.5-7B --outtype bf16 --outfile ./models/quant-audit/track2/qwen25_7b_orig_bf16.gguf
python convert_hf_to_gguf.py ./models/Qwen2.5-7B-rebalanced --outtype bf16 --outfile ./models/quant-audit/track2/qwen25_7b_rebal_bf16.gguf
for v in orig rebal; do
  llama-quantize ./models/quant-audit/track2/qwen25_7b_${v}_bf16.gguf ./models/quant-audit/track2/qwen25_7b_${v}_q4km.gguf Q4_K_M
  llama-quantize ./models/quant-audit/track2/qwen25_7b_${v}_bf16.gguf ./models/quant-audit/track2/qwen25_7b_${v}_q2k.gguf Q2_K
done

# Export WikiText-2 test text to data/wikitext2_test.txt (for Python code, place any >=100k-char .py concatenation at data/real_python_code.txt; our private code corpus is not redistributed):
uv run python -c "from datasets import load_dataset; from pathlib import Path; ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test'); Path('data').mkdir(exist_ok=True); Path('data/wikitext2_test.txt').write_text('\n'.join(ds['text']))"

# 6. Run Part C llama.cpp Docker KL-divergence evaluation
uv run python part_c_eval.py --track all --models-root ./models --track2-gpus 0 --track1-gpus 0,1

# 7. Part C Track 2b: exact SwiGLU down_proj column equalization (CPU, FP32 check included), one report per model
uv run python rebalance_swiglu_ab.py --model-dir ./models/quant-audit/Qwen2.5-7B \
  --output-dir ./models/quant-audit/Qwen2.5-7B-down_l2_eq --swiglu-mode down_l2_eq \
  --report-json ./models/quant-audit/g2mm_runs/rebalance_qwen25_7b.json
uv run python rebalance_swiglu_ab.py --model-dir ./models/quant-audit/Llama-3.1-8B \
  --output-dir ./models/quant-audit/Llama-3.1-8B-down_l2_eq --swiglu-mode down_l2_eq \
  --report-json ./models/quant-audit/g2mm_runs/rebalance_llama31_8b.json

# 8. Track 2b multi-model pipeline: convert, imatrix, quantize and KLD-evaluate both models (Docker, one 24 GB GPU).
#    Needs llama.cpp's converter checked out at tools/llama_cpp_convert (we used commit 8b8662c3).
ROUTH_GPU=GPU-<uuid> uv run python part_c_g2_multimodel.py --quant-audit-dir ./models/quant-audit --steps all

# 9. Print every derived Track 2b number used in the write-ups (CPU; also redraws the Track 2b figure)
CUDA_VISIBLE_DEVICES="" uv run python plot_part_c_g2.py --print-tables
```

*(The 2026-12-07 Track 2b runs on `Qwen2.5-7B` (`swiglu_l2`, `full_l2`, `swiglu_linf`, and the channel sorts) used `rebalance_swiglu_ab.py` with the other `--swiglu-mode`, `--sort-down-channels`, `--include-attn`, and `--vo-per-channel` settings and the same `llama-perplexity` flags; the script that drove those runs is not in this repository. That script also wrote the imatrix calibration text, `data/imatrix_calib.txt` (`40` chunks of `512` tokens of `WikiText-2` train text, not committed), which step 8 reads.)*

---

## Repository Layout

- [`metrics.py`](metrics.py) — Exact `float64` QK/RoPE/VO Noether charges, discrete gauge angular momentum $S_k$, and activation kurtosis / outlier ratio metrics.
- [`model.py`](model.py) — `ExactSymmetryGPT` (`44.75M` zero-bias balanced-init Transformer with exact $\mathrm{GL}(d_{\text{head}})$ gauge invariance).
- [`part_a_audit.py`](part_a_audit.py) & [`plot_results.py`](plot_results.py) — Part A CPU-only `Pythia-160M` checkpoint audit and lead-lag figures.
- [`part_b_train.py`](part_b_train.py) & [`plot_part_b.py`](plot_part_b.py) — Part B `fp32` sanity checks, 9-run SGD/AdamW/Muon trainer, and 4 figures.
- [`rebalance_quant_ab.py`](rebalance_quant_ab.py), [`part_c_eval.py`](part_c_eval.py), & [`plot_part_c.py`](plot_part_c.py) — Part C GQA zero-loss QK/VO gauge rebalancer, `llama.cpp` KLD runner, and figures.
- [`rebalance_swiglu_ab.py`](rebalance_swiglu_ab.py), [`part_c_g2_multimodel.py`](part_c_g2_multimodel.py), & [`plot_part_c_g2.py`](plot_part_c_g2.py) — Track 2b exact SwiGLU `up_proj`/`down_proj` rescaling (`Qwen2ForCausalLM`, `LlamaForCausalLM`), the two-model convert / imatrix / quantize / KLD pipeline, and the Track 2b figure and tables.
- [`part_c_g3_layer_ablation.py`](part_c_g3_layer_ablation.py), [`part_c_part2_hadamard.py`](part_c_part2_hadamard.py), [`part_c_part2_svd_lora.py`](part_c_part2_svd_lora.py), & [`part_c_part3_pareto.py`](part_c_part3_pareto.py) — Track 2c–2e per-layer ablations, exact global Hadamard `R1` rotation, activation-weighted SVD-LoRA extraction, and the `IQ3_S`/`Q4_K_M` Pareto + GPU/CPU throughput falsification suite.
- [`part_d_exp1_horizontal.py`](part_d_exp1_horizontal.py), [`part_d_exp2_symmetry_cascade.py`](part_d_exp2_symmetry_cascade.py), [`part_d_exp3_kv_cache_quant.py`](part_d_exp3_kv_cache_quant.py), & [`plot_part_d.py`](plot_part_d.py) — Part D causal horizontal AdamW projection, Two-Key $O(d)$ exit-spike cascade, and `Qwen2.5-7B` KV-cache quantization audit.
- [`part_e_osp14b_audit.py`](part_e_osp14b_audit.py) & [`plot_part_e.py`](plot_part_e.py) — Part E real `1.4B` (`100B` & `1T`) `dmis-lab/OSP-1.4B` Adam vs. Muon `llama.cpp` + PyTorch W/A sign-flip audit and figure generator.
- [`tests/`](tests/) — CPU unit tests covering Parts A–D (including SwiGLU rebalancing and horizontal gauge projection).
- [`results/`](results/) — Raw JSON/CSV measurements (`part_c_g3_layer_ablation.json`, `part_c_part2_linalg.json`, `part_c_part3_pareto.json`, `part_d_exp*`, `part_e_osp14b_results.json`, etc.), `llama.cpp` logs, PNG figures, and per-part reports ([`RESULTS.md`](results/RESULTS.md), [`PART_B_RESULTS.md`](results/PART_B_RESULTS.md), [`PART_C_RESULTS.md`](results/PART_C_RESULTS.md), [`PART_E_OSP14B_MUON_QUANT.md`](results/PART_E_OSP14B_MUON_QUANT.md)).
