# Part B Results: Controlled Optimizer Comparison (SGD-Momentum vs. AdamW vs. Muon)

## 1. Setup, Training Protocol & Experimental Disclosures

- **Model (`ExactSymmetryGPT`):** `44.75M` total parameters (`18.89M` non-embedding), `6` layers, `d_model = 512`, `8` heads, `d_head = 64`, `vocab_size = 50257` (GPT-2 tokenizer), `seq_len = 256`, learned positional embeddings (`use_rope = False`), **zero biases** on separate `Q, K, V, O` projections, and matched `init_std = 0.02` across `Q, K, V, O` (giving balanced Wishart baselines `C_qk_norm = 0.0314`, `C_vo_norm = 0.0316` at step 0, eliminating Pythia's `3.8×` VO init asymmetry).
- **Dataset & Validation Probe:** `50M` train + `1M` validation tokens cached from `HuggingFaceFW/fineweb-edu` (`sample-10BT`), identical initial weights (`seed = 1337`), identical sequential batch order (`batch_size = 32`, `seq_len = 256`, `6,000` steps = `49.15M` tokens/run). All reported `"val_loss"`, excess kurtosis, and outlier-ratio metrics are evaluated on a **fixed `64 × 256 = 16,384`-token validation probe batch**.
- **Schedule, Clipping & Weight-Decay Disclosures:**
  - Every run used a **constant learning rate with no warmup** and **global gradient norm clipping at `1.0`**.
  - Nominal weight decay was `wd = 0.0` for `SGD-momentum` and decoupled `wd = 0.01` for `AdamW` and `Muon`. Because decoupled shrinkage per step is `lr × wd`, cumulative multiplicative weight-decay shrinkage $(1 - \eta \lambda)^{6000}$ differs substantially across the grid: `0.982` (`adamw_lr3e-04`), `0.942` (`adamw_lr1e-03`), `0.835` (`adamw_lr3e-03` and `muon_lr3e-03`), `0.549` (`muon_lr1e-02`), and `0.165` (`muon_lr3e-02`).
  - Both best-loss configurations (`adamw_lr3e-04` and `muon_lr3e-03`) sit at the lowest learning rate of their respective 3-point grids, and `adamw_lr3e-04` was still improving at step `6,000` (`5.280 → 5.214 → 5.182` across steps `5,000–6,000`). The `0.46`-nat final loss gap should therefore be read as a controlled symmetry/kurtosis comparison under fixed schedules rather than a tuned optimizer benchmark.
- **Hardware & Precision:** Executed on `1× NVIDIA RTX 4090 (24 GB)`. `SGD-momentum` ran in strict IEEE `fp32` (`allow_tf32 = False`, peak allocated VRAM `9.06 GB`) so `bf16` rounding never contaminates $S_k = 0$ or $O(\eta^2)$; `AdamW` and `Muon` ran in `bf16` autocast with `fp32` master weights. Logged run-end GPU temperatures were `50–51 °C`, and total wall time recorded in `part_b_runs.json` for the 9 training runs was `4,296.25 s` (`71.6 min`).
- **Terminology Note:** We use **"Routhian gauge angular momentum"** for the discrete gauge-orbit skew product $S_k = \mathrm{skew}(Q_k^\top Q_{k+1} + K_k^\top K_{k+1})$ and **"Routh barrier"** for its zero-init invariance under isotropic momentum; both names are our terminology. The geometric $\beta^k$ decay of injected gauge spin is the discrete-time counterpart of the damped Noether charge derived in continuous/modified dynamics by Tanaka & Kunin (2021).
- **Pre-Run Verification:** `14/14` Part A + Part B CPU unit tests in [tests/test_part_b.py](../tests/test_part_b.py) and [tests/test_metrics.py](../tests/test_metrics.py) passed before GPU execution.
- **Artifacts:**
  - Raw logs: [part_b_runs.json](part_b_runs.json), [part_b_runs.csv](part_b_runs.csv)
  - Plots: [part_b_lr_scaling.png](part_b_lr_scaling.png), [part_b_routh_spin.png](part_b_routh_spin.png), [part_b_symmetry_vs_outliers.png](part_b_symmetry_vs_outliers.png), [part_b_per_layer_kurtosis.png](part_b_per_layer_kurtosis.png)

---

## 2. Direct Answers to the Three Core Questions

### Q1. Did the `fp32` SGD $S_k = 0$ and $\beta^k$ damped-spin checks pass?
**Yes — both passed to 6–8 significant figures on the full 44.75M model:**
1. **Zero-Momentum Exactness (50 steps `fp32`, heavy-ball SGD $\beta = 0.9$, coupled L2 `wd = 1e-2`):**
   - `global_max ||S_k||_F = 1.525e-08` (vs. `< 1e-5` threshold — **655× below tolerance**).
   - `global_max ||S_k^VO||_F = 1.533e-08`.
   - Across all `6,000` steps of all three full SGD-momentum runs (`lr ∈ {1e-3, 3e-3, 1e-2}`), mean $\|S_k\|_F$ stayed locked at **`1.44e-08 – 1.45e-08`** (`cum_S_qk = 0.0001` after 6,000 steps; [part_b_routh_spin.png](part_b_routh_spin.png)).
2. **Damped Gauge-Spin Geometric Decay (50 steps `fp32`, injected $O(d_{\text{head}})$ gauge velocity at step 0, coupled L2 `wd = 1e-2`):**
   - Initial injected spin `S_0 = 2.248e-03`.
   - Empirical decay across Transformer minibatches matched $\beta^k = 0.9^k$ with **fitted $\beta = 0.89999998$** (`max |ratio(k) - 0.9^k| = 1.200e-07` across steps `0..34`; Panel C of [part_b_routh_spin.png](part_b_routh_spin.png)).

---

### Q2. How did single-step Noether charge drift scale across SGD, AdamW, and Muon?
**Magnitude separates by `2.0 × 10^5` to `6.8 × 10^8×` at matched learning rate; power-law slopes separate cleanly at step 1 (`2.00` vs. `1.00–1.22`) but overlap over multi-step trajectories** ([part_b_lr_scaling.png](part_b_lr_scaling.png)):

| Optimizer | `fp64` Step-1 Slope (`wd=0`) | `fp64` 10-Step Slope (`wd=0`) | First-50-Step Slope (main runs) | 6k-Step Mean Slope (main runs) | Drift at `lr = 3e-3` (step 1 `fp64` / 6k mean) |
|---|---:|---:|---:|---:|---:|
| **SGD-momentum** | **`2.000`** | `1.560` | `0.159` | `1.218` (`2.117` top-2 LRs) | `2.88e-10` / `3.80e-08` |
| **AdamW** | **`1.217`** (`1.07` low-2 LRs) | `1.678` | `1.624` | `2.121` | `1.94e-01` / `5.13e-01` |
| **Muon** | **`1.001`** | **`1.045`** | `1.243` | `1.727` | `4.55e-03` / `7.63e-03` |

*Key findings & caveats:*
1. **Primary result — `5–8` orders-of-magnitude drift separation:** At identical `lr = 3e-3`, AdamW's single-step QK charge drift is **`6.8 × 10^8×` larger** than SGD-momentum at step 1 (`1.94e-01` vs. `2.88e-10`) and **`1.3 × 10^7×` larger** over 6,000 steps; Muon's is **`1.6 × 10^7×` larger** at step 1 (`4.55e-03`) and **`2.0 × 10^5×` larger** over 6,000 steps.
2. **Step-1 vs. multi-step slope nuance:** In exact `fp64` (`wd = 0`) from identical initial weights, step-1 drift confirms $O(\eta^2)$ for SGD (`2.000`) and $O(\eta)$ for Muon (`1.001`), with AdamW at `1.07` across `3e-4 → 1e-3` and `1.217` across all three LRs (as large step-1 AdamW updates add an $\eta^2$ quadratic contribution). Beyond step 1, however, the 10-step `fp64` slopes for SGD (`1.560`) and AdamW (`1.678`) already overlap, and over 6,000 steps `fp32` ULP rounding (`~3e-08`) flattens low-LR SGD (`1.218` overall; `2.117` between `3e-3` and `1e-2`) while faster weight-norm growth steepens AdamW (`2.121`) and Muon (`1.727`).

---

### Q3. At matched validation loss, how did outliers compare, and did cumulative $\sum \|S_j\|_F$ predict kurtosis?

#### A. Matched-Loss Outlier Comparison ([part_b_symmetry_vs_outliers.png](part_b_symmetry_vs_outliers.png))
Across both overlapping validation-loss thresholds on the `16,384`-token probe, AdamW produced substantially higher residual excess kurtosis and outlier ratios than both SGD-momentum and low/mid-LR Muon:

**At matched `val_loss = 6.30` (where all 3 optimizers overlap):**
| Run | Step | Norm $C_{\text{QK}}$ | Norm $C_{\text{VO}}$ | Cumulative $\sum \|S_j\|_F$ | Excess Kurtosis (mean / max) | Outlier Ratio (mean / max) |
|---|---:|---:|---:|---:|---:|---:|
| **`muon_lr3e-03`** | `375` | **`0.0266`** | **`0.0262`** | `0.813` | **`-0.02 / 0.12`** | **`7.9 / 8.8`** |
| **`sgd_lr1e-02`** | `5,789` | `0.0313` | `0.0317` | **`0.0001`** | **`0.81 / 2.21`** | **`12.6 / 15.5`** |
| `adamw_lr3e-04` (best AdamW) | `961` | `0.0331` | `0.0295` | `1.378` | `2.55 / 2.88` *(3.2× SGD)* | `17.5 / 18.3` |
| `adamw_lr1e-03` (no warmup) | `1,223` | `0.0687` | `0.0700` | `13.445` | `44.93 / 55.15` *(56× SGD)* | `55.7 / 63.0` |

**At matched `val_loss = 5.20` (AdamW vs. Muon):**
| Run | Step | Norm $C_{\text{QK}}$ | Norm $C_{\text{VO}}$ | Cumulative $\sum \|S_j\|_F$ | Excess Kurtosis (mean / max) | Outlier Ratio (mean / max) |
|---|---:|---:|---:|---:|---:|---:|
| **`muon_lr3e-03`** | `2,086` | **`0.0236`** | **`0.0235`** | `6.019` | **`0.83 / 3.75`** | **`12.5 / 23.8`** |
| `muon_lr1e-02` | `1,539` | `0.0223` | `0.0221` | `26.630` | `3.23 / 13.77` | `17.2 / 35.2` |
| `adamw_lr3e-04` (best AdamW) | `5,753` | `0.0650` | `0.0325` | `10.083` | `11.50 / 19.38` *(13.8× Muon 3e-3)* | `36.8 / 59.6` *(3.0× Muon 3e-3)* |
| `muon_lr3e-02` (high LR) | `2,724` | `0.0199` | `0.0198` | `453.274` | `15.17 / 57.98` | `35.8 / 59.1` |

- **Normalized Imbalance Split:** AdamW is the only optimizer whose normalized QK imbalance finishes `2–4×` above initialization (`0.0314 → 0.0656` at `3e-4`, `→ 0.1296` at `1e-3`, peaking at `0.1436` at `3e-3`). In Muon, final normalized QK imbalance drops below random init (`0.0314 → 0.0210–0.0234`; `muon_lr3e-02` briefly rises to `0.0466` around step `100` before decaying), and final normalized VO imbalance drops from `0.0316 → 0.0210–0.0279`.
- **Warmup caveat on `adamw_lr1e-03`:** Because no LR warmup was used, `adamw_lr1e-03`'s mean excess kurtosis passes `10.2` by step `150` and reaches `44.9` by step `1,000`—precisely the early high-LR transient warmup is designed to avoid. Even so, conservative `adamw_lr3e-04` still reaches `11.50 / 19.38` kurtosis at `val_loss = 5.20` (`4.87–19.38` across all 6 blocks, vs. `0.10–0.69` across `L0–L4` and `3.75` in `L5` for `muon_lr3e-03`).

#### B. Cumulative Gauge Spin $\sum \|S_j\|_F$ Did Not Predict Kurtosis in These Runs
1. **Cross-optimizer counterexamples:** At matched `val_loss = 5.20`, `muon_lr1e-02` accumulates **`2.6×` more** cumulative spin (`26.63` vs. `10.08`) than `adamw_lr3e-04`, yet has **`3.6×` lower** mean excess kurtosis (`3.23` vs. `11.50`). By step `6,000`, `muon_lr3e-03` accumulates **`2.1×` more** spin (`22.42` vs. `10.55`) than `adamw_lr3e-04`, yet ends with **`3.8×` lower** mean excess kurtosis (`3.43` vs. `13.02`). (Conversely, at `val_loss = 5.20`, `muon_lr3e-03` has `0.60×` the spin of `adamw_lr3e-04` and `13.8×` lower mean kurtosis.)
2. **Temporal lag test:** Because per-step $\|S_k\|_F$ is nearly steady, $\sum \|S_j\|_F$ grows approximately linearly (reaching 50% of final value at logging steps `3,200–3,850` across the 6 AdamW/Muon runs, including `3,850` for `adamw_lr3e-03`). Step-to-step 50-step increment correlations between $\Delta \sum \|S_j\|_F$ and $\Delta\text{kurtosis}$ (at lags `0` and `+1`) span **`r ∈ [-0.32, +0.04]`** across the 6 AdamW/Muon runs (`+0.03 / -0.08` for `adamw_lr3e-04`, `+0.04 / +0.01` for `muon_lr3e-03`, and negative `-0.22` to `-0.32` for high-LR runs where kurtosis spikes early and then plateaus or recedes).
3. **Relation to prior outlier literature:** Lower kurtosis under orthogonalized matrix updates (`Muon`) relative to diagonal preconditioning (`AdamW`) is consistent with Elhage et al. (2023), He et al. (2024), and Park et al. (2025), who link diagonal adaptive preconditioning and Pre-Norm signal propagation to outlier features. We did not run a random-basis rotation control here, so we measure distribution heavy-tailedness (kurtosis and max/median ratio) rather than proving coordinate-axis alignment directly.

#### C. Per-Layer Depth Profile at Step 6,000 ([part_b_per_layer_kurtosis.png](part_b_per_layer_kurtosis.png))

| Run | Final Val Loss | `embed` | `L0` | `L1` | `L2` | `L3` | `L4` | `L5` | `final_ln` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sgd_lr1e-02` | `6.290` | `0.48` | **`0.18`** | **`0.26`** | **`0.36`** | **`0.66`** | `1.28` | `2.31` | `12.97` |
| `adamw_lr3e-04` (best AdamW) | `5.182` | `7.37` | `10.68` | `10.81` | `7.83` | `4.94` | `20.42` | `23.47` | `15.15` |
| `adamw_lr1e-03` (no warmup) | `5.295` | `31.77` | `50.35` | `47.52` | `45.96` | `38.96` | `37.65` | `36.55` | `50.33` |
| `adamw_lr3e-03` (high LR) | `6.894` | `7.68` | `7.23` | `12.08` | `13.08` | `14.30` | `17.86` | `31.19` | `159.38` |
| **`muon_lr3e-03`** | **`4.723`** | `3.65` | **`0.21`** | **`0.13`** | **`0.38`** | **`0.40`** | **`1.39`** | `18.07` | `13.61` |
| `muon_lr1e-02` | `4.752` | `3.46` | **`0.18`** | **`0.21`** | **`0.50`** | **`1.02`** | `10.18` | `67.71` | `77.37` |
| `muon_lr3e-02` (high LR) | `4.895` | `2.66` | `11.50` | `8.14` | `5.52` | `4.47` | `13.73` | `92.61` | `128.87` |

- **Internal blocks (`L0–L3`):** Best AdamW (`3e-4`) develops heavy tails across every block (`4.94–23.47` across `L0–L5`; `36.5–50.4` in no-warmup `adamw_lr1e-03`), whereas `muon_lr3e-03` (`0.13–0.40` in `L0–L3`, `1.39` in `L4`) and `muon_lr1e-02` (`0.18–1.02` in `L0–L3`) remain close to `sgd_lr1e-02` (`0.18–0.66` in `L0–L3`). (This separation holds under exact loss matching at `val_loss = 5.20` as well: `4.87–19.38` across `L0–L5` in `adamw_lr3e-04` vs. `0.10–0.69` in `L0–L4` and `3.75` in `L5` for `muon_lr3e-03`.)
- **Why kurtosis still rises at `L5 / final_ln` (untested hypothesis):** In `muon_lr3e-03` and `muon_lr1e-02`, elevated kurtosis appears primarily at `L5` (`18.07`, `67.71`) and `final_ln` (`13.61`, `77.37`). One candidate contributor is the output projection / LayerNorm coupling with the tied `wte`/`lm_head` weights trained by auxiliary AdamW (cf. Park et al., 2025). However, **our data does not isolate auxiliary AdamW as the sole cause**: auxiliary AdamW also trains `embed` and every block's 1D LayerNorm gains, pure `sgd_lr1e-02` (with no AdamW anywhere) also rises to `12.97` at `final_ln` beside `muon_lr3e-03`'s `13.61` and `adamw_lr3e-04`'s `15.15`, and `adamw_lr3e-03` spikes to `159.38` at `final_ln`. Separating final-layer logit-projection geometry from auxiliary-AdamW effects requires a dedicated ablation.

---

## 3. Full Summary Table (All 9 Runs, 6,000 Steps Each)

| Run | Precision | Final Val Loss (Best) | Mean $\|\Delta C_k\|_F$ | Mean $\|S_k\|_F$ | Final $\sum \|S_j\|_F$ | Final $C_{\text{QK}}$ (norm) | Final $C_{\text{VO}}$ (norm) | Final Excess Kurtosis (mean / max) | Final Outlier Ratio (mean / max) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sgd_lr1e-03` | `fp32` | `7.363` (`7.363`) | `3.04e-08` | `1.44e-08` | `0.0001` | `0.0314` | `0.0317` | `0.22 / 0.53` | `7.9 / 9.6` |
| `sgd_lr3e-03` | `fp32` | `6.870` (`6.866`) | `3.80e-08` | `1.45e-08` | `0.0001` | `0.0314` | `0.0318` | `0.55 / 1.23` | `9.3 / 10.1` |
| `sgd_lr1e-02` | `fp32` | `6.290` (`6.290`) | `4.87e-07` | `1.45e-08` | `0.0001` | `0.0313` | `0.0317` | `0.84 / 2.31` | `12.5 / 15.3` |
| `adamw_lr3e-04` | `bf16` | `5.182` (`5.182`) | `3.84e-03` | `1.76e-03` | `10.5536` | `0.0656` | `0.0327` | `13.02 / 23.47` | `41.7 / 71.3` |
| `adamw_lr1e-03` | `bf16` | `5.295` (`5.283`) | `3.45e-02` | `1.39e-02` | `83.4503` | `0.1296` | `0.0698` | `42.83 / 50.35` | `58.8 / 67.5` |
| `adamw_lr3e-03` | `bf16` | `6.894` (`6.730`) | `5.13e-01` | `2.10e-01` | `1259.9905` | `0.0982` | `0.0761` | `15.95 / 31.19` *(peak 76.7 / 99.7)* | `27.2 / 45.6` |
| **`muon_lr3e-03`** | `bf16` | **`4.723` (`4.718`)** | `7.63e-03` | `3.74e-03` | `22.4219` | `0.0234` | `0.0279` | `3.43 / 18.07` | `16.4 / 37.7` |
| `muon_lr1e-02` | `bf16` | `4.752` (`4.734`) | `5.71e-02` | `2.80e-02` | `168.2188` | `0.0227` | `0.0228` | `13.30 / 67.71` | `24.3 / 65.7` |
| `muon_lr3e-02` | `bf16` | `4.895` (`4.880`) | `4.08e-01` | `2.00e-01` | `1197.6717` | `0.0210` | `0.0210` | `22.66 / 92.61` | `47.5 / 65.0` |
