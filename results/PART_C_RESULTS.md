# Part C Results: Quantization KL-Divergence Ladder & Exact Weight-Rebalancing Audit

## 1. Setup & Methodology

- **Inference & Quantization Engine:** `llama.cpp` (`ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1`; `llama-imatrix` and `llama-quantize` from `full-cuda-v1.1.1`), evaluated via `llama-perplexity` with `--kl-divergence-base` / `--kl-divergence` (`--chunks 64 -c 512`). Tracks 1 and 2a quantized without an importance matrix; Tracks 2b–2d quantized both without and with `--imatrix`; Track 2e (`IQ3_S` / `Q4_K_M` Pareto & throughput) used `--imatrix`.
- **Importance matrices (Tracks 2b–2e):** one per model variant (`orig` and each transformed model get their own; Track 2c grafted imatrix runs analytically scale only the grafted layers' `ffn_down` energies in `orig.imatrix.gguf`), from `40` chunks of `512` tokens of the `WikiText-2` *train* split (`data/imatrix_calib.txt`, no overlap with either evaluation corpus). The `WikiText-2` evaluation is therefore in-domain for the imatrix and the Python-code evaluation is not.
- **Scored Sample Size (`16,320` tokens per corpus):** Although `llama-perplexity` ingests `64 × 512 = 32,768` context tokens, it scores next-token NLL, KL divergence, and top-1 agreement only over the **second half of each `512`-token chunk (`255` scored predictions/chunk)**, yielding **`64 × 255 = 16,320` scored tokens** per corpus.
- **Evaluation Corpora:**
  1. **English Prose (`WikiText-2`):** `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split).
  2. **Python Code:** Production Python source corpus (`51` modules spanning async web services, numerical scientific Python, and CLI utilities; not bundled in the repository because it is drawn from private local codebases).
- **Hardware Execution:**
  - **Track 1 (`Qwen/Qwen4-35B-A3B`):** Evaluated across `1× RTX 4090 (24 GB) + 1× RTX 3090 (24 GB)` (`-ngl 99 -fa on` for `UD-Q6_K_XL`, `UD-Q4_K_XL`, and `UD-Q2_K_XL`; `-ngl 42 -ts 13,29` with blocks `24–40` FFN expert tensors offloaded to DDR5 system RAM for the `112.81 GB` `BF16` base pass).
  - **Track 2a (`Qwen/Qwen2.5-7B`):** Evaluated on `1× RTX 4090 (24 GB)` (`-ngl 99 -fa on`, `6.1–9.2 s` per pass).
  - **Tracks 2b–2e (`Qwen/Qwen2.5-7B`, `Llama-3.1-8B`):** Evaluated on `1× RTX 3090 (24 GB)` (`-ngl 99 -fa on -t 16` for quantized models and GPU throughput; `BF16` models with partial offload, `-ngl 10` on 2026-12-07 and `-ngl 8` in the multi-model and Track 2d runs; CPU throughput with `-ngl 0 -t 16`). The `orig` and `attn_only` rows without imatrix in the 2026-12-07 Track 2b tables are the Track 2a runs, measured on the `RTX 4090`.
- **Raw Artifacts:**
  - Structured metrics: [part_c_results.json](part_c_results.json), [part_c_qwen25_7b_rebalance_audit.json](part_c_qwen25_7b_rebalance_audit.json); Track 2b: [part_c_swiglu_ab.json](part_c_swiglu_ab.json), [part_c_g2_imatrix_perm.json](part_c_g2_imatrix_perm.json), [part_c_g2_multimodel.json](part_c_g2_multimodel.json); Track 2c: [part_c_g3_layer_ablation.json](part_c_g3_layer_ablation.json); Track 2d & 2e: [part_c_part2_linalg.json](part_c_part2_linalg.json), [part_c_part3_pareto.json](part_c_part3_pareto.json)
  - Raw `llama.cpp` logs: [part_c_logs/](part_c_logs/) (`406` committed files: Track 1 `8`, Track 2a `12`, Track 2b's 2026-12-07 runs `54` (`track2_g2_*`), multi-model run `84` evaluation/imatrix logs (`g2mm_*`) plus `36` quantization logs in [g2mm_build/](part_c_logs/g2mm_build/) used by `plot_part_c_g2.py`, Track 2c `52` eval logs (`g3_*`), Track 2d/2e `80` eval/imatrix logs (`p2_exp_*`), and Track 2e Part 3 `64` eval logs (`p3_p1_*`, `p3_p2_*`) + `16` throughput benchmark logs (`p3_bench_*`); verbose GGUF conversion/quantization build logs outside `g2mm_build/*_quantize.log` are excluded via `.gitignore`)
  - Figures: [part_c_qwen4_quant_ladder.png](part_c_qwen4_quant_ladder.png), [part_c_rebalance_ab.png](part_c_rebalance_ab.png), [part_c_swiglu_imatrix.png](part_c_swiglu_imatrix.png)

---

## 2. Track 1: `Qwen4-35B-A3B` Full-Logit Quantization Ladder (`BF16` vs. `UD-Q6_K_XL` / `UD-Q4_K_XL` / `UD-Q2_K_XL`)

### A. Python Code (`64 × 255 = 16,320` scored tokens)

| Variant | GGUF Disk Size (`GB`) | PPL ($\pm$ SE) | Paired $\Delta$PPL vs. Base | Mean KLD ($\pm$ SE, nats) | Median KLD | p99 KLD | Max KLD | Same Top-1 ($\pm$ SE) | RMS $\Delta p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BF16` (Base)** | `112.81` | `2.8011 ± 0.0461` | `0.0000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000%` | `0.000%` |
| **`UD-Q6_K_XL`** | `52.21` | `2.8004 ± 0.0460` | `+0.0008` | `0.015263 ± 0.000373` | `0.001002` | `0.159231` | `2.687136` | `95.729 ± 0.158%` | `3.380%` |
| **`UD-Q4_K_XL`** | `36.24` | `2.8021 ± 0.0461` | `+0.0024` | `0.020763 ± 0.000434` | `0.001421` | `0.231997` | `1.984876` | `94.908 ± 0.172%` | `3.941%` |
| **`UD-Q2_K_XL`** | `27.68` | `2.7658 ± 0.0445` | `-0.0339` | `0.043313 ± 0.000969` | `0.003737` | `0.443854` | `7.900399` | `93.039 ± 0.199%` | `5.865%` |

### B. English Prose — `WikiText-2` Test (`64 × 255 = 16,320` scored tokens)

| Variant | GGUF Disk Size (`GB`) | PPL ($\pm$ SE) | Paired $\Delta$PPL vs. Base | Mean KLD ($\pm$ SE, nats) | Median KLD | p99 KLD | Max KLD | Same Top-1 ($\pm$ SE) | RMS $\Delta p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BF16` (Base)** | `112.81` | `7.4062 ± 0.1576` | `0.0000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000%` | `0.000%` |
| **`UD-Q6_K_XL`** | `52.21` | `7.3511 ± 0.1557` | `-0.0437` | `0.032115 ± 0.000744` | `0.010459` | `0.372514` | `3.202896` | `93.058 ± 0.199%` | `4.873%` |
| **`UD-Q4_K_XL`** | `36.24` | `7.3958 ± 0.1568` | `+0.0010` | `0.048411 ± 0.001116` | `0.016319` | `0.539962` | `4.928908` | `91.330 ± 0.220%` | `5.851%` |
| **`UD-Q2_K_XL`** | `27.68` | `6.9497 ± 0.1395` | `-0.4451` | `0.122339 ± 0.002224` | `0.045695` | `1.374576` | `6.337176` | `86.036 ± 0.271%` | `9.440%` |

*(Note on `llama.cpp` base PPL reporting: in `--kl-divergence-base` mode `llama.cpp` prints the final chunk-accumulated estimate [`7.4062` Wiki, `2.8011` Code], whereas `--kl-divergence` eval mode computes `Mean PPL(base)` over the saved `.kld` logit stream [`7.3948 ± 0.1568` Wiki, `2.7996 ± 0.0460` Code]. Thus on WikiText-2, `UD-Q2_K_XL`'s `6.9497` differs by `-0.4565` [`-0.46`] from the base-run printout `7.4062`, and has a paired difference of `-0.4451 ± 0.0400` against `Mean PPL(base) = 7.3948`.)*

### Track 1 Observations ([part_c_qwen4_quant_ladder.png](part_c_qwen4_quant_ladder.png))
1. **Why raw perplexity masks divergence from `BF16` on `UD-Q2_K_XL`:** Note first that `UD-Q2_K_XL` (`27.68 GB`, `24.5%` of the `112.81 GB` `BF16` GGUF, or `~3.93` effective bits/weight across all stored tensors) is a mixed-precision dynamic quant rather than uniform 2-bit. On `WikiText-2`, `UD-Q2_K_XL` reports a *lower* perplexity (`6.9497`) than `BF16` (`7.4062`; paired $\Delta\text{PPL} = -0.4451 \pm 0.0400$). The raw log statistics ([track1_wiki_UD-Q2_K_XL.log](part_c_logs/track1_wiki_UD-Q2_K_XL.log)) confirm probability flattening: average probability on the true target token actually *drops* (**`Mean Δp = -0.729 ± 0.074%`**) and greedy Top-1 agreement falls to **`86.036 ± 0.271%`**, while **`Mean ln(PPL(Q)/PPL(base))` falls by `-0.0621 ± 0.0052`** because slightly flatter logit tails soften high-loss rare-token penalties. Full-vocabulary KL divergence (`Mean KLD = 0.1223` nats, `p99 = 1.3746` nats) measures true divergence from `BF16` without being fooled by entropy shifts.
2. **`UD-Q6_K_XL` vs. `UD-Q4_K_XL` across both corpora:** Moving from `UD-Q6_K_XL` (`52.21 GB` disk) to `UD-Q4_K_XL` (`36.24 GB` disk, saving `15.97 GB` on disk) adds **`+0.0055` nats Mean KLD** (`0.0153 → 0.0208`) and **`-0.82` percentage points Top-1 agreement** (`95.73% → 94.91%`) on Python code, and **`+0.0163` nats** (`0.0321 → 0.0484`) and **`-1.73` percentage points** (`93.06% → 91.33%`) on `WikiText-2` (with no independent `BF16` run-to-run noise baseline, and `UD-Q6_K_XL` itself matching `BF16` top-1 tokens `93.06–95.73%` of the time).
3. **Steeper divergence from `UD-Q4_K_XL` to `UD-Q2_K_XL`:** Dropping to `UD-Q2_K_XL` (`27.68 GB` disk) more than doubles Mean KLD (`2.09×` on Python code, `2.53×` on `WikiText-2`), nearly triples Median KLD (`0.00142 → 0.00374` on Code, `0.01632 → 0.04570` on Wiki), and increases single-token `Max KLD` on Python code from `1.985 → 7.900` nats.

---

## 3. Track 2a: Zero-Loss QK/VO Gauge Rebalancing A/B (`Qwen/Qwen2.5-7B`)

**Up-front format expectation:** Because GGUF k-quants assign independent scale factors to small `16`- or `32`-element row sub-blocks (`256`-element super-blocks), scalar row/head rescaling should theoretically be absorbed almost completely by block scale factors—up to super-block scale quantization (`4`-bit or `6`-bit sub-block scales) and `o_proj` column boundaries. Track 2a tests empirically whether eliminating `Qwen2.5-7B`'s trained QK/VO norm skew yields any measurable gain on real `Q4_K_M` or `Q2_K` GGUFs.

### A. Pre-Quantization Symmetry Audit & Forward-Equivalence Checks
`Qwen/Qwen2.5-7B` (`7.62B` parameters, `28` layers, `d_model = 3584`, `d_ff = 18944`, GQA with `28` query heads and `4` KV heads, `head_dim = 128` = `64` 2D RoPE planes, non-zero `Q/K/V` biases) exhibits trained attention weight imbalance ([part_c_qwen25_7b_rebalance_audit.json](part_c_qwen25_7b_rebalance_audit.json)):

- **Before rebalancing:**
  - Mean per-RoPE-plane QK normalized imbalance: **`0.1817`** (`|log ρ| = 0.1887`; worst layer `L1 = 0.3189`, single-plane $\|Q_{(p)}\|/\|K_{(p)}\|$ ratio reaching `6.52×` in `L1` and `2.54×` in `L21`).
  - Mean per-KV-group VO normalized imbalance: **`0.1293`** (`|log ρ| = 0.1324`; rising to `0.3403` in `L26` and `0.3584` in `L27`).
- **Exact GQA + bias-aware gauge transformation ([rebalance_quant_ab.py](../rebalance_quant_ab.py)):**
  - For each KV group $g$ and 2D RoPE plane $p = (j, j + 64)$, rescaled $Q_{h,(p)} \leftarrow s_p Q_{h,(p)}$ ($b_{Q,h,(p)} \leftarrow s_p b_{Q,h,(p)}$) across all $7$ query heads $h \in G(g)$ and $K_{g,(p)} \leftarrow s_p^{-1} K_{g,(p)}$ ($b_{K,g,(p)} \leftarrow s_p^{-1} b_{K,g,(p)}$), matching the group-mean query norm to the key norm ($s_p \in [0.3916, 1.5013]$, median `1.0104`).
  - For each KV group $g$, rescaled $V_g \leftarrow s_v V_g$ ($b_{V,g} \leftarrow s_v b_{V,g}$) and $O_h \leftarrow s_v^{-1} O_h$ for all $h \in G(g)$ ($s_v \in [0.7353, 1.2489]$, median `0.9802`).
- **After rebalancing:**
  - Mean per-RoPE-plane QK normalized imbalance: **`1.77e-09`** (max layer `2.45e-09`); mean per-KV-group VO normalized imbalance: **`2.18e-09`**.
  - **PyTorch `fp32` sanity probe (`41` tokens):** `max |Δlogit| = 6.44e-05`, `mean |Δlogit| = 6.68e-06`, **`mean KL = 8.85e-12` nats** (`max KL = 7.00e-11`), `Top-1 = 100.0%` (`41/41` tokens).
  - **Exported `BF16` GGUF equivalence (`rebal_bf16` vs. `orig_bf16` in `llama.cpp` over `16,320` scored tokens per corpus):** `Mean KLD = 0.000042 ± 0.000001` nats (`Median = 0.000011`, `Top-1 = 99.632 ± 0.047%`) on Python code and `Mean KLD = 0.000104 ± 0.000002` nats (`Median = 0.000048`, `Top-1 = 99.442 ± 0.058%`) on `WikiText-2`—reflecting 7-bit `BF16` weight-storage mantissa rounding.

### B. Controlled GGUF Quantization A/B (`BF16`, `Q4_K_M`, `Q2_K` over `16,320` scored tokens)

Both `orig_bf16.gguf` and `rebal_bf16.gguf` (`15.24 GB`) were quantized with identical `llama-quantize` commands to `Q4_K_M` (`4.68 GB`) and `Q2_K` (`3.02 GB`) and evaluated against the **original `BF16` reference logits**:

| Corpus | Precision | Variant | Disk (`GB`) | PPL ($\pm$ SE) | Mean KLD ($\pm$ SE, nats) | Median KLD | p99 KLD | Max KLD | Same Top-1 ($\pm$ SE) | RMS $\Delta p$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python Code** | `BF16` | `orig` | `15.24` | `4.2563 ± 0.0812` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000%` | `0.000%` |
| **Python Code** | `BF16` | `rebal` | `15.24` | `4.2568 ± 0.0813` | `0.000042 ± 0.000001` | `0.000011` | `0.000359` | `0.003306` | `99.632 ± 0.047%` | `0.193%` |
| **Python Code** | `Q4_K_M` | `orig` | `4.68` | `4.3018 ± 0.0825` | `0.011511 ± 0.000159` | `0.003693` | `0.089536` | `0.572627` | `94.553 ± 0.178%` | `3.020%` |
| **Python Code** | `Q4_K_M` | `rebal` | `4.68` | `4.3046 ± 0.0826` | `0.011545 ± 0.000163` | `0.003698` | `0.088373` | `0.544973` | `94.589 ± 0.177%` | `3.006%` |
| **Python Code** | `Q2_K` | `orig` | `3.02` | `5.3156 ± 0.1056` | `0.229707 ± 0.003310` | `0.090948` | `2.024062` | `7.320659` | `80.576 ± 0.310%` | `16.013%` |
| **Python Code** | `Q2_K` | `rebal` | `3.02` | `5.3101 ± 0.1056` | `0.227303 ± 0.003255` | `0.089988` | `1.971956` | `6.752533` | `80.741 ± 0.309%` | `15.942%` |
| **WikiText-2** | `BF16` | `orig` | `15.24` | `6.6263 ± 0.1259` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000%` | `0.000%` |
| **WikiText-2** | `BF16` | `rebal` | `15.24` | `6.6265 ± 0.1259` | `0.000104 ± 0.000002` | `0.000048` | `0.000997` | `0.013203` | `99.442 ± 0.058%` | `0.307%` |
| **WikiText-2** | `Q4_K_M` | `orig` | `4.68` | `6.7836 ± 0.1303` | `0.032641 ± 0.000535` | `0.014884` | `0.312804` | `2.500469` | `91.446 ± 0.219%` | `5.170%` |
| **WikiText-2** | `Q4_K_M` | `rebal` | `4.68` | `6.7875 ± 0.1303` | `0.032787 ± 0.000520` | `0.015173` | `0.315459` | `2.258313` | `91.562 ± 0.218%` | `5.161%` |
| **WikiText-2** | `Q2_K` | `orig` | `3.02` | `9.5344 ± 0.1864` | `0.429940 ± 0.004413` | `0.264343` | `2.755496` | `8.880634` | `70.717 ± 0.356%` | `20.217%` |
| **WikiText-2** | `Q2_K` | `rebal` | `3.02` | `9.5366 ± 0.1865` | `0.432263 ± 0.004463` | `0.263185` | `2.778741` | `9.242883` | `70.668 ± 0.356%` | `20.270%` |

### C. Null Verdict & Mechanistic Explanation ([part_c_rebalance_ab.png](part_c_rebalance_ab.png))

**Verdict: Null result — no detectable effect on GGUF k-quants.** Eliminating attention QK/VO group-mean weight imbalance (`0.1817 → 1.77e-09` QK, `0.1293 → 2.18e-09` VO) left `Q4_K_M` and `Q2_K` perplexity, Mean KLD, Median KLD, p99 KLD, and Top-1 agreement unchanged:
- **Mean KLD differences (`rebal − orig`):** `+0.000034` nats (`+0.30%`, `Code Q4_K_M`), `+0.000146` nats (`+0.45%`, `Wiki Q4_K_M`), `-0.002404` nats (`-1.05%`, `Code Q2_K`), and `+0.002323` nats (`+0.54%`, `Wiki Q2_K`). Note that `llama.cpp` reports per-run standard errors against `orig_bf16` (not paired SEs between `orig` and `rebal`); the four Mean KLD differences sit at `0.2–0.7` of one per-run standard error, with 3 of 4 slightly higher KLD.
- **Top-1 agreement differences:** `+0.036 pp`, `+0.116 pp`, `+0.165 pp`, `-0.049 pp` (vs. per-run SEs of `±0.18%` to `±0.36%`).
- **Single-token `Max KLD`:** Lower by `4.8%–9.7%` on 3 of 4 runs (`0.5726 → 0.5450` on `Code Q4_K_M`, `2.5005 → 2.2583` on `Wiki Q4_K_M`, `7.3207 → 6.7525` on `Code Q2_K`) and higher by `+4.1%` on `Wiki Q2_K` (`8.8806 → 9.2429`)—consistent with single-token tail noise.

**Three structural reasons explain why post-hoc attention QK/VO gauge rebalancing had no measurable effect on GGUF weight quantization:**

1. **`llama.cpp` per-row sub-block scaling absorbs scalar row/head rescaling:**
   GGUF k-quants store weights in `256`-element super-blocks subdivided into **`16`- or `32`-element sub-blocks** along each row (`Q2_K` uses `16 × 16`-element sub-blocks with quantized `4`-bit scales/mins inside an FP16 super-block scale; `Q4_K` uses `8 × 32`-element sub-blocks with `6`-bit scales/mins, and `Q4_K_M` mixes `Q4_K` and `Q6_K` tensors; `d_in = 3584 = 14 × 256`). Multiplying whole output rows in `q_proj`, `k_proj`, or `v_proj` by $s_p$ or $s_v$ simply rescales each row's super-block FP16 multiplier proportionally. Even on `o_proj` (where $s_v^{-1}$ scales contiguous `head_dim = 128`-column slices along each row), `128` aligns cleanly onto eight `16`-element (`Q2_K`) or four `32`-element (`Q4_K`) sub-blocks (half a `256`-element super-block), so quantized sub-block scales absorb almost the entire rescaling.
2. **Attention projections represent a small minority of `7:1` GQA Transformer weights:**
   In `Qwen2.5-7B` (`28Q / 4KV` GQA with `intermediate_size = 18,944`), `q_proj + k_proj + v_proj + o_proj` account for only **`10.79%` of total parameters (`12.60%` of non-embedding block weights)**, whereas the SwiGLU MLP (`gate_proj + up_proj + down_proj`) accounts for **`74.89%` of total parameters (`87.40%` of non-embedding block weights)** (`~15–20%` attention in milder-GQA 7B/8B models). *(Note: for GQA our rebalancer matches the **average** squared norm of the `7` query heads to their shared KV head rather than their sum—a constant $\sqrt{7}$ offset also absorbed by per-row scales.)*
3. **Scalar attention weight rescaling does not alter residual-stream or MLP activation tails:**
   Rescaling $(Q, K)$ or $(V, O)$ *inside* attention leaves residual-stream activations $x$ and MLP weights unchanged. Mitigating heavy-tailed activations post-training requires cross-norm channel migration when quantizing activations (SmoothQuant / AWQ) or cross-channel orthogonal/Hadamard rotations (QuaRot / SpinQuant).

Track 2b (section 4) applies the same kind of exact rescaling to the SwiGLU MLP, where the column side of the rescaling is not aligned with the quantization sub-blocks.

---

## 4. Track 2b: Exact SwiGLU `up_proj` / `down_proj` Rescaling (G2)

### A. Transform, and why it is not absorbed like Track 2a

In a SwiGLU MLP, `mlp(x) = W_down (silu(W_gate x) ⊙ (W_up x + b_up)) + b_down`. For every intermediate channel $i$, multiplying row $i$ of `W_up` (and `b_up[i]`, if present) by $s_i > 0$ and dividing column $i$ of `W_down` by $s_i$ leaves the output unchanged, because `silu` acts only on the `gate_proj` branch. `W_gate`, its bias, and `b_down` are not touched. [rebalance_swiglu_ab.py](../rebalance_swiglu_ab.py) computes the scales in `float64` from the weights alone (no calibration data, no extra runtime operations), checks the logits in `FP32`, and saves the rebalanced model in `BF16`.

GGUF quantizes each weight matrix along its rows (the input dimension, `ne[0]`), so the two sides of this rescaling land differently:
- **`ffn_up`:** row $i$ is multiplied by $s_i$ as a whole, and that row's block scales absorb it, as in Track 2a.
- **`ffn_down`:** its rows run across the intermediate channels (`18,944` in `Qwen2.5-7B`), so column $i$ sits inside one `16`- or `32`-element sub-block of every row. Dividing column $i$ by $s_i$ changes the mix of magnitudes inside those sub-blocks, which per-block scales cannot absorb.

Unlike Track 2a, the choice of $s_i$ can therefore change quantization error, in either direction. The transform also scales `ffn_down`'s input activations by $s_i$; any effect through `llama.cpp`'s 8-bit activation quantization in its quantized matrix kernels was not separated from the weight-side effect.

| Variant | Scale $s_i$ per intermediate channel (geometric means per layer) | Other changes |
|---|---|---|
| `swiglu_l2` | $\sqrt{\lVert W_{\text{down}}[:, i]\rVert_2 / \lVert W_{\text{up}}[i, :]\rVert_2}$ | none |
| `full_l2` | same as `swiglu_l2` | plus per-RoPE-plane Q/K and per-channel V/O rebalancing |
| `swiglu_linf` | $\sqrt{\lVert W_{\text{down}}[:, i]\rVert_\infty / \lVert W_{\text{up}}[i, :]\rVert_\infty}$ | none |
| **`down_l2_eq`** | $\lVert W_{\text{down}}[:, i]\rVert_2 \,/\, \mathrm{geomean}_j \lVert W_{\text{down}}[:, j]\rVert_2$ | none |
| `down_l2_eq_perm` | same as `down_l2_eq` | then channels sorted by $\lVert W_{\text{down}}[:, i]\rVert_\infty$, descending |
| `down_linf_eq_perm` | $\lVert W_{\text{down}}[:, i]\rVert_\infty \,/\, \mathrm{geomean}_j \lVert W_{\text{down}}[:, j]\rVert_\infty$ | then channels sorted by $\lVert W_{\text{down}}[:, i]\rVert_2$, descending |

`down_l2_eq` gives every `down_proj` column of a layer the same L2 norm (the layer's geometric mean) and lets `up_proj` take the inverse scale on the side the format absorbs. The channel sorts permute `gate_proj`/`up_proj` rows and `down_proj` columns together, which is also exact. Scales are clamped to `[0.05, 20]`; no scale was clamped in any variant. `attn_only` is the Track 2a rebalanced model.

### B. Exactness and Weight Statistics (`Qwen/Qwen2.5-7B`)

The `FP32` columns compare rebalanced and original logits on a short probe prompt. The block statistics are means over all 32-column groups of every `down_proj` (`28` layers): *col L2 ratio* and *col Linf ratio* are the largest over the smallest column norm inside a group of 32 adjacent intermediate channels, and the simulated relative MSEs come from a plain min/max quantizer (2-bit on 16-element and 4-bit on 32-element row blocks, no scale quantization), a rough stand-in for the real formats.

| Variant | s_i p05-p95 | s_i min-max | FP32 max abs logit diff | FP32 mean KL (nats) | col L2 ratio | col Linf ratio | sim. 2-bit rel. MSE | sim. 4-bit rel. MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig` | — | — | — | — | `2.529` | `5.255` | `0.11181` | `0.006568` |
| `swiglu_l2` | `0.965-1.040` | `0.397-1.639` | `4.91e-05` | `2.93e-12` | `2.585` | `5.178` | `0.11189` | `0.006580` |
| `full_l2` | `0.965-1.040` | `0.397-1.639` | `6.48e-05` | `8.71e-12` | `2.585` | `5.178` | `0.11189` | `0.006580` |
| `swiglu_linf` | `0.876-1.258` | `0.350-3.914` | `3.89e-05` | `2.97e-12` | `3.306` | `3.743` | `0.11295` | `0.006673` |
| `down_l2_eq` | `0.826-1.542` | `0.090-3.289` | `3.41e-05` | `2.96e-12` | `1.000` | `3.552` | `0.10941` | `0.006370` |
| `down_l2_eq_perm` | `0.826-1.542` | `0.090-3.289` | `4.86e-05` | `3.28e-12` | `1.000` | `1.005` | `0.10794` | `0.006249` |
| `down_linf_eq_perm` | `0.763-1.714` | `0.060-14.016` | `4.15e-05` | `2.66e-12` | `1.005` | `1.000` | `0.10788` | `0.006221` |

Exported `BF16` GGUFs against the original `BF16` GGUF (`16,320` scored tokens per corpus; the differences come from `BF16` rounding of the rescaled weights):

| Corpus | Variant | Mean KLD (± SE, nats) | Median KLD | Same top-1 (± SE) | PPL |
|---|---|---:|---:|---:|---:|
| Python code | `attn_only` | `0.000042 ± 0.000001` | `0.000011` | `99.632 ± 0.047%` | `4.2568` |
| Python code | `swiglu_l2` | `0.000031 ± 0.000001` | `0.000008` | `99.645 ± 0.047%` | `4.2560` |
| Python code | `full_l2` | `0.000046 ± 0.000001` | `0.000013` | `99.577 ± 0.051%` | `4.2559` |
| Python code | `swiglu_linf` | `0.000033 ± 0.000001` | `0.000009` | `99.645 ± 0.047%` | `4.2566` |
| Python code | `down_l2_eq` | `0.000033 ± 0.000001` | `0.000008` | `99.632 ± 0.047%` | `4.2566` |
| WikiText-2 | `attn_only` | `0.000104 ± 0.000002` | `0.000048` | `99.442 ± 0.058%` | `6.6265` |
| WikiText-2 | `swiglu_l2` | `0.000067 ± 0.000001` | `0.000033` | `99.602 ± 0.049%` | `6.6255` |
| WikiText-2 | `full_l2` | `0.000113 ± 0.000002` | `0.000053` | `99.461 ± 0.057%` | `6.6261` |
| WikiText-2 | `swiglu_linf` | `0.000069 ± 0.000001` | `0.000035` | `99.522 ± 0.054%` | `6.6257` |
| WikiText-2 | `down_l2_eq` | `0.000071 ± 0.000001` | `0.000036` | `99.657 ± 0.046%` | `6.6249` |

### C. Results without imatrix: `Q2_K` and `Q4_K_M` (`Qwen/Qwen2.5-7B`)

All rows are scored against the original `BF16` logits. Δ and z are against `orig` at the same quant type, with $z = \Delta / \sqrt{SE_{\text{orig}}^2 + SE_{\text{variant}}^2}$ from the two runs' own standard errors (unpaired, which is conservative here because both runs score the same tokens). These tables are printed by `plot_part_c_g2.py --print-tables`.

| Corpus | Quant | Variant | Mean KLD (± SE, nats) | Δ vs. orig | z | Median KLD | p99 KLD | Same top-1 (± SE) | PPL (± SE) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Python code | `Q2_K` | `orig` | `0.229707 ± 0.003310` | — | — | `0.090948` | `2.024062` | `80.576 ± 0.310%` | `5.3156 ± 0.1056` |
| Python code | `Q2_K` | `attn_only` | `0.227303 ± 0.003255` | `-1.05%` | `-0.52` | `0.089988` | `1.971956` | `80.741 ± 0.309%` | `5.3101 ± 0.1056` |
| Python code | `Q2_K` | `swiglu_l2` | `0.210593 ± 0.003227` | `-8.32%` | `-4.13` | `0.075728` | `1.913814` | `81.685 ± 0.303%` | `5.1846 ± 0.1026` |
| Python code | `Q2_K` | `full_l2` | `0.209356 ± 0.003152` | `-8.86%` | `-4.45` | `0.075630` | `1.883447` | `81.544 ± 0.304%` | `5.1788 ± 0.1024` |
| Python code | `Q2_K` | `swiglu_linf` | `0.370470 ± 0.006145` | `+61.28%` | `+20.17` | `0.139171` | `3.991620` | `77.249 ± 0.328%` | `6.1269 ± 0.1253` |
| Python code | `Q2_K` | `down_l2_eq` | `0.210501 ± 0.003242` | `-8.36%` | `-4.15` | `0.075655` | `1.890313` | `81.973 ± 0.301%` | `5.1597 ± 0.1023` |
| Python code | `Q4_K_M` | `orig` | `0.011511 ± 0.000159` | — | — | `0.003693` | `0.089536` | `94.553 ± 0.178%` | `4.3018 ± 0.0825` |
| Python code | `Q4_K_M` | `attn_only` | `0.011545 ± 0.000163` | `+0.30%` | `+0.15` | `0.003698` | `0.088373` | `94.589 ± 0.177%` | `4.3046 ± 0.0826` |
| Python code | `Q4_K_M` | `swiglu_l2` | `0.011462 ± 0.000164` | `-0.43%` | `-0.21` | `0.003657` | `0.084877` | `94.608 ± 0.177%` | `4.3028 ± 0.0825` |
| Python code | `Q4_K_M` | `full_l2` | `0.011767 ± 0.000197` | `+2.22%` | `+1.01` | `0.003671` | `0.091104` | `94.577 ± 0.177%` | `4.3026 ± 0.0826` |
| Python code | `Q4_K_M` | `swiglu_linf` | `0.012532 ± 0.000219` | `+8.87%` | `+3.77` | `0.004057` | `0.093883` | `94.675 ± 0.176%` | `4.3046 ± 0.0824` |
| Python code | `Q4_K_M` | `down_l2_eq` | `0.011663 ± 0.000175` | `+1.32%` | `+0.64` | `0.003663` | `0.093143` | `94.608 ± 0.177%` | `4.2983 ± 0.0823` |
| WikiText-2 | `Q2_K` | `orig` | `0.429940 ± 0.004413` | — | — | `0.264343` | `2.755496` | `70.717 ± 0.356%` | `9.5344 ± 0.1864` |
| WikiText-2 | `Q2_K` | `attn_only` | `0.432263 ± 0.004463` | `+0.54%` | `+0.37` | `0.263185` | `2.778741` | `70.668 ± 0.356%` | `9.5366 ± 0.1865` |
| WikiText-2 | `Q2_K` | `swiglu_l2` | `0.381958 ± 0.004178` | `-11.16%` | `-7.90` | `0.220227` | `2.610278` | `72.610 ± 0.349%` | `9.1443 ± 0.1802` |
| WikiText-2 | `Q2_K` | `full_l2` | `0.381002 ± 0.004197` | `-11.38%` | `-8.04` | `0.220911` | `2.658622` | `72.414 ± 0.350%` | `9.1493 ± 0.1803` |
| WikiText-2 | `Q2_K` | `swiglu_linf` | `0.658649 ± 0.007952` | `+53.20%` | `+25.15` | `0.366260` | `5.407824` | `65.031 ± 0.373%` | `11.9158 ± 0.2398` |
| WikiText-2 | `Q2_K` | `down_l2_eq` | `0.380254 ± 0.004312` | `-11.56%` | `-8.05` | `0.211563` | `2.714684` | `73.388 ± 0.346%` | `9.1111 ± 0.1794` |
| WikiText-2 | `Q4_K_M` | `orig` | `0.032641 ± 0.000535` | — | — | `0.014884` | `0.312804` | `91.446 ± 0.219%` | `6.7836 ± 0.1303` |
| WikiText-2 | `Q4_K_M` | `attn_only` | `0.032787 ± 0.000520` | `+0.45%` | `+0.20` | `0.015173` | `0.315459` | `91.562 ± 0.218%` | `6.7875 ± 0.1303` |
| WikiText-2 | `Q4_K_M` | `swiglu_l2` | `0.033037 ± 0.000518` | `+1.21%` | `+0.53` | `0.015277` | `0.320889` | `91.066 ± 0.223%` | `6.7915 ± 0.1305` |
| WikiText-2 | `Q4_K_M` | `full_l2` | `0.033128 ± 0.000518` | `+1.49%` | `+0.65` | `0.015130` | `0.322400` | `91.170 ± 0.222%` | `6.7868 ± 0.1303` |
| WikiText-2 | `Q4_K_M` | `swiglu_linf` | `0.034569 ± 0.000549` | `+5.91%` | `+2.52` | `0.015669` | `0.332329` | `91.164 ± 0.222%` | `6.7696 ± 0.1292` |
| WikiText-2 | `Q4_K_M` | `down_l2_eq` | `0.032483 ± 0.000522` | `-0.48%` | `-0.21` | `0.014628` | `0.311630` | `91.299 ± 0.221%` | `6.7837 ± 0.1299` |

1. **`Q2_K`:** the three L2-based variants lowered Mean KLD by similar amounts: `down_l2_eq` by `8.36%` on Python code (z `-4.15`) and `11.56%` on `WikiText-2` (z `-8.05`), `swiglu_l2` by `8.32%` and `11.16%`, and `full_l2` by `8.86%` and `11.38%`. The three are within noise of each other. Adding attention rebalancing (`full_l2` vs. `swiglu_l2`) made no measurable difference, as Track 2a predicts.
2. **`swiglu_linf` (control):** equally exact in `FP32`, it raised Mean KLD by `61.28%` (code) and `53.20%` (`WikiText-2`) at `Q2_K`, and by `8.87%` and `5.91%` at `Q4_K_M`. An exact rescaling is not automatically harmless once the model is quantized; the choice of $s_i$ matters.
3. **`Q4_K_M`:** apart from `swiglu_linf`, no variant moved Mean KLD by more than about one unpaired standard error (largest: `full_l2` on code, `+2.22%`, z `+1.01`). `down_l2_eq` gave `+1.32%` (code, z `+0.64`) and `-0.48%` (`WikiText-2`, z `-0.21`).

### D. With imatrix, and Channel Sorting (`Qwen/Qwen2.5-7B`)

Δ vs. `orig` compares like with like (both with or both without imatrix). Δ vs. `down_l2_eq` isolates the channel sort (for `down_linf_eq_perm` it also includes the switch to max-abs equalization). `down_linf_eq_perm` was not run at plain `Q4_K_M`.

| Corpus | Setting | Quant | Variant | Mean KLD (± SE, nats) | Δ vs. orig | z | Δ vs. down_l2_eq | z | Median KLD | Same top-1 (± SE) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Python code | plain | `Q2_K` | `orig` | `0.229707 ± 0.003310` | — | — | — | — | `0.090948` | `80.576 ± 0.310%` |
| Python code | plain | `Q2_K` | `down_l2_eq` | `0.210501 ± 0.003242` | `-8.36%` | `-4.15` | — | — | `0.075655` | `81.973 ± 0.301%` |
| Python code | plain | `Q2_K` | `down_l2_eq_perm` | `0.215021 ± 0.003270` | `-6.39%` | `-3.16` | `+2.15%` | `+0.98` | `0.077797` | `81.746 ± 0.302%` |
| Python code | plain | `Q2_K` | `down_linf_eq_perm` | `0.225773 ± 0.003395` | `-1.71%` | `-0.83` | `+7.26%` | `+3.25` | `0.082445` | `81.232 ± 0.306%` |
| Python code | plain | `Q4_K_M` | `orig` | `0.011511 ± 0.000159` | — | — | — | — | `0.003693` | `94.553 ± 0.178%` |
| Python code | plain | `Q4_K_M` | `down_l2_eq` | `0.011663 ± 0.000175` | `+1.32%` | `+0.64` | — | — | `0.003663` | `94.608 ± 0.177%` |
| Python code | plain | `Q4_K_M` | `down_l2_eq_perm` | `0.011885 ± 0.000185` | `+3.25%` | `+1.53` | `+1.90%` | `+0.87` | `0.003672` | `94.835 ± 0.173%` |
| Python code | imatrix | `Q2_K` | `orig` | `0.122346 ± 0.001847` | — | — | — | — | `0.046301` | `85.613 ± 0.275%` |
| Python code | imatrix | `Q2_K` | `down_l2_eq` | `0.100187 ± 0.001619` | `-18.11%` | `-9.02` | — | — | `0.032039` | `86.900 ± 0.264%` |
| Python code | imatrix | `Q2_K` | `down_l2_eq_perm` | `0.107991 ± 0.001768` | `-11.73%` | `-5.61` | `+7.79%` | `+3.26` | `0.034304` | `86.446 ± 0.268%` |
| Python code | imatrix | `Q2_K` | `down_linf_eq_perm` | `0.109489 ± 0.001821` | `-10.51%` | `-4.96` | `+9.28%` | `+3.82` | `0.035044` | `86.342 ± 0.269%` |
| Python code | imatrix | `IQ2_M` | `orig` | `0.144369 ± 0.002023` | — | — | — | — | `0.053005` | `84.283 ± 0.285%` |
| Python code | imatrix | `IQ2_M` | `down_l2_eq` | `0.139094 ± 0.002038` | `-3.65%` | `-1.84` | — | — | `0.051224` | `84.859 ± 0.281%` |
| Python code | imatrix | `IQ2_M` | `down_l2_eq_perm` | `0.148789 ± 0.002184` | `+3.06%` | `+1.48` | `+6.97%` | `+3.25` | `0.054596` | `84.112 ± 0.286%` |
| Python code | imatrix | `IQ2_M` | `down_linf_eq_perm` | `0.141823 ± 0.002109` | `-1.76%` | `-0.87` | `+1.96%` | `+0.93` | `0.052253` | `84.350 ± 0.284%` |
| Python code | imatrix | `Q4_K_M` | `orig` | `0.008527 ± 0.000122` | — | — | — | — | `0.002748` | `95.080 ± 0.169%` |
| Python code | imatrix | `Q4_K_M` | `down_l2_eq` | `0.008663 ± 0.000124` | `+1.59%` | `+0.78` | — | — | `0.002778` | `95.074 ± 0.169%` |
| Python code | imatrix | `Q4_K_M` | `down_l2_eq_perm` | `0.008586 ± 0.000127` | `+0.69%` | `+0.34` | `-0.89%` | `-0.43` | `0.002814` | `95.025 ± 0.170%` |
| Python code | imatrix | `Q4_K_M` | `down_linf_eq_perm` | `0.008434 ± 0.000116` | `-1.09%` | `-0.55` | `-2.64%` | `-1.35` | `0.002846` | `95.172 ± 0.168%` |
| WikiText-2 | plain | `Q2_K` | `orig` | `0.429940 ± 0.004413` | — | — | — | — | `0.264343` | `70.717 ± 0.356%` |
| WikiText-2 | plain | `Q2_K` | `down_l2_eq` | `0.380254 ± 0.004312` | `-11.56%` | `-8.05` | — | — | `0.211563` | `73.388 ± 0.346%` |
| WikiText-2 | plain | `Q2_K` | `down_l2_eq_perm` | `0.384807 ± 0.004279` | `-10.50%` | `-7.34` | `+1.20%` | `+0.75` | `0.219891` | `72.941 ± 0.348%` |
| WikiText-2 | plain | `Q2_K` | `down_linf_eq_perm` | `0.390967 ± 0.004278` | `-9.06%` | `-6.34` | `+2.82%` | `+1.76` | `0.225224` | `72.457 ± 0.350%` |
| WikiText-2 | plain | `Q4_K_M` | `orig` | `0.032641 ± 0.000535` | — | — | — | — | `0.014884` | `91.446 ± 0.219%` |
| WikiText-2 | plain | `Q4_K_M` | `down_l2_eq` | `0.032483 ± 0.000522` | `-0.48%` | `-0.21` | — | — | `0.014628` | `91.299 ± 0.221%` |
| WikiText-2 | plain | `Q4_K_M` | `down_l2_eq_perm` | `0.033119 ± 0.000526` | `+1.46%` | `+0.64` | `+1.96%` | `+0.86` | `0.015011` | `91.324 ± 0.220%` |
| WikiText-2 | imatrix | `Q2_K` | `orig` | `0.261229 ± 0.003193` | — | — | — | — | `0.138858` | `77.138 ± 0.329%` |
| WikiText-2 | imatrix | `Q2_K` | `down_l2_eq` | `0.215159 ± 0.002992` | `-17.64%` | `-10.53` | — | — | `0.103353` | `79.951 ± 0.313%` |
| WikiText-2 | imatrix | `Q2_K` | `down_l2_eq_perm` | `0.217245 ± 0.002959` | `-16.84%` | `-10.10` | `+0.97%` | `+0.50` | `0.105675` | `79.455 ± 0.316%` |
| WikiText-2 | imatrix | `Q2_K` | `down_linf_eq_perm` | `0.218864 ± 0.002963` | `-16.22%` | `-9.73` | `+1.72%` | `+0.88` | `0.106759` | `79.528 ± 0.316%` |
| WikiText-2 | imatrix | `IQ2_M` | `orig` | `0.263506 ± 0.003200` | — | — | — | — | `0.140542` | `77.561 ± 0.327%` |
| WikiText-2 | imatrix | `IQ2_M` | `down_l2_eq` | `0.259357 ± 0.003209` | `-1.57%` | `-0.92` | — | — | `0.134673` | `77.739 ± 0.326%` |
| WikiText-2 | imatrix | `IQ2_M` | `down_l2_eq_perm` | `0.273229 ± 0.003161` | `+3.69%` | `+2.16` | `+5.35%` | `+3.08` | `0.152219` | `76.440 ± 0.332%` |
| WikiText-2 | imatrix | `IQ2_M` | `down_linf_eq_perm` | `0.285056 ± 0.003258` | `+8.18%` | `+4.72` | `+9.91%` | `+5.62` | `0.162274` | `75.968 ± 0.334%` |
| WikiText-2 | imatrix | `Q4_K_M` | `orig` | `0.024430 ± 0.000416` | — | — | — | — | `0.010331` | `92.322 ± 0.208%` |
| WikiText-2 | imatrix | `Q4_K_M` | `down_l2_eq` | `0.024492 ± 0.000429` | `+0.25%` | `+0.10` | — | — | `0.010240` | `92.531 ± 0.206%` |
| WikiText-2 | imatrix | `Q4_K_M` | `down_l2_eq_perm` | `0.024497 ± 0.000419` | `+0.27%` | `+0.11` | `+0.02%` | `+0.01` | `0.010270` | `92.463 ± 0.207%` |
| WikiText-2 | imatrix | `Q4_K_M` | `down_linf_eq_perm` | `0.024382 ± 0.000428` | `-0.20%` | `-0.08` | `-0.45%` | `-0.18` | `0.010368` | `92.420 ± 0.207%` |

4. **`Q2_K` with imatrix:** `down_l2_eq` lowered Mean KLD by `18.11%` (code, z `-9.02`) and `17.64%` (`WikiText-2`, z `-10.53`), and median KLD by `30.80%` and `25.57%`; same-top-1 agreement rose by `1.287` and `2.813` pp. The relative reduction was larger than without imatrix in both corpora (`8.36%` and `11.56%`).
5. **`IQ2_M` (imatrix only):** `-3.65%` (code, z `-1.84`) and `-1.57%` (`WikiText-2`, z `-0.92`): smaller, and not clearly different from zero by the unpaired z (the paired chunk test in F gives `-3.96` and `-2.46`).
6. **`Q4_K_M` with imatrix:** `+1.59%` (code, z `+0.78`) and `+0.25%` (`WikiText-2`, z `+0.10`): no detectable change.
7. **Channel sort:** sorting the channels after `down_l2_eq` gave higher Mean KLD than `down_l2_eq` alone in 9 of 10 comparisons (`+0.02%` to `+7.79%`, z up to `+3.26`) and `-0.89%` (z `-0.43`) in the tenth, although it lowered the within-group max-abs spread (col Linf ratio `3.552 → 1.005`) and the simulated 2-bit error. `down_linf_eq_perm`, which also switches to max-abs equalization, was higher than `down_l2_eq` in 6 of 8 comparisons (`-2.64%` to `+9.91%`). We found no benefit from sorting.

All four combinations at `Q2_K` and `Q4_K_M`, relative to `orig` without imatrix:

| Corpus | Quant | orig, no imatrix | orig + imatrix | down_l2_eq, no imatrix | down_l2_eq + imatrix | imatrix alone | down_l2_eq alone | both |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Python code | `Q2_K` | `0.229707` | `0.122346` | `0.210501` | `0.100187` | `-46.74%` | `-8.36%` | `-56.38%` |
| Python code | `Q4_K_M` | `0.011511` | `0.008527` | `0.011663` | `0.008663` | `-25.92%` | `+1.32%` | `-24.74%` |
| WikiText-2 | `Q2_K` | `0.429940` | `0.261229` | `0.380254` | `0.215159` | `-39.24%` | `-11.56%` | `-49.96%` |
| WikiText-2 | `Q4_K_M` | `0.032641` | `0.024430` | `0.032483` | `0.024492` | `-25.16%` | `-0.48%` | `-24.97%` |

8. **Stacking:** at `Q2_K`, the imatrix alone lowered Mean KLD by `46.74%` (code) and `39.24%` (`WikiText-2`), `down_l2_eq` alone by `8.36%` and `11.56%`, and both together by `56.38%` and `49.96%`. At `Q4_K_M` the imatrix accounts for all of the change.

### E. What the Weight Statistics Do and Do Not Explain

The block statistics in B do not predict the KLD results. `down_l2_eq` sets the col L2 ratio to `1.000` and lowers the simulated 2-bit error by about 2% (`0.11181 → 0.10941`), while `swiglu_l2` leaves both almost unchanged (`2.529 → 2.585`, `0.11181 → 0.11189`; `90%` of its scales lie in `0.965-1.040`) and still reaches about the same `Q2_K` Mean KLD. The channel sorts lower the within-group max-abs spread (col Linf ratio `3.552 → 1.005` and `1.000`) and the simulated 2-bit error (`0.10794` and `0.10788`) further, and do slightly worse. One reason the simulation is a poor guide: `ffn_down` is not stored in the file's nominal type. In `Qwen2.5-7B`'s `Q2_K` files it is `q3_K` in all `28` layers (16 sub-blocks of 16 weights with 6-bit scales), and in `Q4_K_M` it is `q4_K` in `14` layers and `q6_K` in the other `14` (from the multi-model run's `llama-quantize` logs, same `llama.cpp` build; F lists the types for every file). Track 2b alone did not isolate which layers or channels carry the change; **Section 5 (Track 2c / G3)** and **Section 7 (Track 2e / Part 3)** resolve this via per-layer ablations and sparse-column residual tests.

### F. Second Model and 3-bit Quants: `Qwen2.5-7B` and `Llama-3.1-8B` (Multi-Model Run)

[part_c_g2_multimodel.py](../part_c_g2_multimodel.py) re-ran `orig` against `down_l2_eq` for both models through one pipeline: `BF16` GGUF conversion with `llama.cpp`'s `convert_hf_to_gguf.py` (commit `8b8662c3`), a tensor-by-tensor check that the two `BF16` GGUFs differ only in `ffn_up` and `ffn_down`, one imatrix per model variant, `Q2_K`, `Q3_K_S`, `Q3_K_M`, and `Q4_K_M` without imatrix and `Q2_K`, `IQ2_M`, `Q3_K_S`, `Q3_K_M`, and `Q4_K_M` with it, all scored against each model's original `BF16` logits on one `RTX 3090`. `Llama-3.1-8B` is the base model, downloaded from `unsloth/Meta-Llama-3.1-8B` at revision `e9a141a2`; its four safetensors shards have the same Hub SHA-256 as those of `NousResearch/Meta-Llama-3.1-8B`. `Qwen2.5-7B` reused the `BF16` reference logits of the 2026-12-07 runs; `Llama-3.1-8B`'s were computed in this run (`-ngl 8`).

Both transformed models reproduce their originals in `FP32`, and after conversion the two `BF16` GGUFs of each model differ only in their `ffn_up` and `ffn_down` tensors:

| Model | Layers | s_i p05-p95 | s_i min-max | clamped | FP32 max abs logit diff | FP32 mean KL (nats) | FP32 top-1 | col L2 ratio before -> after | col Linf ratio before -> after | sim. 2-bit rel. MSE before -> after | `BF16` GGUF tensors changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 28 | `0.826-1.542` | `0.090-3.289` | 0 | `3.53e-05` | `2.43e-12` | `100.0%` | `2.529 -> 1.000` | `5.255 -> 3.552` | `0.11181 -> 0.10941` | 56 of 339 (all `ffn_up`/`ffn_down`) |
| Llama-3.1-8B | 32 | `0.899-1.089` | `0.366-2.513` | 0 | `4.15e-05` | `3.35e-12` | `100.0%` | `1.348 -> 1.000` | `3.088 -> 2.942` | `0.10816 -> 0.10764` | 64 of 292 (all `ffn_up`/`ffn_down`) |

`Llama-3.1-8B`'s `down_proj` columns are already closer to equal within groups of 32 (mean largest-to-smallest L2 ratio `1.348`, against `2.529` for `Qwen2.5-7B`), so its scales spread less (`90%` of them within `0.899-1.089`, against `0.826-1.542`).

`BF16` GGUFs against the original `BF16` reference logits. For `Qwen2.5-7B`, the `orig` rows (the original `BF16` GGUF evaluated at `-ngl 8` against the reference logits from the earlier run) show the size of run-to-run differences:

| Model | Corpus | Variant | Mean KLD (± SE, nats) | Median KLD | Same top-1 (± SE) | PPL (reference PPL) |
|---|---|---|---:|---:|---:|---:|
| Qwen2.5-7B | Python code | `orig` | `0.000027 ± 0.000000` | `0.000007` | `99.700 ± 0.043%` | `4.2565` (`4.2561`) |
| Qwen2.5-7B | Python code | `down_l2_eq` | `0.000033 ± 0.000001` | `0.000008` | `99.632 ± 0.047%` | `4.2566` (`4.2561`) |
| Qwen2.5-7B | WikiText-2 | `orig` | `0.000056 ± 0.000001` | `0.000028` | `99.645 ± 0.047%` | `6.6262` (`6.6204`) |
| Qwen2.5-7B | WikiText-2 | `down_l2_eq` | `0.000071 ± 0.000001` | `0.000036` | `99.657 ± 0.046%` | `6.6249` (`6.6204`) |
| Llama-3.1-8B | Python code | `down_l2_eq` | `0.000034 ± 0.000001` | `0.000014` | `99.645 ± 0.047%` | `4.9680` (`4.9667`) |
| Llama-3.1-8B | WikiText-2 | `down_l2_eq` | `0.000057 ± 0.000002` | `0.000030` | `99.571 ± 0.051%` | `6.6535` (`6.6509`) |

Besides the unpaired z, this run reports a paired test: both variants score the same `64` chunks, so per-chunk Mean KLD (recovered from `llama-perplexity`'s cumulative chunk table, printed to 5 decimals) gives `64` paired differences, and $z_{\text{paired}} = \bar d / (s_d / \sqrt{64})$. The rounding adds noise to the per-chunk values, so this test is weakest where KLD is small (`Q4_K_M`). *ffn_down stored as* is read from the `llama-quantize` logs in [part_c_logs/g2mm_build/](part_c_logs/g2mm_build/): the nominal file type does not set every tensor's type.

**Qwen2.5-7B**

| Corpus | imatrix | Quant | ffn_down stored as | Mean KLD orig (± SE) | Mean KLD down_l2_eq (± SE) | Δ | z (unpaired) | z (paired, 64 chunks) | chunks lower | Δ median KLD | Δ same top-1 (pp) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Python code | no | `Q2_K` | 28 q3_K | `0.230050 ± 0.003317` | `0.210501 ± 0.003242` | `-8.50%` | `-4.21` | `-9.75` | 57/64 | `-16.99%` | `+1.256` |
| Python code | no | `Q3_K_S` | 28 q3_K | `0.086801 ± 0.001258` | `0.066817 ± 0.001221` | `-23.02%` | `-11.40` | `-15.80` | 64/64 | `-29.67%` | `+1.562` |
| Python code | no | `Q3_K_M` | 27 q4_K + 1 q5_K | `0.042270 ± 0.000761` | `0.039301 ± 0.000738` | `-7.02%` | `-2.80` | `-7.99` | 56/64 | `-7.15%` | `+0.411` |
| Python code | no | `Q4_K_M` | 14 q6_K + 14 q4_K | `0.011539 ± 0.000159` | `0.011663 ± 0.000175` | `+1.07%` | `+0.52` | `+1.00` | 28/64 | `-1.29%` | `+0.037` |
| Python code | yes | `Q2_K` | 28 q3_K | `0.122346 ± 0.001847` | `0.100187 ± 0.001619` | `-18.11%` | `-9.02` | `-14.19` | 62/64 | `-30.80%` | `+1.287` |
| Python code | yes | `IQ2_M` | 25 iq2_s + 3 iq3_s | `0.144369 ± 0.002023` | `0.139094 ± 0.002038` | `-3.65%` | `-1.84` | `-3.96` | 46/64 | `-3.36%` | `+0.576` |
| Python code | yes | `Q3_K_S` | 28 q3_K | `0.084400 ± 0.001355` | `0.050681 ± 0.000916` | `-39.95%` | `-20.62` | `-14.73` | 64/64 | `-42.06%` | `+2.518` |
| Python code | yes | `Q3_K_M` | 27 q4_K + 1 q5_K | `0.030025 ± 0.000703` | `0.029964 ± 0.000736` | `-0.20%` | `-0.06` | `-0.17` | 37/64 | `+2.02%` | `-0.024` |
| Python code | yes | `Q4_K_M` | 14 q6_K + 14 q4_K | `0.008527 ± 0.000122` | `0.008663 ± 0.000124` | `+1.59%` | `+0.78` | `+1.14` | 31/64 | `+1.09%` | `-0.006` |
| WikiText-2 | no | `Q2_K` | 28 q3_K | `0.430459 ± 0.004416` | `0.380254 ± 0.004312` | `-11.66%` | `-8.13` | `-16.00` | 63/64 | `-19.80%` | `+2.573` |
| WikiText-2 | no | `Q3_K_S` | 28 q3_K | `0.194693 ± 0.002313` | `0.153576 ± 0.002109` | `-21.12%` | `-13.14` | `-20.40` | 64/64 | `-31.71%` | `+3.131` |
| WikiText-2 | no | `Q3_K_M` | 27 q4_K + 1 q5_K | `0.104015 ± 0.001533` | `0.101267 ± 0.001489` | `-2.64%` | `-1.29` | `-3.74` | 44/64 | `-3.20%` | `+0.110` |
| WikiText-2 | no | `Q4_K_M` | 14 q6_K + 14 q4_K | `0.032553 ± 0.000528` | `0.032483 ± 0.000522` | `-0.22%` | `-0.09` | `-0.18` | 38/64 | `-1.52%` | `-0.221` |
| WikiText-2 | yes | `Q2_K` | 28 q3_K | `0.261229 ± 0.003193` | `0.215159 ± 0.002992` | `-17.64%` | `-10.53` | `-15.90` | 63/64 | `-25.57%` | `+2.813` |
| WikiText-2 | yes | `IQ2_M` | 25 iq2_s + 3 iq3_s | `0.263506 ± 0.003200` | `0.259357 ± 0.003209` | `-1.57%` | `-0.92` | `-2.46` | 44/64 | `-4.18%` | `+0.178` |
| WikiText-2 | yes | `Q3_K_S` | 28 q3_K | `0.176486 ± 0.002293` | `0.120609 ± 0.001787` | `-31.66%` | `-19.22` | `-17.51` | 64/64 | `-36.83%` | `+3.971` |
| WikiText-2 | yes | `Q3_K_M` | 27 q4_K + 1 q5_K | `0.075647 ± 0.001154` | `0.075742 ± 0.001160` | `+0.13%` | `+0.06` | `+0.16` | 31/64 | `-1.65%` | `-0.037` |
| WikiText-2 | yes | `Q4_K_M` | 14 q6_K + 14 q4_K | `0.024430 ± 0.000416` | `0.024492 ± 0.000429` | `+0.25%` | `+0.10` | `+0.28` | 26/64 | `-0.88%` | `+0.209` |

**Llama-3.1-8B**

| Corpus | imatrix | Quant | ffn_down stored as | Mean KLD orig (± SE) | Mean KLD down_l2_eq (± SE) | Δ | z (unpaired) | z (paired, 64 chunks) | chunks lower | Δ median KLD | Δ same top-1 (pp) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Python code | no | `Q2_K` | 32 q3_K | `0.329494 ± 0.004935` | `0.327859 ± 0.005065` | `-0.50%` | `-0.23` | `-0.73` | 35/64 | `-9.43%` | `+0.264` |
| Python code | no | `Q3_K_S` | 32 q3_K | `0.139145 ± 0.001879` | `0.128819 ± 0.001933` | `-7.42%` | `-3.83` | `-6.71` | 51/64 | `-22.67%` | `+0.993` |
| Python code | no | `Q3_K_M` | 30 q4_K + 2 q5_K | `0.056193 ± 0.000809` | `0.057692 ± 0.000887` | `+2.67%` | `+1.25` | `+2.46` | 27/64 | `-2.36%` | `-0.092` |
| Python code | no | `Q4_K_M` | 16 q6_K + 16 q4_K | `0.016739 ± 0.000251` | `0.017542 ± 0.000349` | `+4.80%` | `+1.87` | `+2.51` | 21/64 | `+5.64%` | `+0.091` |
| Python code | yes | `Q2_K` | 32 q3_K | `0.244385 ± 0.004016` | `0.242114 ± 0.004225` | `-0.93%` | `-0.39` | `-0.98` | 32/64 | `-12.20%` | `+0.515` |
| Python code | yes | `IQ2_M` | 28 iq2_s + 4 iq3_s | `0.234218 ± 0.003509` | `0.229617 ± 0.003712` | `-1.96%` | `-0.90` | `-2.82` | 41/64 | `-3.21%` | `+0.809` |
| Python code | yes | `Q3_K_S` | 32 q3_K | `0.129182 ± 0.002136` | `0.115050 ± 0.002334` | `-10.94%` | `-4.47` | `-7.66` | 53/64 | `-27.49%` | `+1.477` |
| Python code | yes | `Q3_K_M` | 30 q4_K + 2 q5_K | `0.045693 ± 0.000701` | `0.046300 ± 0.000823` | `+1.33%` | `+0.56` | `+1.23` | 33/64 | `-2.82%` | `+0.184` |
| Python code | yes | `Q4_K_M` | 16 q6_K + 16 q4_K | `0.014600 ± 0.000235` | `0.014949 ± 0.000232` | `+2.39%` | `+1.06` | `+2.76` | 23/64 | `+2.90%` | `-0.025` |
| WikiText-2 | no | `Q2_K` | 32 q3_K | `0.400943 ± 0.004528` | `0.393515 ± 0.004679` | `-1.85%` | `-1.14` | `-2.78` | 38/64 | `-6.73%` | `+0.674` |
| WikiText-2 | no | `Q3_K_S` | 32 q3_K | `0.209635 ± 0.002640` | `0.184991 ± 0.002665` | `-11.76%` | `-6.57` | `-12.35` | 61/64 | `-19.38%` | `+1.594` |
| WikiText-2 | no | `Q3_K_M` | 30 q4_K + 2 q5_K | `0.096797 ± 0.001807` | `0.096427 ± 0.001850` | `-0.38%` | `-0.14` | `-0.38` | 36/64 | `-3.13%` | `+0.411` |
| WikiText-2 | no | `Q4_K_M` | 16 q6_K + 16 q4_K | `0.028119 ± 0.000609` | `0.029158 ± 0.000602` | `+3.70%` | `+1.21` | `+2.16` | 17/64 | `+3.60%` | `-0.325` |
| WikiText-2 | yes | `Q2_K` | 32 q3_K | `0.317469 ± 0.003967` | `0.292436 ± 0.003914` | `-7.89%` | `-4.49` | `-9.12` | 59/64 | `-9.36%` | `+1.746` |
| WikiText-2 | yes | `IQ2_M` | 28 iq2_s + 4 iq3_s | `0.296435 ± 0.003977` | `0.287639 ± 0.004011` | `-2.97%` | `-1.56` | `-3.57` | 48/64 | `-3.93%` | `+0.484` |
| WikiText-2 | yes | `Q3_K_S` | 32 q3_K | `0.194994 ± 0.002635` | `0.158284 ± 0.002572` | `-18.83%` | `-9.97` | `-15.11` | 63/64 | `-21.43%` | `+2.536` |
| WikiText-2 | yes | `Q3_K_M` | 30 q4_K + 2 q5_K | `0.077970 ± 0.001589` | `0.077349 ± 0.001621` | `-0.80%` | `-0.27` | `-1.31` | 38/64 | `-1.43%` | `-0.062` |
| WikiText-2 | yes | `Q4_K_M` | 16 q6_K + 16 q4_K | `0.024814 ± 0.000592` | `0.026091 ± 0.000733` | `+5.15%` | `+1.36` | `+2.47` | 22/64 | `+3.53%` | `-0.165` |

9. **`Q3_K_S`, both models:** `down_l2_eq` lowered Mean KLD in all eight comparisons, by `21.12%` to `39.95%` on `Qwen2.5-7B` and by `7.42%` to `18.83%` on `Llama-3.1-8B` (unpaired z `-3.83` to `-20.62`), with lower per-chunk Mean KLD in `51` to `64` of the `64` chunks.
10. **`Q2_K`:** lower on `Qwen2.5-7B` in all four comparisons (`-8.50%` to `-18.11%`, unpaired z `-4.21` to `-10.53`). On `Llama-3.1-8B`, `-0.50%` (code) and `-1.85%` (`WikiText-2`) without imatrix (unpaired z `-0.23` and `-1.14`), and `-0.93%` and `-7.89%` with it (`-0.39` and `-4.49`).
11. **`IQ2_M` (imatrix only):** small reductions on both models, `-1.57%` to `-3.65%` (unpaired z `-0.90` to `-1.84`, paired `-2.46` to `-3.96`).
12. **`Q3_K_M`:** without imatrix, `-7.02%` (code, unpaired z `-2.80`) and `-2.64%` (`WikiText-2`, `-1.29`) on `Qwen2.5-7B`, and `+2.67%` (code, `+1.25`) and `-0.38%` (`-0.14`) on `Llama-3.1-8B`. With imatrix, all four lie within `-0.80%` to `+1.33%` (unpaired |z| at most `0.56`).
13. **`Q4_K_M`:** no detectable change on `Qwen2.5-7B` (`-0.22%` to `+1.59%`, unpaired z `-0.09` to `+0.78`). On `Llama-3.1-8B` all four comparisons were higher with `down_l2_eq`, by `2.39%` to `5.15%` (unpaired z `+1.06` to `+1.87`, paired `+2.16` to `+2.76`), and its per-chunk Mean KLD was lower in only `17` to `23` of the `64` chunks. At `Q4_K_M` the transform brought no gain on either model.
14. **`Q2_K` against `Q3_K_S`:** in both models, both file types store `ffn_down` as `q3_K`, and within each variant and imatrix setting the `ffn_down` tensors of the two files are byte-identical (compared with `gguf-py`'s `GGUFReader`; `ffn_up`, for example, is `q2_K` in one and `q3_K` in the other). On `Qwen2.5-7B` the absolute reductions at the two types are of similar size (`0.019549` to `0.050205` nats at `Q2_K`, `0.019984` to `0.055877` at `Q3_K_S`), so the smaller relative change at `Q2_K` mostly reflects its larger baseline. On `Llama-3.1-8B` the absolute reduction at `Q2_K` was smaller than at `Q3_K_S` in all four comparisons (`0.001635` to `0.025033` nats, against `0.010326` to `0.036710`). The size of the effect therefore depends on how the rest of the model is quantized, not only on `ffn_down`:

| Model | Corpus | imatrix | `ffn_down` in `Q2_K` / `Q3_K_S` files | Δ Mean KLD at `Q2_K` (nats) | Δ at `Q3_K_S` (nats) | Δ at `Q2_K` | Δ at `Q3_K_S` |
|---|---|---|---|---:|---:|---:|---:|
| Qwen2.5-7B | Python code | no | 28 q3_K / 28 q3_K | `-0.019549` | `-0.019984` | `-8.50%` | `-23.02%` |
| Qwen2.5-7B | Python code | yes | 28 q3_K / 28 q3_K | `-0.022159` | `-0.033719` | `-18.11%` | `-39.95%` |
| Qwen2.5-7B | WikiText-2 | no | 28 q3_K / 28 q3_K | `-0.050205` | `-0.041117` | `-11.66%` | `-21.12%` |
| Qwen2.5-7B | WikiText-2 | yes | 28 q3_K / 28 q3_K | `-0.046070` | `-0.055877` | `-17.64%` | `-31.66%` |
| Llama-3.1-8B | Python code | no | 32 q3_K / 32 q3_K | `-0.001635` | `-0.010326` | `-0.50%` | `-7.42%` |
| Llama-3.1-8B | Python code | yes | 32 q3_K / 32 q3_K | `-0.002271` | `-0.014132` | `-0.93%` | `-10.94%` |
| Llama-3.1-8B | WikiText-2 | no | 32 q3_K / 32 q3_K | `-0.007428` | `-0.024644` | `-1.85%` | `-11.76%` |
| Llama-3.1-8B | WikiText-2 | yes | 32 q3_K / 32 q3_K | `-0.025033` | `-0.036710` | `-7.89%` | `-18.83%` |

**Reproduction of the 2026-12-07 `Qwen2.5-7B` runs.** Twenty `Qwen2.5-7B` configurations (`orig` and `down_l2_eq`, both corpora; `Q2_K` and `Q4_K_M` without imatrix, `Q2_K`, `IQ2_M`, and `Q4_K_M` with it) were measured in both runs. The `16` that ran on the `RTX 3090` both times gave identical numbers. The `4` that differ are the `orig` runs without imatrix, which on 2026-12-07 were the Track 2a runs on the `RTX 4090`; they differ by less than one fifth of a per-run standard error (for example `WikiText-2` `Q4_K_M`: `0.032641 ± 0.000535` against `0.032553 ± 0.000528`). We did not test whether the GPU accounts for the difference. As a result the 2026-12-07 tables in C and D compare `down_l2_eq` against an `orig` measured on another GPU; this run compares like with like, and changes `down_l2_eq`'s `Q2_K` result from `-8.36%` to `-8.50%` (code) and from `-11.56%` to `-11.66%` (`WikiText-2`), and its `Q4_K_M` result from `+1.32%` to `+1.07%` and from `-0.48%` to `-0.22%`.

| Corpus | Setting | Quant | Variant | Mean KLD, 2026-12-07 run | Mean KLD, multi-model run | Same top-1, 2026-12-07 | Same top-1, multi-model |
|---|---|---|---|---:|---:|---:|---:|
| Python code | plain | `Q2_K` | `orig` | `0.229707 ± 0.003310` | `0.230050 ± 0.003317` | `80.576 ± 0.310%` | `80.717 ± 0.309%` |
| Python code | plain | `Q2_K` | `down_l2_eq` | `0.210501 ± 0.003242` | `0.210501 ± 0.003242` | `81.973 ± 0.301%` | `81.973 ± 0.301%` |
| Python code | plain | `Q4_K_M` | `orig` | `0.011511 ± 0.000159` | `0.011539 ± 0.000159` | `94.553 ± 0.178%` | `94.571 ± 0.177%` |
| Python code | plain | `Q4_K_M` | `down_l2_eq` | `0.011663 ± 0.000175` | `0.011663 ± 0.000175` | `94.608 ± 0.177%` | `94.608 ± 0.177%` |
| Python code | imatrix | `Q2_K` | `orig` | `0.122346 ± 0.001847` | `0.122346 ± 0.001847` | `85.613 ± 0.275%` | `85.613 ± 0.275%` |
| Python code | imatrix | `Q2_K` | `down_l2_eq` | `0.100187 ± 0.001619` | `0.100187 ± 0.001619` | `86.900 ± 0.264%` | `86.900 ± 0.264%` |
| Python code | imatrix | `IQ2_M` | `orig` | `0.144369 ± 0.002023` | `0.144369 ± 0.002023` | `84.283 ± 0.285%` | `84.283 ± 0.285%` |
| Python code | imatrix | `IQ2_M` | `down_l2_eq` | `0.139094 ± 0.002038` | `0.139094 ± 0.002038` | `84.859 ± 0.281%` | `84.859 ± 0.281%` |
| Python code | imatrix | `Q4_K_M` | `orig` | `0.008527 ± 0.000122` | `0.008527 ± 0.000122` | `95.080 ± 0.169%` | `95.080 ± 0.169%` |
| Python code | imatrix | `Q4_K_M` | `down_l2_eq` | `0.008663 ± 0.000124` | `0.008663 ± 0.000124` | `95.074 ± 0.169%` | `95.074 ± 0.169%` |
| WikiText-2 | plain | `Q2_K` | `orig` | `0.429940 ± 0.004413` | `0.430459 ± 0.004416` | `70.717 ± 0.356%` | `70.815 ± 0.356%` |
| WikiText-2 | plain | `Q2_K` | `down_l2_eq` | `0.380254 ± 0.004312` | `0.380254 ± 0.004312` | `73.388 ± 0.346%` | `73.388 ± 0.346%` |
| WikiText-2 | plain | `Q4_K_M` | `orig` | `0.032641 ± 0.000535` | `0.032553 ± 0.000528` | `91.446 ± 0.219%` | `91.520 ± 0.218%` |
| WikiText-2 | plain | `Q4_K_M` | `down_l2_eq` | `0.032483 ± 0.000522` | `0.032483 ± 0.000522` | `91.299 ± 0.221%` | `91.299 ± 0.221%` |
| WikiText-2 | imatrix | `Q2_K` | `orig` | `0.261229 ± 0.003193` | `0.261229 ± 0.003193` | `77.138 ± 0.329%` | `77.138 ± 0.329%` |
| WikiText-2 | imatrix | `Q2_K` | `down_l2_eq` | `0.215159 ± 0.002992` | `0.215159 ± 0.002992` | `79.951 ± 0.313%` | `79.951 ± 0.313%` |
| WikiText-2 | imatrix | `IQ2_M` | `orig` | `0.263506 ± 0.003200` | `0.263506 ± 0.003200` | `77.561 ± 0.327%` | `77.561 ± 0.327%` |
| WikiText-2 | imatrix | `IQ2_M` | `down_l2_eq` | `0.259357 ± 0.003209` | `0.259357 ± 0.003209` | `77.739 ± 0.326%` | `77.739 ± 0.326%` |
| WikiText-2 | imatrix | `Q4_K_M` | `orig` | `0.024430 ± 0.000416` | `0.024430 ± 0.000416` | `92.322 ± 0.208%` | `92.322 ± 0.208%` |
| WikiText-2 | imatrix | `Q4_K_M` | `down_l2_eq` | `0.024492 ± 0.000429` | `0.024492 ± 0.000429` | `92.531 ± 0.206%` | `92.531 ± 0.206%` |

### G. Limitations of Track 2b

- Two base models of similar size, two corpora, `16,320` scored tokens per corpus, and one imatrix calibration set (`WikiText-2` train). No instruction-tuned, larger, or MoE models.
- KL divergence against `BF16` logits only; no downstream task evaluations.
- The unpaired z ignores the positive correlation between two runs on the same tokens (conservative), while `llama-perplexity`'s standard errors treat tokens as independent (not conservative). The paired chunk test in F is a second check.
- No head-to-head comparison with calibration-based (AWQ) or Sinkhorn-based (SINQ) scales on these models (see the README's Prior Art section).
- The layer concentration (`last 5` layers), Layer-1 super-weight regression, and sparse-column dominance are isolated in Sections 5 and 7 below, while any separate contribution from `llama.cpp`'s 8-bit activation quantization of `ffn_down` inputs remains unseparated.
- The script that drove the 2026-12-07 runs, which also wrote the imatrix calibration text (`data/imatrix_calib.txt`, not committed), is not in this repository; `part_c_g2_multimodel.py` reuses that text.

---

## 5. Track 2c (G3): Per-Layer Ablation & Single-Layer `q6_K` Control

Raw data: [part_c_g3_layer_ablation.json](part_c_g3_layer_ablation.json) | Script: [part_c_g3_layer_ablation.py](../part_c_g3_layer_ablation.py)

Track 2b left two open questions: (1) does a simpler native precision bump on a single `ffn_down` tensor beat `down_l2_eq` at `Q3_K_S`, and (2) *which* layers carry `down_l2_eq`'s `Q3_K_S` gain and `Llama-3.1-8B`'s `Q4_K_M` regression?

For per-layer ablations, all untouched tensors are verified **100% byte-identical** against `orig` (for plain GGUFs, grafted directly at the quantized tensor level via `gguf-py`; for imatrix GGUFs, grafted at the `BF16` GGUF level with only the grafted layers' `ffn_down` `in_sum2`/`in_sum` scaled analytically by $s_i^2$/$s_i$ in `orig.imatrix.gguf` so untouched layers see identical imatrix statistics).

### A. Experiment 1: Single-Layer `q6_K` Bump vs. Full `down_l2_eq` (`Q3_K_S`)

Promoting `blk.last.ffn_down` (`blk.31` on `Llama-3.1-8B`, `+21.88 MiB / +0.63%`; `blk.27` on `Qwen2.5-7B`, `+25.29 MiB / +0.76%`) to `q6_K` vs. the equal-byte first-layer control (`blk.0.ffn_down=q6_K`) and stacking `down_l2_eq + blk.last=q6_K`:

| Model | Corpus | imatrix | `orig` KLD | `down_l2_eq` KLD (`Δ vs orig`) | `bump_last` (`blk.last=q6_K`) | `Δ vs orig` (`z_pair`, chunks) | `% of eq gain` | `bump_first` (`blk.0=q6_K`) `Δ vs orig` | `eq + bump_last` `Δ vs orig` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | WikiText-2 | no | `0.209635` | `0.184991` (`-11.76%`) | **`0.171876`** | **`-18.01%`** (`-26.86`, `64/64`) | `153.2%` | `-0.87%` | `-14.56%` |
| Llama-3.1-8B | Python code | no | `0.139145` | `0.128819` (`-7.42%`) | **`0.116858`** | **`-16.02%`** (`-18.83`, `64/64`) | `215.8%` | `-1.48%` | `-10.59%` |
| Llama-3.1-8B | WikiText-2 | yes | `0.194994` | `0.158284` (`-18.83%`) | **`0.151411`** | **`-22.35%`** (`-20.15`, `64/64`) | `118.7%` | `-1.01%` | `-21.02%` |
| Llama-3.1-8B | Python code | yes | `0.129182` | `0.115050` (`-10.94%`) | **`0.107227`** | **`-17.00%`** (`-14.28`, `64/64`) | `155.4%` | `-2.58%` | `-13.49%` |
| Qwen2.5-7B | WikiText-2 | no | `0.194693` | `0.153576` (`-21.12%`) | **`0.149793`** | **`-23.06%`** (`-23.08`, `64/64`) | `109.2%` | `-0.44%` | `-23.74%` |
| Qwen2.5-7B | Python code | no | `0.086801` | `0.066817` (`-23.02%`) | **`0.061152`** | **`-29.55%`** (`-18.66`, `64/64`) | `128.3%` | `-0.04%` | `-29.63%` |
| Qwen2.5-7B | WikiText-2 | yes | `0.176486` | `0.120609` (`-31.66%`) | **`0.116083`** | **`-34.23%`** (`-19.51`, `64/64`) | `108.1%` | `-0.14%` | `-33.89%` |
| Qwen2.5-7B | Python code | yes | `0.084400` | `0.050681` (`-39.95%`) | **`0.047288`** | **`-43.97%`** (`-17.34`, `64/64`) | `110.1%` | `-0.29%` | `-44.11%` |

1. **Single-layer `blk.last.ffn_down=q6_K` beats full `down_l2_eq` in `8/8` comparisons** (`108.1%–215.8%` of `down_l2_eq`'s KLD reduction, `64/64` chunks lower than `orig` in every cell, paired `z = -14.28` to `-26.86`).
2. **Depth concentration:** The identical-byte first-layer control (`blk.0.ffn_down=q6_K`) recovers only `0.1%–15.2%` of `blk.last`'s reduction (`-0.04%` to `-2.58%` vs. `orig`).
3. **No additive stacking:** Applying `down_l2_eq` on top of `blk.last=q6_K` beats `blk.last=q6_K` alone by $\ge 2\text{ SE}$ in **`0/8`** comparisons (within `0.44 SE` on `Qwen2.5-7B`; **worse** on `Llama-3.1-8B` in `4/4` comparisons by `+1.7%` to `+6.5%`).

### B. Experiment 2: Per-Layer Grafts (Last-5-Only & Layer-1 Super-Weight Skip)

| Model | Quant | Corpus | imatrix | Arm | `orig` KLD | Full `down_l2_eq` (`Δ`) | Graft KLD (`Δ vs orig`) | `Δ vs eq` | Paired `z` vs `orig` |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | `Q3_K_S` | WikiText-2 | no | `last5` (`blk.27..31`) | `0.209635` | `0.184991` (`-11.76%`) | **`0.176095`** (`-16.00%`) | **`-4.81%`** | `-21.31` |
| Llama-3.1-8B | `Q3_K_S` | Python code | no | `last5` (`blk.27..31`) | `0.139145` | `0.128819` (`-7.42%`) | **`0.120980`** (`-13.05%`) | **`-6.09%`** | `-15.00` |
| Llama-3.1-8B | `Q3_K_S` | WikiText-2 | yes | `last5` (`blk.27..31`) | `0.194994` | `0.158284` (`-18.83%`) | **`0.155431`** (`-20.29%`) | **`-1.80%`** | `-18.38` |
| Llama-3.1-8B | `Q3_K_S` | Python code | yes | `last5` (`blk.27..31`) | `0.129182` | `0.115050` (`-10.94%`) | **`0.110368`** (`-14.56%`) | **`-4.07%`** | `-12.40` |
| Qwen2.5-7B | `Q3_K_S` | WikiText-2 | no | `last5` (`blk.23..27`) | `0.194693` | `0.153576` (`-21.12%`) | `0.153818` (`-20.99%`) | `+0.16%` | `-20.48` |
| Qwen2.5-7B | `Q3_K_S` | Python code | no | `last5` (`blk.23..27`) | `0.086801` | `0.066817` (`-23.02%`) | `0.066190` (`-23.75%`) | `-0.94%` | `-15.39` |
| Qwen2.5-7B | `Q3_K_S` | WikiText-2 | yes | `last5` (`blk.23..27`) | `0.176486` | `0.120609` (`-31.66%`) | `0.119821` (`-32.11%`) | `-0.65%` | `-17.89` |
| Qwen2.5-7B | `Q3_K_S` | Python code | yes | `last5` (`blk.23..27`) | `0.084400` | `0.050681` (`-39.95%`) | `0.050877` (`-39.72%`) | `+0.39%` | `-15.69` |
| Llama-3.1-8B | `Q4_K_M` | WikiText-2 | no | `skip_l1` | `0.028119` | `0.029158` (`+3.70%`) | `0.028336` (`+0.77%`) | `-2.82%` | `+0.62` |
| Llama-3.1-8B | `Q4_K_M` | Python code | no | `skip_l1` | `0.016739` | `0.017542` (`+4.80%`) | `0.016769` (`+0.18%`) | `-4.41%` | `+0.11` |
| Llama-3.1-8B | `Q4_K_M` | WikiText-2 | yes | `skip_l1` | `0.024814` | `0.026091` (`+5.15%`) | `0.025564` (`+3.02%`) | `-2.02%` | `+1.65` |
| Llama-3.1-8B | `Q4_K_M` | Python code | yes | `skip_l1` | `0.014600` | `0.014949` (`+2.39%`) | `0.014477` (`-0.84%`) | `-3.16%` | `-0.97` |
| Llama-3.1-8B | `Q2_K` | WikiText-2 | no | `skip_l1` | `0.400943` | `0.393515` (`-1.85%`) | `0.379242` (`-5.41%`) | `-3.63%` | `-7.95` |
| Llama-3.1-8B | `Q2_K` | Python code | no | `skip_l1` | `0.329494` | `0.327859` (`-0.50%`) | `0.317879` (`-3.53%`) | `-3.04%` | `-5.03` |
| Llama-3.1-8B | `Q2_K` | WikiText-2 | yes | `skip_l1` | `0.317469` | `0.292436` (`-7.89%`) | `0.289497` (`-8.81%`) | `-1.01%` | `-10.51` |
| Llama-3.1-8B | `Q2_K` | Python code | yes | `skip_l1` | `0.244385` | `0.242114` (`-0.93%`) | `0.235855` (`-3.49%`) | `-2.59%` | `-4.30` |

- **Last-5-only carries the entire gain:** Restricting `down_l2_eq` to the last 5 layers (`0.00 MiB`) recovers **`99.4%–103.1%`** of full `down_l2_eq`'s gain on `Qwen2.5-7B` and **`107.8%–175.9%`** on `Llama-3.1-8B` (beating full `down_l2_eq` `4/4`).
- **Llama's Layer-1 super weight explains the `Q4_K_M` regression:** Skipping `blk.1` (`skip_l1`; `skip_l0_1` gives nearly identical numbers) eliminates the `Q4_K_M` regression (all `4/4` within `0.82` unpaired SE of `orig`) and improves `Llama Q2_K` by `+3.0–3.7 pp` in `3/4` comparisons.

---

## 6. Track 2d (Part 2A): Offline Residual-Stream Hadamard Rotation (`R1`) Fails `48/48`

Raw data: [part_c_part2_linalg.json](part_c_part2_linalg.json) | Script: [part_c_part2_hadamard.py](../part_c_part2_hadamard.py)

We tested whether offline QuaRot-style global residual rotation (`R1`) improves weight-only GGUF k-quants (`Q2_K`, `Q3_K_S`, `Q4_K_M`, plain and `imatrix`, alone and combined with `down_l2_eq`):
- **Exactness verified:** After folding all `RMSNorm` scales into downstream weights and applying $H_{4096}/\sqrt{4096}$ (Walsh–Hadamard on `Llama-3.1-8B`, orthogonality error `0.0`) or $(H_{28} \otimes H_{128})/\sqrt{3584}$ (Paley–Sylvester on `Qwen2.5-7B`, orthogonality error `7.57e-14`), `FP32` mean KL was `9.25e-12` nats (`Llama`) and `5.51e-12` nats (`Qwen`) with `100.0%` Top-1 agreement; exported `BF16` GGUF WikiText-2 KLD was `0.000108–0.000118` nats (`99.34–99.38%` Top-1).
- **Outlier suppression worked as intended on activations and weights:** Residual-stream excess kurtosis collapsed from `21–358` down to `~0.0` across layers, and `Llama-3.1-8B` Layer 1's super weight `W_down[788, 2427]` shrank **`59.3×`** (`-0.6055 → -0.0102`).
- **Quantization outcome — `48/48` regressions:**

| Model | Corpus | Quant | imatrix | `orig` KLD | `R1` KLD (`Δ vs orig`, `z_pair`) | `R1 + down_l2_eq` KLD (`Δ vs orig`, `z_pair`) |
|---|---|---|---|---:|---:|---:|
| Llama-3.1-8B | WikiText-2 | `Q2_K` | no | `0.400943` | `0.585597` (`+46.05%`, `+26.71`) | `0.842226` (`+110.06%`, `+24.70`) |
| Llama-3.1-8B | WikiText-2 | `Q3_K_S` | no | `0.209635` | `0.480789` (`+129.35%`, `+26.90`) | `0.589389` (`+181.15%`, `+29.90`) |
| Llama-3.1-8B | WikiText-2 | `Q4_K_M` | no | `0.028119` | `0.044074` (`+56.74%`, `+7.71`) | `0.044010` (`+56.51%`, `+8.18`) |
| Llama-3.1-8B | WikiText-2 | `Q2_K` | yes | `0.317469` | `0.353896` (`+11.47%`, `+6.96`) | `0.352096` (`+10.91%`, `+6.70`) |
| Llama-3.1-8B | WikiText-2 | `Q3_K_S` | yes | `0.194994` | `0.286616` (`+46.99%`, `+12.92`) | `0.284828` (`+46.07%`, `+12.15`) |
| Llama-3.1-8B | WikiText-2 | `Q4_K_M` | yes | `0.024814` | `0.040956` (`+65.05%`, `+5.90`) | `0.041648` (`+67.84%`, `+6.76`) |
| Llama-3.1-8B | Python code | `Q2_K` | no | `0.329494` | `0.513163` (`+55.74%`, `+14.95`) | `0.663267` (`+101.30%`, `+15.63`) |
| Llama-3.1-8B | Python code | `Q3_K_S` | no | `0.139145` | `0.416228` (`+199.13%`, `+13.51`) | `0.595064` (`+327.66%`, `+14.88`) |
| Llama-3.1-8B | Python code | `Q4_K_M` | no | `0.016739` | `0.024467` (`+46.17%`, `+13.81`) | `0.024773` (`+48.00%`, `+16.09`) |
| Llama-3.1-8B | Python code | `Q2_K` | yes | `0.244385` | `0.308749` (`+26.34%`, `+10.45`) | `0.303000` (`+23.98%`, `+12.37`) |
| Llama-3.1-8B | Python code | `Q3_K_S` | yes | `0.129182` | `0.238981` (`+85.00%`, `+12.27`) | `0.240950` (`+86.52%`, `+11.94`) |
| Llama-3.1-8B | Python code | `Q4_K_M` | yes | `0.014600` | `0.022855` (`+56.54%`, `+16.09`) | `0.023384` (`+60.16%`, `+15.74`) |
| Qwen2.5-7B | WikiText-2 | `Q2_K` | no | `0.430459` | `0.511663` (`+18.86%`, `+10.26`) | `0.500814` (`+16.34%`, `+9.03`) |
| Qwen2.5-7B | WikiText-2 | `Q3_K_S` | no | `0.194693` | `0.246869` (`+26.80%`, `+9.86`) | `0.231143` (`+18.72%`, `+7.85`) |
| Qwen2.5-7B | WikiText-2 | `Q4_K_M` | no | `0.032553` | `0.047789` (`+46.80%`, `+7.70`) | `0.047905` (`+47.16%`, `+8.11`) |
| Qwen2.5-7B | WikiText-2 | `Q2_K` | yes | `0.261229` | `0.379263` (`+45.18%`, `+20.21`) | `0.378519` (`+44.90%`, `+20.54`) |
| Qwen2.5-7B | WikiText-2 | `Q3_K_S` | yes | `0.176486` | `0.200855` (`+13.81%`, `+3.99`) | `0.202901` (`+14.97%`, `+4.09`) |
| Qwen2.5-7B | WikiText-2 | `Q4_K_M` | yes | `0.024430` | `0.048311` (`+97.75%`, `+11.96`) | `0.047765` (`+95.52%`, `+12.02`) |
| Qwen2.5-7B | Python code | `Q2_K` | no | `0.230050` | `0.342575` (`+48.91%`, `+16.86`) | `0.329402` (`+43.19%`, `+14.89`) |
| Qwen2.5-7B | Python code | `Q3_K_S` | no | `0.086801` | `0.127154` (`+46.49%`, `+14.63`) | `0.116382` (`+34.08%`, `+11.14`) |
| Qwen2.5-7B | Python code | `Q4_K_M` | no | `0.011539` | `0.018287` (`+58.48%`, `+18.23`) | `0.017897` (`+55.10%`, `+17.15`) |
| Qwen2.5-7B | Python code | `Q2_K` | yes | `0.122346` | `0.250994` (`+105.15%`, `+22.11`) | `0.249362` (`+103.82%`, `+21.44`) |
| Qwen2.5-7B | Python code | `Q3_K_S` | yes | `0.084400` | `0.101774` (`+20.59%`, `+6.10`) | `0.099545` (`+17.94%`, `+5.48`) |
| Qwen2.5-7B | Python code | `Q4_K_M` | yes | `0.008527` | `0.018334` (`+115.01%`, `+18.97`) | `0.018548` (`+117.52%`, `+18.41`) |

**Root cause ("Gaussian Noise-Floor Trap"):** In weight-only `W2/3/4A16` with per-sub-block scales and diagonal `imatrix`, rotating `x → Q x` (1) destroys `imatrix` diagonal anisotropy (e.g., `Qwen2.5-7B` `ffn_gate/up` `max/median` drops **`42,994 → 8.4`**, CV `8.69 → 0.38`; `Llama-3.1-8B` `attn_q/k/v` `max/median` drops **`17,708 → 4.5`**, CV `3.40 → 0.25`), completely erasing `imatrix`'s `Q4_K_M` gain on Qwen (`R1 plain 0.0478` vs. `R1 imat 0.0483`); (2) folds lossless `FP32` `RMSNorm` scales into quantized weight rows; and (3) smears Llama Layer 1's localized super weight out of a single sub-block into all `4,096` rows (`8.95×` higher weighted MSE).

---

## 7. Track 2e (Part 2B & Part 3): Hessian-Weighted SVD-LoRA Falsification, True Frontier (`IQ3_S` / `Q4_K_M`), Counter-Shift Bug, & Throughput

Raw data: [part_c_part2_linalg.json](part_c_part2_linalg.json), [part_c_part3_pareto.json](part_c_part3_pareto.json) | Scripts: [part_c_part2_svd_lora.py](../part_c_part2_svd_lora.py), [part_c_part3_pareto.py](../part_c_part3_pareto.py)

### A. Initial `Q3_K_S` Result & Part 3.1 Ablations (`Llama-3.1-8B Q3_K_S + imatrix`)

Extracting a division-free activation-weighted rank-16 LoRA residual (`B = U_r^T E`, `A = U_r`, `l1_last5 r=16`, `+3.38 MiB`, loaded via unmodified `llama.cpp --lora`) cut `Llama-3.1-8B Q3_K_S + imat` Mean KLD by **`-30.39%` Wiki / `-29.18%` Code** (`64/64` chunks). Part 3.1's ablations isolated what drove that gain:

| Arm (`Llama-3.1-8B Q3_K_S + imat`) | Wiki KLD (`Δ vs orig`, `z_pair`) | Code KLD (`Δ vs orig`, `z_pair`) | Finding |
|---|---:|---:|---|
| Base `Q3_K_S + imat` | `0.194994` | `0.129182` | Reference |
| `arm_b1_weighted_l1_last5_r16` (`+3.38 MiB`) | `0.135740` (`-30.39%`, `-23.75`) | `0.091486` (`-29.18%`, `-18.31`) | Full diagonal-Hessian weighted SVD |
| `l1_last5_unweighted_r16` | `0.192224` (`-1.42%`, `-14.81`) | `0.128091` (`-0.84%`, `-5.10`) | **Diagonal Hessian drives `21–35×` of gain** |
| `l1_last5_sparse_col16` (`0.11%` of `14,336` cols) | `0.135929` (`-30.29%`, `-23.64`) | `0.091706` (`-29.01%`, `-18.16`) | **Matches full SVD to `99.4%–99.7%`** |
| `l1_last5_tikhonov_r16` | `0.135769` (`-30.37%`, `-23.78`) | `0.091508` (`-29.16%`, `-18.33`) | Identical to division-free B1 |
| `blk31_only_r16` (`+0.56 MiB`) | `0.157233` (`-19.37%`, `-18.36`) | `0.110980` (`-14.09%`, `-12.90`) | Single final layer accounts for `~50–64%` |

### B. Part 3.2: True Pareto Frontier on `IQ3_S` and `Q4_K_M` (Both Models)

Testing against the actual `llama.cpp` Pareto frontier (`IQ3_S`, `IQ3_M`, `Q3_K_M`, `Q4_K_M`, and equal-byte native `--tensor-type` / `--target-size` allocations; `IQ3_S` dequantizer verified bit-for-bit against `libggml-base.so`, `max_abs = 0.0`) overturned the LoRA hypothesis and uncovered a clean native-quantization win:

| Model | Method | Total MiB (`Δ MiB`) | Wiki KLD (`Δ vs Base`) | Code KLD (`Δ vs Base`) | Pareto (Wiki / Code) |
|---|---|---:|---:|---:|---|
| **Llama-3.1-8B** | `IQ3_S (base)` | `3511.7` (`+0.0`) | `0.09733` | `0.06906` | Yes / Yes |
| | `IQ3_S + SVD-B1 (top6 / all32 r=16)` | `+3.4 / +18.0` | `0.09735` (`+0.02%`) / `0.10035` (`+3.10%`) | `0.06908` (`+0.03%`) / `0.07134` (`+3.31%`) | No / No |
| | **`IQ3_S + native_top1_q4k`** (`L31=q4_K`) | **`3519.2` (`+7.5`)** | **`0.09433` (`-3.08%`)** | **`0.06607` (`-4.33%`)** | **Yes / Yes** |
| | **`IQ3_S + native_top3_q4k`** (`L31/30/29=q4_K`) | **`3534.1` (`+22.3`)** | **`0.09320` (`-4.25%`)** | **`0.06532` (`-5.41%`)** | **Yes / No** |
| | `IQ3_S + native_target_size` *(global DP)* | `3529.9` (`+18.2`) | `0.09461` (`-2.80%`) | **`0.05894` (`-14.66%`)** | No / Yes |
| | `IQ3_M (base)` *(native ref)* | `3609.5` (`+97.8`) | `0.09379` (`-3.64%`) | `0.06367` (`-7.81%`) | No / No |
| | `Q4_K_M (base)` | `4692.8` (`+0.0`) | `0.02481` | `0.01460` | Yes / Yes |
| | `Q4_K_M + SVD-B1 (all32 r=16)` | `4710.8` (`+18.0`) | `0.02400` (`-3.28%`) | `0.01411` (`-3.33%`) | Yes / Yes *(slow)* |
| | **`Q4_K_M + native_target_size`** *(global DP)* | **`4710.9` (`+18.1`)** | **`0.01961` (`-20.96%`)** | **`0.01124` (`-23.02%`)** | **Yes / Yes** |
| **Qwen2.5-7B** | `IQ3_S (base)` | `3337.1` (`+0.0`) | `0.09856` | `0.03593` | Yes / Yes |
| | `IQ3_S + SVD-B1 (top6 / all28 r=16)` | `+4.1 / +19.3` | `0.09778` (`-0.80%`) / `0.09837` (`-0.19%`) | `0.03561` (`-0.89%`) / `0.03567` (`-0.71%`) | Yes / Yes *(top6)* |
| | **`IQ3_S + native_top1_q4k`** (`L27=q4_K`) | **`3345.7` (`+8.6`)** | **`0.09500` (`-3.61%`)** | **`0.03239` (`-9.85%`)** | **Yes / Yes** |
| | **`IQ3_S + native_top2_q4k`** (`L27/26=q4_K`) | **`3354.3` (`+17.2`)** | **`0.09380` (`-4.83%`)** | **`0.03199` (`-10.95%`)** | **Yes / Yes** |
| | `IQ3_S + native_target_size` *(global DP)* | `3356.0` (`+18.9`) | `0.09650` (`-2.09%`) | `0.03879` (`+7.98%` OOD) | No / No |
| | `IQ3_M (base)` *(native ref)* | `3408.4` (`+71.4`) | `0.09679` (`-1.80%`) | `0.03707` (`+3.19%`) | No / No |
| | `Q4_K_M (base)` | `4466.1` (`+0.0`) | `0.02443` | `0.00853` | Yes / Yes |
| | `Q4_K_M + native_unprom_top2_q5k` | `4482.3` (`+16.2`) | `0.02405` (`-1.56%`) | `0.00832` (`-2.46%`) | Yes / Yes |
| | `Q4_K_M + native_target_size` *(global DP)* | `4484.9` (`+18.9`) | `0.02229` (`-8.76%`) | `0.00921` (`+7.97%` OOD) | Yes / No |

- **Why `IQ3_S` eliminates SVD-LoRA's `Q3_K_S` win:** On `Llama L31 col 13336`, `IQ3_S`'s non-linear codebook reduces squared quantization error **`14.8×`** relative to `Q3_K_S` (`||E||` `0.0788 → 0.0205`, shrinkage bias `+5.47% → +0.06%`).
- **Actionable `IQ3_S` Pareto win:** Promoting `1–3` high-error `ffn_down` layers (`iq3_s → q4_K`, `+7.5–22.3 MiB`, `0%` GPU overhead) **beats `IQ3_M` (`+71.4–97.8 MiB`) on both models at `4–8×` fewer bytes**, without `--target-size`'s `+7.98%` OOD Code regression on `Qwen2.5-7B`.
- **Upstream `llama-quantize` `i_ffn_down % 3` counter-shift bug (`Q4_K_M`):** Passing a single `--tensor-type blk.26.ffn_down=q6_K` override skips incrementing `llama-quantize`'s internal `i_ffn_down % 3` counter, silently shifting which downstream `ffn_down` layers receive `Q6_K` vs. `Q4_K` unless all `ffn_down` tensors are pinned explicitly (as implemented in `part_c_part3_pareto.py`).

### C. Part 3.3: GPU & CPU `--lora` Throughput Benchmarks (`Llama-3.1-8B`)

Measured on `1× RTX 3090` (`-ngl 99 -fa on`) and `16`-thread CPU (`-ngl 0 -t 16`) via `llama-completion` (`5` repetitions each; `pp512` prompt processing and `tg128` token generation):

| Quant | Device | LoRA Config (`MiB`) | Base `pp512` (t/s) | LoRA `pp512` (`Δ`) | Base `tg128` (t/s) | LoRA `tg128` (`Δ`) |
|---|---|---|---:|---:|---:|---:|
| `IQ3_S` | GPU (`RTX 3090`) | `top6 r=16` (`3.38`) | `3555.8` | `2691.0` (`-24.3%`) | `64.14` | `53.97` (`-15.9%`) |
| `IQ3_S` | GPU (`RTX 3090`) | `all32 r=16` (`18.00`) | `3555.8` | `2532.7` (`-28.8%`) | `64.14` | `51.79` (`-19.2%`) |
| `Q4_K_M` | GPU (`RTX 3090`) | `top6 r=16` (`3.38`) | `3654.5` | `2444.2` (`-33.1%`) | `63.72` | `55.85` (`-12.3%`) |
| `Q4_K_M` | GPU (`RTX 3090`) | `all32 r=16` (`18.00`) | `3654.5` | `1938.0` (`-47.0%`) | `63.72` | `56.08` (`-12.0%`) |
| `IQ3_S` | CPU (`16` threads) | `top6 r=16` (`3.38`) | `307.9` | `299.9` (`-2.6%`) | `20.30` | `20.07` (`-1.2%`) |
| `IQ3_S` | CPU (`16` threads) | `all32 r=16` (`18.00`) | `307.9` | `296.9` (`-3.6%`) | `20.30` | `19.89` (`-2.0%`) |
| `Q4_K_M` | CPU (`16` threads) | `top6 r=16` (`3.38`) | `212.6` | `215.2` (`+1.2%`) | `21.50` | `20.78` (`-3.4%`) |
| `Q4_K_M` | CPU (`16` threads) | `all32 r=16` (`18.00`) | `212.6` | `211.2` (`-0.6%`) | `21.50` | `20.25` (`-5.8%`) |

On GPU, enabling `--lora` for even `6` layers (`3.38 MiB`) imposes a fixed `+2.2–2.9 ms/tok` CUDA dispatch tax (`-12.3%` to `-15.9%` `tg128`, `-24.3%` to `-33.1%` `pp512`), whereas expanding from `6 → 32` layers adds only `0.0–0.8 ms/tok`. Native `--tensor-type` promotions incur `0%` dispatch tax.
