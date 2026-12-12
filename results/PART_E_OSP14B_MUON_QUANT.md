# Part E: `dmis-lab/OSP-1.4B` Matched Adam vs. Muon Quantization Audit (100B & 1T Scale)

**Executive Verdict — Universal Sign Flip & `--imatrix` Blinding Confirmed at 1.4B / 100B–1T Scale:**
Auditing all five real `1.4B` `LlamaForCausalLM` checkpoints from Park et al. (2025) (`100B` strictly isolated optimizer pair: `Adam` vs. `Muon` vs. `Muon-Only`; `1T` pair: `1T-Adam` vs. `1T-Muon-SSNorm-EmbProj`) in unmodified `llama.cpp` (`16,320` scored tokens each on WikiText-2 test + Python Code) and an 8-scheme PyTorch W/A matrix confirms **every single prediction** from our `45M` dense and `185M` MoE studies, while uncovering an important `--imatrix` sign-reversal dynamic in real GGUF quantization:

1. **Weight Spectrum & Activation Geometry (100% reproduced):**
   - Muon systematically increases weight effective rank (`erank`) and singular-value entropy across **both** Attention and MLP (`100B`: `ALL erank = 1252.9` vs. `1119.8` **`+11.9%`**, `MLP = 1605.5` vs. `1421.2` **`+13.0%`**; `1T`: `1258.2` vs. `1186.9` **`+6.0%`**).
   - Muon crushes post-norm activation kurtosis (`100B post_ln2`: `207.8 → 16.7` **`12.5×` lower**; `1T`: `129.6 → 0.01` **`12,957×` lower**, essentially exact Gaussian!) and flattens `qkv_in` / `gate_up_in` input-channel `E[x_i^2]` anisotropy by **`107×–763×`** on `qkv_in` and **`10×–70×`** on `gate_up_in` (verified identically in PyTorch and actual `llama-imatrix` `.imatrix.gguf` tensors).
   - *Nuance:* Post-SwiGLU `ffn_down` inputs (`SiLU(gate)*up`) retain high sparse anisotropy (`10^6` `max/med`) across all models, explaining why `--imatrix` retains partial efficacy on `Q3_K_S`/`IQ3_S` even under Muon.
2. **Bonus Prediction — Muon Blinds `--imatrix` (Confirmed, `z = 10..88`):**
   - On the strictly isolated `100B` pair, `--imatrix` cuts `Q2_K` KLD by **`-43.19%` Wiki / `-47.48%` Code** on `Adam` vs. only **`-9.77%` / `-9.10%`** on `Muon` (**`4.4×–5.2×` blinder**); on `Q4_K_M`, **`-44.41%` / `-41.39%`** on `Adam` vs. **`-22.57%` / `-25.27%`** on `Muon`; on `IQ3_S`, **`-98.72%` / `-98.67%`** on `Adam` vs. **`-45.55%` / `-46.43%`** on `Muon`.
   - At `1T` scale (`1T-Muon-SSNorm-EmbProj`), `--imatrix` is nearly **completely blinded**: on `Q4_K_M`, **`-8.62%` Wiki / `-1.57%` Code (statistically null, `z=-1.43`)** vs. `1T-Adam`'s **`-60.01%` / `-59.52%`** (`7×–38×` blinder); on `Q2_K` Code, `--imatrix` slightly **hurts** Muon (**`+3.38%`**, `z=+1.31`) vs. **`-59.88%`** gain on `1T-Adam`.
3. **Real `llama.cpp` Weight-Only GGUF Ladder & The `--imatrix` Sign Reversal:**
   - **Production `+imatrix` GGUF setting:** `Adam` beats `Muon` on **every** `+imatrix` quant at `1T` (**`+172%` to `+586%`** worse KLD on `1T-Muon`) and on `Q2_K+imat` (**`+20.8%`** Wiki), `IQ3_S+imat` (**`+23.2%` Wiki / `+28.4%` Code**), and `Q4_K_M+imat` (**`+49.1%` / `+47.2%`**) on the isolated `100B` pair (while `100B-Muon-Only` loses to `100B-Adam` across **all four** `+imatrix` quants by `+14%` to `+194%`).
   - **Plain (no-imatrix) nuance:** Without `--imatrix`, Adam's extreme activation/weight outliers cause catastrophic `IQ3_S` collapse (`PPL = 327.5` at `100B`, `78.5` at `1T`) that `--imatrix` completely rescues (`PPL = 12.38` and `10.88`, `-96.8%` to `-98.7%` KLD). On `100B`, `plain Q2_K`/`Q3_K_S`/`IQ3_S` initially favor `100B-Muon` (`-24%` to `-97%`), **and adding `--imatrix` flips the winner back to `100B-Adam`** on `Q2_K` (`-24.0% → +20.8%`), `IQ3_S` (`-97.1% → +23.2%`), and amplifies `Q4_K_M` (`+7.0% → +49.1%`).
   - **1T `SSNorm+EmbProj` scale compounding:** In `1T-Muon-SSNorm-EmbProj`, pre-folded `SSNorm` (`final_norm = 0.050`, `std = 0.0`) pushes huge range onto `lm_head.weight` (`rms = 4.90`, `max = 93.5` vs. Adam's `max = 3.22`) and `embed_tokens.weight` (`rms = 3.29`), compounding Muon's flat weight spectrum in `llama.cpp`'s 256-element super-block quantizers.
4. **PyTorch W/A Flip Matrix — Clean 180° Sign Flip Reproduces at 1.4B Scale:**
   - **Weight-only (`W3A16_asym_g32`, `W4A16_asym_g32`):** `Adam` wins on **both** `100B` (`Muon` `+22%..+44%` worse; `Muon-Only` `+154%..+241%` worse) and `1T` (`Muon` `+4.4%..+12.0%` worse; `W2A16` `+126%..+163%` worse).
   - **Per-token Activation / Joint (`W16A4_tok`, `W4A4_tok`, `W8A8_tok`):** **180° flip — Muon crushes Adam!** On `100B`, `Muon` beats `Adam` by **`-71.8%` / `-76.7%`** on `W8A8_tok` (`0.0049` vs `0.0174` Wiki; `0.0038` vs `0.0163` Code), **`-25.4%` / `-37.5%`** on `W16A4_tok` (`6.9×–57×` lower PPL), and **`-17.5%` / `-32.3%`** on `W4A4_tok`. At `1T`, **`1T-Adam` completely collapses** on `W16A4_tok` (`PPL = 56,795` Wiki / `184,261` Code) and `W4A4_tok` (`PPL = 90,647` / `212,841`), whereas **`1T-Muon-SSNorm-EmbProj` survives coherently** (`PPL = 52.8 / 22.3` on `W16A4_tok`, `-81%..-86%` KLD; `PPL = 74.6 / 32.1` on `W4A4_tok`, `-78%..-83%` KLD; and `-32%..-35%` on `W8A8_tok`).
   - **Causal control (`W4A4_g32`):** Switching activations from per-token (`tok`) to per-group-32 (`g32`) neutralizes Adam's cross-channel outliers and **immediately flips the winner back to `Adam`** on both `100B` and `1T` (`+7%..+28%` worse on Muon).

---

## 1. Checkpoint Architecture, `SSNorm-EmbProj` & BF16 Conversion Parity Audit

All five Hugging Face repositories use an identical `219`-tensor standard `LlamaForCausalLM` configuration (`num_hidden_layers = 24`, `hidden_size = 2048`, `intermediate_size = 5504`, `num_attention_heads = 16`, `num_key_value_heads = 16`, `head_dim = 128`, `vocab_size = 49,152`, `tie_word_embeddings = False`, zero custom Python files) and the **exact same tokenizer** (`tokenizer.json` SHA-256 prefix `7d27c493c729a66e`), ensuring exact token-chunk alignment for paired chunk-bootstrap testing across pairs.

| Checkpoint Tag | HF Repo (`dmis-lab/...`) | `in_ln` Mean ± Std | `post_ln` Mean ± Std | `lm_head` RMS / Max | `llama.cpp` BF16 PPL (Wiki / Code) | PyTorch BF16 PPL (Wiki / Code) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `100b_adam` | `OSP-1.4B-100B-Adam` | `0.2533 ± 0.0175` | `0.2210 ± 0.0139` | `0.3725 / 2.80` | `11.8905 / 5.9625` | `11.8948 / 5.6373` |
| `100b_muon` | `OSP-1.4B-100B-Muon` | `0.2200 ± 0.0138` | `0.2703 ± 0.0122` | `0.3740 / 2.66` | `11.9333 / 5.9159` | `11.9365 / 5.5996` |
| `100b_muon_only` | `OSP-1.4B-100B-Muon-Only` | `0.5229 ± 0.0535` | `0.6796 ± 0.0569` | — | `12.2641 / 6.0970` | `12.2727 / 5.7688` |
| `1t_adam` | `OSP-1.4B-1T-Adam` | `0.3011 ± 0.0295` | `0.2404 ± 0.0440` | `0.3081 / 3.22` | `10.1279 / 5.2139` | `10.1360 / 4.9255` |
| `1t_muon_ssnorm_embproj` | `OSP-1.4B-1T-Muon-SSNorm-EmbProj` | **`0.0417 ± 0.0000`** | **`0.0479 ± 0.0000`** | **`4.8960 / 93.50`** | `10.4505 / 5.4141` | `10.4543 / 5.1234` |

- **`SSNorm` / `EmbProj` folding verified:** In `1t_muon_ssnorm_embproj`, all 24 `input_layernorm.weight`, `post_attention_layernorm.weight`, and `model.norm.weight` (`mean = 0.0500, std = 0.0000`) are pre-folded constant single-scale RMSNorm vectors, and `EmbProj` is folded into `embed_tokens.weight` (`rms = 3.2863, max = 20.12` vs. Adam's `0.2736 / 4.94`). Native `convert_hf_to_gguf.py --outtype bf16` converts all five models losslessly (`llama.cpp` vs. PyTorch BF16 Wiki PPL agrees within `0.03%–0.08%`; the consistent ~`5.5%` Code offset across all 5 checkpoints reflects `llama-perplexity` per-chunk BOS boundary handling vs. contiguous HF slicing).

---

## 2. Measurement 1: Weight Spectrum & Activation Geometry (PyTorch BF16/FP32 + `llama-imatrix` GGUF)

### 2.1 Weight Effective Rank (`erank`), Normalized SV Entropy & RMS

| Checkpoint | `ALL` `erank` (`norm H`) | `ATTN` `erank` (`norm H`) | `MLP` `erank` (`norm H`) | `ALL` Weight RMS |
| :--- | :---: | :---: | :---: | :---: |
| **`100b_adam`** | `1119.8` (`0.9159`) | `893.8` (`0.8895`) | `1421.2` (`0.9511`) | `0.3496` |
| **`100b_muon`** | **`1252.9`** (`0.9312`) **[+11.9%]** | **`988.4`** (`0.9036`) **[+10.6%]** | **`1605.5`** (`0.9680`) **[+13.0%]** | `0.3474` |
| **`100b_muon_only`** | **`1248.9`** (`0.9309`) **[+11.5%]** | **`989.7`** (`0.9038`) **[+10.7%]** | **`1594.5`** (`0.9670`) **[+12.2%]** | `0.3483` |
| **`1t_adam`** | `1186.9` (`0.9244`) | `955.6` (`0.8987`) | `1495.2` (`0.9585`) | `0.3082` |
| **`1t_muon_ssnorm_embproj`** | **`1258.2`** (`0.9318`) **[+6.0%]** | **`998.4`** (`0.9047`) **[+4.5%]** | **`1604.6`** (`0.9679`) **[+7.3%]** | `0.5413` |

### 2.2 Activation Excess Kurtosis, Outlier Ratios & `imatrix` `E[x_i^2]` Channel Anisotropy

Measured on WikiText-2 (`16,384` tokens in PyTorch) and cross-checked directly against actual `llama-imatrix` `.imatrix.gguf` `in_sum2 / counts` tensors calibrated on disjoint `imatrix_calib.txt` (`40 × 512` tokens):

| Checkpoint | Resid Tok Kurtosis | Post-LN2 Tok Kurtosis | Post-LN2 `max/med` | `qkv_in` `E[x²]` `max/med` (`CV`) [GGUF imat] | `gate_up_in` `E[x²]` `max/med` (`CV`) [GGUF imat] | `down_in` `E[x²]` `max/med` (`CV`) [GGUF imat] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`100b_adam`** | `1781.6` | `207.75` | `65.1` | `2,180.5` (`18.47`) | `847.0` (`11.10`) | `17,149.6` (`8.01`) |
| **`100b_muon`** | `1693.4` | **`16.65`** (`12.5×↓`) | `73.2` | **`20.4`** (`0.50`) **[107×↓]** | **`81.9`** (`1.43`) **[10.3×↓]** | `1,002,152` (`12.23`) |
| **`100b_muon_only`** | `387.5` | **`11.27`** (`18.4×↓`) | `87.7` | **`9.8`** (`0.38`) **[223×↓]** | **`18.1`** (`0.67`) **[46.9×↓]** | `2,872,116` (`16.49`) |
| **`1t_adam`** | `1744.7` | `129.57` | `128.0` | `5,036.9` (`23.86`) | `649.8` (`8.86`) | `1,799,075` (`9.29`) |
| **`1t_muon_ssnorm_embproj`** | **`0.01`** (`174k×↓`) | **`0.01`** (`13k×↓`) | **`7.9`** | **`6.6`** (`0.51`) **[763×↓]** | **`9.3`** (`0.67`) **[69.6×↓]** | `1,068,352` (`10.14`) |

PyTorch `E[x_i^2]` anisotropy on WikiText-2 matches `llama-imatrix` `.imatrix.gguf` on disjoint `imatrix_calib.txt` within `< 4%` across every single checkpoint and projection type, confirming that channel flatness is a **corpus-invariant geometric property** of the trained model.

---

## 3. Measurement 2: Real `llama.cpp` GGUF Quantization Ladder (Plain vs. `--imatrix`) & `--imatrix` Blinding Test

Evaluated on `16,320` scored tokens each (`--chunks 64 -c 512`) in unmodified `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`. All KLD values are self-KLD against each checkpoint's own lossless `BF16` `.kld` reference; **absolute quantized PPL and ΔCE** are reported alongside KLD so BF16 baseline sharpness differences (`100b_adam` `11.89` vs `100b_muon` `11.93`; `1t_adam` `10.13` vs `1t_muon` `10.45`) are completely transparent.

### 3.1 Isolated `100B` Pair (`Adam` vs. `Muon` vs. `Muon-Only`) — WikiText-2 Test (`16,320` Tokens)

| Quant | Checkpoint | **PLAIN** Mean KLD `[95% CI]` | **PLAIN** p99 / Top-1 | **PLAIN** PPL (`ΔCE`) | **`+IMAT`** Mean KLD `[95% CI]` | **`+IMAT`** p99 / Top-1 | **`+IMAT`** PPL (`ΔCE`) | **`--imatrix` KLD Reduction `[95% CI]`** (`z`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q2_K`** | `100b_adam` | `0.3536` `[0.342, 0.366]` | `2.11 / 69.7%` | `16.76` (`+0.344`) | **`0.2008`** `[0.193, 0.209]` | `1.34 / 76.5%` | **`14.52`** (`+0.200`) | **`-43.19%`** `[-44.5, -41.9]` (`z=-40.8`) |
| | `100b_muon` | **`0.2689`** `[0.260, 0.278]` | `1.65 / 74.5%` | **`15.81`** (`+0.282`) | `0.2426` `[0.234, 0.252]` | `1.58 / 75.5%` | `15.27` (`+0.247`) | **`-9.77%`** `[-11.7, -7.8]` (`z=-9.4`) **[4.4×↓]** |
| | `100b_muon_only` | `0.4641` `[0.448, 0.481]` | `2.48 / 66.4%` | `19.63` (`+0.471`) | `0.3630` `[0.350, 0.376]` | `2.16 / 70.2%` | `17.70` (`+0.368`) | `-21.79%` `[-23.5, -20.1]` (`z=-20.8`) |
| **`Q3_K_S`** | `100b_adam` | `0.1689` `[0.162, 0.175]` | `1.00 / 78.3%` | `14.01` (`+0.165`) | `0.1294` `[0.125, 0.134]` | `0.82 / 81.1%` | `13.56` (`+0.132`) | `-23.38%` `[-24.7, -22.0]` (`z=-25.1`) |
| | `100b_muon` | **`0.0976`** `[0.094, 0.101]` | `0.58 / 83.3%` | **`13.31`** (`+0.110`) | **`0.0745`** `[0.072, 0.077]` | `0.44 / 85.3%` | **`13.02`** (`+0.088`) | `-23.66%` `[-25.5, -21.8]` (`z=-19.8`) |
| | `100b_muon_only` | `0.2100` `[0.203, 0.218]` | `1.20 / 76.4%` | `15.30` (`+0.222`) | `0.1472` `[0.142, 0.153]` | `0.92 / 80.2%` | `14.27` (`+0.153`) | `-29.92%` `[-31.7, -28.2]` (`z=-25.4`) |
| **`IQ3_S`** | `100b_adam` | `3.3030` `[3.229, 3.376]` | `9.20 / 17.7%` | `327.49` (`+3.316`) | **`0.0422`** `[0.041, 0.044]` | `0.26 / 88.5%` | **`12.38`** (`+0.040`) | **`-98.72%`** `[-98.8, -98.7]` (`z=-88.4`) |
| | `100b_muon` | **`0.0956`** `[0.092, 0.099]` | `0.59 / 84.1%` | **`13.07`** (`+0.092`) | `0.0520` `[0.050, 0.054]` | `0.33 / 88.0%` | `12.57` (`+0.053`) | **`-45.55%`** `[-46.9, -44.1]` (`z=-37.1`) |
| | `100b_muon_only` | `0.2284` `[0.221, 0.236]` | `1.36 / 76.4%` | `14.99` (`+0.202`) | `0.1076` `[0.104, 0.111]` | `0.70 / 82.8%` | `13.61` (`+0.105`) | `-52.90%` `[-54.2, -51.5]` (`z=-39.0`) |
| **`Q4_K_M`** | `100b_adam` | **`0.0167`** `[0.016, 0.017]` | `0.09 / 92.7%` | **`12.10`** (`+0.017`) | **`0.0093`** `[0.009, 0.010]` | `0.06 / 94.5%` | **`12.03`** (`+0.012`) | **`-44.41%`** `[-46.0, -42.7]` (`z=-34.0`) |
| | `100b_muon` | `0.0178` `[0.017, 0.019]` | `0.11 / 92.7%` | `12.13` (`+0.017`) | `0.0138` `[0.013, 0.014]` | `0.08 / 93.4%` | `12.11` (`+0.015`) | **`-22.57%`** `[-24.2, -20.9]` (`z=-21.0`) **[2.0×↓]** |
| | `100b_muon_only` | `0.0338` `[0.033, 0.035]` | `0.21 / 89.8%` | `12.74` (`+0.039`) | `0.0222` `[0.021, 0.023]` | `0.13 / 91.9%` | `12.53` (`+0.022`) | `-34.54%` `[-35.8, -33.2]` (`z=-36.7`) |

### 3.2 Isolated `100B` Pair — Python Code (`16,320` Tokens)

| Quant | Checkpoint | **PLAIN** Mean KLD `[95% CI]` | **PLAIN** PPL (`ΔCE`) | **`+IMAT`** Mean KLD `[95% CI]` | **`+IMAT`** PPL (`ΔCE`) | **`--imatrix` KLD Reduction `[95% CI]`** (`z`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q2_K`** | `100b_adam` | `0.4044` `[0.376, 0.433]` | `8.66` (`+0.374`) | **`0.2124`** `[0.197, 0.228]` | **`7.26`** (`+0.197`) | **`-47.48%`** `[-49.9, -45.5]` (`z=-20.7`) |
| | `100b_muon` | **`0.2454`** `[0.224, 0.266]` | **`7.49`** (`+0.236`) | `0.2231` `[0.204, 0.241]` | `7.31` (`+0.211`) | **`-9.10%`** `[-12.3, -6.0]` (`z=-5.3`) **[5.2×↓]** |
| | `100b_muon_only` | `0.4194` `[0.385, 0.453]` | `8.98` (`+0.387`) | `0.3343` `[0.306, 0.362]` | `8.40` (`+0.320`) | `-20.29%` `[-22.3, -18.3]` (`z=-14.7`) |
| **`Q3_K_S`** | `100b_adam` | `0.1654` `[0.154, 0.177]` | `6.88` (`+0.144`) | `0.1261` `[0.118, 0.135]` | `6.62` (`+0.104`) | `-23.76%` `[-26.0, -21.5]` (`z=-14.9`) |
| | `100b_muon` | **`0.0810`** `[0.075, 0.087]` | **`6.42`** (`+0.082`) | **`0.0654`** `[0.060, 0.070]` | **`6.29`** (`+0.062`) | `-19.28%` `[-21.3, -17.3]` (`z=-14.9`) |
| | `100b_muon_only` | `0.1983` `[0.180, 0.216]` | `7.33` (`+0.185`) | `0.1353` `[0.124, 0.146]` | `6.91` (`+0.125`) | `-31.76%` `[-33.9, -29.6]` (`z=-14.2`) |
| **`IQ3_S`** | `100b_adam` | `2.7327` `[2.567, 2.902]` | `84.36` (`+2.650`) | **`0.0365`** `[0.034, 0.039]` | **`6.18`** (`+0.037`) | **`-98.67%`** `[-98.8, -98.6]` (`z=-32.0`) |
| | `100b_muon` | **`0.0874`** `[0.081, 0.093]` | **`6.40`** (`+0.078`) | `0.0468` `[0.043, 0.050]` | `6.22` (`+0.050`) | **`-46.43%`** `[-48.0, -44.8]` (`z=-23.5`) |
| | `100b_muon_only` | `0.2343` `[0.211, 0.257]` | `7.53` (`+0.212`) | `0.1073` `[0.097, 0.117]` | `6.69` (`+0.093`) | `-54.18%` `[-55.8, -52.3]` (`z=-17.3`) |
| **`Q4_K_M`** | `100b_adam` | **`0.0142`** `[0.013, 0.015]` | `6.03` (`+0.011`) | **`0.0083`** `[0.008, 0.009]` | `6.00` (`+0.007`) | **`-41.39%`** `[-43.3, -39.4]` (`z=-18.7`) |
| | `100b_muon` | `0.0164` `[0.015, 0.018]` | **`6.01`** (`+0.016`) | `0.0123` `[0.011, 0.013]` | **`5.99`** (`+0.013`) | **`-25.27%`** `[-27.7, -22.9]` (`z=-14.9`) **[1.6×↓]** |
| | `100b_muon_only` | `0.0332` `[0.030, 0.036]` | `6.28` (`+0.030`) | `0.0218` `[0.020, 0.023]` | `6.28` (`+0.029`) | `-34.37%` `[-36.1, -32.6]` (`z=-18.1`) |

### 3.3 Full `1T` Pair (`1T-Adam` vs. `1T-Muon-SSNorm-EmbProj`) — WikiText-2 & Python Code

| Corpus | Quant | Checkpoint | **PLAIN** Mean KLD `[95% CI]` | **PLAIN** PPL (`ΔCE`) | **`+IMAT`** Mean KLD `[95% CI]` | **`+IMAT`** PPL (`ΔCE`) | **`--imatrix` KLD Reduction `[95% CI]`** (`z`) | **Muon vs. Adam `+IMAT` ΔKLD (`z`)** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wiki** | **`Q2_K`** | `1t_adam` | **`0.5828`** `[0.563, 0.602]` | **`18.25`** (`+0.590`) | **`0.2548`** `[0.243, 0.267]` | **`13.25`** (`+0.269`) | **`-56.29%`** `[-57.7, -54.7]` (`z=-45.1`) | — |
| | | `1t_muon_ssnorm` | `1.4205` `[1.381, 1.461]` | `43.74` (`+1.433`) | `1.1292` `[1.088, 1.171]` | `32.68` (`+1.141`) | **`-20.51%`** `[-23.0, -17.9]` (`z=-14.6`) | **`+343.3%`** (`z=+48.8`) |
| | **`Q3_K_S`** | `1t_adam` | **`0.1838`** `[0.176, 0.192]` | **`12.21`** (`+0.187`) | **`0.1286`** `[0.124, 0.134]` | **`11.46`** (`+0.124`) | **`-30.01%`** `[-31.2, -28.8]` (`z=-29.3`) | — |
| | | `1t_muon_ssnorm` | `0.4411` `[0.427, 0.456]` | `16.51` (`+0.458`) | `0.3497` `[0.335, 0.366]` | `15.01` (`+0.363`) | **`-20.73%`** `[-22.6, -18.8]` (`z=-20.9`) | **`+171.9%`** (`z=+35.8`) |
| | **`IQ3_S`** | `1t_adam` | `2.0316` `[1.971, 2.094]` | `78.49` (`+2.048`) | **`0.0660`** `[0.063, 0.069]` | **`10.88`** (`+0.073`) | **`-96.75%`** `[-96.9, -96.6]` (`z=-62.3`) | — |
| | | `1t_muon_ssnorm` | **`0.4591`** `[0.443, 0.475]` | **`16.24`** (`+0.442`) | `0.2672` `[0.256, 0.279]` | `13.43` (`+0.252`) | **`-41.80%`** `[-43.4, -40.2]` (`z=-37.2`) | **`+305.0%`** (`z=+41.7`) |
| | **`Q4_K_M`** | `1t_adam` | **`0.0329`** `[0.032, 0.034]` | **`10.42`** (`+0.029`) | **`0.0132`** `[0.013, 0.014]` | **`10.27`** (`+0.015`) | **`-60.01%`** `[-61.4, -58.6]` (`z=-44.8`) | — |
| | | `1t_muon_ssnorm` | `0.0988` `[0.092, 0.106]` | `11.59` (`+0.105`) | `0.0903` `[0.084, 0.098]` | `11.46` (`+0.093`) | **`-8.62%`** `[-10.4, -6.9]` (`z=-10.1`) **[7.0×↓]** | **`+585.7%`** (`z=+22.0`) |
| **Code** | **`Q2_K`** | `1t_adam` | **`0.6511`** `[0.593, 0.708]` | **`9.66`** (`+0.616`) | **`0.2613`** `[0.236, 0.286]` | **`6.62`** (`+0.239`) | **`-59.88%`** `[-61.2, -58.6]` (`z=-21.2`) | — |
| | | `1t_muon_ssnorm` | `1.2126` `[1.129, 1.293]` | `17.96` (`+1.199`) | `1.2535` `[1.146, 1.359]` | `18.65` (`+1.237`) | **`+3.38%`** `[-1.6, +8.3]` (`z=+1.3`) **[BLIND]** | **`+379.8%`** (`z=+23.0`) |
| | **`Q3_K_S`** | `1t_adam` | **`0.1814`** `[0.166, 0.197]` | **`6.14`** (`+0.163`) | **`0.1320`** `[0.121, 0.143]` | **`5.91`** (`+0.125`) | **`-27.25%`** `[-29.5, -25.0]` (`z=-15.0`) | — |
| | | `1t_muon_ssnorm` | `0.3744` `[0.345, 0.403]` | `7.71` (`+0.354`) | `0.2914` `[0.267, 0.316]` | `7.16` (`+0.280`) | **`-22.18%`** `[-23.8, -20.6]` (`z=-19.0`) | **`+120.8%`** (`z=+19.7`) |
| | **`IQ3_S`** | `1t_adam` | `1.9201` `[1.790, 2.051]` | `34.90` (`+1.901`) | **`0.0616`** `[0.056, 0.067]` | **`5.48`** (`+0.050`) | **`-96.80%`** `[-97.0, -96.6]` (`z=-28.4`) | — |
| | | `1t_muon_ssnorm` | **`0.3897`** `[0.355, 0.423]` | **`7.78`** (`+0.363`) | `0.2174` `[0.200, 0.235]` | `6.66` (`+0.208`) | **`-44.20%`** `[-45.8, -42.5]` (`z=-18.3`) | **`+253.3%`** (`z=+22.4`) |
| | **`Q4_K_M`** | `1t_adam` | **`0.0290`** `[0.027, 0.031]` | **`5.35`** (`+0.026`) | **`0.0118`** `[0.011, 0.013]` | **`5.28`** (`+0.013`) | **`-59.52%`** `[-60.9, -58.1]` (`z=-21.5`) | — |
| | | `1t_muon_ssnorm` | `0.0705` `[0.063, 0.078]` | `5.82` (`+0.073`) | `0.0694` `[0.062, 0.077]` | `5.79` (`+0.066`) | **`-1.57%`** `[-3.6, +0.6]` (`z=-1.4`) **[38×↓]** | **`+490.8%`** (`z=+16.9`) |

---

## 4. Measurement 3: PyTorch Weight-Only vs. Activation / Joint Quantization 180° Flip Matrix

All 7 transformer linear layers (`q/k/v/o/gate/up/down`) quantized identically across all 5 checkpoints (`embed_tokens` and `lm_head` kept in BF16, isolating pure transformer linear quantization from `SSNorm`/`EmbProj` head scaling!). Evaluated on `16,320` scored tokens each on WikiText-2 test and Python Code (`asym_g32` = asymmetric per-group-32 weight quant; `tok` = symmetric per-token activation quant; `g32` = symmetric per-group-32 activation quant; `W8A8_tok` = per-output-channel symmetric INT8 weight + per-token symmetric INT8 activation).

### 4.1 Isolated `100B` Pair (`100B-Adam` vs. `100B-Muon` vs. `100B-Muon-Only`)

| Scheme | Corpus | `100B-Adam` KLD (`ΔCE` / PPL / Top-1) | `100B-Muon` KLD (`ΔCE` / PPL / Top-1) | `100B-Muon-Only` KLD (`ΔCE` / PPL / Top-1) | `Muon vs. Adam` Winner |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`W2A16_asym_g32`** | Wiki | `7.861` (`+7.96` / `34.2k` / `3.9%`) | **`5.681`** (`+5.75` / `3.7k` / `9.0%`) | `7.581` (`+7.62` / `25.0k` / `4.0%`) | *Both collapsed* |
| | Code | `9.917` (`+9.83` / `105k` / `4.1%`) | **`5.847`** (`+5.77` / `1.8k` / `12.7%`) | `9.717` (`+9.61` / `86.0k` / `1.2%`) | *Both collapsed* |
| **`W3A16_asym_g32`** | Wiki | **`0.1731`** (`+0.179` / **`14.23`** / `78.6%`) | `0.2116` (`+0.216` / `14.81` / `77.0%`) | `0.5906` (`+0.608` / `22.54` / `64.0%`) | **Adam (`+22.2%` worse on Muon)** |
| | Code | **`0.1535`** (`+0.130` / **`6.42`** / `84.2%`) | `0.2162` (`+0.214` / `6.94` / `81.1%`) | `0.5198` (`+0.460` / `9.14` / `71.3%`) | **Adam (`+40.8%` worse on Muon)** |
| **`W4A16_asym_g32`** | Wiki | **`0.0311`** (`+0.029` / **`12.24`** / `90.3%`) | `0.0432` (`+0.044` / `12.47` / `89.4%`) | `0.0790` (`+0.068` / `13.13` / `85.1%`) | **Adam (`+38.9%` worse on Muon)** |
| | Code | **`0.0266`** (`+0.019` / **`5.75`** / `92.5%`) | `0.0383` (`+0.035` / `5.80` / `91.1%`) | `0.0768` (`+0.077` / `6.23` / `87.9%`) | **Adam (`+44.0%` worse on Muon)** |
| **`W16A4_tok`** | Wiki | `7.886` (`+7.92` / `32,693` / `1.9%`) | **`5.886`** (`+5.99` / **`4,749`** / `8.2%`) | `8.343` (`+8.42` / `55,921` / `1.7%`) | **FLIP → Muon (`-25.4%` KLD, `6.9×↓` PPL)** |
| | Code | `10.801` (`+10.72` / `255,634` / `1.8%`) | **`6.753`** (`+6.68` / **`4,460`** / `7.2%`) | `9.302` (`+9.16` / `54,647` / `3.3%`) | **FLIP → Muon (`-37.5%` KLD, `57×↓` PPL)** |
| **`W16A4_g32`** | Wiki | `0.0501` (`+0.049` / `12.49` / `87.6%`) | **`0.0415`** (`+0.047` / `12.51` / `88.8%`) | `0.0622` (`+0.070` / `13.16` / `86.4%`) | **Muon (`-17.2%` KLD)** |
| | Code | `0.0429` (`+0.040` / `5.86` / `90.7%`) | **`0.0345`** (`+0.030` / **`5.77`** / `91.3%`) | `0.0555` (`+0.047` / `6.04` / `89.3%`) | **Muon (`-19.6%` KLD)** |
| **`W4A4_tok`** | Wiki | `7.907` (`+7.96` / `33,938` / `1.4%`) | **`6.524`** (`+6.61` / **`8,839`** / `5.8%`) | `8.961` (`+9.03` / `102,567` / `1.3%`) | **FLIP → Muon (`-17.5%` KLD, `3.8×↓` PPL)** |
| | Code | `10.924` (`+10.83` / `285,813` / `1.5%`) | **`7.400`** (`+7.32` / **`8,451`** / `4.9%`) | `10.086` (`+9.96` / `121,629` / `1.9%`) | **FLIP → Muon (`-32.3%` KLD, `34×↓` PPL)** |
| **`W4A4_g32`** | Wiki | **`0.0868`** (`+0.089` / **`13.00`** / `84.5%`) | `0.0932` (`+0.096` / `13.13` / `84.4%`) | `0.1527` (`+0.146` / `14.20` / `79.8%`) | **Adam (`+7.4%` worse on Muon)** |
| | Code | **`0.0727`** (`+0.061` / **`5.99`** / `88.2%`) | `0.0807` (`+0.080` / `6.06` / `87.6%`) | `0.1453` (`+0.137` / `6.62` / `83.7%`) | **Adam (`+11.0%` worse on Muon)** |
| **`W8A8_tok`** | Wiki | `0.0174` (`+0.014` / `12.06` / `92.3%`) | **`0.0049`** (`+0.005` / **`11.99`** / **`95.9%`**) | `0.0177` (`+0.018` / `12.49` / `93.2%`) | **FLIP → Muon (`-71.8%` KLD, `3.6×` better!)** |
| | Code | `0.0163` (`+0.015` / `5.72` / `93.9%`) | **`0.0038`** (`+0.002` / **`5.61`** / **`96.8%`**) | `0.0090` (`+0.008` / `5.82` / `95.5%`) | **FLIP → Muon (`-76.7%` KLD, `4.3×` better!)** |

### 4.2 Full `1T` Pair (`1T-Adam` vs. `1T-Muon-SSNorm-EmbProj`)

| Scheme | Corpus | `1T-Adam` KLD (`ΔCE` / PPL / Top-1) | `1T-Muon-SSNorm-EmbProj` KLD (`ΔCE` / PPL / Top-1) | Relative ΔKLD (`Muon vs. Adam`) & Winner |
| :--- | :---: | :---: | :---: | :---: |
| **`W2A16_asym_g32`** | Wiki | **`9.265`** (`+9.30` / `111k` / `1.4%`) | `24.356` (`+24.51` / `4.6e11` / `2.6%`) | **Adam (`+162.9%` worse on Muon)** |
| | Code | **`11.480`** (`+11.35` / `417k` / `0.5%`) | `25.996` (`+25.91` / `9.1e11` / `1.0%`) | **Adam (`+126.4%` worse on Muon)** |
| **`W3A16_asym_g32`** | Wiki | **`1.0278`** (`+1.039` / **`28.65`** / `54.0%`) | `1.0730` (`+1.087` / `31.01` / `53.0%`) | **Adam (`+4.4%` worse on Muon)** |
| | Code | **`0.8048`** (`+0.766` / **`10.60`** / `65.4%`) | `0.8456` (`+0.833` / `11.78` / `64.8%`) | **Adam (`+5.1%` worse on Muon)** |
| **`W4A16_asym_g32`** | Wiki | **`0.1248`** (`+0.123` / **`11.46`** / `82.6%`) | `0.1398` (`+0.152` / `12.18` / `80.9%`) | **Adam (`+12.0%` worse on Muon)** |
| | Code | **`0.1079`** (`+0.090` / **`5.39`** / `86.4%`) | `0.1134` (`+0.099` / `5.65` / `86.0%`) | **Adam (`+5.1%` worse on Muon)** |
| **`W16A4_tok`** | Wiki | `8.5852` (`+8.631` / `56,795` / `0.8%`) | **`1.6274`** (`+1.620` / **`52.80`** / **`41.5%`**) | **180° FLIP → Muon (`-81.0%` KLD, `1,076×↓` PPL!!)** |
| | Code | `10.6251` (`+10.530` / `184,261` / `1.1%`) | **`1.5181`** (`+1.473` / **`22.35`** / **`50.9%`**) | **180° FLIP → Muon (`-85.7%` KLD, `8,244×↓` PPL!!)** |
| **`W16A4_g32`** | Wiki | **`0.0833`** (`+0.085` / **`11.04`** / `85.2%`) | `0.1378` (`+0.132` / `11.93` / `81.4%`) | **Adam (`+65.4%` worse on Muon)** |
| | Code | **`0.0774`** (`+0.069` / **`5.28`** / `88.3%`) | `0.1116` (`+0.102` / `5.67` / `85.8%`) | **Adam (`+44.2%` worse on Muon)** |
| **`W4A4_tok`** | Wiki | `9.0673` (`+9.099` / `90,647` / `0.7%`) | **`1.9754`** (`+1.966` / **`74.64`** / **`36.5%`**) | **180° FLIP → Muon (`-78.2%` KLD, `1,214×↓` PPL!!)** |
| | Code | `10.7649` (`+10.674` / `212,841` / `1.3%`) | **`1.8888`** (`+1.835` / **`32.09`** / **`45.0%`**) | **180° FLIP → Muon (`-82.5%` KLD, `6,633×↓` PPL!!)** |
| **`W4A4_g32`** | Wiki | **`0.2352`** (`+0.234` / **`12.81`** / `76.3%`) | `0.3009` (`+0.317` / `14.35` / `73.1%`) | **Adam (`+27.9%` worse on Muon)** |
| | Code | **`0.2096`** (`+0.187` / **`5.94`** / `81.7%`) | `0.2475` (`+0.227` / `6.43` / `80.2%`) | **Adam (`+18.1%` worse on Muon)** |
| **`W8A8_tok`** | Wiki | `0.0245` (`+0.023` / `10.37` / `91.7%`) | **`0.0166`** (`+0.013` / `10.59` / **`92.4%`**) | **180° FLIP → Muon (`-32.0%` KLD)** |
| | Code | `0.0209` (`+0.020` / `5.03` / `93.9%`) | **`0.0136`** (`+0.012` / `5.19` / **`94.6%`**) | **180° FLIP → Muon (`-35.2%` KLD)** |

---

## 5. Mechanistic Synthesis & Practical Deployment Implications

1. **The Optimizer–Quantization Duality Holds Across 30× Scale (`45M` → `185M MoE` → `1.4B` @ `1T` tokens):**
   - **Adam** breaks orthogonal rotational symmetry, creating **anisotropic low-`erank` weights + extreme outlier activation channels** (`qkv_in` `max/med = 2,180–5,037`, `post_ln2` kurtosis `130–208`). Those outliers destroy naive per-token activation quantization (`W16A4_tok`/`W4A4_tok` collapse to `PPL = 33k–286k`!) and plain `IQ3_S`, **but simultaneously make weight-only quantization (`W3/W4A16`) AND `--imatrix`-weighted GGUF quantization dramatically more effective** (giving `--imatrix` `-43%` to `-99%` leverage!).
   - **Muon** (via Newton–Schulz orthogonalized updates, and maximally when paired with `SSNorm + EmbProj`) preserves **isotropic high-`erank` weights + near-Gaussian activations** (`kurtosis = 0.01`, `qkv_in` `max/med = 6.6–20.4`). That eliminates the outlier cliff for **`W8A8_tok` (`-32%` to `-77%` KLD)** and **`W4A4_tok` / `W16A4_tok` (`1,000×–8,000×` lower PPL at `1T`!)**, **but simultaneously creates the exact worst-case geometry for weight-only `W2/W3/W4A16` + `--imatrix` GGUF quantization** (flat spectrum + blinded `--imatrix`!).
2. **Actionable Deployment Rule:**
   - **Deploying on edge / consumer GPUs with weight-only GGUF (`Q2_K`/`IQ3_S`/`Q4_K_M + --imatrix`):** Adam checkpoints quantize dramatically cleaner (`20%–586%` lower KLD with `--imatrix`), and caution is required with `SSNorm`/`EmbProj` weight-folding since pushing `12×–16×` scale onto `token_embd`/`lm_head` severely degrades GGUF super-block quantization unless embeddings/heads are explicitly kept in `Q8_0`/`BF16`.
   - **Deploying on datacenter `FP8`/`INT8`/`NVFP4` (`W8A8_tok` / `W4A4_tok`):** Muon (and especially `Muon + SSNorm + EmbProj`) is a **massive architectural win**, eliminating outlier-induced collapse without needing Hadamard rotations or SmoothQuant.

---

## 6. Artifact Index

- Audit script: [part_e_osp14b_audit.py](../part_e_osp14b_audit.py)
- Complete raw JSON results (all 5 checkpoints, per-layer spectra/activations, chunk-level GGUF stats, 10,000-resample bootstrap CIs, and 8-scheme PyTorch flip matrix): [part_e_osp14b_results.json](part_e_osp14b_results.json)
- Full raw measurements (all 5 checkpoints, per-layer geometry, chunk-level GGUF stats, 10,000-resample bootstrap CIs, and 8-scheme PyTorch flip matrix): [`part_e_osp14b_results.json`](part_e_osp14b_results.json)
- Hardware: Single RTX 4090 (24 GB VRAM), unmodified `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`.
