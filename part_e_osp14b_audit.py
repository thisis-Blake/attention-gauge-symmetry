"""Part E: dmis-lab/OSP-1.4B Matched Adam vs. Muon Quantization Audit (100B & 1T Scale).

Tests whether the 45M dense + 185M MoE universal sign flip reproduces on real 1.4B LLMs
(Park et al., 2025, `dmis-lab/OSP-1.4B-*`):
  - Weight-only quantization (real llama.cpp Q2_K / Q3_K_S / IQ3_S / Q4_K_M + PyTorch W2/W3/W4A16):
    Does Muon's higher weight effective rank (`erank`) and flat spectrum hurt weight-only quant?
  - Activation / joint quantization (PyTorch W16A4_tok, W16A4_g32, W4A4_tok, W4A4_g32, W8A8_tok):
    Does Muon's low-kurtosis / outlier-free activation geometry crush Adam on per-token A4 / W4A4?
  - Bonus prediction: Does Muon's flat input-channel activation geometry blind `--imatrix`?

HARDWARE & ISOLATION CONSTRAINTS (STRICT):
  - NEVER touches 3090_A (GPU-eb6435a2-7bb3-612c-b8da-cc36df50c388) or 3090_B (GPU-c5b34273-0321-8f7b-d023-b1678f9dc84f).
  - Pins ALL PyTorch and Docker `--gpus` calls EXCLUSIVELY to RTX 4090 (GPU-ae9b3dde-e1da-f1eb-3d8d-d7faed67c7d5).
  - Stores ALL HF caches, converted GGUFs, imatrix files, and run artifacts under /mnt/backup/models/routh-audit-osp14b/.
  - NEVER modifies any Part D files.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
CONVERTER = ROOT_DIR / "tools" / "llama_cpp_convert" / "convert_hf_to_gguf.py"
GGUF_PY_DIR = ROOT_DIR / "tools" / "llama_cpp_convert" / "gguf-py"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))

from gguf import GGUFReader  # type: ignore[import-not-found]  # noqa: E402
from part_c_eval import parse_perplexity_output  # noqa: E402
from part_c_g2_multimodel import parse_chunks, per_chunk_means  # noqa: E402

# Strict RTX 4090 ONLY hardware guards
RTX_4090_UUID = "GPU-ae9b3dde-e1da-f1eb-3d8d-d7faed67c7d5"
FORBIDDEN_3090_A_UUID = "GPU-eb6435a2-7bb3-612c-b8da-cc36df50c388"
FORBIDDEN_3090_B_UUID = "GPU-c5b34273-0321-8f7b-d023-b1678f9dc84f"

LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1"
DEFAULT_WORK_DIR = Path("/mnt/backup/models/routh-audit-osp14b")

CORPORA = {"wiki": "wikitext2_test.txt", "code": "real_python_code.txt"}
IMATRIX_CORPUS = "imatrix_calib.txt"
CHUNKS = 64
CTX = 512
IMATRIX_CHUNKS = 40
THREADS = 16

CHECKPOINTS: dict[str, dict[str, str]] = {
    "100b_adam": {"repo": "dmis-lab/OSP-1.4B-100B-Adam", "pair": "100b", "opt": "Adam"},
    "100b_muon": {"repo": "dmis-lab/OSP-1.4B-100B-Muon", "pair": "100b", "opt": "Muon"},
    "100b_muon_only": {"repo": "dmis-lab/OSP-1.4B-100B-Muon-Only", "pair": "100b", "opt": "Muon-Only"},
    "1t_adam": {"repo": "dmis-lab/OSP-1.4B-1T-Adam", "pair": "1t", "opt": "Adam"},
    "1t_muon_ssnorm_embproj": {
        "repo": "dmis-lab/OSP-1.4B-1T-Muon-SSNorm-EmbProj",
        "pair": "1t",
        "opt": "Muon+SSNorm+EmbProj",
    },
}

GGUF_QUANTS: list[tuple[str, str]] = [
    ("Q2_K", "q2k"),
    ("Q3_K_S", "q3ks"),
    ("IQ3_S", "iq3s"),
    ("Q4_K_M", "q4km"),
]

_CONTAINER_SEQ = itertools.count()
_LAUNCHER = (
    "import os, runpy, sys; s = sys.argv[1]; sys.path.insert(0, os.path.dirname(s)); "
    "sys.argv = sys.argv[1:]; runpy.run_path(s, run_name='__main__')"
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_4090_strict() -> torch.device:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_A_UUID in vis or FORBIDDEN_3090_B_UUID in vis:
        raise RuntimeError(f"FORBIDDEN GPU in CUDA_VISIBLE_DEVICES: {vis!r}")
    if vis != RTX_4090_UUID:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be {RTX_4090_UUID!r}, got {vis!r}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 CUDA device (RTX 4090), got {torch.cuda.device_count()}")
    name = torch.cuda.get_device_name(0)
    if "4090" not in name:
        raise RuntimeError(f"Expected RTX 4090, saw {name!r}")
    return torch.device("cuda:0")


def run_docker_4090(
    docker_args: list[str],
    what: str,
    *,
    use_gpu: bool = True,
    log_path: Path | None = None,
) -> tuple[int, str, float]:
    cname = f"pe-osp14b-{os.getpid()}-{next(_CONTAINER_SEQ)}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        cname,
        "--network",
        "none",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
    ]
    if use_gpu:
        assert RTX_4090_UUID not in (FORBIDDEN_3090_A_UUID, FORBIDDEN_3090_B_UUID)
        cmd += ["--gpus", f"device={RTX_4090_UUID}"]
    cmd += docker_args
    _log(f"[docker] {what} ({'RTX 4090' if use_gpu else 'CPU'})")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    combined = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(combined.splitlines()[-30:])
        raise RuntimeError(f"Docker step {what!r} failed (rc={proc.returncode}):\n{tail}")
    return proc.returncode, combined, elapsed


def single_chunk_bootstrap(
    rec: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> list[float]:
    ka = np.asarray(per_chunk_means(rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    n = len(ka)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_m = ka[idx].mean(axis=1)
    return [round(float(np.quantile(boot_m, 0.025)), 6), round(float(np.quantile(boot_m, 0.975)), 6)]


def paired_chunk_bootstrap(
    base_rec: dict[str, Any],
    cand_rec: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    ka = np.asarray(per_chunk_means(base_rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    kb = np.asarray(per_chunk_means(cand_rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    d = kb - ka
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    z_pair = float(md / (sd / math.sqrt(n))) if (sd > 0 and math.isfinite(sd)) else None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = ka[idx].mean(axis=1)
    boot_b = kb[idx].mean(axis=1)
    boot_d = boot_b - boot_a
    boot_pct = 100.0 * boot_d / np.maximum(boot_a, 1e-30)

    ci_nats = [round(float(np.quantile(boot_d, 0.025)), 6), round(float(np.quantile(boot_d, 0.975)), 6)]
    ci_pct = [round(float(np.quantile(boot_pct, 0.025)), 3), round(float(np.quantile(boot_pct, 0.975)), 3)]
    pct_mean = round(100.0 * (cand_rec["mean_kld"] - base_rec["mean_kld"]) / max(base_rec["mean_kld"], 1e-30), 3)
    return {
        "delta_mean_kld_nats": round(float(cand_rec["mean_kld"] - base_rec["mean_kld"]), 6),
        "delta_mean_kld_pct": pct_mean,
        "z_paired_chunks": round(z_pair, 3) if z_pair is not None else None,
        "boot_delta_nats_ci95": ci_nats,
        "boot_delta_pct_ci95": ci_pct,
        "ci95_excludes_zero": bool(ci_nats[1] < 0.0 or ci_nats[0] > 0.0),
    }


# ---------------------------------------------------------------------------
# Stage 1: Download HF Checkpoints & Convert to BF16 GGUF
# ---------------------------------------------------------------------------


def download_checkpoint(work_dir: Path, tag: str, repo_id: str) -> Path:
    local_dir = work_dir / "hf_models" / tag
    has_weights = (local_dir / "model.safetensors").exists() or (local_dir / "model.safetensors.index.json").exists()
    if (local_dir / "config.json").exists() and has_weights:
        _log(f"[skip] HF checkpoint {tag} already cached at {local_dir}")
        return local_dir
    _log(f"[dl  ] Downloading {repo_id} -> {local_dir}...")
    t0 = time.perf_counter()
    os.environ["HF_HOME"] = str(work_dir / "hf_cache")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        cache_dir=str(work_dir / "hf_cache"),
    )
    _log(f"[done] Downloaded {repo_id} in {time.perf_counter()-t0:.1f}s")
    return local_dir


def convert_to_bf16_gguf(work_dir: Path, tag: str, hf_dir: Path) -> Path:
    gdir = work_dir / "gguf" / tag
    gdir.mkdir(parents=True, exist_ok=True)
    out = gdir / f"{tag}_bf16.gguf"
    if out.exists():
        _log(f"[skip] BF16 GGUF {out.name} exists")
        return out
    tmp = out.with_suffix(".tmp.gguf")
    _log(f"[run ] Converting {tag} -> {out.name} (CPU only)...")
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-I",
        "-c",
        _LAUNCHER,
        str(CONVERTER),
        str(hf_dir),
        "--outtype",
        "bf16",
        "--outfile",
        str(tmp),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(THREADS))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT_DIR))
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)
    (work_dir / "logs" / f"convert_{tag}.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0 or not tmp.exists():
        raise RuntimeError(f"convert_hf_to_gguf failed for {tag}:\n{proc.stderr[-1500:]}")
    tmp.replace(out)
    _log(f"[done] Converted {out.name} ({out.stat().st_size/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s)")
    return out


# ---------------------------------------------------------------------------
# Measurement 1: Weight Spectrum & Activation Geometry (PyTorch)
# ---------------------------------------------------------------------------


def _compute_matrix_spectrum(w_f32: torch.Tensor) -> dict[str, float]:
    sv = torch.linalg.svdvals(w_f32)
    s2 = sv * sv
    ps = s2 / s2.sum().clamp_min(1e-30)
    ent = float(-(ps * ps.clamp_min(1e-30).log()).sum().item())
    erank = float(math.exp(ent))
    max_ent = math.log(float(min(w_f32.shape)))
    norm_ent = float(ent / max_ent) if max_ent > 0 else 0.0
    rms = float(w_f32.pow(2).mean().sqrt().item())
    return {"erank": round(erank, 3), "norm_entropy": round(norm_ent, 5), "rms": round(rms, 6)}


def _compute_kurtosis_and_outlier(x_flat: torch.Tensor) -> dict[str, float]:
    """Compute per-token mean excess kurtosis, global excess kurtosis, and max/median outlier ratio."""
    # x_flat: (N_tok, D) float64/float32
    xf = x_flat.float()
    # Per-token excess kurtosis across hidden dim D
    mu_t = xf.mean(dim=-1, keepdim=True)
    c_t = xf - mu_t
    m2_t = c_t.pow(2).mean(dim=-1).clamp_min(1e-12)
    m4_t = c_t.pow(4).mean(dim=-1)
    tok_kurt = (m4_t / (m2_t * m2_t)) - 3.0

    # Global excess kurtosis across all N_tok * D entries (in float64 for stability)
    xd = x_flat.double().reshape(-1)
    mu_g = xd.mean()
    cg = xd - mu_g
    m2_g = cg.pow(2).mean().clamp_min(1e-24)
    m4_g = cg.pow(4).mean()
    glob_kurt = float((m4_g / (m2_g * m2_g) - 3.0).item())

    abs_x = xf.abs()
    med = float(torch.median(abs_x).item())
    mx = float(abs_x.max().item())
    outlier_ratio = float(mx / max(med, 1e-12))

    return {
        "mean_token_excess_kurtosis": round(float(tok_kurt.mean().item()), 4),
        "p99_token_excess_kurtosis": round(float(torch.quantile(tok_kurt, 0.99).item()), 4),
        "global_excess_kurtosis": round(glob_kurt, 4),
        "outlier_max_over_median": round(outlier_ratio, 3),
    }


def _channel_anisotropy(sq_mean: torch.Tensor) -> dict[str, float]:
    """Compute imatrix input-channel E[x_i^2] anisotropy: max/median and CV."""
    v = sq_mean.float().clamp_min(1e-30)
    med = float(torch.median(v).item())
    mx = float(v.max().item())
    mn = float(v.mean().item())
    sd = float(v.std(unbiased=False).item())
    return {
        "max_over_median": round(mx / max(med, 1e-30), 4),
        "cv": round(sd / max(mn, 1e-30), 5),
        "mean_ex2": round(mn, 6),
    }


def build_eval_chunks_from_text(tokenizer: Any, corpus_path: Path, n_chunks: int = CHUNKS, ctx: int = CTX) -> torch.Tensor:
    txt = corpus_path.read_text(encoding="utf-8")
    ids = tokenizer.encode(txt, add_special_tokens=False)
    needed = n_chunks * ctx
    if len(ids) < needed:
        raise RuntimeError(f"Corpus {corpus_path.name} has {len(ids)} tokens < {needed}")
    arr = np.asarray(ids[:needed], dtype=np.int64).reshape(n_chunks, ctx)
    return torch.from_numpy(arr)


@torch.no_grad()
def measure_spectrum_and_activations(
    work_dir: Path,
    tag: str,
    hf_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    state_file = work_dir / "state" / f"geom_{tag}.json"
    if state_file.exists():
        _log(f"[skip] Spectrum & activation geometry for {tag} recorded")
        return json.loads(state_file.read_text(encoding="utf-8"))

    _log(f"[run ] Measuring weight spectrum & activation geometry for {tag}...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(hf_dir), use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(hf_dir), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    model.config.use_cache = False

    n_layers = int(model.config.num_hidden_layers)

    # 1. Weight spectrum across Attention (Q/K/V/O) & MLP (gate/up/down)
    attn_names = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_names = ("gate_proj", "up_proj", "down_proj")
    per_layer_spec: list[dict[str, Any]] = []
    agg_spec: dict[str, dict[str, list[float]]] = {
        k: {"erank": [], "norm_entropy": [], "rms": []} for k in attn_names + mlp_names
    }
    for L in range(n_layers):
        layer = model.model.layers[L]
        row: dict[str, Any] = {"layer": L}
        for name in attn_names:
            w = getattr(layer.self_attn, name).weight.detach().float()
            st = _compute_matrix_spectrum(w)
            row[name] = st
            for mk, mv in st.items():
                agg_spec[name][mk].append(mv)
        for name in mlp_names:
            w = getattr(layer.mlp, name).weight.detach().float()
            st = _compute_matrix_spectrum(w)
            row[name] = st
            for mk, mv in st.items():
                agg_spec[name][mk].append(mv)
        per_layer_spec.append(row)

    spec_summary = {
        k: {mk: round(float(np.mean(vals)), 5) for mk, vals in d.items()} for k, d in agg_spec.items()
    }
    attn_eranks = [v for k in attn_names for v in agg_spec[k]["erank"]]
    mlp_eranks = [v for k in mlp_names for v in agg_spec[k]["erank"]]
    attn_ent = [v for k in attn_names for v in agg_spec[k]["norm_entropy"]]
    mlp_ent = [v for k in mlp_names for v in agg_spec[k]["norm_entropy"]]
    attn_rms = [v for k in attn_names for v in agg_spec[k]["rms"]]
    mlp_rms = [v for k in mlp_names for v in agg_spec[k]["rms"]]
    spec_summary["ALL_ATTN_MEAN"] = {
        "erank": round(float(np.mean(attn_eranks)), 3),
        "norm_entropy": round(float(np.mean(attn_ent)), 5),
        "rms": round(float(np.mean(attn_rms)), 6),
    }
    spec_summary["ALL_MLP_MEAN"] = {
        "erank": round(float(np.mean(mlp_eranks)), 3),
        "norm_entropy": round(float(np.mean(mlp_ent)), 5),
        "rms": round(float(np.mean(mlp_rms)), 6),
    }
    spec_summary["ALL_LINEAR_MEAN"] = {
        "erank": round(float(np.mean(attn_eranks + mlp_eranks)), 3),
        "norm_entropy": round(float(np.mean(attn_ent + mlp_ent)), 5),
        "rms": round(float(np.mean(attn_rms + mlp_rms)), 6),
    }

    # 2. Activation geometry + imatrix input-channel E[x_i^2] anisotropy on WikiText-2 (32 chunks x 512 = 16,384 tok)
    wiki_chunks = build_eval_chunks_from_text(tok, DATA_DIR / CORPORA["wiki"], n_chunks=32, ctx=CTX)

    resid_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    post_attn_ln_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    ex2_accum: dict[str, list[torch.Tensor]] = {
        "qkv_in": [torch.zeros(model.config.hidden_size, dtype=torch.float64) for _ in range(n_layers)],
        "o_in": [torch.zeros(model.config.hidden_size, dtype=torch.float64) for _ in range(n_layers)],
        "gate_up_in": [torch.zeros(model.config.hidden_size, dtype=torch.float64) for _ in range(n_layers)],
        "down_in": [torch.zeros(model.config.intermediate_size, dtype=torch.float64) for _ in range(n_layers)],
    }
    n_tok_seen = 0
    hooks = []

    for L in range(n_layers):
        layer = model.model.layers[L]

        def _make_pre_resid(idx: int):
            def _hook(_mod, inp):
                # Subsample every 4th token to keep CPU buffer small (~4K tokens x 2048)
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])[::4].cpu()
                resid_samples[idx].append(x)
            return _hook

        def _make_post_ln2(idx: int):
            def _hook(_mod, _inp, out):
                x = out.detach().reshape(-1, out.shape[-1])[::4].cpu()
                post_attn_ln_samples[idx].append(x)
            return _hook

        def _make_ex2_hook(key: str, idx: int):
            def _hook(_mod, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                ex2_accum[key][idx] += (x * x).sum(dim=0, dtype=torch.float64).cpu()
            return _hook

        hooks.append(layer.register_forward_pre_hook(_make_pre_resid(L)))
        hooks.append(layer.post_attention_layernorm.register_forward_hook(_make_post_ln2(L)))
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(_make_ex2_hook("qkv_in", L)))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_ex2_hook("o_in", L)))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(_make_ex2_hook("gate_up_in", L)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(_make_ex2_hook("down_in", L)))

    for i in range(0, wiki_chunks.shape[0], 4):
        xb = wiki_chunks[i : i + 4].to(device)
        n_tok_seen += int(xb.numel())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.model(input_ids=xb, use_cache=False)

    for h in hooks:
        h.remove()

    per_layer_act: list[dict[str, Any]] = []
    for L in range(n_layers):
        r_cat = torch.cat(resid_samples[L], dim=0)
        p_cat = torch.cat(post_attn_ln_samples[L], dim=0)
        r_st = _compute_kurtosis_and_outlier(r_cat)
        p_st = _compute_kurtosis_and_outlier(p_cat)
        aniso = {
            k: _channel_anisotropy(ex2_accum[k][L] / float(n_tok_seen))
            for k in ("qkv_in", "o_in", "gate_up_in", "down_in")
        }
        per_layer_act.append({"layer": L, "residual": r_st, "post_ln2": p_st, "imatrix_anisotropy": aniso})

    act_summary = {
        "mean_resid_tok_kurtosis": round(float(np.mean([r["residual"]["mean_token_excess_kurtosis"] for r in per_layer_act])), 4),
        "max_resid_tok_kurtosis": round(float(np.max([r["residual"]["mean_token_excess_kurtosis"] for r in per_layer_act])), 4),
        "mean_resid_global_kurtosis": round(float(np.mean([r["residual"]["global_excess_kurtosis"] for r in per_layer_act])), 4),
        "mean_resid_outlier_max_med": round(float(np.mean([r["residual"]["outlier_max_over_median"] for r in per_layer_act])), 3),
        "max_resid_outlier_max_med": round(float(np.max([r["residual"]["outlier_max_over_median"] for r in per_layer_act])), 3),
        "mean_post_ln2_tok_kurtosis": round(float(np.mean([r["post_ln2"]["mean_token_excess_kurtosis"] for r in per_layer_act])), 4),
        "mean_post_ln2_outlier_max_med": round(float(np.mean([r["post_ln2"]["outlier_max_over_median"] for r in per_layer_act])), 3),
        "imatrix_anisotropy_mean": {
            k: {
                "max_over_median": round(float(np.mean([r["imatrix_anisotropy"][k]["max_over_median"] for r in per_layer_act])), 3),
                "cv": round(float(np.mean([r["imatrix_anisotropy"][k]["cv"] for r in per_layer_act])), 4),
            }
            for k in ("qkv_in", "o_in", "gate_up_in", "down_in")
        },
    }

    del model, resid_samples, post_attn_ln_samples, ex2_accum
    gc.collect()
    torch.cuda.empty_cache()

    rec = {
        "tag": tag,
        "weight_spectrum_summary": spec_summary,
        "activation_geometry_summary": act_summary,
        "per_layer_spectrum": per_layer_spec,
        "per_layer_activations": per_layer_act,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    _log(
        f"[done] geom {tag:22s} | erank(MLP)={spec_summary['ALL_MLP_MEAN']['erank']:.1f} | "
        f"erank(ATTN)={spec_summary['ALL_ATTN_MEAN']['erank']:.1f} | "
        f"resid_kurt={act_summary['mean_resid_tok_kurtosis']:.2f} | "
        f"down_aniso_max/med={act_summary['imatrix_anisotropy_mean']['down_in']['max_over_median']:.1f} "
        f"({rec['elapsed_sec']}s)"
    )
    return rec


# ---------------------------------------------------------------------------
# Measurement 2: Real llama.cpp GGUF Quant Ladder (Plain + Imatrix)
# ---------------------------------------------------------------------------


def run_gguf_ladder_for_ckpt(work_dir: Path, tag: str, bf16_gguf: Path) -> dict[str, Any]:
    gdir = bf16_gguf.parent
    kld_dir = work_dir / "kld" / tag
    kld_dir.mkdir(parents=True, exist_ok=True)

    # 1. BF16 reference .kld for Wiki & Code
    bf16_bases: dict[str, Any] = {}
    for c, cfile in CORPORA.items():
        kld_file = kld_dir / f"{tag}_{c}_bf16.kld"
        st_file = work_dir / "state" / f"llama_base_{tag}_{c}.json"
        if kld_file.exists() and st_file.exists():
            bf16_bases[c] = json.loads(st_file.read_text(encoding="utf-8"))
        else:
            tmp = kld_file.with_suffix(".kld.tmp")
            args = [
                "-v", f"{gdir}:/work:ro",
                "-v", f"{kld_dir}:/kld",
                "-v", f"{DATA_DIR}:/data:ro",
                "--entrypoint", "/app/llama", LLAMA_IMAGE,
                "perplexity", "-m", f"/work/{bf16_gguf.name}",
                "-f", f"/data/{cfile}",
                "--chunks", str(CHUNKS), "-c", str(CTX),
                "--kl-divergence-base", f"/kld/{tmp.name}",
                "-ngl", "99", "-fa", "on", "-t", str(THREADS),
            ]
            _, text, elapsed = run_docker_4090(
                args, f"bf16 base {tag}/{c}", use_gpu=True, log_path=work_dir / "logs" / f"base_{tag}_{c}.log"
            )
            tmp.replace(kld_file)
            parsed = parse_perplexity_output(text)
            rec = {"corpus": c, "ppl": parsed.get("ppl"), "ppl_stderr": parsed.get("ppl_stderr"), "elapsed_sec": elapsed}
            st_file.parent.mkdir(parents=True, exist_ok=True)
            st_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            bf16_bases[c] = rec
            _log(f"[done] BF16 base {tag}/{c}: PPL={rec['ppl']} ({elapsed}s)")

    # 2. Compute disjoint imatrix (40 chunks x 512 on imatrix_calib.txt)
    imat_file = gdir / f"{tag}.imatrix.gguf"
    if not imat_file.exists():
        tmp = imat_file.with_suffix(".tmp.gguf")
        args = [
            "-v", f"{gdir}:/work",
            "-v", f"{DATA_DIR}:/data:ro",
            "--entrypoint", "/app/llama-imatrix", LLAMA_IMAGE,
            "-m", f"/work/{bf16_gguf.name}",
            "-f", f"/data/{IMATRIX_CORPUS}",
            "-o", f"/work/{tmp.name}",
            "--output-format", "gguf",
            "--chunks", str(IMATRIX_CHUNKS), "-c", str(CTX),
            "-ngl", "99", "-fa", "on", "-t", str(THREADS),
        ]
        run_docker_4090(args, f"imatrix {tag}", use_gpu=True, log_path=work_dir / "logs" / f"imatrix_{tag}.log")
        tmp.replace(imat_file)

    # Also read actual llama.cpp imatrix GGUF tensor anisotropy!
    imat_gguf_aniso = _audit_imatrix_gguf_anisotropy(imat_file)

    # 3. Quantize & evaluate plain + imatrix for Q2_K, Q3_K_S, IQ3_S, Q4_K_M
    evals: dict[str, dict[str, Any]] = {"plain": {}, "imat": {}}
    imat_gains: dict[str, dict[str, Any]] = {}

    for mode in ("plain", "imat"):
        for qtype, qtag in GGUF_QUANTS:
            q_gguf = gdir / f"{tag}_{mode}_{qtag}.gguf"
            if not q_gguf.exists():
                tmp = q_gguf.with_suffix(".tmp.gguf")
                q_cmd = ["-v", f"{gdir}:/work", "--entrypoint", "/app/llama-quantize", LLAMA_IMAGE]
                if mode == "imat":
                    q_cmd += ["--imatrix", f"/work/{imat_file.name}"]
                q_cmd += [f"/work/{bf16_gguf.name}", f"/work/{tmp.name}", qtype, str(THREADS)]
                run_docker_4090(
                    q_cmd, f"quant {tag} {mode} {qtype}", use_gpu=False, log_path=work_dir / "logs" / f"quant_{tag}_{mode}_{qtag}.log"
                )
                tmp.replace(q_gguf)

            evals[mode][qtag] = {}
            for c, cfile in CORPORA.items():
                st_file = work_dir / "state" / f"llama_eval_{tag}_{mode}_{qtag}_{c}.json"
                if st_file.exists():
                    rec = json.loads(st_file.read_text(encoding="utf-8"))
                else:
                    kld_file = kld_dir / f"{tag}_{c}_bf16.kld"
                    args = [
                        "-v", f"{gdir}:/work:ro",
                        "-v", f"{kld_dir}:/kld:ro",
                        "-v", f"{DATA_DIR}:/data:ro",
                        "--entrypoint", "/app/llama", LLAMA_IMAGE,
                        "perplexity", "-m", f"/work/{q_gguf.name}",
                        "-f", f"/data/{cfile}",
                        "--chunks", str(CHUNKS), "-c", str(CTX),
                        "--kl-divergence-base", f"/kld/{kld_file.name}", "--kl-divergence",
                        "-ngl", "99", "-fa", "on", "-t", str(THREADS),
                    ]
                    _, text, elapsed = run_docker_4090(
                        args, f"eval {tag}/{mode}/{qtag}/{c}", use_gpu=True, log_path=work_dir / "logs" / f"eval_{tag}_{mode}_{qtag}_{c}.log"
                    )
                    parsed = parse_perplexity_output(text)
                    chunks = parse_chunks(text)
                    delta_ce = math.log(parsed["ppl"] / parsed["base_ppl"]) if ("ppl" in parsed and "base_ppl" in parsed) else None
                    rec = {
                        **parsed,
                        "delta_ce": round(delta_ce, 6) if delta_ce is not None else None,
                        "file_bytes": q_gguf.stat().st_size,
                        "elapsed_sec": elapsed,
                        "chunks": chunks,
                    }
                    rec["boot_mean_kld_ci95"] = single_chunk_bootstrap(rec)
                    st_file.parent.mkdir(parents=True, exist_ok=True)
                    st_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    _log(
                        f"[done] {tag:22s} | {mode:5s} {qtag:4s} | {c:4s} | PPL={rec['ppl']:.4f} "
                        f"(base={rec['base_ppl']:.4f}, dCE={rec['delta_ce']:+.4f}) | "
                        f"KLD={rec['mean_kld']:.5f} | p99={rec.get('p99_kld'):.4f} | Top1={rec['same_top1_pct']:.2f}%"
                    )
                evals[mode][qtag][c] = rec

    # 4. Compute relative imatrix KLD reduction (%) with paired bootstrap CIs!
    for _, qtag in GGUF_QUANTS:
        imat_gains[qtag] = {
            c: paired_chunk_bootstrap(evals["plain"][qtag][c], evals["imat"][qtag][c]) for c in CORPORA
        }

    return {
        "bf16_bases": bf16_bases,
        "imatrix_gguf_anisotropy": imat_gguf_aniso,
        "evals": evals,
        "imatrix_vs_plain_bootstrap": imat_gains,
    }


def _audit_imatrix_gguf_anisotropy(imat_gguf: Path) -> dict[str, Any]:
    """Read actual llama-imatrix GGUF squared-activation vectors (in_sum2 / counts) and measure max/median & CV."""
    r = GGUFReader(str(imat_gguf))
    raw = {t.name: np.asarray(t.data, dtype=np.float64).reshape(-1) for t in r.tensors}
    by_kind: dict[str, list[dict[str, float]]] = {"attn_q": [], "attn_output": [], "ffn_gate": [], "ffn_down": []}
    for name, arr in raw.items():
        if not name.endswith(".in_sum2"):
            continue
        base = name[: -len(".in_sum2")]
        counts = raw.get(base + ".counts")
        denom = float(counts[0]) if (counts is not None and counts.size > 0 and counts[0] > 0) else 1.0
        mean_sq = arr / denom
        for kind in by_kind:
            if f".{kind}.weight.in_sum2" in name:
                by_kind[kind].append(_channel_anisotropy(torch.from_numpy(mean_sq)))
    return {
        k: {
            "n_layers": len(v),
            "mean_max_over_median": round(float(np.mean([x["max_over_median"] for x in v])), 3) if v else None,
            "mean_cv": round(float(np.mean([x["cv"] for x in v])), 4) if v else None,
            "mean_ex2": round(float(np.mean([x["mean_ex2"] for x in v])), 6) if v else None,
        }
        for k, v in by_kind.items()
    }


# ---------------------------------------------------------------------------
# Measurement 3: PyTorch Weight-Only vs. Activation / Joint Quant Flip Matrix
# ---------------------------------------------------------------------------


def fake_quant_weight_asym_g(w: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    orig_shape, orig_dtype = w.shape, w.dtype
    wf = w.detach().float().reshape(-1, group_size)
    qmax = float((1 << bits) - 1)
    w_min = wf.amin(dim=-1, keepdim=True)
    span = wf.amax(dim=-1, keepdim=True) - w_min
    const = span == 0.0
    scale = torch.where(const, torch.ones_like(span), span / qmax)
    q = torch.clamp(torch.round((wf - w_min) / scale), 0.0, qmax)
    w_hat = torch.where(const, w_min.expand_as(wf), q * scale + w_min)
    return w_hat.reshape(orig_shape).to(orig_dtype)


def fake_quant_sym(x: torch.Tensor, bits: int, group_size: int | None = None) -> torch.Tensor:
    """Symmetric mid-tread quantization per-token (group_size=None) or per-group along last dim."""
    orig_shape, orig_dtype = x.shape, x.dtype
    qmax = float((1 << (bits - 1)) - 1)  # 7 for 4-bit, 127 for 8-bit
    xf = x.float()
    if group_size is None:
        max_abs = xf.abs().amax(dim=-1, keepdim=True)
        zero = max_abs == 0.0
        scale = torch.where(zero, torch.ones_like(max_abs), max_abs / qmax)
        q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
        out = torch.where(zero, torch.zeros_like(xf), q * scale)
        return out.to(orig_dtype)
    xr = xf.reshape(-1, group_size)
    max_abs = xr.abs().amax(dim=-1, keepdim=True)
    zero = max_abs == 0.0
    scale = torch.where(zero, torch.ones_like(max_abs), max_abs / qmax)
    q = torch.clamp(torch.round(xr / scale), -qmax, qmax)
    out = torch.where(zero, torch.zeros_like(xr), q * scale)
    return out.reshape(orig_shape).to(orig_dtype)


@contextmanager
def _activation_quant_hooks(model: nn.Module, a_bits: int | None, a_group: int | None):
    if a_bits is None:
        yield
        return
    hooks = []

    def _pre_hook(_mod, inp):
        x = inp[0]
        xq = fake_quant_sym(x, bits=a_bits, group_size=a_group)
        return (xq,) + inp[1:]

    for layer in model.model.layers:
        for mod in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            hooks.append(mod.register_forward_pre_hook(_pre_hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def _eval_chunks_logits_stats(
    model: nn.Module,
    chunks_ids: torch.Tensor,
    device: torch.device,
    *,
    ref_probs_and_ce: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Evaluate exact CE, PPL, Mean KLD (vs BF16 self), and Top-1 agreement on positions [CTX//2..CTX-2] (16,320 tok)."""
    start_pos = CTX // 2
    n_scored = CTX // 2 - 1  # 255 scored tokens/chunk -> 64 * 255 = 16,320 scored tokens!
    n_chunks = int(chunks_ids.shape[0])

    if ref_probs_and_ce is None:
        # Capture reference BF16 log-probs & CE (store top-1 argmax & full log-softmax? Wait: 16320 x 49152 x 2 = 1.6 GB fp16!)
        # Even cleaner: store final hidden states (16320, 2048) bf16 = ONLY 67 MB! Recompute exact ref logits per batch!
        ref_h = torch.empty((n_chunks, n_scored, model.config.hidden_size), dtype=torch.bfloat16)
        tot_nll = 0.0
        tot_tok = 0
        for i in range(0, n_chunks, batch_size):
            xb = chunks_ids[i : i + batch_size].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=xb, use_cache=False).last_hidden_state
                h_sc = h[:, start_pos : start_pos + n_scored, :]
                ref_h[i : i + xb.shape[0]].copy_(h_sc.cpu())
                logits = model.lm_head(h_sc).float()
            targets = xb[:, start_pos + 1 : start_pos + 1 + n_scored]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += int(targets.numel())
        ce = tot_nll / tot_tok
        return {"ref_h": ref_h, "ref_ce": ce, "ref_ppl": math.exp(ce), "n_scored_tokens": tot_tok}

    ref_h, lm_w_ref, ref_ce = ref_probs_and_ce
    tot_nll = 0.0
    tot_kl = 0.0
    tot_top1 = 0
    tot_tok = 0
    for i in range(0, n_chunks, batch_size):
        xb = chunks_ids[i : i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=xb, use_cache=False).last_hidden_state
            h_sc = h[:, start_pos : start_pos + n_scored, :]
            q_logits = model.lm_head(h_sc).float()
            r_logits = F.linear(ref_h[i : i + xb.shape[0]].to(device), lm_w_ref).float()

        targets = xb[:, start_pos + 1 : start_pos + 1 + n_scored]
        nll = F.cross_entropy(q_logits.reshape(-1, q_logits.shape[-1]), targets.reshape(-1), reduction="sum")
        tot_nll += float(nll.item())

        r_lp = F.log_softmax(r_logits, dim=-1)
        q_lp = F.log_softmax(q_logits, dim=-1)
        r_p = r_lp.exp()
        kl = (r_p * (r_lp - q_lp)).sum(dim=-1).clamp_min(0.0).sum()
        tot_kl += float(kl.item())
        tot_top1 += int((r_logits.argmax(dim=-1) == q_logits.argmax(dim=-1)).sum().item())
        tot_tok += int(targets.numel())

    ce = tot_nll / tot_tok
    return {
        "mean_kld": round(tot_kl / tot_tok, 6),
        "ce": round(ce, 6),
        "delta_ce": round(ce - ref_ce, 6),
        "ppl": round(math.exp(ce), 5),
        "ref_ppl": round(math.exp(ref_ce), 5),
        "same_top1_pct": round(100.0 * tot_top1 / tot_tok, 3),
        "n_scored_tokens": tot_tok,
    }


@torch.no_grad()
def run_pytorch_flip_matrix(
    work_dir: Path,
    tag: str,
    hf_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    state_file = work_dir / "state" / f"flip_matrix_{tag}.json"
    if state_file.exists():
        _log(f"[skip] PyTorch W/A flip matrix for {tag} recorded")
        return json.loads(state_file.read_text(encoding="utf-8"))

    _log(f"[run ] Running PyTorch W/A quantization flip matrix for {tag}...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(hf_dir), use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(hf_dir), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    model.config.use_cache = False

    # Prepare both held-out corpora (64 chunks x 512 -> 16,320 scored tokens each!)
    eval_chunks = {c: build_eval_chunks_from_text(tok, DATA_DIR / cfile, n_chunks=CHUNKS, ctx=CTX) for c, cfile in CORPORA.items()}

    # Capture exact BF16 self-reference hidden states & CE
    refs: dict[str, Any] = {}
    for c, ch in eval_chunks.items():
        refs[c] = _eval_chunks_logits_stats(model, ch, device, ref_probs_and_ce=None)
        _log(f"  [flip ref {tag} | {c}] BF16 PPL={refs[c]['ref_ppl']:.4f} (CE={refs[c]['ref_ce']:.5f})")

    # Snapshot original linear weights on CPU so we can cleanly restore between schemes
    target_linears: list[tuple[str, nn.Linear]] = []
    for L, layer in enumerate(model.model.layers):
        for name, mod in (
            (f"L{L}.q", layer.self_attn.q_proj),
            (f"L{L}.k", layer.self_attn.k_proj),
            (f"L{L}.v", layer.self_attn.v_proj),
            (f"L{L}.o", layer.self_attn.o_proj),
            (f"L{L}.gate", layer.mlp.gate_proj),
            (f"L{L}.up", layer.mlp.up_proj),
            (f"L{L}.down", layer.mlp.down_proj),
        ):
            target_linears.append((name, mod))
    orig_weights = {name: mod.weight.detach().cpu().clone() for name, mod in target_linears}
    lm_w_ref = model.lm_head.weight.detach().clone()

    # Exact 8 required schemes: (scheme_name, w_bits, w_mode, w_group, a_bits, a_group)
    schemes = [
        ("W2A16_asym_g32", 2, "asym", 32, None, None),
        ("W3A16_asym_g32", 3, "asym", 32, None, None),
        ("W4A16_asym_g32", 4, "asym", 32, None, None),
        ("W16A4_tok", None, None, None, 4, None),
        ("W16A4_g32", None, None, None, 4, 32),
        ("W4A4_tok", 4, "asym", 32, 4, None),
        ("W4A4_g32", 4, "asym", 32, 4, 32),
        ("W8A8_tok", 8, "sym", None, 8, None),
    ]

    out_schemes: dict[str, dict[str, Any]] = {}
    for s_name, wb, wm, wg, ab, ag in schemes:
        # Apply weight quantization (or restore BF16)
        for name, mod in target_linears:
            w0 = orig_weights[name].to(device)
            if wb is None:
                mod.weight.data.copy_(w0)
            elif wm == "asym":
                mod.weight.data.copy_(fake_quant_weight_asym_g(w0, bits=wb, group_size=wg))
            else:
                mod.weight.data.copy_(fake_quant_sym(w0, bits=wb, group_size=wg))

        out_schemes[s_name] = {}
        with _activation_quant_hooks(model, ab, ag):
            for c, ch in eval_chunks.items():
                st = _eval_chunks_logits_stats(
                    model, ch, device, ref_probs_and_ce=(refs[c]["ref_h"], lm_w_ref, refs[c]["ref_ce"])
                )
                out_schemes[s_name][c] = st
        _log(
            f"  [flip {tag:22s} | {s_name:15s}] "
            f"Wiki KLD={out_schemes[s_name]['wiki']['mean_kld']:.5f} (PPL={out_schemes[s_name]['wiki']['ppl']:.3f}) | "
            f"Code KLD={out_schemes[s_name]['code']['mean_kld']:.5f} (PPL={out_schemes[s_name]['code']['ppl']:.3f})"
        )

    del model, orig_weights, refs, lm_w_ref
    gc.collect()
    torch.cuda.empty_cache()

    rec = {
        "tag": tag,
        "schemes": out_schemes,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description="Part E: dmis-lab/OSP-1.4B Matched Adam vs Muon Quantization Audit")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--checkpoints", type=str, default=",".join(CHECKPOINTS.keys()))
    args = p.parse_args()

    t_all = time.perf_counter()
    device = resolve_4090_strict()
    free_gb, tot_gb = (x / 1e9 for x in torch.cuda.mem_get_info(0))
    _log(f"[Part E OSP-1.4B | GPU] {torch.cuda.get_device_name(0)} | free={free_gb:.2f}GB / {tot_gb:.2f}GB")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    selected = [c.strip() for c in args.checkpoints.split(",") if c.strip()]
    all_results: dict[str, Any] = {
        "experiment": "part_e_osp14b_adam_vs_muon_quant_audit",
        "checkpoints": {},
    }

    for tag in selected:
        info = CHECKPOINTS[tag]
        _log(f"\n==================== {tag} ({info['repo']}) ====================")
        hf_dir = download_checkpoint(args.work_dir, tag, info["repo"])
        bf16_gguf = convert_to_bf16_gguf(args.work_dir, tag, hf_dir)
        geom = measure_spectrum_and_activations(args.work_dir, tag, hf_dir, device)
        gguf_res = run_gguf_ladder_for_ckpt(args.work_dir, tag, bf16_gguf)
        flip_res = run_pytorch_flip_matrix(args.work_dir, tag, hf_dir, device)

        # Strip heavy per-layer/per-chunk arrays only? Keep clean full JSON in work_dir and sanitized summary in results/
        all_results["checkpoints"][tag] = {
            "repo": info["repo"],
            "pair": info["pair"],
            "optimizer": info["opt"],
            "weight_spectrum_summary": geom["weight_spectrum_summary"],
            "activation_geometry_summary": geom["activation_geometry_summary"],
            "per_layer_spectrum": geom["per_layer_spectrum"],
            "per_layer_activations": geom["per_layer_activations"],
            "llama_cpp_ladder": gguf_res,
            "pytorch_flip_matrix": flip_res,
        }

    # Cross-checkpoint paired chunk-bootstrap comparisons (Muon vs Adam on identical corpus chunks)
    pair_specs = [
        ("100b_muon_vs_adam", "100b_adam", "100b_muon"),
        ("100b_muon_only_vs_adam", "100b_adam", "100b_muon_only"),
        ("1t_muon_vs_adam", "1t_adam", "1t_muon_ssnorm_embproj"),
    ]
    pair_comps: dict[str, Any] = {}
    for pname, base_tag, cand_tag in pair_specs:
        if base_tag not in all_results["checkpoints"] or cand_tag not in all_results["checkpoints"]:
            continue
        b_ev = all_results["checkpoints"][base_tag]["llama_cpp_ladder"]["evals"]
        c_ev = all_results["checkpoints"][cand_tag]["llama_cpp_ladder"]["evals"]
        pair_comps[pname] = {}
        for mode in ("plain", "imat"):
            pair_comps[pname][mode] = {}
            for _, qtag in GGUF_QUANTS:
                pair_comps[pname][mode][qtag] = {
                    c: paired_chunk_bootstrap(b_ev[mode][qtag][c], c_ev[mode][qtag][c]) for c in CORPORA
                }
    all_results["pairwise_muon_vs_adam_bootstrap"] = pair_comps

    all_results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    out_json = RESULTS_DIR / "part_e_osp14b_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    _log(f"\n[Part E Complete] Wrote {out_json} in {all_results['total_elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
