"""Part C: Quantization KL-Divergence & Free Gauge Rebalancing Evaluation Harness.

Runs llama.cpp (default image: ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1) via Docker:
  - Track 2 (Qwen2.5-7B A/B): single GPU by default (ROUTH_TRACK2_GPUS, default "0")
  - Track 1 (Qwen4-35B-A3B Quant Ladder): multi-GPU by default (ROUTH_TRACK1_GPUS, default "0,1")

Stores temporary .kld reference logit files in --kld-dir (default: ./models/quant-audit/kld)
and parses exact PPL, Mean KLD (nats), Median/Max/p99 KLD, Same Top-1 Token (%), and disk
footprint into results/part_c_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = RESULTS_DIR / "part_c_logs"

DEFAULT_MODELS_ROOT = Path(os.environ.get("ROUTH_MODELS_ROOT", str(ROOT_DIR / "models")))
DEFAULT_QUANT_AUDIT_DIR = Path(
    os.environ.get("ROUTH_QUANT_AUDIT_DIR", str(DEFAULT_MODELS_ROOT / "quant-audit"))
)
DEFAULT_KLD_DIR = Path(os.environ.get("ROUTH_KLD_DIR", str(DEFAULT_QUANT_AUDIT_DIR / "kld")))
DEFAULT_QWEN4_DIR = Path(
    os.environ.get(
        "ROUTH_QWEN4_GGUF_DIR",
        str(DEFAULT_MODELS_ROOT / "Qwen4-35B-A3B-GGUF"),
    )
)

DEFAULT_LLAMA_IMG = os.environ.get(
    "ROUTH_LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1"
)
DEFAULT_TRACK2_GPUS = os.environ.get("ROUTH_TRACK2_GPUS", "0")
DEFAULT_TRACK1_GPUS = os.environ.get("ROUTH_TRACK1_GPUS", "0,1")


def parse_perplexity_output(text: str) -> dict[str, Any]:
    """Parse llama.cpp v1.1.1 perplexity / kl-divergence stdout/stderr cleanly."""
    out: dict[str, Any] = {}
    pm = r"(?:\+/-|±)"

    # Base mode: Final estimate: PPL = 7.1234 +/- 0.0456
    m_ppl = re.search(rf"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ppl:
        out["ppl"] = float(m_ppl.group(1))
        out["ppl_stderr"] = float(m_ppl.group(2))

    # Eval mode: Mean PPL(Q) : 6.783629 ± 0.130271
    m_ppl_q = re.search(rf"Mean\s+PPL\(Q\)\s*:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ppl_q:
        out["ppl"] = float(m_ppl_q.group(1))
        out["ppl_stderr"] = float(m_ppl_q.group(2))

    m_ppl_b = re.search(rf"Mean\s+PPL\(base\)\s*:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)", text)
    if m_ppl_b:
        out["base_ppl"] = float(m_ppl_b.group(1))
        out["base_ppl_stderr"] = float(m_ppl_b.group(2))

    m_dppl = re.search(rf"Mean\s+PPL\(Q\)-PPL\(base\)\s*:\s*([0-9.eE+-]+)\s*{pm}\s*([0-9.eE+-]+)", text)
    if m_dppl:
        out["delta_ppl"] = float(m_dppl.group(1))

    # Mean KLD: 0.032641 ± 0.000535
    m_kld = re.search(rf"Mean\s+KLD:\s*([0-9.eE+-]+)\s*{pm}\s*([0-9.eE+-]+)", text)
    if m_kld:
        out["mean_kld"] = float(m_kld.group(1))
        out["mean_kld_stderr"] = float(m_kld.group(2))

    m_p99 = re.search(r"99(?:\.0)?%\s+(?:KLD|quantile):\s*([0-9.eE+-]+)", text)
    if m_p99:
        out["p99_kld"] = float(m_p99.group(1))

    m_p999 = re.search(r"99\.9%\s+(?:KLD|quantile):\s*([0-9.eE+-]+)", text)
    if m_p999:
        out["p999_kld"] = float(m_p999.group(1))

    m_p95 = re.search(r"95(?:\.0)?%\s+(?:KLD|quantile):\s*([0-9.eE+-]+)", text)
    if m_p95:
        out["p95_kld"] = float(m_p95.group(1))

    m_med = re.search(r"Median\s+KLD:\s*([0-9.eE+-]+)", text)
    if m_med:
        out["median_kld"] = float(m_med.group(1))

    m_max = re.search(r"Maximum\s+KLD:\s*([0-9.eE+-]+)", text)
    if m_max:
        out["max_kld"] = float(m_max.group(1))

    m_rms = re.search(rf"RMS\s+Δp\s*:\s*([0-9.]+)\s*{pm}\s*([0-9.]+)\s*%", text)
    if m_rms:
        out["rms_delta_p_pct"] = float(m_rms.group(1))

    # Same top p: 91.446 ± 0.219 %
    m_top1 = re.search(
        rf"(?:Same\s+top(?:\s+p|-1(?:\s+token)?)|Top-1\s+agreement)\s*:\s*([0-9.]+)\s*(?:{pm}\s*([0-9.]+))?\s*%",
        text,
        re.IGNORECASE,
    )
    if m_top1:
        out["same_top1_pct"] = float(m_top1.group(1))
        if m_top1.group(2):
            out["same_top1_stderr"] = float(m_top1.group(2))

    # Parse CUDA buffer allocations (MiB) reported by llama.cpp
    cuda_bufs = re.findall(r"CUDA(\d+)\s+model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", text)
    if cuda_bufs:
        per_gpu: dict[str, float] = {}
        for dev, mib in cuda_bufs:
            per_gpu[f"CUDA{dev}_model_mib"] = float(mib)
        out["vram_model_gb"] = round(sum(per_gpu.values()) / 1024.0, 2)
        out["vram_breakdown"] = per_gpu

    kv_bufs = re.findall(r"CUDA(\d+)\s+KV\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", text)
    if kv_bufs:
        out["vram_kv_gb"] = round(sum(float(m) for _, m in kv_bufs) / 1024.0, 2)

    compute_bufs = re.findall(r"CUDA(\d+)\s+compute\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", text)
    if compute_bufs:
        out["vram_compute_gb"] = round(sum(float(m) for _, m in compute_bufs) / 1024.0, 2)

    if "vram_model_gb" in out:
        out["vram_total_gb"] = round(
            out.get("vram_model_gb", 0.0)
            + out.get("vram_kv_gb", 0.0)
            + out.get("vram_compute_gb", 0.0),
            2,
        )

    m_off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", text)
    if m_off:
        out["layers_offloaded"] = f"{m_off.group(1)}/{m_off.group(2)}"

    return out


def run_llama_perplexity(
    run_name: str,
    model_host_path: Path,
    corpus_host_path: Path,
    kld_host_path: Path,
    mode: str,  # "base" (save logits) or "eval" (compute KLD vs base)
    gpu_ids: list[str],
    models_root: Path = DEFAULT_MODELS_ROOT,
    llama_img: str = DEFAULT_LLAMA_IMG,
    chunks: int = 64,
    ctx_size: int = 512,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run /app/llama perplexity inside pinned Docker container and return parsed metrics."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    kld_dir = kld_host_path.resolve().parent
    kld_dir.mkdir(parents=True, exist_ok=True)

    gpu_arg = f'"device={",".join(gpu_ids)}"'
    uid_gid = f"{os.getuid()}:{os.getgid()}"

    models_root_resolved = models_root.resolve()
    model_resolved = model_host_path.resolve()
    try:
        model_rel = model_resolved.relative_to(models_root_resolved)
        mount_models_dir = models_root_resolved
    except ValueError:
        mount_models_dir = model_resolved.parent
        model_rel = Path(model_resolved.name)

    model_container_path = f"/models/{model_rel}"
    corpus_container_path = f"/data/{corpus_host_path.name}"
    kld_container_path = f"/kld/{kld_host_path.name}"

    cmd = [
        "docker",
        "run",
        "--rm",
        "-u",
        uid_gid,
        "--gpus",
        gpu_arg,
        "-v",
        f"{mount_models_dir}:/models:ro",
        "-v",
        f"{kld_dir}:/kld:rw",
        "-v",
        f"{DATA_DIR}:/data:ro",
        "--entrypoint",
        "/app/llama",
        llama_img,
        "perplexity",
        "-m",
        model_container_path,
        "-f",
        corpus_container_path,
        "--chunks",
        str(chunks),
        "-c",
        str(ctx_size),
        "--kl-divergence-base",
        kld_container_path,
    ]
    if mode == "eval":
        cmd.append("--kl-divergence")
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.time()
    print(f"\n[part-c] Running {run_name} ({mode}) on GPUs={len(gpu_ids)}...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)

    combined = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    log_file = LOGS_DIR / f"{run_name}.log"
    log_file.write_text(combined, encoding="utf-8")

    if proc.returncode != 0:
        print(f"[error] {run_name} failed (rc={proc.returncode}); see {log_file}", flush=True)
        tail = "\n".join(combined.splitlines()[-25:])
        print(tail, flush=True)
        raise RuntimeError(f"{run_name} failed with returncode {proc.returncode}")

    parsed = parse_perplexity_output(combined)
    parsed["run_name"] = run_name
    parsed["mode"] = mode
    try:
        parsed["model_path"] = str(model_resolved.relative_to(models_root_resolved.parent))
    except ValueError:
        parsed["model_path"] = model_host_path.name
    parsed["corpus"] = corpus_host_path.name
    parsed["elapsed_sec"] = elapsed
    parsed["log_file"] = str(log_file.relative_to(ROOT_DIR))
    if model_host_path.exists():
        # Handle split GGUF shards if filename ends with -00001-of-0000N.gguf
        m_split = re.match(r"^(.*)-\d{5}-of-\d{5}\.gguf$", model_host_path.name)
        if m_split:
            prefix = m_split.group(1)
            shards = list(model_host_path.parent.glob(f"{prefix}-*-of-*.gguf"))
            parsed["disk_gb"] = round(sum(s.stat().st_size for s in shards) / 1e9, 2)
        else:
            parsed["disk_gb"] = round(model_host_path.stat().st_size / 1e9, 2)

    print(
        f"[done] {run_name} ({elapsed}s) | PPL={parsed.get('ppl')} | "
        f"MeanKLD={parsed.get('mean_kld')} | p99={parsed.get('p99_kld')} | "
        f"Top1={parsed.get('same_top1_pct')}% | VRAM={parsed.get('vram_total_gb')}GB",
        flush=True,
    )
    return parsed


def load_results(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"track2_qwen25_7b": {}, "track1_qwen4_35b": {}}


def save_results(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_track2(
    results_path: Path,
    models_root: Path = DEFAULT_MODELS_ROOT,
    quant_audit_dir: Path = DEFAULT_QUANT_AUDIT_DIR,
    kld_dir: Path = DEFAULT_KLD_DIR,
    gpu_ids: list[str] | None = None,
    llama_img: str = DEFAULT_LLAMA_IMG,
    chunks: int = 64,
    ctx_size: int = 512,
) -> None:
    """Track 2: Zero-Loss Gauge-Rebalance A/B on Qwen2.5-7B."""
    data = load_results(results_path)
    t2 = data.setdefault("track2_qwen25_7b", {})
    t2_dir = quant_audit_dir / "track2"
    gpus = gpu_ids if gpu_ids is not None else [g.strip() for g in DEFAULT_TRACK2_GPUS.split(",") if g.strip()]

    corpora = [
        ("wiki", DATA_DIR / "wikitext2_test.txt"),
        ("code", DATA_DIR / "real_python_code.txt"),
    ]
    models = [
        ("orig_bf16", t2_dir / "qwen25_7b_orig_bf16.gguf", "base"),
        ("rebal_bf16", t2_dir / "qwen25_7b_rebal_bf16.gguf", "eval"),
        ("orig_q4km", t2_dir / "qwen25_7b_orig_q4km.gguf", "eval"),
        ("rebal_q4km", t2_dir / "qwen25_7b_rebal_q4km.gguf", "eval"),
        ("orig_q2k", t2_dir / "qwen25_7b_orig_q2k.gguf", "eval"),
        ("rebal_q2k", t2_dir / "qwen25_7b_rebal_q2k.gguf", "eval"),
    ]

    for cname, cpath in corpora:
        kld_path = kld_dir / f"qwen25_7b_{cname}_bf16.kld"
        c_res = t2.setdefault(cname, {})
        for mname, mpath, mode in models:
            if mname in c_res and (mode == "eval" or kld_path.exists()):
                print(f"[skip] Track 2 {cname}/{mname} already recorded", flush=True)
                continue
            res = run_llama_perplexity(
                run_name=f"track2_{cname}_{mname}",
                model_host_path=mpath,
                corpus_host_path=cpath,
                kld_host_path=kld_path,
                mode=mode,
                gpu_ids=gpus,
                models_root=models_root,
                llama_img=llama_img,
                chunks=chunks,
                ctx_size=ctx_size,
                extra_args=["-ngl", "99", "-fa", "on", "-t", "16"],
            )
            c_res[mname] = res
            save_results(results_path, data)


def run_track1(
    results_path: Path,
    models_root: Path = DEFAULT_MODELS_ROOT,
    quant_audit_dir: Path = DEFAULT_QUANT_AUDIT_DIR,
    qwen4_gguf_dir: Path = DEFAULT_QWEN4_DIR,
    kld_dir: Path = DEFAULT_KLD_DIR,
    gpu_ids: list[str] | None = None,
    llama_img: str = DEFAULT_LLAMA_IMG,
    chunks: int = 64,
    ctx_size: int = 512,
    bf16_extra_args: list[str] | None = None,
) -> None:
    """Track 1: Qwen4-35B-A3B Quant Ladder (BF16 vs UD-Q6_K_XL vs UD-Q4_K_XL vs UD-Q2_K_XL)."""
    data = load_results(results_path)
    t1 = data.setdefault("track1_qwen4_35b", {})
    gpus = gpu_ids if gpu_ids is not None else [g.strip() for g in DEFAULT_TRACK1_GPUS.split(",") if g.strip()]

    corpora = [
        ("wiki", DATA_DIR / "wikitext2_test.txt"),
        ("code", DATA_DIR / "real_python_code.txt"),
    ]
    bf16_cand = quant_audit_dir / "Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
    bf16_path = bf16_cand if bf16_cand.exists() else (qwen4_gguf_dir / "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf")
    q6_path = qwen4_gguf_dir / "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    q4_path = qwen4_gguf_dir / "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    q2_cand = quant_audit_dir / "Qwen4-35B-A3B-GGUF/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
    q2_path = q2_cand if q2_cand.exists() else (qwen4_gguf_dir / "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf")

    # Fit-params layout for 2x 24 GB GPUs (~45 GB combined free VRAM):
    # - BF16 puts all 42 attention layers + blocks 0-23 MoE experts on GPUs and offloads
    #   blocks 24-40 MoE experts to system DDR5 RAM.
    # - UD-Q6_K_XL, UD-Q4_K_XL, and UD-Q2_K_XL fit 100% of active layers on 2x 24 GB GPUs (-ngl 99).
    bf16_ot = (
        r"blk\.12\.ffn_(gate|up|gate_up|down).*=CUDA1,"
        r"blk\.24\.ffn_(gate|gate_up|down).*=CPU,"
        + ",".join(
            rf"blk\.{i}\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
            for i in range(25, 41)
        )
    )
    default_bf16_args = bf16_extra_args if bf16_extra_args is not None else [
        "-ngl", "42",
        "-ts", "13,29",
        "-ot", bf16_ot,
        "-fa", "on",
        "-t", "16",
    ]
    quant_args_fit = ["-ngl", "99", "-fa", "on", "-t", "16"]

    models = [
        ("BF16", bf16_path, "base", default_bf16_args),
        ("UD-Q6_K_XL", q6_path, "eval", quant_args_fit),
        ("UD-Q4_K_XL", q4_path, "eval", quant_args_fit),
        ("UD-Q2_K_XL", q2_path, "eval", quant_args_fit),
    ]

    for cname, cpath in corpora:
        kld_path = kld_dir / f"qwen4_{cname}_bf16.kld"
        c_res = t1.setdefault(cname, {})
        for mname, mpath, mode, extra in models:
            if mname in c_res and (mode == "eval" or kld_path.exists()):
                print(f"[skip] Track 1 {cname}/{mname} already recorded", flush=True)
                continue
            res = run_llama_perplexity(
                run_name=f"track1_{cname}_{mname}",
                model_host_path=mpath,
                corpus_host_path=cpath,
                kld_host_path=kld_path,
                mode=mode,
                gpu_ids=gpus,
                models_root=models_root,
                llama_img=llama_img,
                chunks=chunks,
                ctx_size=ctx_size,
                extra_args=extra,
            )
            c_res[mname] = res
            save_results(results_path, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part C Quantization KL-Divergence Runner")
    parser.add_argument("--track", choices=["track2", "track1", "all"], default="all")
    parser.add_argument("--chunks", type=int, default=64)
    parser.add_argument("--ctx-size", type=int, default=512)
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT, help="Root directory containing GGUF models")
    parser.add_argument("--quant-audit-dir", type=Path, default=DEFAULT_QUANT_AUDIT_DIR, help="Directory containing Track 2 & scratch audit GGUFs")
    parser.add_argument("--qwen4-gguf-dir", type=Path, default=DEFAULT_QWEN4_DIR, help="Directory containing Qwen4-35B-A3B GGUF shards")
    parser.add_argument("--kld-dir", type=Path, default=DEFAULT_KLD_DIR, help="Directory to store temporary .kld logit files")
    parser.add_argument("--track2-gpus", type=str, default=DEFAULT_TRACK2_GPUS, help="Comma-separated GPU IDs/UUIDs for Track 2")
    parser.add_argument("--track1-gpus", type=str, default=DEFAULT_TRACK1_GPUS, help="Comma-separated GPU IDs/UUIDs for Track 1")
    parser.add_argument("--llama-image", type=str, default=DEFAULT_LLAMA_IMG, help="Docker image for llama.cpp")
    parser.add_argument("--results-json", type=Path, default=RESULTS_DIR / "part_c_results.json")
    args = parser.parse_args()

    t2_gpus = [g.strip() for g in args.track2_gpus.split(",") if g.strip()]
    t1_gpus = [g.strip() for g in args.track1_gpus.split(",") if g.strip()]

    if args.track in ("track2", "all"):
        run_track2(
            args.results_json,
            models_root=args.models_root,
            quant_audit_dir=args.quant_audit_dir,
            kld_dir=args.kld_dir,
            gpu_ids=t2_gpus,
            llama_img=args.llama_image,
            chunks=args.chunks,
            ctx_size=args.ctx_size,
        )
    if args.track in ("track1", "all"):
        run_track1(
            args.results_json,
            models_root=args.models_root,
            quant_audit_dir=args.quant_audit_dir,
            qwen4_gguf_dir=args.qwen4_gguf_dir,
            kld_dir=args.kld_dir,
            gpu_ids=t1_gpus,
            llama_img=args.llama_image,
            chunks=args.chunks,
            ctx_size=args.ctx_size,
        )


if __name__ == "__main__":
    main()
