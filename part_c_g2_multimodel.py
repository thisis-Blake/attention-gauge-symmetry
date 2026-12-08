"""Part C G2 multi-model check of zero-loss SwiGLU down_proj column L2 equalization.

Questions
---------
1. Does `swiglu_down_l2_eq` (rebalance_swiglu_ab.py --swiglu-mode down_l2_eq) generalize from
   Qwen2.5-7B to a different model family (Llama-3.1-8B)?
2. Does it also help at 3-bit (Q3_K_S, Q3_K_M), next to 2-bit (Q2_K, IQ2_M) and 4-bit (Q4_K_M)?

Pipeline per model (resumable: every step is skipped when its output already exists)
-------------------------------------------------------------------------------------
  convert    HF checkpoints (orig, down_l2_eq) -> BF16 GGUF with llama.cpp convert_hf_to_gguf.py
  integrity  the two BF16 GGUFs must hold the same tensors, byte for byte, except
             blk.*.ffn_up.weight and blk.*.ffn_down.weight; metadata differences are listed
  base       orig BF16 reference logits per corpus (llama-perplexity --kl-divergence-base);
             a model whose references were kept from an earlier run reuses them
  imatrix    one importance matrix per variant, from the same disjoint calibration text
  quantize   plain Q2_K/Q3_K_S/Q3_K_M/Q4_K_M and imatrix Q2_K/IQ2_M/Q3_K_S/Q3_K_M/Q4_K_M
  eval       every quant, and the BF16 exports, scored against the orig BF16 reference
  collect    results/part_c_g2_multimodel.json and the comparison tables

GPU safety
----------
GPU steps run one at a time on the single GPU named by the ROUTH_GPU environment variable
(its UUID; read at run time and never written to any output). ROUTH_GPU_DENY lists UUID
prefixes the script must refuse. Before each run the GPU must report --min-free-mib free; while
it runs, a watchdog kills our container if free memory falls below --kill-free-mib or if our
run grows past --max-use-mib (default 6500). Offload
stays under ~6.5 GB: -ngl 99 for the 2-5 GB quants and -ngl 8 (CPU+GPU hybrid, 16 threads) for
BF16 references, BF16 checks and imatrix runs. Quantization runs on the CPU only.

Example
-------
  ROUTH_GPU=GPU-<uuid> ROUTH_GPU_DENY=GPU-<other-uuid> \\
    uv run python part_c_g2_multimodel.py --quant-audit-dir ./models/quant-audit --steps all
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from part_c_eval import parse_perplexity_output

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = RESULTS_DIR / "part_c_logs"
BUILD_LOGS_DIR = LOGS_DIR / "g2mm_build"
RESULTS_JSON = RESULTS_DIR / "part_c_g2_multimodel.json"
PRIOR_QWEN_JSON = RESULTS_DIR / "part_c_g2_imatrix_perm.json"
CONVERTER = ROOT_DIR / "tools" / "llama_cpp_convert" / "convert_hf_to_gguf.py"
GGUF_PY_DIR = ROOT_DIR / "tools" / "llama_cpp_convert" / "gguf-py"

EVAL_IMAGE = os.environ.get("ROUTH_LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1")
TOOLS_IMAGE = os.environ.get("ROUTH_LLAMA_TOOLS_IMAGE", "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1")

CHUNKS = 64
CTX = 512
SCORED_PER_CHUNK = CTX // 2 - 1  # llama-perplexity scores the second half of each chunk: 255 tokens
IMATRIX_CORPUS = "imatrix_calib.txt"
IMATRIX_CHUNKS = 40
THREADS = 16
NGL_FULL = "99"
NGL_HYBRID = "8"

CORPORA = {"wiki": "wikitext2_test.txt", "code": "real_python_code.txt"}
CORPUS_LABELS = {"wiki": "WikiText-2", "code": "Python code"}
VARIANTS = ("orig", "down_l2_eq")
QUANTS: list[tuple[str, str, str]] = [  # (mode, llama.cpp type, file tag)
    ("plain", "Q2_K", "q2k"),
    ("plain", "Q3_K_S", "q3ks"),
    ("plain", "Q3_K_M", "q3km"),
    ("plain", "Q4_K_M", "q4km"),
    ("imat", "Q2_K", "q2k"),
    ("imat", "IQ2_M", "iq2m"),
    ("imat", "Q3_K_S", "q3ks"),
    ("imat", "Q3_K_M", "q3km"),
    ("imat", "Q4_K_M", "q4km"),
]

MODELS: dict[str, dict[str, Any]] = {
    "llama31_8b": {
        "label": "Llama-3.1-8B",
        "hf_source": (
            "unsloth/Meta-Llama-3.1-8B @ e9a141a2 (base model; its four safetensors shards are "
            "byte-identical, by Hub SHA-256, to NousResearch/Meta-Llama-3.1-8B)"
        ),
        "hf_dirs": {"orig": "Llama-3.1-8B", "down_l2_eq": "Llama-3.1-8B-down_l2_eq"},
        "gguf_dir": "track2_llama",
        "kld": {"wiki": "llama31_8b_wiki_bf16.kld", "code": "llama31_8b_code_bf16.kld"},
        "kld_kept": False,
    },
    "qwen25_7b": {
        "label": "Qwen2.5-7B",
        "hf_source": "Qwen/Qwen2.5-7B",
        "hf_dirs": {"orig": "Qwen2.5-7B", "down_l2_eq": "Qwen2.5-7B-down_l2_eq"},
        "gguf_dir": "track2_qwen",
        "kld": {"wiki": "qwen25_7b_wiki_bf16.kld", "code": "qwen25_7b_code_bf16.kld"},
        "kld_kept": True,
    },
}

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_PM = r"\s*(?:±|\+/-)\s*"
_NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
# One row of the --kl-divergence chunk table (cumulative values):
# chunk  PPL ± se  ln(PPL(Q)/PPL(base)) ± se  KL Divergence ± se  Δp RMS ± se %  Same top p ± se %
_CHUNK_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+{_NUM}{_PM}{_NUM}\s+{_NUM}{_PM}{_NUM}\s+{_NUM}{_PM}{_NUM}"
    rf"\s+{_NUM}{_PM}{_NUM}\s*%\s+{_NUM}{_PM}{_NUM}\s*%\s*$",
    re.M,
)
_FINAL_PPL_RE = re.compile(rf"Final estimate:\s*PPL\s*=\s*{_NUM}{_PM}{_NUM}")

_print_lock = threading.Lock()
_container_ids = itertools.count()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Paths:
    """Every file location, under one quant-audit root (outside the repo)."""

    def __init__(self, quant_audit_dir: Path) -> None:
        self.qa = quant_audit_dir.resolve()
        self.kld_dir = self.qa / "kld"
        self.state_dir = self.qa / "g2mm_runs"
        replacements = [
            (str(self.qa), "models/quant-audit"),
            (str(self.qa.parent), "models"),
            (str(ROOT_DIR), "."),
            (str(Path.home()), "~"),
        ]
        disk_root = str(self.qa.parent.parent)
        if disk_root not in ("/", ""):
            replacements.append((disk_root, "<models-disk>"))
        self._replacements = sorted(replacements, key=lambda kv: len(kv[0]), reverse=True)
        self.forbidden = [str(Path.home()), str(self.qa)] + ([disk_root] if disk_root not in ("/", "") else [])

    def sanitize(self, text: str) -> str:
        for old, new in self._replacements:
            text = text.replace(old, new)
        return _UUID_RE.sub("<uuid>", text)

    def gdir(self, m: str) -> Path:
        return self.qa / MODELS[m]["gguf_dir"]

    def hf(self, m: str, v: str) -> Path:
        return self.qa / MODELS[m]["hf_dirs"][v]

    def bf16(self, m: str, v: str) -> Path:
        return self.gdir(m) / f"{m}_{v}_bf16.gguf"

    def imatrix(self, m: str, v: str) -> Path:
        return self.gdir(m) / f"{m}_{v}.imatrix.gguf"

    def quant(self, m: str, v: str, mode: str, tag: str) -> Path:
        return self.gdir(m) / f"{m}_{v}_{mode}_{tag}.gguf"

    def kld(self, m: str, corpus: str) -> Path:
        return self.kld_dir / MODELS[m]["kld"][corpus]

    def state(self, name: str) -> Path:
        return self.state_dir / f"{name}.json"


class Gpu:
    """The one GPU we may use, with a free-memory gate before runs and a watchdog during them."""

    def __init__(self, uuid: str, deny: list[str], min_free_mib: int, kill_free_mib: int, max_use_mib: int,
                 wait_max_sec: int) -> None:
        if not uuid.startswith("GPU-"):
            raise SystemExit("ROUTH_GPU must be a GPU UUID (GPU-...)")
        if any(uuid.startswith(d) for d in deny if d):
            raise SystemExit("ROUTH_GPU names a GPU listed in ROUTH_GPU_DENY; refusing to run")
        self.uuid = uuid
        self.min_free_mib = min_free_mib
        self.kill_free_mib = kill_free_mib
        self.max_use_mib = max_use_mib
        self.wait_max_sec = wait_max_sec
        self.name = self.mem()[2]

    def mem(self) -> tuple[int, int, str]:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.used,name", "--format=csv,noheader,nounits", "-i", self.uuid],
            capture_output=True, text=True, timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError("nvidia-smi could not query the selected GPU")
        free, used, name = [x.strip() for x in proc.stdout.strip().split(",", 2)]
        return int(free), int(used), name

    def wait_for_free(self, what: str) -> tuple[int, int]:
        deadline = time.time() + self.wait_max_sec
        while True:
            free, used, _ = self.mem()
            if free >= self.min_free_mib:
                return free, used
            if time.time() > deadline:
                raise RuntimeError(f"{what}: GPU stayed below {self.min_free_mib} MiB free; stopping")
            log(f"[vram] {what}: {free} MiB free, need {self.min_free_mib}; waiting 30 s")
            time.sleep(30)


def run_container(args: list[str], what: str, gpu: Gpu | None) -> tuple[int, str, float, int | None]:
    """docker run --rm (no network, our uid) and return (rc, stdout+stderr, seconds, peak MiB)."""
    cname = f"g2mm-{os.getpid()}-{next(_container_ids)}"
    cmd = ["docker", "run", "--rm", "--name", cname, "--network", "none", "-u", f"{os.getuid()}:{os.getgid()}"]
    if gpu is not None:
        cmd += ["--gpus", f"device={gpu.uuid}"]
    cmd += args

    used0 = 0
    if gpu is not None:
        free0, used0 = gpu.wait_for_free(what)
        log(f"[vram] {what}: {free0} MiB free before start")

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = 0
    killed = threading.Event()
    stop = threading.Event()

    def watch() -> None:
        nonlocal peak
        assert gpu is not None
        while not stop.is_set():
            try:
                free, used, _ = gpu.mem()
            except Exception:
                stop.wait(1.0)
                continue
            peak = max(peak, used - used0)
            too_low = free < gpu.kill_free_mib
            too_big = used - used0 > gpu.max_use_mib
            if (too_low or too_big) and not killed.is_set():
                killed.set()
                why = f"only {free} MiB free" if too_low else f"our run grew to {used - used0} MiB"
                log(f"[vram] {what}: {why}; killing our container")
                subprocess.run(["docker", "kill", cname], capture_output=True, text=True)
            stop.wait(1.0)

    watcher = None
    if gpu is not None:
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    out, err = proc.communicate()
    stop.set()
    if watcher is not None:
        watcher.join()
    elapsed = round(time.time() - t0, 2)
    text = out + "\n--- STDERR ---\n" + err
    if killed.is_set():
        raise RuntimeError(f"{what}: killed by the VRAM watchdog")
    return proc.returncode, text, elapsed, (peak if gpu is not None else None)


def write_log(paths: Paths, path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(paths.sanitize(text), encoding="utf-8")
    return str(path.relative_to(ROOT_DIR))


def save_state(paths: Paths, name: str, record: dict[str, Any]) -> None:
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.state(name).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(paths.state(name))


def load_state(paths: Paths, name: str) -> dict[str, Any] | None:
    p = paths.state(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fail(what: str, text: str, log_rel: str) -> None:
    tail = "\n".join(text.splitlines()[-25:])
    log(f"[error] {what} failed; log: {log_rel}\n{tail}")
    raise RuntimeError(f"{what} failed")


# ---------------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------------

_LAUNCHER = (
    "import os, runpy, sys; s = sys.argv[1]; sys.path.insert(0, os.path.dirname(s)); "
    "sys.argv = sys.argv[1:]; runpy.run_path(s, run_name='__main__')"
)


def step_convert(paths: Paths, m: str, v: str) -> None:
    out = paths.bf16(m, v)
    if out.exists():
        log(f"[skip] convert {out.name} exists")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.gguf")
    what = f"convert {m}/{v}"
    log(f"[run ] {what} -> {out.name}")
    # Isolated interpreter: the model folder is read as data, never imported from.
    cmd = [sys.executable, "-I", "-c", _LAUNCHER, str(CONVERTER), str(paths.hf(m, v)),
           "--outtype", "bf16", "--outfile", str(tmp)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(THREADS))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT_DIR))
    text = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    log_rel = write_log(paths, BUILD_LOGS_DIR / f"g2mm_{m}_{v}_convert.log", text)
    if proc.returncode != 0:
        fail(what, text, log_rel)
    tmp.replace(out)
    log(f"[done] {what} ({round(time.time() - t0, 1)} s, {out.stat().st_size / 1e9:.2f} GB)")


def step_integrity(paths: Paths, m: str) -> dict[str, Any]:
    name = f"integrity_{m}"
    prior = load_state(paths, name)
    if prior is not None:
        log(f"[skip] integrity {m} recorded")
        return prior
    import numpy as np

    if str(GGUF_PY_DIR) not in sys.path:
        sys.path.insert(0, str(GGUF_PY_DIR))
    from gguf import GGUFReader  # type: ignore[import-not-found]

    log(f"[run ] integrity {m}: comparing the two BF16 GGUFs")
    t0 = time.time()
    ra, rb = GGUFReader(paths.bf16(m, "orig")), GGUFReader(paths.bf16(m, "down_l2_eq"))

    def kv(reader: Any) -> dict[str, Any]:
        return {f.name: f.contents() for f in reader.fields.values() if not f.name.startswith("GGUF.")}

    ka, kb = kv(ra), kv(rb)
    meta_diff = sorted(k for k in set(ka) | set(kb) if ka.get(k) != kb.get(k))
    meta_diff_values = {
        k: {"orig": ka.get(k), "down_l2_eq": kb.get(k)}
        for k in meta_diff
        if not isinstance(ka.get(k), list) and not isinstance(kb.get(k), list)
    }
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}
    only_one = sorted(set(ta) ^ set(tb))
    common = sorted(set(ta) & set(tb))
    layout_diff = [
        n for n in common
        if list(ta[n].shape) != list(tb[n].shape) or ta[n].tensor_type != tb[n].tensor_type
    ]
    data_diff = [n for n in common if n not in layout_diff and not np.array_equal(ta[n].data, tb[n].data)]
    expected = {n for n in common if re.fullmatch(r"blk\.\d+\.ffn_(up|down)\.weight", n)}
    unexpected = sorted(set(data_diff) - expected)
    unchanged_expected = sorted(expected - set(data_diff))
    record = {
        "n_tensors": len(ta),
        "tensors_only_in_one_file": only_one,
        "tensor_layout_differences": layout_diff,
        "n_tensors_with_different_data": len(data_diff),
        "n_ffn_up_down_tensors": len(expected),
        "unexpected_tensor_differences": unexpected,
        "ffn_up_down_tensors_unchanged": unchanged_expected,
        "metadata_keys_differing": meta_diff,
        "metadata_scalar_differences": meta_diff_values,
        "tensors_ok": not only_one and not layout_diff and not unexpected and not unchanged_expected,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_state(paths, name, record)
    log(
        f"[done] integrity {m}: tensors_ok={record['tensors_ok']} "
        f"changed={len(data_diff)}/{len(ta)} (ffn_up/down={len(expected)}) metadata_diff={meta_diff}"
    )
    if not record["tensors_ok"]:
        raise RuntimeError(f"integrity {m}: unexpected tensor differences; stopping")
    return record


def step_base(paths: Paths, gpu: Gpu, m: str, corpus: str) -> None:
    out = paths.kld(m, corpus)
    if MODELS[m]["kld_kept"]:
        if not out.exists():
            raise RuntimeError(f"kept reference {out.name} is missing")
        log(f"[skip] base {m}/{corpus}: kept reference {out.name}")
        return
    if out.exists():
        log(f"[skip] base {m}/{corpus}: {out.name} exists")
        return
    run_name = f"g2mm_{m}_{corpus}_orig_bf16_base"
    tmp = out.with_name(out.name + ".tmp")
    what = f"base {m}/{corpus}"
    log(f"[run ] {what} (-ngl {NGL_HYBRID} hybrid)")
    args = [
        "-v", f"{paths.gdir(m)}:/work:ro", "-v", f"{paths.kld_dir}:/kld", "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity", "-m", f"/work/{paths.bf16(m, 'orig').name}", "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX), "--kl-divergence-base", f"/kld/{tmp.name}",
        "-ngl", NGL_HYBRID, "-fa", "on", "-t", str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0:
        fail(what, text, log_rel)
    parsed = parse_perplexity_output(text)
    tmp.replace(out)
    record = {
        "run_name": run_name, "mode": "base", "ngl": NGL_HYBRID, "corpus": CORPORA[corpus],
        "ppl": parsed.get("ppl"), "ppl_stderr": parsed.get("ppl_stderr"),
        "kld_file_gb": round(out.stat().st_size / 1e9, 2), "elapsed_sec": elapsed,
        "peak_vram_mib": peak, "log_file": log_rel,
    }
    save_state(paths, run_name, record)
    log(f"[done] {what} ({elapsed} s) PPL={record['ppl']} peak VRAM {peak} MiB")


def step_imatrix(paths: Paths, gpu: Gpu, m: str, v: str) -> None:
    out = paths.imatrix(m, v)
    run_name = f"g2mm_{m}_{v}_imatrix"
    if out.exists():
        log(f"[skip] imatrix {out.name} exists")
        return
    tmp = out.with_name(f"{m}_{v}.imatrix.tmp.gguf")
    what = f"imatrix {m}/{v}"
    log(f"[run ] {what} (-ngl {NGL_HYBRID} hybrid, {IMATRIX_CHUNKS} chunks x {CTX})")
    args = [
        "-v", f"{paths.gdir(m)}:/work", "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama-imatrix", TOOLS_IMAGE,
        "-m", f"/work/{paths.bf16(m, v).name}", "-f", f"/data/{IMATRIX_CORPUS}",
        "-o", f"/work/{tmp.name}", "--output-format", "gguf",
        "--chunks", str(IMATRIX_CHUNKS), "-c", str(CTX),
        "-ngl", NGL_HYBRID, "-fa", "on", "-t", str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)
    m_ppl = _FINAL_PPL_RE.search(text)
    record = {
        "run_name": run_name, "calib_corpus": f"data/{IMATRIX_CORPUS}", "chunks": IMATRIX_CHUNKS, "ctx_size": CTX,
        "calib_ppl": float(m_ppl.group(1)) if m_ppl else None,
        "calib_ppl_stderr": float(m_ppl.group(2)) if m_ppl else None,
        "ngl": NGL_HYBRID, "elapsed_sec": elapsed, "peak_vram_mib": peak, "log_file": log_rel,
    }
    save_state(paths, run_name, record)
    log(f"[done] {what} ({elapsed} s) calib PPL={record['calib_ppl']} peak VRAM {peak} MiB")


def step_quantize(paths: Paths, m: str, v: str, mode: str, qtype: str, tag: str, threads: int) -> None:
    out = paths.quant(m, v, mode, tag)
    run_name = f"g2mm_{m}_{v}_{mode}_{tag}_quantize"
    if out.exists():
        log(f"[skip] quantize {out.name} exists")
        return
    tmp = out.with_name(out.stem + ".tmp.gguf")
    what = f"quantize {m}/{v}/{mode}/{qtype}"
    log(f"[run ] {what}")
    args = ["-v", f"{paths.gdir(m)}:/work", "--entrypoint", "/app/llama-quantize", TOOLS_IMAGE]
    if mode == "imat":
        args += ["--imatrix", f"/work/{paths.imatrix(m, v).name}"]
    args += [f"/work/{paths.bf16(m, v).name}", f"/work/{tmp.name}", qtype, str(threads)]
    rc, text, elapsed, _ = run_container(args, what, None)
    log_rel = write_log(paths, BUILD_LOGS_DIR / f"{run_name}.log", text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)
    record = {"run_name": run_name, "type": qtype, "imatrix": mode == "imat",
              "disk_gb": round(out.stat().st_size / 1e9, 3), "elapsed_sec": elapsed, "log_file": log_rel}
    save_state(paths, run_name, record)
    log(f"[done] {what} ({elapsed} s, {record['disk_gb']} GB)")


def parse_chunks(text: str) -> dict[str, list[float]]:
    rows = _CHUNK_ROW_RE.findall(text)
    return {
        "cum_mean_kld": [float(r[5]) for r in rows],
        "cum_same_top1_pct": [float(r[9]) for r in rows],
    }


def step_eval(paths: Paths, gpu: Gpu, m: str, v: str, label: str, gguf: Path, corpus: str, ngl: str) -> None:
    run_name = f"g2mm_{m}_{corpus}_{v}_{label}"
    if load_state(paths, run_name) is not None:
        log(f"[skip] eval {run_name} recorded")
        return
    if not gguf.exists():
        raise RuntimeError(f"eval {run_name}: {gguf.name} is missing")
    what = f"eval {m}/{corpus}/{v}/{label}"
    log(f"[run ] {what} (-ngl {ngl})")
    args = [
        "-v", f"{paths.gdir(m)}:/work:ro", "-v", f"{paths.kld_dir}:/kld:ro", "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity", "-m", f"/work/{gguf.name}", "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{paths.kld(m, corpus).name}", "--kl-divergence",
        "-ngl", ngl, "-fa", "on", "-t", str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0:
        fail(what, text, log_rel)
    parsed = parse_perplexity_output(text)
    chunks = parse_chunks(text)
    if "mean_kld" not in parsed or len(chunks["cum_mean_kld"]) != CHUNKS:
        fail(f"{what} (parse: {len(chunks['cum_mean_kld'])} chunk rows)", text, log_rel)
    for key in ("vram_breakdown", "vram_model_gb", "vram_kv_gb", "vram_compute_gb", "vram_total_gb"):
        parsed.pop(key, None)
    parsed.update({
        "run_name": run_name, "variant": v, "label": label, "corpus": CORPORA[corpus], "ngl": ngl,
        "gguf": gguf.name, "disk_gb": round(gguf.stat().st_size / 1e9, 3), "elapsed_sec": elapsed,
        "peak_vram_mib": peak, "log_file": log_rel, "chunks": chunks,
    })
    parsed.pop("model_path", None)
    save_state(paths, run_name, parsed)
    log(
        f"[done] {what} ({elapsed} s) PPL={parsed.get('ppl')} MeanKLD={parsed.get('mean_kld')} "
        f"Top1={parsed.get('same_top1_pct')} peak VRAM {peak} MiB"
    )


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------

def run_pipeline(paths: Paths, gpu: Gpu | None, models: list[str], steps: set[str], quant_jobs: int,
                 quant_threads: int) -> None:
    need_gpu = steps & {"base", "imatrix", "eval"}
    if need_gpu and gpu is None:
        raise SystemExit("GPU steps need ROUTH_GPU")

    if "convert" in steps:
        with ThreadPoolExecutor(max_workers=2) as ex:
            for f in [ex.submit(step_convert, paths, m, v) for m in models for v in VARIANTS]:
                f.result()
    if "integrity" in steps:
        for m in models:
            step_integrity(paths, m)

    pool = ThreadPoolExecutor(max_workers=quant_jobs)
    qf: dict[tuple[str, str, str, str], Future[None]] = {}

    def submit(m: str, mode_wanted: str) -> None:
        if "quantize" not in steps:
            return
        for v in VARIANTS:
            for mode, qtype, tag in QUANTS:
                if mode == mode_wanted and (m, v, mode, tag) not in qf:
                    qf[(m, v, mode, tag)] = pool.submit(step_quantize, paths, m, v, mode, qtype, tag, quant_threads)

    def wait_quant(m: str, v: str, mode: str, tag: str) -> None:
        f = qf.get((m, v, mode, tag))
        if f is not None:
            f.result()

    try:
        # Plain quants of the first model start at once; later models queue behind its imatrix quants.
        submit(models[0], "plain")
        for i, m in enumerate(models):
            if "base" in steps:
                for corpus in CORPORA:
                    assert gpu is not None
                    step_base(paths, gpu, m, corpus)
            if "imatrix" in steps:
                for v in VARIANTS:
                    assert gpu is not None
                    step_imatrix(paths, gpu, m, v)
            submit(m, "imat")
            if i + 1 < len(models):
                submit(models[i + 1], "plain")
        if "eval" in steps:
            assert gpu is not None
            for m in models:
                for mode, _qtype, tag in QUANTS:
                    for v in VARIANTS:
                        wait_quant(m, v, mode, tag)
                        for corpus in CORPORA:
                            step_eval(paths, gpu, m, v, f"{mode}_{tag}", paths.quant(m, v, mode, tag), corpus, NGL_FULL)
            for m in models:
                for corpus in CORPORA:
                    step_eval(paths, gpu, m, "down_l2_eq", "bf16", paths.bf16(m, "down_l2_eq"), corpus, NGL_HYBRID)
                    if MODELS[m]["kld_kept"]:
                        # Re-converted orig BF16 against the kept reference: the pipeline's noise floor.
                        step_eval(paths, gpu, m, "orig", "bf16", paths.bf16(m, "orig"), corpus, NGL_HYBRID)
        for f in qf.values():
            f.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------------------------

def per_chunk_means(cumulative: list[float]) -> list[float]:
    """Each chunk scores the same number of tokens, so chunk i's mean is i*c_i - (i-1)*c_(i-1)."""
    out: list[float] = []
    prev = 0.0
    for i, c in enumerate(cumulative, start=1):
        out.append(i * c - (i - 1) * prev)
        prev = c
    return out


def paired_chunks(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ka = per_chunk_means(a["chunks"]["cum_mean_kld"])
    kb = per_chunk_means(b["chunks"]["cum_mean_kld"])
    d = [y - x for x, y in zip(ka, kb)]
    n = len(d)
    md = sum(d) / n
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) if n > 1 else float("nan")
    return {
        "n_chunks": n,
        "down_l2_eq_lower_kld_chunks": sum(1 for x in d if x < 0),
        "mean_chunk_kld_delta": md,
        "z_paired_chunks": md / (sd / math.sqrt(n)) if sd > 0 else None,
    }


def _pct(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return 100.0 * (new - old) / old


def _z(new: float | None, old: float | None, se_new: float | None, se_old: float | None) -> float | None:
    if None in (new, old, se_new, se_old):
        return None
    den = math.sqrt(se_new ** 2 + se_old ** 2)  # type: ignore[operator]
    return (new - old) / den if den > 0 else None  # type: ignore[operator]


METRIC_KEYS = ("ppl", "ppl_stderr", "mean_kld", "mean_kld_stderr", "median_kld", "p95_kld", "p99_kld",
               "p999_kld", "max_kld", "rms_delta_p_pct", "same_top1_pct", "same_top1_stderr", "disk_gb")


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        "orig": {k: a.get(k) for k in METRIC_KEYS},
        "down_l2_eq": {k: b.get(k) for k in METRIC_KEYS},
        "mean_kld_delta_pct": _pct(b.get("mean_kld"), a.get("mean_kld")),
        "mean_kld_z_unpaired": _z(b.get("mean_kld"), a.get("mean_kld"), b.get("mean_kld_stderr"), a.get("mean_kld_stderr")),
        "median_kld_delta_pct": _pct(b.get("median_kld"), a.get("median_kld")),
        "p99_kld_delta_pct": _pct(b.get("p99_kld"), a.get("p99_kld")),
        "ppl_delta_pct": _pct(b.get("ppl"), a.get("ppl")),
        "top1_delta_pp": (b["same_top1_pct"] - a["same_top1_pct"]) if "same_top1_pct" in a and "same_top1_pct" in b else None,
        "top1_z_unpaired": _z(b.get("same_top1_pct"), a.get("same_top1_pct"), b.get("same_top1_stderr"), a.get("same_top1_stderr")),
        "paired_chunks": paired_chunks(a, b),
    }


def _rebalance_summary(report: dict[str, Any]) -> dict[str, Any]:
    keep = ("col_l2_blk32_ratio_mean", "col_l2_blk32_ratio_p99", "col_l2_blk32_ratio_max",
            "col_linf_blk32_ratio_mean", "crest_mean", "crest_p99", "sb256_span_ratio_mean",
            "sim_q2_rel_mse", "sim_q4_rel_mse")
    before = report["audit_before"]["down_proj_blk32_mean"]
    after = report["audit_after"]["down_proj_blk32_mean"]
    return {
        "script": "rebalance_swiglu_ab.py --swiglu-mode down_l2_eq",
        "verify_dtype": report.get("verify_dtype"),
        "equivalence_fp32": report.get("equivalence"),
        "swiglu_scale_stats": report.get("swiglu_scale_stats"),
        "down_proj_blk32_before": {k: before[k] for k in keep},
        "down_proj_blk32_after": {k: after[k] for k in keep},
        "down_proj_blk32_change_pct": {k: _pct(after[k], before[k]) for k in keep},
        "swiglu_before": {
            "down_l2_norm": report["audit_before"]["swiglu"]["down_l2_norm"],
            "up_l2_norm": report["audit_before"]["swiglu"]["up_l2_norm"],
            "pearson_corr_up_down_l2": report["audit_before"]["swiglu"]["pearson_corr_up_down_l2"],
        },
        "num_layers": report["audit_before"]["num_layers"],
        "total_channels": report["audit_before"]["swiglu"]["total_channels"],
        "elapsed_sec": report.get("elapsed_sec"),
    }


def collect(paths: Paths, gpu_label: str, models: list[str]) -> dict[str, Any]:
    converter_rev = subprocess.run(
        ["git", "-C", str(CONVERTER.parent), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip() or "unknown"
    prior = json.loads(PRIOR_QWEN_JSON.read_text(encoding="utf-8")) if PRIOR_QWEN_JSON.exists() else None

    out: dict[str, Any] = {
        "experiment": (
            "Part C G2 multi-model check: zero-loss SwiGLU down_proj column L2 equalization "
            "(swiglu_down_l2_eq) on Qwen2.5-7B and Llama-3.1-8B, 2/3/4-bit ladder, plain and imatrix"
        ),
        "date": time.strftime("%Y-%m-%d"),
        "transform": (
            "Per intermediate channel i: s_i = ||W_down[:, i]||_2 / geomean_j ||W_down[:, j]||_2; "
            "W_up[i, :] *= s_i and W_down[:, i] /= s_i (exact: silu acts only on gate_proj). No calibration "
            "data, no runtime ops; the rebalanced model is exported to BF16."
        ),
        "llama_cpp": {
            "eval_image": EVAL_IMAGE,
            "imatrix_and_quantize_image": TOOLS_IMAGE,
            "converter": f"llama.cpp convert_hf_to_gguf.py @ {converter_rev} (tools/llama_cpp_convert)",
        },
        "eval_config": {
            "chunks": CHUNKS, "ctx_size": CTX, "scored_tokens_per_corpus": CHUNKS * SCORED_PER_CHUNK,
            "corpora": {k: f"data/{v}" for k, v in CORPORA.items()},
            "reference": "orig BF16 GGUF logits (llama-perplexity --kl-divergence-base)",
            "quant_flags": f"-ngl {NGL_FULL} -fa on -t {THREADS}",
            "bf16_flags": f"-ngl {NGL_HYBRID} -fa on -t {THREADS} (CPU+GPU hybrid)",
            "hardware": f"1x {gpu_label} (GPU_3090_A), shared with a running llama.cpp server",
        },
        "imatrix_config": {
            "calib_corpus": f"data/{IMATRIX_CORPUS}",
            "source": ("Salesforce/wikitext (wikitext-2-raw-v1, train split; 0 overlap with wikitext2_test.txt "
                       "and real_python_code.txt, per the earlier G2 run)"),
            "chunks": IMATRIX_CHUNKS, "ctx_size": CTX, "separate_imatrix_per_model": True,
            "flags": f"-ngl {NGL_HYBRID} -fa on -t {THREADS}",
        },
        "statistics": {
            "mean_kld_delta_pct": "100 * (down_l2_eq - orig) / orig; negative = down_l2_eq is closer to BF16",
            "z_unpaired": "(down_l2_eq - orig) / sqrt(SE_orig^2 + SE_down_l2_eq^2), from llama-perplexity's SEs",
            "paired_chunks": (
                "Both variants score the identical 64 x 255 tokens. Per-chunk mean KLD is recovered from "
                "llama-perplexity's cumulative chunk table (printed to 5 decimals) as i*c_i - (i-1)*c_(i-1); "
                "z_paired_chunks = mean(d) / (sd(d) / sqrt(64)) with d = per-chunk KLD(down_l2_eq) - KLD(orig)."
            ),
        },
        "models": {},
    }

    for m in models:
        cfg = MODELS[m]
        rec: dict[str, Any] = {"label": cfg["label"], "hf_source": cfg["hf_source"]}
        rep = load_state(paths, f"rebalance_{m}")
        if rep is not None:
            rec["rebalance_audit"] = _rebalance_summary(rep)
        rec["gguf_integrity"] = load_state(paths, f"integrity_{m}")
        rec["reference_logits"] = (
            "kept from the 2026-12-07 Track 2 run (orig BF16 GGUF, -ngl 99 on one RTX 3090)"
            if cfg["kld_kept"] else f"computed here from the orig BF16 GGUF (-ngl {NGL_HYBRID} hybrid)"
        )
        rec["references"] = {c: load_state(paths, f"g2mm_{m}_{c}_orig_bf16_base") for c in CORPORA}
        rec["imatrix"] = {v: load_state(paths, f"g2mm_{m}_{v}_imatrix") for v in VARIANTS}
        rec["quantize"] = {
            f"{v}_{mode}_{tag}": load_state(paths, f"g2mm_{m}_{v}_{mode}_{tag}_quantize")
            for v in VARIANTS for mode, _q, tag in QUANTS
        }
        bf16_checks: dict[str, Any] = {}
        for c in CORPORA:
            for v in VARIANTS:
                r = load_state(paths, f"g2mm_{m}_{c}_{v}_bf16")
                if r is not None:
                    r = {k: val for k, val in r.items() if k != "chunks"}
                    bf16_checks.setdefault(c, {})[v] = r
        rec["bf16_checks"] = bf16_checks

        comparisons = []
        for c in CORPORA:
            for mode, qtype, tag in QUANTS:
                a = load_state(paths, f"g2mm_{m}_{c}_orig_{mode}_{tag}")
                b = load_state(paths, f"g2mm_{m}_{c}_down_l2_eq_{mode}_{tag}")
                if a is None or b is None:
                    continue
                row = {"corpus": c, "quant": qtype, "imatrix": mode == "imat",
                       "runs": {"orig": a["run_name"], "down_l2_eq": b["run_name"]}}
                row.update(compare(a, b))
                if m == "qwen25_7b" and prior is not None:
                    key = f"{mode}_{tag}"
                    pe = prior.get("evaluations", {}).get(c, {})
                    po, pd = pe.get("orig", {}).get(key), pe.get("down_l2_eq", {}).get(key)
                    if po and pd:
                        row["prior_run_2026_12_07"] = {
                            "orig_mean_kld": po.get("mean_kld"), "down_l2_eq_mean_kld": pd.get("mean_kld"),
                            "mean_kld_delta_pct": _pct(pd.get("mean_kld"), po.get("mean_kld")),
                            "median_kld_delta_pct": _pct(pd.get("median_kld"), po.get("median_kld")),
                        }
                comparisons.append(row)
        rec["comparisons"] = comparisons
        out["models"][m] = rec
    return out


def _f(x: float | None, nd: int = 4) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def tables_markdown(res: dict[str, Any]) -> str:
    lines: list[str] = []
    for m, rec in res["models"].items():
        for c in CORPORA:
            rows = [r for r in rec["comparisons"] if r["corpus"] == c]
            if not rows:
                continue
            lines.append(f"\n### {rec['label']} — {CORPUS_LABELS[c]} ({CHUNKS * SCORED_PER_CHUNK:,} scored tokens)\n")
            lines.append(
                "| Quant | imatrix | GB | PPL orig → eq | Mean KLD orig ± SE | Mean KLD eq ± SE | Δ Mean KLD | z | "
                "Median KLD orig → eq | Δ Median | Top-1 % orig ± SE | Top-1 % eq ± SE | chunks eq lower |"
            )
            lines.append("|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
            for r in rows:
                o, e = r["orig"], r["down_l2_eq"]
                lines.append(
                    f"| {r['quant']} | {'yes' if r['imatrix'] else 'no'} | {_f(o['disk_gb'], 2)} | "
                    f"{_f(o['ppl'])} → {_f(e['ppl'])} | "
                    f"{_f(o['mean_kld'], 6)} ± {_f(o['mean_kld_stderr'], 6)} | "
                    f"{_f(e['mean_kld'], 6)} ± {_f(e['mean_kld_stderr'], 6)} | "
                    f"{r['mean_kld_delta_pct']:+.2f}% | {r['mean_kld_z_unpaired']:+.2f} | "
                    f"{_f(o['median_kld'], 6)} → {_f(e['median_kld'], 6)} | {r['median_kld_delta_pct']:+.2f}% | "
                    f"{_f(o['same_top1_pct'], 3)} ± {_f(o['same_top1_stderr'], 3)} | "
                    f"{_f(e['same_top1_pct'], 3)} ± {_f(e['same_top1_stderr'], 3)} | "
                    f"{r['paired_chunks']['down_l2_eq_lower_kld_chunks']}/{r['paired_chunks']['n_chunks']} |"
                )
    return "\n".join(lines)


def audit_outputs(paths: Paths, gpu_uuid: str | None, files: list[Path]) -> list[str]:
    problems = []
    terms = list(paths.forbidden) + ([gpu_uuid] if gpu_uuid else [])
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        for t in terms:
            if t and t in text:
                problems.append(f"{f.relative_to(ROOT_DIR)} contains a private path or GPU id")
        if _UUID_RE.search(text):
            problems.append(f"{f.relative_to(ROOT_DIR)} contains a UUID")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quant-audit-dir", type=Path,
                        default=Path(os.environ.get("ROUTH_QUANT_AUDIT_DIR", str(ROOT_DIR / "models" / "quant-audit"))))
    parser.add_argument("--models", default="llama31_8b,qwen25_7b", help="comma-separated keys of MODELS, in run order")
    parser.add_argument("--steps", default="all",
                        help="comma-separated: convert,integrity,base,imatrix,quantize,eval,collect (or all)")
    parser.add_argument("--quant-jobs", type=int, default=2, help="parallel CPU quantize containers")
    parser.add_argument("--quant-threads", type=int, default=16, help="threads per quantize container")
    parser.add_argument("--min-free-mib", type=int, default=7500, help="GPU free memory needed before each GPU run")
    parser.add_argument("--kill-free-mib", type=int, default=600, help="kill our container below this free memory")
    parser.add_argument("--max-use-mib", type=int, default=6500, help="kill our container if it uses more than this")
    parser.add_argument("--wait-max-sec", type=int, default=1200, help="longest wait for GPU memory before stopping")
    args = parser.parse_args()

    all_steps = {"convert", "integrity", "base", "imatrix", "quantize", "eval", "collect"}
    steps = all_steps if args.steps == "all" else {s.strip() for s in args.steps.split(",") if s.strip()}
    if steps - all_steps:
        raise SystemExit(f"unknown steps: {sorted(steps - all_steps)}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m}")

    paths = Paths(args.quant_audit_dir)
    gpu_uuid = os.environ.get("ROUTH_GPU")
    gpu = None
    if gpu_uuid:
        deny = [d.strip() for d in os.environ.get("ROUTH_GPU_DENY", "").split(",") if d.strip()]
        gpu = Gpu(gpu_uuid, deny, args.min_free_mib, args.kill_free_mib, args.max_use_mib, args.wait_max_sec)
        log(
            f"[gpu ] using one {gpu.name}; need {args.min_free_mib} MiB free per run; kill ours above "
            f"{args.max_use_mib} MiB used or below {args.kill_free_mib} MiB free"
        )

    t0 = time.time()
    run_pipeline(paths, gpu, models, steps, args.quant_jobs, args.quant_threads)
    log(f"[time] pipeline {round((time.time() - t0) / 60, 1)} min")

    if "collect" in steps:
        res = collect(paths, gpu.name.replace("NVIDIA GeForce ", "") if gpu else "RTX 3090", models)
        RESULTS_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(tables_markdown(res), flush=True)
        g2mm_logs = sorted(LOGS_DIR.glob("g2mm_*.log")) + sorted(BUILD_LOGS_DIR.glob("g2mm_*.log"))
        problems = audit_outputs(paths, gpu_uuid, [RESULTS_JSON] + g2mm_logs)
        if problems:
            for p in problems:
                log(f"[audit] {p}")
            raise SystemExit("private paths or GPU ids found in outputs")
        log(f"[audit] {RESULTS_JSON.relative_to(ROOT_DIR)} and {len(g2mm_logs)} logs: no private paths or GPU ids")


if __name__ == "__main__":
    main()
