"""Part C G3: Last-layer q6_K bit-bump vs down_l2_eq (Exp 1) & per-layer ablations (Exp 2).

Experiment 1 — Last-layer q6_K bit bump vs down_l2_eq (Q3_K_S, both models, plain + imatrix)
  Arm 1a (bump_last):     orig BF16 (+ orig imatrix) with last-layer ffn_down=q6_K
                          (blk.31 on Llama-3.1-8B; blk.27 on Qwen2.5-7B)
  Arm 1b (bump_first):    orig BF16 (+ orig imatrix) with blk.0.ffn_down=q6_K on both models
  Arm 1c (eq_bump_last):  down_l2_eq BF16 (+ down_l2_eq imatrix) with last-layer ffn_down=q6_K

Experiment 2 — Per-layer ablation (layer-1 super-weight skip + last-5-layers-only)
  - Plain GGUFs: non-ffn_up/ffn_down quantized tensors are 100% byte-identical between orig and
    down_l2_eq, so grafted GGUFs are assembled directly by copying raw quantized tensor bytes via
    gguf-py (zero requantization).
  - imatrix GGUFs: BF16 rounding in blk.0 perturbs downstream imatrix calibration statistics in
    blk.1..N-1, so we graft ffn_up/ffn_down at the BF16 GGUF level, analytically scale only the
    down_l2_eq-enabled layers' ffn_down.weight.in_sum2 by s_i^2 (and in_sum by s_i) in
    orig.imatrix.gguf, quantize with llama-quantize, and verify 100% byte-identity on all
    non-grafted tensors against orig_imat.
  Arm 2a (Llama Q4_K_M & Q2_K): down_l2_eq everywhere except blk.1 (skip_l1), and skipping
                                blk.0 + blk.1 together (skip_l0_1), plain + imatrix.
  Arm 2b (Both models Q3_K_S):  orig everywhere except down_l2_eq on the last 5 layers
                                (blk.27..31 Llama; blk.23..27 Qwen), plain + imatrix.
  Arm 2c (Llama Q3_K_S):        down_l2_eq skipping blk.0..1 (skip_l0_1), plain + imatrix.

All new temporary GGUF files and resumable per-step state JSONs are written under
<quant-audit-dir>/track2_g3_ablation/ without modifying any existing files.
"""

from __future__ import annotations

import argparse
import getpass
import itertools
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from part_c_eval import parse_perplexity_output

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = RESULTS_DIR / "part_c_logs"
RESULTS_JSON = RESULTS_DIR / "part_c_g3_layer_ablation.json"
GGUF_PY_DIR = ROOT_DIR / "tools" / "llama_cpp_convert" / "gguf-py"

if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))
from gguf import GGUFReader  # type: ignore[import-not-found]
from gguf.constants import GGMLQuantizationType  # type: ignore[import-not-found]
from gguf.quants import dequantize  # type: ignore[import-not-found]

EVAL_IMAGE = os.environ.get("ROUTH_LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1")
TOOLS_IMAGE = os.environ.get("ROUTH_LLAMA_TOOLS_IMAGE", "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1")

CHUNKS = 64
CTX = 512
SCORED_PER_CHUNK = CTX // 2 - 1  # 255 tokens scored per chunk
THREADS = 16
NGL_FULL = "99"

CORPORA = {"wiki": "wikitext2_test.txt", "code": "real_python_code.txt"}
CORPUS_LABELS = {"wiki": "WikiText-2", "code": "Python code"}

MODELS: dict[str, dict[str, Any]] = {
    "llama31_8b": {
        "label": "Llama-3.1-8B",
        "num_layers": 32,
        "last_layer": 31,
        "gguf_dir": "track2_llama",
        "kld": {"wiki": "llama31_8b_wiki_bf16.kld", "code": "llama31_8b_code_bf16.kld"},
    },
    "qwen25_7b": {
        "label": "Qwen2.5-7B",
        "num_layers": 28,
        "last_layer": 27,
        "gguf_dir": "track2_qwen",
        "kld": {"wiki": "qwen25_7b_wiki_bf16.kld", "code": "qwen25_7b_code_bf16.kld"},
    },
}

QTYPE_TO_TAG = {"Q2_K": "q2k", "Q3_K_S": "q3ks", "Q4_K_M": "q4km"}

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_PM = r"\s*(?:±|\+/-)\s*"
_NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
_CHUNK_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+{_NUM}{_PM}{_NUM}\s+{_NUM}{_PM}{_NUM}\s+{_NUM}{_PM}{_NUM}"
    rf"\s+{_NUM}{_PM}{_NUM}\s*%\s+{_NUM}{_PM}{_NUM}\s*%\s*$",
    re.M,
)
_FFN_UP_DOWN_RE = re.compile(r"^blk\.(\d+)\.ffn_(up|down)\.weight$")

_print_lock = threading.Lock()
_container_ids = itertools.count()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class Exp1Spec:
    exp: str  # "1a", "1b", "1c"
    arm_key: str  # e.g. "exp1a_bump31"
    model: str
    base_variant: str  # "orig" or "down_l2_eq"
    bump_layer: int
    mode: str  # "plain" or "imat"
    qtype: str = "Q3_K_S"

    @property
    def tag(self) -> str:
        return QTYPE_TO_TAG[self.qtype]

    @property
    def tensor_type_arg(self) -> str:
        return rf"blk\.{self.bump_layer}\.ffn_down=q6_K"

    @property
    def gguf_name(self) -> str:
        return f"{self.model}_{self.arm_key}_{self.mode}_{self.tag}.gguf"

    @property
    def quant_run_name(self) -> str:
        return f"g3_{self.model}_{self.arm_key}_{self.mode}_{self.tag}_quantize"

    def eval_run_name(self, corpus: str) -> str:
        return f"g3_{self.model}_{corpus}_{self.arm_key}_{self.mode}_{self.tag}"


@dataclass(frozen=True)
class Exp2Spec:
    exp: str  # "2a", "2b", "2c"
    arm_key: str  # e.g. "exp2a_skip_l1", "exp2a_skip_l0_1", "exp2b_last5", "exp2c_skip_l0_1"
    subset_key: str  # shared BF16/imatrix graft key: "skip_l1", "skip_l0_1", "last5"
    model: str
    eq_layers: tuple[int, ...]
    mode: str  # "plain" or "imat"
    qtype: str  # "Q4_K_M", "Q2_K", "Q3_K_S"

    @property
    def tag(self) -> str:
        return QTYPE_TO_TAG[self.qtype]

    @property
    def gguf_name(self) -> str:
        return f"{self.model}_{self.arm_key}_{self.mode}_{self.tag}.gguf"

    @property
    def build_run_name(self) -> str:
        return f"g3_{self.model}_{self.arm_key}_{self.mode}_{self.tag}_build"

    def eval_run_name(self, corpus: str) -> str:
        return f"g3_{self.model}_{corpus}_{self.arm_key}_{self.mode}_{self.tag}"


def build_exp1_specs() -> list[Exp1Spec]:
    specs: list[Exp1Spec] = []
    for m, cfg in MODELS.items():
        last_l = int(cfg["last_layer"])
        for mode in ("plain", "imat"):
            specs.append(Exp1Spec("1a", f"exp1a_bump{last_l}", m, "orig", last_l, mode))
            specs.append(Exp1Spec("1b", "exp1b_bump0", m, "orig", 0, mode))
            specs.append(Exp1Spec("1c", f"exp1c_eq_bump{last_l}", m, "down_l2_eq", last_l, mode))
    return specs


def build_exp2_specs() -> list[Exp2Spec]:
    specs: list[Exp2Spec] = []
    llama_skip_l1 = tuple(i for i in range(32) if i != 1)
    llama_skip_l0_1 = tuple(i for i in range(32) if i not in (0, 1))
    llama_last5 = (27, 28, 29, 30, 31)
    qwen_last5 = (23, 24, 25, 26, 27)

    # Arm 2a: Llama skip_l1 and skip_l0_1 at Q4_K_M and Q2_K (plain + imatrix)
    for subset_key, eq_layers in (("skip_l1", llama_skip_l1), ("skip_l0_1", llama_skip_l0_1)):
        for qtype in ("Q4_K_M", "Q2_K"):
            for mode in ("plain", "imat"):
                specs.append(
                    Exp2Spec("2a", f"exp2a_{subset_key}", subset_key, "llama31_8b", eq_layers, mode, qtype)
                )

    # Arm 2b: Last-5-layers-only on both models at Q3_K_S (plain + imatrix)
    for m, eq_layers in (("llama31_8b", llama_last5), ("qwen25_7b", qwen_last5)):
        for mode in ("plain", "imat"):
            specs.append(Exp2Spec("2b", "exp2b_last5", "last5", m, eq_layers, mode, "Q3_K_S"))

    # Arm 2c: Skip blk.0-1 on Llama at Q3_K_S (plain + imatrix)
    for mode in ("plain", "imat"):
        specs.append(
            Exp2Spec("2c", "exp2c_skip_l0_1", "skip_l0_1", "llama31_8b", llama_skip_l0_1, mode, "Q3_K_S")
        )
    return specs


class Paths:
    """File locations and private-path/UUID/hostname sanitizer."""

    def __init__(self, quant_audit_dir: Path) -> None:
        self.qa = quant_audit_dir.resolve()
        self.kld_dir = self.qa / "kld"
        self.g2_state_dir = self.qa / "g2mm_runs"
        self.ab_dir = self.qa / "track2_g3_ablation"
        self.state_dir = self.ab_dir / "state"

        host = socket.gethostname()
        fqdn = socket.getfqdn()
        user = getpass.getuser()

        replacements: list[tuple[str, str]] = [
            (str(self.qa), "models/quant-audit"),
            (str(self.qa.parent), "models"),
            (str(ROOT_DIR), "."),
            (str(Path.home()), "~"),
        ]
        disk_root = str(self.qa.parent.parent)
        if disk_root not in ("/", ""):
            replacements.append((disk_root, "<models-disk>"))
        for h in (fqdn, host):
            if h and h not in ("localhost",):
                replacements.append((h, "<host>"))
        if user:
            replacements.append((user, "<user>"))

        self._replacements = sorted(set(replacements), key=lambda kv: len(kv[0]), reverse=True)
        slash_home = "/" + "home"
        slash_mnt = "/" + "mnt"
        self.forbidden = [slash_home, slash_mnt]
        for term in (str(Path.home()), str(self.qa), host, fqdn, user):
            if term and term not in ("/", "", "localhost"):
                self.forbidden.append(term)
        if disk_root not in ("/", ""):
            self.forbidden.append(disk_root)

    def sanitize(self, text: str) -> str:
        text = re.sub(r"GPU-[0-9a-fA-F-]{36}", "GPU-<uuid>", text)
        text = _UUID_RE.sub("<uuid>", text)
        for old, new in self._replacements:
            text = text.replace(old, new)
        text = text.replace("/" + "mnt/", "<mnt>/").replace("/" + "home/", "~/")
        return text

    def gdir(self, m: str) -> Path:
        return self.qa / MODELS[m]["gguf_dir"]

    def bf16(self, m: str, v: str) -> Path:
        return self.gdir(m) / f"{m}_{v}_bf16.gguf"

    def imatrix(self, m: str, v: str) -> Path:
        return self.gdir(m) / f"{m}_{v}.imatrix.gguf"

    def base_quant(self, m: str, v: str, mode: str, tag: str) -> Path:
        return self.gdir(m) / f"{m}_{v}_{mode}_{tag}.gguf"

    def kld(self, m: str, corpus: str) -> Path:
        return self.kld_dir / MODELS[m]["kld"][corpus]

    def g2_eval_state(self, m: str, corpus: str, v: str, mode: str, tag: str) -> Path:
        return self.g2_state_dir / f"g2mm_{m}_{corpus}_{v}_{mode}_{tag}.json"

    def ab_gguf(self, name: str) -> Path:
        return self.ab_dir / name

    def grafted_bf16(self, m: str, subset_key: str) -> Path:
        return self.ab_dir / f"{m}_exp2_{subset_key}_bf16.gguf"

    def grafted_imatrix(self, m: str, subset_key: str) -> Path:
        return self.ab_dir / f"{m}_exp2_{subset_key}_s2.imatrix.gguf"

    def state(self, name: str) -> Path:
        return self.state_dir / f"{name}.json"


class Gpu:
    """Single-GPU gate and live VRAM watchdog mirroring part_c_g2_multimodel.py."""

    def __init__(
        self,
        uuid: str,
        deny: list[str],
        min_free_mib: int,
        kill_free_mib: int,
        max_use_mib: int,
        wait_max_sec: int,
    ) -> None:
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

    @property
    def short_label(self) -> str:
        if "4090" in self.name:
            return "RTX 4090"
        if "3090" in self.name:
            return "RTX 3090"
        return self.name.replace("NVIDIA GeForce ", "").strip()

    def mem(self) -> tuple[int, int, str]:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.used,name",
                "--format=csv,noheader,nounits",
                "-i",
                self.uuid,
            ],
            capture_output=True,
            text=True,
            timeout=30,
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
    """Run throwaway Docker container (--network none, caller uid:gid) with optional GPU watchdog."""
    cname = f"g3ab-{os.getpid()}-{next(_container_ids)}"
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
    ]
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


def write_log(paths: Paths, run_name: str, text: str) -> str:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    lpath = LOGS_DIR / f"{run_name}.log"
    lpath.write_text(paths.sanitize(text), encoding="utf-8")
    return str(lpath.relative_to(ROOT_DIR))


def save_state(paths: Paths, name: str, record: dict[str, Any]) -> None:
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.state(name).with_suffix(".json.tmp")
    tmp.write_text(paths.sanitize(json.dumps(record, indent=2)), encoding="utf-8")
    tmp.replace(paths.state(name))


def load_state(paths: Paths, name: str) -> dict[str, Any] | None:
    p = paths.state(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fail(what: str, text: str, log_rel: str) -> None:
    tail = "\n".join(text.splitlines()[-25:])
    log(f"[error] {what} failed; log: {log_rel}\n{tail}")
    raise RuntimeError(f"{what} failed")


# ---------------------------------------------------------------------------------------------
# CPU Audit & Grafting Utilities (Experiment 2)
# ---------------------------------------------------------------------------------------------

def step_byte_identity_audit(paths: Paths) -> dict[str, Any]:
    """Check on CPU whether non-ffn_up/ffn_down quantized tensors are byte-identical."""
    state_name = "g3_byte_identity_audit"
    prior = load_state(paths, state_name)
    if prior is not None:
        log("[skip] byte-identity audit already recorded")
        return prior

    log("[run ] CPU byte-identity audit across orig vs down_l2_eq quantized GGUFs")
    t0 = time.time()
    pairs = [
        ("llama31_8b", "plain", "q2k"),
        ("llama31_8b", "imat", "q2k"),
        ("llama31_8b", "plain", "q3ks"),
        ("llama31_8b", "imat", "q3ks"),
        ("llama31_8b", "plain", "q4km"),
        ("llama31_8b", "imat", "q4km"),
        ("qwen25_7b", "plain", "q3ks"),
        ("qwen25_7b", "imat", "q3ks"),
    ]
    checks = []
    plain_all_identical = True
    imat_all_identical = True
    for m, mode, tag in pairs:
        pa = paths.base_quant(m, "orig", mode, tag)
        pb = paths.base_quant(m, "down_l2_eq", mode, tag)
        ra, rb = GGUFReader(pa), GGUFReader(pb)
        ta = {t.name: t for t in ra.tensors}
        tb = {t.name: t for t in rb.tensors}
        if set(ta) != set(tb):
            raise RuntimeError(f"Tensor name mismatch between {pa.name} and {pb.name}")
        same_layout = True
        ffn_diffs = 0
        non_ffn_diffs: list[str] = []
        for name in sorted(ta):
            a, b = ta[name], tb[name]
            if (
                a.n_bytes != b.n_bytes
                or a.tensor_type != b.tensor_type
                or list(a.shape) != list(b.shape)
            ):
                same_layout = False
            eq = np.array_equal(a.data, b.data)
            if _FFN_UP_DOWN_RE.match(name):
                if not eq:
                    ffn_diffs += 1
            elif not eq:
                non_ffn_diffs.append(name)
        if mode == "plain" and non_ffn_diffs:
            plain_all_identical = False
        if mode == "imat" and non_ffn_diffs:
            imat_all_identical = False
        checks.append({
            "model": m,
            "mode": mode,
            "tag": tag,
            "n_tensors": len(ta),
            "same_tensor_shapes_and_types": same_layout,
            "n_ffn_up_down_differing": ffn_diffs,
            "n_non_ffn_differing": len(non_ffn_diffs),
            "first_non_ffn_differing": non_ffn_diffs[:5],
        })
        log(
            f"[audit] {m} {mode:5s} {tag:4s}: ffn_diff={ffn_diffs}, "
            f"non_ffn_diff={len(non_ffn_diffs)} (same_layout={same_layout})"
        )

    record = {
        "plain_non_ffn_byte_identical": plain_all_identical,
        "imat_non_ffn_byte_identical": imat_all_identical,
        "plain_strategy": (
            "Direct gguf-py raw quantized tensor copy from down_l2_eq_plain_<tag>.gguf into a copy "
            "of orig_plain_<tag>.gguf for the selected down_l2_eq layers (zero requantization)."
        ),
        "imat_strategy": (
            "Non-ffn_up/ffn_down quantized tensors differ in blk.1..N-1 under imatrix (155 tensors "
            "on Llama-3.1-8B = 31 layers x 5 projections; 135 on Qwen2.5-7B = 27 layers x 5 "
            "projections; 0 in blk.0, token_embd, or output) because BF16 rounding of blk.0's "
            "rescaled weights slightly perturbs downstream calibration activations in llama-imatrix. "
            "To eliminate imatrix calibration noise on untouched tensors while giving grafted "
            "ffn_down tensors their exact rescaled channel energies, we graft ffn_up/ffn_down at "
            "the BF16 GGUF level, analytically scale only the grafted layers' "
            "ffn_down.weight.in_sum2 by s_i^2 (and in_sum by s_i) in orig.imatrix.gguf, quantize "
            "with llama-quantize, and verify 100% byte-identity of all non-grafted tensors vs "
            "orig_imat_<tag>.gguf."
        ),
        "checks": checks,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_state(paths, state_name, record)
    return record


def _compute_down_l2_eq_scales_from_bf16_tensor(t_orig_down: Any) -> np.ndarray:
    """Exact float64 scale formula from rebalance_swiglu_ab.py (mode='down_l2_eq')."""
    u16 = np.frombuffer(t_orig_down.data.tobytes(), dtype=np.uint16)
    shape_rev = tuple(reversed(t_orig_down.shape.tolist()))  # (d_model, d_ff)
    w64 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape_rev).astype(np.float64)
    dn_n = np.sqrt(np.maximum((w64 ** 2).sum(axis=0), 0.0))
    eps = 1e-12
    gm = np.exp(np.log(dn_n + eps).mean())
    s_raw = (dn_n + eps) / gm
    return np.clip(s_raw, 0.05, 20.0)


def graft_gguf_layers(base_orig_gguf: Path, donor_eq_gguf: Path, out_gguf: Path, eq_layers: tuple[int, ...]) -> int:
    """Copy base_orig_gguf and overwrite blk.<L>.ffn_{up,down}.weight bytes for L in eq_layers."""
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_gguf.with_name(out_gguf.stem + ".tmp.gguf")
    shutil.copyfile(base_orig_gguf, tmp)

    rdst = GGUFReader(tmp, mode="r+")
    rsrc = GGUFReader(donor_eq_gguf, mode="r")
    tdst = {t.name: t for t in rdst.tensors}
    tsrc = {t.name: t for t in rsrc.tensors}
    copied = 0
    for layer_idx in eq_layers:
        for proj in ("ffn_up", "ffn_down"):
            tname = f"blk.{layer_idx}.{proj}.weight"
            a, b = tdst[tname], tsrc[tname]
            if (
                a.n_bytes != b.n_bytes
                or a.tensor_type != b.tensor_type
                or list(a.shape) != list(b.shape)
            ):
                raise RuntimeError(f"Layout mismatch grafting {tname}")
            rdst.data[a.data_offset : a.data_offset + a.n_bytes] = (
                rsrc.data[b.data_offset : b.data_offset + b.n_bytes]
            )
            copied += 1
    rdst.data.flush()
    del rdst, rsrc
    tmp.replace(out_gguf)
    return copied


def build_analytical_imatrix(
    orig_bf16_gguf: Path,
    orig_imatrix_gguf: Path,
    out_imatrix_gguf: Path,
    eq_layers: tuple[int, ...],
) -> None:
    """Copy orig.imatrix.gguf and multiply blk.<L>.ffn_down.weight.in_sum2 by s_i^2 for L in eq_layers."""
    out_imatrix_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_imatrix_gguf.with_name(out_imatrix_gguf.stem + ".tmp.gguf")
    shutil.copyfile(orig_imatrix_gguf, tmp)

    ro_bf = GGUFReader(orig_bf16_gguf, mode="r")
    to_bf = {t.name: t for t in ro_bf.tensors}
    rim = GGUFReader(tmp, mode="r+")
    tim = {t.name: t for t in rim.tensors}

    for layer_idx in eq_layers:
        s = _compute_down_l2_eq_scales_from_bf16_tensor(to_bf[f"blk.{layer_idx}.ffn_down.weight"])
        for suffix, mult in ((".in_sum2", s ** 2), (".in_sum", s)):
            t_im = tim[f"blk.{layer_idx}.ffn_down.weight{suffix}"]
            raw = rim.data[t_im.data_offset : t_im.data_offset + t_im.n_bytes]
            arr = np.frombuffer(raw, dtype=np.float32).copy()
            if arr.shape[0] != mult.shape[0]:
                raise RuntimeError(f"Channel mismatch on blk.{layer_idx}.ffn_down.weight{suffix}")
            updated = (arr.astype(np.float64) * mult).astype(np.float32)
            rim.data[t_im.data_offset : t_im.data_offset + t_im.n_bytes] = np.frombuffer(
                updated.tobytes(), dtype=np.uint8
            )

    rim.data.flush()
    del rim, ro_bf
    tmp.replace(out_imatrix_gguf)


def ensure_bf16_and_imatrix_subset(paths: Paths, m: str, subset_key: str, eq_layers: tuple[int, ...]) -> None:
    bf16_out = paths.grafted_bf16(m, subset_key)
    imat_out = paths.grafted_imatrix(m, subset_key)
    if not bf16_out.exists():
        log(f"[run ] graft BF16 {m}/{subset_key} ({len(eq_layers)} down_l2_eq layers)")
        t0 = time.time()
        n_copied = graft_gguf_layers(
            paths.bf16(m, "orig"), paths.bf16(m, "down_l2_eq"), bf16_out, eq_layers
        )
        log(f"[done] graft BF16 {bf16_out.name} ({n_copied} tensors, {round(time.time() - t0, 1)} s)")
    else:
        log(f"[skip] graft BF16 {bf16_out.name} exists")

    if not imat_out.exists():
        log(f"[run ] analytical s^2 imatrix {m}/{subset_key}")
        t0 = time.time()
        build_analytical_imatrix(
            paths.bf16(m, "orig"), paths.imatrix(m, "orig"), imat_out, eq_layers
        )
        log(f"[done] analytical imatrix {imat_out.name} ({round(time.time() - t0, 1)} s)")
    else:
        log(f"[skip] analytical imatrix {imat_out.name} exists")


# ---------------------------------------------------------------------------------------------
# Build Steps (Experiment 1 & Experiment 2)
# ---------------------------------------------------------------------------------------------

def verify_exp1_tensor_override(bump_gguf: Path, orig_q3ks_gguf: Path, bump_layer: int) -> dict[str, Any]:
    """Verify ONLY blk.<bump_layer>.ffn_down.weight changed type (Q3_K -> Q6_K)."""
    rb = GGUFReader(bump_gguf)
    ro = GGUFReader(orig_q3ks_gguf)
    tb = {t.name: t for t in rb.tensors}
    to = {t.name: t for t in ro.tensors}
    target = f"blk.{bump_layer}.ffn_down.weight"
    type_diffs = [n for n in tb if tb[n].tensor_type != to[n].tensor_type]
    if type_diffs != [target] or tb[target].tensor_type != GGMLQuantizationType.Q6_K:
        raise RuntimeError(
            f"Unexpected tensor-type override in {bump_gguf.name}: diffs={type_diffs}, "
            f"target_type={tb[target].tensor_type}"
        )
    return {
        "overridden_tensor": target,
        "from_type": to[target].tensor_type.name,
        "to_type": tb[target].tensor_type.name,
        "other_tensors_type_changed": 0,
    }


def step_build_exp1(paths: Paths, spec: Exp1Spec, threads: int) -> None:
    out = paths.ab_gguf(spec.gguf_name)
    prior = load_state(paths, spec.quant_run_name)
    if out.exists() and prior is not None:
        log(f"[skip] quantize {out.name} recorded")
        return

    paths.ab_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.gguf")
    what = f"quantize {spec.model}/{spec.arm_key}/{spec.mode}/{spec.qtype}"
    log(f"[run ] {what} (--tensor-type '{spec.tensor_type_arg}')")

    args = [
        "-v",
        f"{paths.gdir(spec.model)}:/src:ro",
        "-v",
        f"{paths.ab_dir}:/ab",
        "--entrypoint",
        "/app/llama-quantize",
        TOOLS_IMAGE,
    ]
    if spec.mode == "imat":
        args += ["--imatrix", f"/src/{paths.imatrix(spec.model, spec.base_variant).name}"]
    args += [
        "--tensor-type",
        spec.tensor_type_arg,
        f"/src/{paths.bf16(spec.model, spec.base_variant).name}",
        f"/ab/{tmp.name}",
        spec.qtype,
        str(threads),
    ]
    rc, text, elapsed, _ = run_container(args, what, None)
    log_rel = write_log(paths, spec.quant_run_name, text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)

    check = verify_exp1_tensor_override(
        out, paths.base_quant(spec.model, spec.base_variant, spec.mode, spec.tag), spec.bump_layer
    )
    size_bytes = out.stat().st_size
    record = {
        "run_name": spec.quant_run_name,
        "exp": spec.exp,
        "arm_key": spec.arm_key,
        "model": spec.model,
        "base_variant": spec.base_variant,
        "bump_layer": spec.bump_layer,
        "tensor_type_arg": spec.tensor_type_arg,
        "type": spec.qtype,
        "imatrix": spec.mode == "imat",
        "disk_bytes": size_bytes,
        "disk_mib": round(size_bytes / (1024.0 * 1024.0), 3),
        "disk_gb": round(size_bytes / 1e9, 4),
        "override_verification": check,
        "elapsed_sec": elapsed,
        "log_file": log_rel,
    }
    save_state(paths, spec.quant_run_name, record)
    log(f"[done] {what} ({elapsed} s, {record['disk_mib']} MiB)")


def verify_exp2_graft(
    out_gguf: Path,
    orig_quant_gguf: Path,
    eq_quant_gguf: Path,
    eq_layers: tuple[int, ...],
    mode: str,
) -> dict[str, Any]:
    """Verify 100% byte-identity of all non-grafted tensors vs orig, and audit grafted tensors."""
    ro = GGUFReader(orig_quant_gguf)
    re_ = GGUFReader(eq_quant_gguf)
    rg = GGUFReader(out_gguf)
    to = {t.name: t for t in ro.tensors}
    te = {t.name: t for t in re_.tensors}
    tg = {t.name: t for t in rg.tensors}

    grafted_set = {f"blk.{l}.{p}.weight" for l in eq_layers for p in ("ffn_up", "ffn_down")}
    non_grafted = [n for n in tg if n not in grafted_set]
    non_grafted_match_orig = sum(1 for n in non_grafted if np.array_equal(tg[n].data, to[n].data))
    if non_grafted_match_orig != len(non_grafted):
        raise RuntimeError(
            f"{out_gguf.name}: only {non_grafted_match_orig}/{len(non_grafted)} non-grafted "
            f"tensors matched {orig_quant_gguf.name}"
        )

    grafted_match_eq = sum(1 for n in grafted_set if np.array_equal(tg[n].data, te[n].data))
    if mode == "plain" and grafted_match_eq != len(grafted_set):
        raise RuntimeError(
            f"{out_gguf.name}: plain graft mismatch ({grafted_match_eq}/{len(grafted_set)})"
        )

    rel_l2_diffs: list[float] = []
    if mode == "imat":
        # Sample up to 6 grafted tensors for dequantized relative L2 check vs full down_l2_eq_imat
        sample_names = sorted(grafted_set)[:3] + sorted(grafted_set)[-3:]
        seen: set[str] = set()
        for n in sample_names:
            if n in seen:
                continue
            seen.add(n)
            dq_g = dequantize(tg[n].data, tg[n].tensor_type)
            dq_e = dequantize(te[n].data, te[n].tensor_type)
            denom = float(np.linalg.norm(dq_e))
            rel_l2_diffs.append(float(np.linalg.norm(dq_g - dq_e)) / denom if denom > 0 else 0.0)

    return {
        "n_total_tensors": len(tg),
        "n_grafted_tensors": len(grafted_set),
        "non_grafted_byte_identical_to_orig": f"{non_grafted_match_orig}/{len(non_grafted)}",
        "grafted_byte_identical_to_full_eq": f"{grafted_match_eq}/{len(grafted_set)}",
        "sample_rel_l2_vs_full_eq_imat_max": round(max(rel_l2_diffs), 6) if rel_l2_diffs else 0.0,
    }


def step_build_exp2_plain(paths: Paths, spec: Exp2Spec) -> None:
    assert spec.mode == "plain"
    out = paths.ab_gguf(spec.gguf_name)
    prior = load_state(paths, spec.build_run_name)
    if out.exists() and prior is not None:
        log(f"[skip] graft plain {out.name} recorded")
        return

    what = f"graft plain {spec.model}/{spec.arm_key}/{spec.qtype}"
    log(f"[run ] {what} (direct gguf-py quantized tensor copy, {len(spec.eq_layers)} eq layers)")
    t0 = time.time()
    orig_q = paths.base_quant(spec.model, "orig", "plain", spec.tag)
    eq_q = paths.base_quant(spec.model, "down_l2_eq", "plain", spec.tag)
    n_copied = graft_gguf_layers(orig_q, eq_q, out, spec.eq_layers)
    check = verify_exp2_graft(out, orig_q, eq_q, spec.eq_layers, "plain")
    elapsed = round(time.time() - t0, 2)
    size_bytes = out.stat().st_size
    log_text = (
        f"{what}\nbase={orig_q.name}\ndonor={eq_q.name}\nout={out.name}\n"
        f"eq_layers={list(spec.eq_layers)}\ncopied_tensors={n_copied}\ncheck={json.dumps(check)}\n"
    )
    log_rel = write_log(paths, spec.build_run_name, log_text)
    record = {
        "run_name": spec.build_run_name,
        "exp": spec.exp,
        "arm_key": spec.arm_key,
        "subset_key": spec.subset_key,
        "model": spec.model,
        "eq_layers": list(spec.eq_layers),
        "method": "gguf_py_direct_quant_tensor_copy",
        "type": spec.qtype,
        "imatrix": False,
        "disk_bytes": size_bytes,
        "disk_mib": round(size_bytes / (1024.0 * 1024.0), 3),
        "disk_gb": round(size_bytes / 1e9, 4),
        "verification": check,
        "elapsed_sec": elapsed,
        "log_file": log_rel,
    }
    save_state(paths, spec.build_run_name, record)
    log(f"[done] {what} ({elapsed} s, {check['non_grafted_byte_identical_to_orig']} orig + {check['grafted_byte_identical_to_full_eq']} eq)")


def step_build_exp2_imat(paths: Paths, spec: Exp2Spec, threads: int) -> None:
    assert spec.mode == "imat"
    out = paths.ab_gguf(spec.gguf_name)
    prior = load_state(paths, spec.build_run_name)
    if out.exists() and prior is not None:
        log(f"[skip] quantize grafted imat {out.name} recorded")
        return

    bf16_in = paths.grafted_bf16(spec.model, spec.subset_key)
    imat_in = paths.grafted_imatrix(spec.model, spec.subset_key)
    if not bf16_in.exists() or not imat_in.exists():
        raise RuntimeError(f"Missing grafted BF16 or analytical imatrix for {spec.model}/{spec.subset_key}")

    tmp = out.with_name(out.stem + ".tmp.gguf")
    what = f"quantize grafted imat {spec.model}/{spec.arm_key}/{spec.qtype}"
    log(f"[run ] {what}")
    args = [
        "-v",
        f"{paths.ab_dir}:/ab",
        "--entrypoint",
        "/app/llama-quantize",
        TOOLS_IMAGE,
        "--imatrix",
        f"/ab/{imat_in.name}",
        f"/ab/{bf16_in.name}",
        f"/ab/{tmp.name}",
        spec.qtype,
        str(threads),
    ]
    rc, text, elapsed, _ = run_container(args, what, None)
    log_rel = write_log(paths, spec.build_run_name, text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)

    orig_q = paths.base_quant(spec.model, "orig", "imat", spec.tag)
    eq_q = paths.base_quant(spec.model, "down_l2_eq", "imat", spec.tag)
    check = verify_exp2_graft(out, orig_q, eq_q, spec.eq_layers, "imat")
    size_bytes = out.stat().st_size
    record = {
        "run_name": spec.build_run_name,
        "exp": spec.exp,
        "arm_key": spec.arm_key,
        "subset_key": spec.subset_key,
        "model": spec.model,
        "eq_layers": list(spec.eq_layers),
        "method": "bf16_graft_plus_analytical_s2_orig_imatrix",
        "type": spec.qtype,
        "imatrix": True,
        "disk_bytes": size_bytes,
        "disk_mib": round(size_bytes / (1024.0 * 1024.0), 3),
        "disk_gb": round(size_bytes / 1e9, 4),
        "verification": check,
        "elapsed_sec": elapsed,
        "log_file": log_rel,
    }
    save_state(paths, spec.build_run_name, record)
    log(
        f"[done] {what} ({elapsed} s, non-grafted match orig: "
        f"{check['non_grafted_byte_identical_to_orig']})"
    )


def step_plain_bf16_graft_sanity(paths: Paths, threads: int) -> dict[str, Any]:
    """One-time sanity check verifying BF16 graft + plain quantize == direct gguf-py plain graft."""
    state_name = "g3_graft_sanity_check"
    prior = load_state(paths, state_name)
    if prior is not None:
        log("[skip] graft sanity check already recorded")
        return prior

    m = "qwen25_7b"
    eq_layers = (23, 24, 25, 26, 27)
    ensure_bf16_and_imatrix_subset(paths, m, "last5", eq_layers)
    bf16_in = paths.grafted_bf16(m, "last5")
    direct_plain = paths.ab_gguf("qwen25_7b_exp2b_last5_plain_q3ks.gguf")
    if not direct_plain.exists():
        spec = Exp2Spec("2b", "exp2b_last5", "last5", m, eq_layers, "plain", "Q3_K_S")
        step_build_exp2_plain(paths, spec)

    tmp_q = paths.ab_gguf("_sanity_bf16_quant_qwen25_7b_last5_plain_q3ks.gguf")
    what = "sanity check BF16-graft plain quantize vs direct gguf-py graft"
    log(f"[run ] {what}")
    args = [
        "-v",
        f"{paths.ab_dir}:/ab",
        "--entrypoint",
        "/app/llama-quantize",
        TOOLS_IMAGE,
        f"/ab/{bf16_in.name}",
        f"/ab/{tmp_q.name}",
        "Q3_K_S",
        str(threads),
    ]
    rc, text, elapsed, _ = run_container(args, what, None)
    log_rel = write_log(paths, state_name, text)
    if rc != 0 or not tmp_q.exists():
        fail(what, text, log_rel)

    ra = GGUFReader(direct_plain)
    rb = GGUFReader(tmp_q)
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}
    exact_matches = sum(1 for n in ta if np.array_equal(ta[n].data, tb[n].data))
    n_total = len(ta)
    del ra, rb
    tmp_q.unlink(missing_ok=True)
    if exact_matches != n_total:
        raise RuntimeError(f"Sanity check failed: {exact_matches}/{n_total} tensors matched")

    # Also record the imatrix verification for qwen25_7b last5 if built later or check blk.0 s^2 accuracy
    ro_im = GGUFReader(paths.imatrix(m, "orig"))
    re_im = GGUFReader(paths.imatrix(m, "down_l2_eq"))
    ro_bf = GGUFReader(paths.bf16(m, "orig"))
    to_im = {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in ro_im.tensors}
    te_im = {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in re_im.tensors}
    to_bf = {t.name: t for t in ro_bf.tensors}
    s0 = _compute_down_l2_eq_scales_from_bf16_tensor(to_bf["blk.0.ffn_down.weight"])
    pred0 = to_im["blk.0.ffn_down.weight.in_sum2"] * (s0 ** 2)
    actual0 = te_im["blk.0.ffn_down.weight.in_sum2"]
    l0_med_rel = float(np.median(np.abs(pred0 - actual0) / np.maximum(actual0, 1e-30)))
    l0_up_rel = float(
        np.max(
            np.abs(to_im["blk.0.ffn_up.weight.in_sum2"] - te_im["blk.0.ffn_up.weight.in_sum2"])
            / np.maximum(te_im["blk.0.ffn_up.weight.in_sum2"], 1e-30)
        )
    )

    record = {
        "model": m,
        "subset": "last5 (blk.23..27)",
        "plain_direct_vs_bf16_quantize_exact_tensor_matches": f"{exact_matches}/{n_total}",
        "plain_exact_match": exact_matches == n_total,
        "blk0_ffn_up_imatrix_max_rel_diff": l0_up_rel,
        "blk0_ffn_down_analytical_s2_vs_calibrated_median_rel_diff": round(l0_med_rel, 7),
        "elapsed_sec": elapsed,
        "log_file": log_rel,
    }
    save_state(paths, state_name, record)
    log(f"[done] {what}: {exact_matches}/{n_total} exact byte-identical tensors")
    return record


# ---------------------------------------------------------------------------------------------
# GPU Evaluation Step
# ---------------------------------------------------------------------------------------------

def parse_chunks(text: str) -> dict[str, list[float]]:
    rows = _CHUNK_ROW_RE.findall(text)
    return {
        "cum_mean_kld": [float(r[5]) for r in rows],
        "cum_same_top1_pct": [float(r[9]) for r in rows],
    }


def step_eval(
    paths: Paths,
    gpu: Gpu,
    run_name: str,
    model: str,
    arm_key: str,
    mode: str,
    qtype: str,
    gguf_path: Path,
    corpus: str,
) -> dict[str, Any]:
    prior = load_state(paths, run_name)
    if prior is not None:
        log(f"[skip] eval {run_name} recorded")
        return prior
    if not gguf_path.exists():
        raise RuntimeError(f"eval {run_name}: {gguf_path.name} is missing")

    kld_path = paths.kld(model, corpus)
    if not kld_path.exists():
        raise RuntimeError(f"eval {run_name}: KLD reference {kld_path.name} is missing")

    what = f"eval {model}/{corpus}/{arm_key}/{mode}/{qtype}"
    log(f"[run ] {what} (-ngl {NGL_FULL})")
    args = [
        "-v",
        f"{gguf_path.parent}:/work:ro",
        "-v",
        f"{paths.kld_dir}:/kld:ro",
        "-v",
        f"{DATA_DIR}:/data:ro",
        "--entrypoint",
        "/app/llama",
        EVAL_IMAGE,
        "perplexity",
        "-m",
        f"/work/{gguf_path.name}",
        "-f",
        f"/data/{CORPORA[corpus]}",
        "--chunks",
        str(CHUNKS),
        "-c",
        str(CTX),
        "--kl-divergence-base",
        f"/kld/{kld_path.name}",
        "--kl-divergence",
        "-ngl",
        NGL_FULL,
        "-fa",
        "on",
        "-t",
        str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, run_name, text)
    if rc != 0:
        fail(what, text, log_rel)

    parsed = parse_perplexity_output(text)
    chunks = parse_chunks(text)
    if "mean_kld" not in parsed or len(chunks["cum_mean_kld"]) != CHUNKS:
        fail(f"{what} (parse: {len(chunks['cum_mean_kld'])} chunk rows)", text, log_rel)

    for key in ("vram_breakdown", "vram_model_gb", "vram_kv_gb", "vram_compute_gb", "vram_total_gb"):
        parsed.pop(key, None)
    parsed.pop("model_path", None)

    size_bytes = gguf_path.stat().st_size
    parsed.update({
        "run_name": run_name,
        "model": model,
        "arm_key": arm_key,
        "mode": mode,
        "quant": qtype,
        "imatrix": mode == "imat",
        "corpus": CORPORA[corpus],
        "ngl": NGL_FULL,
        "gguf": gguf_path.name,
        "disk_bytes": size_bytes,
        "disk_mib": round(size_bytes / (1024.0 * 1024.0), 3),
        "disk_gb": round(size_bytes / 1e9, 4),
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak,
        "log_file": log_rel,
        "chunks": chunks,
    })
    save_state(paths, run_name, parsed)
    log(
        f"[done] {what} ({elapsed} s) PPL={parsed.get('ppl')} MeanKLD={parsed.get('mean_kld')} "
        f"Top1={parsed.get('same_top1_pct')}% peak VRAM {peak} MiB"
    )
    return parsed


# ---------------------------------------------------------------------------------------------
# Statistics & Result Collection
# ---------------------------------------------------------------------------------------------

def per_chunk_means(cumulative: list[float]) -> list[float]:
    out: list[float] = []
    prev = 0.0
    for i, c in enumerate(cumulative, start=1):
        out.append(i * c - (i - 1) * prev)
        prev = c
    return out


def paired_chunks(ref_rec: dict[str, Any], arm_rec: dict[str, Any]) -> dict[str, Any]:
    """Compare arm against ref across the 64 paired chunks (negative delta = arm has lower KLD)."""
    k_ref = per_chunk_means(ref_rec["chunks"]["cum_mean_kld"])
    k_arm = per_chunk_means(arm_rec["chunks"]["cum_mean_kld"])
    d = [y - x for x, y in zip(k_ref, k_arm)]
    n = len(d)
    md = sum(d) / n
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    return {
        "n_chunks": n,
        "arm_lower_kld_chunks": sum(1 for x in d if x < 0),
        "ref_lower_kld_chunks": sum(1 for x in d if x > 0),
        "tied_chunks": sum(1 for x in d if x == 0),
        "mean_chunk_kld_delta": md,
        "se_chunk_kld_delta": se,
        "z_paired_chunks": md / se if se > 0 else None,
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


METRIC_KEYS = (
    "ppl",
    "ppl_stderr",
    "mean_kld",
    "mean_kld_stderr",
    "median_kld",
    "p95_kld",
    "p99_kld",
    "p999_kld",
    "max_kld",
    "rms_delta_p_pct",
    "same_top1_pct",
    "same_top1_stderr",
    "disk_bytes",
    "disk_mib",
    "disk_gb",
)


def extract_metrics(rec: dict[str, Any], gguf_file: Path) -> dict[str, Any]:
    out = {k: rec.get(k) for k in METRIC_KEYS}
    if out["disk_bytes"] is None and gguf_file.exists():
        sz = gguf_file.stat().st_size
        out["disk_bytes"] = sz
        out["disk_mib"] = round(sz / (1024.0 * 1024.0), 3)
        out["disk_gb"] = round(sz / 1e9, 4)
    return out


def pairwise_summary(ref_rec: dict[str, Any], arm_rec: dict[str, Any]) -> dict[str, Any]:
    """Delta metrics for arm vs ref (negative KLD delta = arm closer to BF16 than ref)."""
    mk_arm, mk_ref = arm_rec.get("mean_kld"), ref_rec.get("mean_kld")
    t1_arm, t1_ref = arm_rec.get("same_top1_pct"), ref_rec.get("same_top1_pct")
    ppl_arm, ppl_ref = arm_rec.get("ppl"), ref_rec.get("ppl")
    return {
        "mean_kld_delta_nats": (mk_arm - mk_ref) if None not in (mk_arm, mk_ref) else None,
        "mean_kld_delta_pct": _pct(mk_arm, mk_ref),
        "mean_kld_z_unpaired": _z(
            mk_arm, mk_ref, arm_rec.get("mean_kld_stderr"), ref_rec.get("mean_kld_stderr")
        ),
        "median_kld_delta_pct": _pct(arm_rec.get("median_kld"), ref_rec.get("median_kld")),
        "p95_kld_delta_pct": _pct(arm_rec.get("p95_kld"), ref_rec.get("p95_kld")),
        "p99_kld_delta_pct": _pct(arm_rec.get("p99_kld"), ref_rec.get("p99_kld")),
        "p999_kld_delta_pct": _pct(arm_rec.get("p999_kld"), ref_rec.get("p999_kld")),
        "max_kld_delta_pct": _pct(arm_rec.get("max_kld"), ref_rec.get("max_kld")),
        "ppl_delta": (ppl_arm - ppl_ref) if None not in (ppl_arm, ppl_ref) else None,
        "ppl_delta_pct": _pct(ppl_arm, ppl_ref),
        "top1_delta_pp": (t1_arm - t1_ref) if None not in (t1_arm, t1_ref) else None,
        "top1_z_unpaired": _z(
            t1_arm, t1_ref, arm_rec.get("same_top1_stderr"), ref_rec.get("same_top1_stderr")
        ),
        "paired_chunks": paired_chunks(ref_rec, arm_rec),
    }


def load_g2_baseline(paths: Paths, m: str, corpus: str, v: str, mode: str, tag: str) -> dict[str, Any]:
    p = paths.g2_eval_state(m, corpus, v, mode, tag)
    if not p.exists():
        raise RuntimeError(f"Missing G2 baseline record: {p.name}")
    rec = json.loads(p.read_text(encoding="utf-8"))
    gfile = paths.base_quant(m, v, mode, tag)
    if gfile.exists():
        sz = gfile.stat().st_size
        rec["disk_bytes"] = sz
        rec["disk_mib"] = round(sz / (1024.0 * 1024.0), 3)
        rec["disk_gb"] = round(sz / 1e9, 4)
    return rec


def collect_results(paths: Paths, hardware_label: str) -> dict[str, Any]:
    byte_audit = load_state(paths, "g3_byte_identity_audit")
    graft_sanity = load_state(paths, "g3_graft_sanity_check")

    exp1_specs = build_exp1_specs()
    exp2_specs = build_exp2_specs()

    # Index Exp 1 evaluations by (model, corpus, mode, exp)
    exp1_evals: dict[tuple[str, str, str, str], tuple[Exp1Spec, dict[str, Any]]] = {}
    for sp in exp1_specs:
        for corpus in CORPORA:
            st = load_state(paths, sp.eval_run_name(corpus))
            if st is not None:
                exp1_evals[(sp.model, corpus, sp.mode, sp.exp)] = (sp, st)

    exp1_rows: list[dict[str, Any]] = []
    for sp in exp1_specs:
        q_state = load_state(paths, sp.quant_run_name)
        for corpus in CORPORA:
            item = exp1_evals.get((sp.model, corpus, sp.mode, sp.exp))
            if item is None:
                continue
            _, arm_rec = item
            orig_rec = load_g2_baseline(paths, sp.model, corpus, "orig", sp.mode, sp.tag)
            eq_rec = load_g2_baseline(paths, sp.model, corpus, "down_l2_eq", sp.mode, sp.tag)

            orig_m = extract_metrics(orig_rec, paths.base_quant(sp.model, "orig", sp.mode, sp.tag))
            eq_m = extract_metrics(eq_rec, paths.base_quant(sp.model, "down_l2_eq", sp.mode, sp.tag))
            arm_m = extract_metrics(arm_rec, paths.ab_gguf(sp.gguf_name))

            size_delta_mib = round(arm_m["disk_mib"] - orig_m["disk_mib"], 3)
            size_delta_pct = _pct(float(arm_m["disk_bytes"]), float(orig_m["disk_bytes"]))

            eq_dkld = eq_m["mean_kld"] - orig_m["mean_kld"]
            arm_dkld = arm_m["mean_kld"] - orig_m["mean_kld"]
            share_vs_eq_pct = (100.0 * arm_dkld / eq_dkld) if eq_dkld != 0 else None

            row: dict[str, Any] = {
                "exp": sp.exp,
                "arm_key": sp.arm_key,
                "model": sp.model,
                "model_label": MODELS[sp.model]["label"],
                "corpus": corpus,
                "corpus_label": CORPUS_LABELS[corpus],
                "quant": sp.qtype,
                "imatrix": sp.mode == "imat",
                "mode": sp.mode,
                "base_variant": sp.base_variant,
                "bump_layer": sp.bump_layer,
                "tensor_type_arg": sp.tensor_type_arg,
                "size_delta_mib_vs_orig": size_delta_mib,
                "size_delta_pct_vs_orig": size_delta_pct,
                "orig": orig_m,
                "down_l2_eq": eq_m,
                "arm": arm_m,
                "down_l2_eq_vs_orig": pairwise_summary(orig_rec, eq_rec),
                "vs_orig": pairwise_summary(orig_rec, arm_rec),
                "vs_down_l2_eq": pairwise_summary(eq_rec, arm_rec),
                "pct_of_down_l2_eq_kld_reduction": share_vs_eq_pct,
                "override_verification": q_state.get("override_verification") if q_state else None,
                "log_file": arm_rec.get("log_file"),
            }

            if sp.exp in ("1b", "1c"):
                a_item = exp1_evals.get((sp.model, corpus, sp.mode, "1a"))
                if a_item is not None:
                    _, a_rec = a_item
                    row["vs_exp1a"] = pairwise_summary(a_rec, arm_rec)
                    a_dkld = a_rec["mean_kld"] - orig_m["mean_kld"]
                    if sp.exp == "1b" and a_dkld != 0:
                        row["pct_of_exp1a_kld_reduction"] = 100.0 * arm_dkld / a_dkld

            exp1_rows.append(row)

    exp2_rows: list[dict[str, Any]] = []
    for sp in exp2_specs:
        b_state = load_state(paths, sp.build_run_name)
        for corpus in CORPORA:
            arm_rec = load_state(paths, sp.eval_run_name(corpus))
            if arm_rec is None:
                continue
            orig_rec = load_g2_baseline(paths, sp.model, corpus, "orig", sp.mode, sp.tag)
            eq_rec = load_g2_baseline(paths, sp.model, corpus, "down_l2_eq", sp.mode, sp.tag)

            orig_m = extract_metrics(orig_rec, paths.base_quant(sp.model, "orig", sp.mode, sp.tag))
            eq_m = extract_metrics(eq_rec, paths.base_quant(sp.model, "down_l2_eq", sp.mode, sp.tag))
            arm_m = extract_metrics(arm_rec, paths.ab_gguf(sp.gguf_name))

            eq_dkld = eq_m["mean_kld"] - orig_m["mean_kld"]
            arm_dkld = arm_m["mean_kld"] - orig_m["mean_kld"]
            share_vs_eq_pct = (100.0 * arm_dkld / eq_dkld) if eq_dkld != 0 else None

            n_total_layers = int(MODELS[sp.model]["num_layers"])
            skipped_layers = [i for i in range(n_total_layers) if i not in sp.eq_layers]

            row = {
                "exp": sp.exp,
                "arm_key": sp.arm_key,
                "subset_key": sp.subset_key,
                "model": sp.model,
                "model_label": MODELS[sp.model]["label"],
                "corpus": corpus,
                "corpus_label": CORPUS_LABELS[corpus],
                "quant": sp.qtype,
                "imatrix": sp.mode == "imat",
                "mode": sp.mode,
                "eq_layers": list(sp.eq_layers),
                "orig_layers": skipped_layers,
                "build_method": b_state.get("method") if b_state else None,
                "graft_verification": b_state.get("verification") if b_state else None,
                "size_delta_mib_vs_orig": round(arm_m["disk_mib"] - orig_m["disk_mib"], 3),
                "size_delta_pct_vs_orig": _pct(float(arm_m["disk_bytes"]), float(orig_m["disk_bytes"])),
                "orig": orig_m,
                "down_l2_eq": eq_m,
                "arm": arm_m,
                "down_l2_eq_vs_orig": pairwise_summary(orig_rec, eq_rec),
                "vs_orig": pairwise_summary(orig_rec, arm_rec),
                "vs_down_l2_eq": pairwise_summary(eq_rec, arm_rec),
                "pct_of_full_down_l2_eq_delta_kld": share_vs_eq_pct,
                "log_file": arm_rec.get("log_file"),
            }
            exp2_rows.append(row)

    return {
        "experiment": (
            "Part C G3: Last-layer q6_K bit-bump vs down_l2_eq (Experiment 1) and per-layer "
            "super-weight skip & last-5-layers-only ablations (Experiment 2)"
        ),
        "date": time.strftime("%Y-%m-%d"),
        "llama_cpp": {
            "eval_image": EVAL_IMAGE,
            "quantize_image": TOOLS_IMAGE,
        },
        "eval_config": {
            "chunks": CHUNKS,
            "ctx_size": CTX,
            "scored_tokens_per_corpus": CHUNKS * SCORED_PER_CHUNK,
            "corpora": {k: f"data/{v}" for k, v in CORPORA.items()},
            "reference": "orig BF16 GGUF logits (reused from models/quant-audit/kld/)",
            "quant_flags": f"-ngl {NGL_FULL} -fa on -t {THREADS}",
            "hardware": hardware_label,
        },
        "byte_identity_audit": byte_audit,
        "graft_sanity_check": graft_sanity,
        "experiment_1_bit_bump": exp1_rows,
        "experiment_2_layer_ablation": exp2_rows,
    }


def audit_outputs(paths: Paths, gpu_uuid: str | None, files: list[Path]) -> list[str]:
    problems: list[str] = []
    terms = list(paths.forbidden) + ([gpu_uuid] if gpu_uuid else [])
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        rel = str(f.relative_to(ROOT_DIR))
        for t in terms:
            if t and t in text:
                problems.append(f"{rel} contains forbidden string {t!r}")
        if _UUID_RE.search(text):
            problems.append(f"{rel} contains a UUID")
    return problems


def print_summary(res: dict[str, Any]) -> None:
    print("\n=== Experiment 1: Last-layer q6_K bit bump vs down_l2_eq (Q3_K_S) ===", flush=True)
    for r in res["experiment_1_bit_bump"]:
        vo = r["vs_orig"]
        ve = r["vs_down_l2_eq"]
        eo = r["down_l2_eq_vs_orig"]
        print(
            f"{r['model']:10s} {r['corpus']:4s} {r['mode']:5s} {r['arm_key']:16s} | "
            f"+{r['size_delta_mib_vs_orig']:.2f} MiB ({r['size_delta_pct_vs_orig']:+.2f}%) | "
            f"KLD orig={r['orig']['mean_kld']:.6f} eq={r['down_l2_eq']['mean_kld']:.6f} "
            f"({eo['mean_kld_delta_pct']:+.2f}%) arm={r['arm']['mean_kld']:.6f} "
            f"(vs_orig {vo['mean_kld_delta_pct']:+.2f}%, {vo['paired_chunks']['arm_lower_kld_chunks']}/64; "
            f"vs_eq {ve['mean_kld_delta_pct']:+.2f}%, {ve['paired_chunks']['arm_lower_kld_chunks']}/64, "
            f"zp={ve['paired_chunks']['z_paired_chunks']:+.2f})",
            flush=True,
        )

    print("\n=== Experiment 2: Per-layer ablations ===", flush=True)
    for r in res["experiment_2_layer_ablation"]:
        vo = r["vs_orig"]
        ve = r["vs_down_l2_eq"]
        eo = r["down_l2_eq_vs_orig"]
        print(
            f"{r['model']:10s} {r['corpus']:4s} {r['mode']:5s} {r['quant']:6s} {r['arm_key']:16s} | "
            f"KLD orig={r['orig']['mean_kld']:.6f} eq={r['down_l2_eq']['mean_kld']:.6f} "
            f"({eo['mean_kld_delta_pct']:+.2f}%) arm={r['arm']['mean_kld']:.6f} "
            f"(vs_orig {vo['mean_kld_delta_pct']:+.2f}%, {vo['paired_chunks']['arm_lower_kld_chunks']}/64; "
            f"vs_eq {ve['mean_kld_delta_pct']:+.2f}%, {ve['paired_chunks']['arm_lower_kld_chunks']}/64) | "
            f"p999 orig={r['orig']['p999_kld']:.3f} eq={r['down_l2_eq']['p999_kld']:.3f} "
            f"arm={r['arm']['p999_kld']:.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--quant-audit-dir",
        type=Path,
        default=Path(os.environ.get("ROUTH_QUANT_AUDIT_DIR", str(ROOT_DIR / "models" / "quant-audit"))),
    )
    parser.add_argument(
        "--exp",
        choices=["1", "2", "all"],
        default="all",
        help="Which experiment(s) to build and evaluate",
    )
    parser.add_argument(
        "--steps",
        default="all",
        help="comma-separated: audit,build,eval,collect (or all)",
    )
    parser.add_argument("--quant-jobs", type=int, default=2, help="parallel CPU quantize containers")
    parser.add_argument("--quant-threads", type=int, default=16, help="threads per quantize container")
    parser.add_argument("--min-free-mib", type=int, default=7500)
    parser.add_argument("--kill-free-mib", type=int, default=600)
    parser.add_argument("--max-use-mib", type=int, default=6500)
    parser.add_argument("--wait-max-sec", type=int, default=1200)
    args = parser.parse_args()

    all_steps = {"audit", "build", "eval", "collect"}
    steps = all_steps if args.steps == "all" else {s.strip() for s in args.steps.split(",") if s.strip()}
    if steps - all_steps:
        raise SystemExit(f"Unknown steps: {sorted(steps - all_steps)}")

    paths = Paths(args.quant_audit_dir)
    paths.ab_dir.mkdir(parents=True, exist_ok=True)
    paths.state_dir.mkdir(parents=True, exist_ok=True)

    gpu_uuid = os.environ.get("ROUTH_GPU")
    gpu: Gpu | None = None
    if "eval" in steps:
        if not gpu_uuid:
            raise SystemExit("ROUTH_GPU must be set when running eval")
        deny = [d.strip() for d in os.environ.get("ROUTH_GPU_DENY", "").split(",") if d.strip()]
        gpu = Gpu(gpu_uuid, deny, args.min_free_mib, args.kill_free_mib, args.max_use_mib, args.wait_max_sec)
        log(
            f"[gpu ] using one {gpu.short_label}; need {args.min_free_mib} MiB free per run; "
            f"kill ours above {args.max_use_mib} MiB used or below {args.kill_free_mib} MiB free"
        )
    elif gpu_uuid:
        deny = [d.strip() for d in os.environ.get("ROUTH_GPU_DENY", "").split(",") if d.strip()]
        gpu = Gpu(gpu_uuid, deny, args.min_free_mib, args.kill_free_mib, args.max_use_mib, args.wait_max_sec)

    t0 = time.time()

    if "audit" in steps:
        step_byte_identity_audit(paths)

    exp1_specs = build_exp1_specs() if args.exp in ("1", "all") else []
    exp2_specs = build_exp2_specs() if args.exp in ("2", "all") else []

    if "build" in steps:
        if exp1_specs:
            with ThreadPoolExecutor(max_workers=args.quant_jobs) as pool:
                futs = [pool.submit(step_build_exp1, paths, sp, args.quant_threads) for sp in exp1_specs]
                for f in futs:
                    f.result()

        if exp2_specs:
            # 1. Build all plain grafted GGUFs directly via gguf-py (zero requantization)
            for sp in exp2_specs:
                if sp.mode == "plain":
                    step_build_exp2_plain(paths, sp)

            # 2. Ensure each unique BF16 + analytical s^2 imatrix pair exists, plus sanity check
            seen_subsets: set[tuple[str, str]] = set()
            for sp in exp2_specs:
                if sp.mode == "imat" and (sp.model, sp.subset_key) not in seen_subsets:
                    seen_subsets.add((sp.model, sp.subset_key))
                    ensure_bf16_and_imatrix_subset(paths, sp.model, sp.subset_key, sp.eq_layers)

            step_plain_bf16_graft_sanity(paths, args.quant_threads)

            # 3. Quantize all imat grafted GGUFs in parallel on CPU
            imat_specs = [sp for sp in exp2_specs if sp.mode == "imat"]
            with ThreadPoolExecutor(max_workers=args.quant_jobs) as pool:
                futs = [pool.submit(step_build_exp2_imat, paths, sp, args.quant_threads) for sp in imat_specs]
                for f in futs:
                    f.result()

    if "eval" in steps:
        assert gpu is not None
        for sp in exp1_specs:
            for corpus in CORPORA:
                step_eval(
                    paths,
                    gpu,
                    sp.eval_run_name(corpus),
                    sp.model,
                    sp.arm_key,
                    sp.mode,
                    sp.qtype,
                    paths.ab_gguf(sp.gguf_name),
                    corpus,
                )
        for sp in exp2_specs:
            for corpus in CORPORA:
                step_eval(
                    paths,
                    gpu,
                    sp.eval_run_name(corpus),
                    sp.model,
                    sp.arm_key,
                    sp.mode,
                    sp.qtype,
                    paths.ab_gguf(sp.gguf_name),
                    corpus,
                )

    if "collect" in steps:
        hw_label = gpu.short_label if gpu is not None else "RTX 3090"
        res = collect_results(paths, hw_label)
        RESULTS_JSON.write_text(paths.sanitize(json.dumps(res, indent=2)), encoding="utf-8")
        print_summary(res)

        g3_logs = sorted(LOGS_DIR.glob("g3_*"))
        problems = audit_outputs(paths, gpu_uuid, [RESULTS_JSON] + g3_logs)
        if problems:
            for p in problems:
                log(f"[audit-fail] {p}")
            raise SystemExit("Sanitization audit failed: private paths, hostnames, or UUIDs found")
        log(
            f"[audit] {RESULTS_JSON.relative_to(ROOT_DIR)} and {len(g3_logs)} g3_* logs clean "
            f"(no private paths, hostnames, or GPU UUIDs)"
        )

    log(f"[time] completed in {round((time.time() - t0) / 60.0, 2)} min")


if __name__ == "__main__":
    main()
