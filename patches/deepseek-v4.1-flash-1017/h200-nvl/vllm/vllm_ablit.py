#!/usr/bin/env python3
# flake8: noqa: E501
"""Start-time patch: runtime abliteration of DeepSeek-V4.1 main layers in stock vLLM (v0.32.0).

Port of the TensorFold runtime edit (TF_DS_ABLIT). The rank-2 weight edit W' = W - s Q Q^T W of attn.wo_b and
ffn.shared_experts.w2 is applied to those matrices' outputs: y' = y - s Q (Q^T y), per layer scale s, Q [5120, 2]. The
projection is linear, so it is the same on a TP partial (before the all-reduce) as on the reduced vector.

What it does (text patch, idempotent, fail-closed):
  vllm/models/deepseek_v41/nvidia/model.py   DeepseekV4DecoderLayer: edit the output of self.attn (wo_b) of main layers
  vllm/models/deepseek_v4/nvidia/model.py    DeepseekV4MLP (the shared expert): edit the down_proj output
  vllm/ds_ablit.py                           the runtime: loads VLLM_DS_ABLIT once per process onto the GPU

Usage (inside the container, before `vllm serve`):
  python3 vllm_ablit.py apply --if-enabled     # no-op unless VLLM_DS_ABLIT is set; validates the .bin when it is
  python3 vllm_ablit.py apply [--vllm-dir DIR]
  python3 vllm_ablit.py status | revert [--vllm-dir DIR]

Env at serve time: VLLM_DS_ABLIT=<edit .bin> (unset, "" or "0": off), VLLM_DS_ABLIT_SCALE=<x> (0 < x <= 16, default 1).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path

ENV = "VLLM_DS_ABLIT"
MARK = "# [vllm-ds-ablit]"
RUNTIME_REL = "ds_ablit.py"
V41_MODEL = "models/deepseek_v41/nvidia/model.py"
V4_MODEL = "models/deepseek_v4/nvidia/model.py"

# The runtime module, written to <vllm>/ds_ablit.py. It imports only torch and the stdlib so that importing it from
# either model file cannot create an import cycle.
RUNTIME_SRC = r'''# SPDX-License-Identifier: Apache-2.0
# [vllm-ds-ablit] runtime written by vllm_ablit.py; do not edit.
"""Runtime abliteration of the DeepSeek-V4.1 main layers (VLLM_DS_ABLIT=<edit file>; lossy, opt-in).

y' = y - s Q (Q^T y) on the output of attn.wo_b and of the shared expert's down_proj, per-layer scale s, Q [5120, 2].
File (little endian): "TFABL001", u32 hidden, u32 rank, Q f32 [hidden, rank] row-major, scales f32 [layers, rank]
(per main layer: [attn.wo_b, shared_experts.w2]).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import struct
import sys
import threading

import torch

logger = logging.getLogger("vllm.ds_ablit")

ENV = "VLLM_DS_ABLIT"
SCALE_ENV = "VLLM_DS_ABLIT_SCALE"
MAGIC = b"TFABL001"
HIDDEN, RANK, LAYERS = 5120, 2, 40
HEADER_BYTES = 16
FILE_BYTES = HEADER_BYTES + HIDDEN * RANK * 4 + LAYERS * RANK * 4
COL_ATTN, COL_SHEXP = 0, 1
ORTHO_TOL = 1e-4
MAX_MULT = 16.0
FINGERPRINT_BYTES = 16
ROW_CHUNK = 4096  # bounds the fp32 temporaries of a prefill batch
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


class AblitError(RuntimeError):
    """A bad edit file, scale or model shape; raised at model construction."""


def path_from_env(env=None) -> str | None:
    """Unset, "" or "0" is off; anything else is the edit file's path."""
    v = (os.environ if env is None else env).get(ENV)
    return None if v is None or v in ("", "0") else v


def mult_from_env(env=None) -> float:
    v = (os.environ if env is None else env).get(SCALE_ENV)
    if v is None or v == "":
        return 1.0
    try:
        x = float(v)
    except ValueError:
        raise AblitError(f"{SCALE_ENV}={v!r} is not a number") from None
    if not (math.isfinite(x) and 0 < x <= MAX_MULT):
        raise AblitError(f"{SCALE_ENV}={v!r} must be a finite number in (0, {MAX_MULT:g}]")
    return x


def decode(blob: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """(Q f32 [5120, 2], scales f32 [40, 2]); size, magic, shape, finiteness, scales >= 0 and orthonormal Q are checked."""
    if sys.byteorder != "little":
        raise AblitError("the edit file is little endian; this host is not")
    if len(blob) != FILE_BYTES:
        raise AblitError(f"edit file is {len(blob)} bytes, expected {FILE_BYTES}")
    if blob[: len(MAGIC)] != MAGIC:
        raise AblitError("edit file has a bad magic")
    hidden, rank = struct.unpack_from("<II", blob, 8)
    if (hidden, rank) != (HIDDEN, RANK):
        raise AblitError(f"edit file is [{hidden}, {rank}], expected [{HIDDEN}, {RANK}]")
    body = torch.frombuffer(bytearray(blob), dtype=torch.float32, offset=HEADER_BYTES)
    q = body[: HIDDEN * RANK].reshape(HIDDEN, RANK).clone()
    s = body[HIDDEN * RANK :].reshape(LAYERS, RANK).clone()
    if not (torch.isfinite(q).all() and torch.isfinite(s).all()) or bool((s < 0).any()):
        raise AblitError("edit file has a non-finite value or a negative scale")
    q64 = q.double()
    err = float((q64.t() @ q64 - torch.eye(RANK, dtype=torch.float64, device="cpu")).abs().max())
    if err > ORTHO_TOL:
        raise AblitError(f"Q is not orthonormal (error {err:.3g})")
    return q, s


def encode(q: torch.Tensor, s: torch.Tensor) -> bytes:
    """The file's bytes (the loader's counterpart; test fixtures)."""
    return (
        MAGIC
        + struct.pack("<II", HIDDEN, RANK)
        + q.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        + s.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
    )


def fingerprint(q: torch.Tensor, s: torch.Tensor) -> bytes:
    """blake2b-128 of Q's then the scales' little-endian bytes (TensorFold's fingerprint)."""
    h = hashlib.blake2b(digest_size=FINGERPRINT_BYTES)
    h.update(q.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    h.update(s.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    return h.digest()


def project(y: torch.Tensor, q: torch.Tensor, k: float) -> torch.Tensor:
    """y - k Q (Q^T y) over the rows of y [..., hidden], in fp32, returned in y's dtype as a new tensor."""
    if y.shape[-1] != HIDDEN:
        raise AblitError(f"ablit expects a last dim of {HIDDEN}, got {tuple(y.shape)}")
    y2 = y.reshape(-1, HIDDEN)
    out = torch.empty_like(y2)
    qt = q.t()
    for i in range(0, y2.shape[0], ROW_CHUNK):
        yc = y2[i : i + ROW_CHUNK].to(torch.float32)
        out[i : i + ROW_CHUNK] = torch.addmm(yc, yc @ q, qt, alpha=-k).to(y2.dtype)
    return out.reshape(y.shape)


class Edit:
    """The loaded edit: Q (fp32, copied once per device) and the python-float scales (constants at graph capture)."""

    def __init__(self, q: torch.Tensor, scales: torch.Tensor, mult: float = 1.0):
        scales = (scales.to(torch.float32) * mult).to(torch.float32)
        if not bool(torch.isfinite(scales).all()):
            raise AblitError(f"{SCALE_ENV}={mult:g} overflows a scale")
        self.fingerprint = fingerprint(q, scales)
        self.q_host = q.contiguous()
        self.scales = [[float(x) for x in row] for row in scales]
        self._q: dict[str, torch.Tensor] = {}

    def scale(self, layer: int, col: int) -> float:
        return self.scales[layer][col] if 0 <= layer < LAYERS else 0.0

    def q_on(self, device) -> torch.Tensor:
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = str(device)
        q = self._q.get(key)
        if q is None:
            q = self._q[key] = self.q_host.to(device)
        return q

    def apply(self, layer: int, col: int, y: torch.Tensor) -> torch.Tensor:
        k = self.scale(layer, col)
        return project(y, self.q_on(y.device), k) if k > 0 else y


def load(env=None) -> Edit | None:
    """The edit named by VLLM_DS_ABLIT (None when off); any problem raises AblitError naming the variable and path."""
    path = path_from_env(env)
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            blob = f.read(FILE_BYTES + 1)  # one more than the size, so a longer file is seen
        q, s = decode(blob)
        return Edit(q, s, mult=mult_from_env(env))
    except (AblitError, OSError) as exc:
        raise AblitError(f"{ENV}: {exc} ({path})") from exc


_lock = threading.Lock()
_edit: Edit | None = None
_loaded = False


def _get() -> Edit | None:
    global _edit, _loaded
    if not _loaded:
        with _lock:
            if not _loaded:
                _edit = load()
                _loaded = True
                if _edit is not None:
                    on = [i for i in range(LAYERS) if _edit.scale(i, COL_ATTN) > 0]
                    sh = [i for i in range(LAYERS) if _edit.scale(i, COL_SHEXP) > 0]
                    logger.warning(
                        "%s: runtime abliteration ON, fingerprint %s, attn layers %d, shared-expert layers %d",
                        ENV, _edit.fingerprint.hex(), len(on), len(sh),
                    )
    return _edit


def layer_of(prefix: str) -> int | None:
    m = _LAYER_RE.search(prefix)
    return int(m.group(1)) if m else None


def on_layer_init(prefix: str, hidden_size: int, num_hidden_layers: int, ffn=None, device=None) -> int | None:
    """Called by each decoder layer's constructor. Returns the layer index to edit, or None (off, or a draft layer).

    Loads the file and puts Q on the device here, in eager model construction, so no host copy happens at graph capture.
    """
    if path_from_env() is None:
        return None
    idx = layer_of(prefix)
    if idx is None or idx >= num_hidden_layers:
        return None  # DSpark / MTP draft layers are never edited
    if hidden_size != HIDDEN or num_hidden_layers != LAYERS:
        raise AblitError(
            f"{ENV} is for hidden {HIDDEN} and {LAYERS} main layers; this model has {hidden_size} and {num_hidden_layers}"
        )
    if getattr(ffn, "use_native_mega_moe", False):
        raise AblitError(f"{ENV} does not support the MegaMoE backend (its shared expert is fused into the kernel)")
    edit = _get()
    assert edit is not None
    if device is None:
        device = torch.get_default_device()
    edit.q_on(device)
    return idx


def shared_layer_of(prefix: str) -> int | None:
    """The shared-expert MLP's layer index from its module prefix (pure; the edit state is read at call time)."""
    return layer_of(prefix)


def attn(layer: int | None, y: torch.Tensor) -> torch.Tensor:
    """attn.wo_b's output of main layer ``layer`` (a TP partial or reduced; the edit is linear in y)."""
    if layer is None or not _loaded or _edit is None:
        return y
    return _edit.apply(layer, COL_ATTN, y)


def shexp(layer: int | None, y: torch.Tensor) -> torch.Tensor:
    """The shared expert's down_proj output (the TP partial; the routed sum and the all-reduce come after)."""
    if layer is None or not _loaded or _edit is None:
        return y
    return _edit.apply(layer, COL_SHEXP, y)


def _reset_for_tests() -> None:
    global _edit, _loaded
    _edit, _loaded = None, False
'''


class PatchError(RuntimeError):
    """An anchor is missing or ambiguous, or a file is half patched; nothing is written."""


@dataclass(frozen=True)
class Hunk:
    name: str
    anchor: str
    replacement: str


def _edits_v41() -> list[Hunk]:
    return [
        Hunk(
            "v41 import",
            "import torch.nn as nn\n",
            f"import torch.nn as nn\nimport vllm.ds_ablit as _ds_ablit  {MARK}\n",
        ),
        Hunk(
            "v41 layer init",
            "        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)\n",
            f"        self._ablit_layer = _ds_ablit.on_layer_init(  {MARK}\n"
            "            prefix, self.hidden_size, config.num_hidden_layers, self.ffn\n"
            "        )\n"
            "        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)\n",
        ),
        Hunk(
            "v41 attn output",
            "        x = self.attn(positions, x, None)\n",
            "        x = self.attn(positions, x, None)\n"
            f"        if self._ablit_layer is not None:  {MARK}\n"
            f"            x = _ds_ablit.attn(self._ablit_layer, x)  {MARK}\n",
        ),
    ]


def _edits_v4() -> list[Hunk]:
    return [
        Hunk(
            "v4 import",
            "import torch.nn as nn\n",
            f"import torch.nn as nn\nimport vllm.ds_ablit as _ds_ablit  {MARK}\n",
        ),
        Hunk(
            "v4 shared-expert init",
            "        super().__init__()\n\n        # If is_sequence_parallel, the input and output tensors are sharded\n",
            "        super().__init__()\n"
            f"        self._ablit_layer = _ds_ablit.shared_layer_of(prefix)  {MARK}\n\n"
            "        # If is_sequence_parallel, the input and output tensors are sharded\n",
        ),
        Hunk(
            "v4 shared-expert output",
            "        x, _ = self.down_proj(x)\n        return x\n",
            "        x, _ = self.down_proj(x)\n"
            f"        x = _ds_ablit.shexp(self._ablit_layer, x)  {MARK}\n"
            "        return x\n",
        ),
    ]


TARGETS: dict[str, list[Hunk]] = {V41_MODEL: _edits_v41(), V4_MODEL: _edits_v4()}


def patch_text(text: str, edits: list[Hunk], where: str) -> tuple[str, list[str]]:
    """Apply each edit once. Already applied (replacement present) is skipped; a marker without its full replacement,
    a missing anchor or an anchor found more than once raises PatchError."""
    done: list[str] = []
    for e in edits:
        if e.replacement in text:
            if text.count(e.replacement) != 1:
                raise PatchError(f"{where}: '{e.name}' is applied more than once")
            continue
        if text.count(e.anchor) != 1:
            raise PatchError(
                f"{where}: anchor of '{e.name}' found {text.count(e.anchor)} times (expected 1); "
                f"this vLLM differs from v0.32.0:\n{e.anchor}"
            )
        if MARK in e.anchor:
            raise PatchError(f"{where}: anchor of '{e.name}' contains the marker")
        text = text.replace(e.anchor, e.replacement, 1)
        done.append(e.name)
    expected = sum(e.replacement.count(MARK) for e in edits)
    if text.count(MARK) != expected:
        raise PatchError(
            f"{where}: {text.count(MARK)} {MARK} lines, expected {expected}: half patched or hand edited"
        )
    return text, done


def unpatch_text(text: str, edits: list[Hunk]) -> str:
    for e in reversed(edits):
        if e.replacement in text:
            text = text.replace(e.replacement, e.anchor, 1)
    return text


def find_vllm_dir(explicit: str | None = None) -> Path:
    cand = explicit or os.environ.get("VLLM_DIR")
    if cand:
        p = Path(cand)
    else:
        spec = importlib.util.find_spec(
            "vllm"
        )  # finds the package without importing it
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed; pass --vllm-dir")
        p = Path(next(iter(spec.submodule_search_locations)))
    if not (p / V41_MODEL).is_file() or not (p / V4_MODEL).is_file():
        raise PatchError(
            f"{p} has no {V41_MODEL} / {V4_MODEL}: not a vLLM with DeepSeek-V4.1"
        )
    return p


def vllm_version(vllm_dir: Path) -> str:
    for name in ("_version.py", "version.py"):
        f = vllm_dir / name
        if f.is_file():
            m = re.search(
                r"""^(?:__version__|version)\s*(?::[^=]+)?=\s*['"]([^'"]+)['"]""",
                f.read_text(),
                re.M,
            )
            if m:
                return m.group(1)
    return "unknown"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".ablit-tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _runtime_module() -> types.ModuleType:
    mod = types.ModuleType("vllm_ds_ablit_runtime")
    exec(compile(RUNTIME_SRC, "<ds_ablit runtime>", "exec"), mod.__dict__)
    return mod


def validate_edit_file(path: str) -> None:
    """Fail at patch time, not at model load, on a bad edit file."""
    rt = _runtime_module()
    try:
        rt.load({**os.environ, rt.ENV: path})
    except rt.AblitError as exc:
        raise PatchError(str(exc)) from exc


def apply(vllm_dir: Path, check_only: bool = False) -> dict[str, list[str]]:
    """Patch the two model files and write the runtime. Everything is validated (anchors, syntax) before any write."""
    plan: dict[Path, str] = {}
    report: dict[str, list[str]] = {}
    for rel, edits in TARGETS.items():
        path = vllm_dir / rel
        new, done = patch_text(path.read_text(), edits, rel)
        compile(new, str(path), "exec")
        report[rel] = done
        if new != path.read_text():
            plan[path] = new
    compile(RUNTIME_SRC, RUNTIME_REL, "exec")
    rt_path = vllm_dir / RUNTIME_REL
    if not rt_path.is_file() or rt_path.read_text() != RUNTIME_SRC:
        plan[rt_path] = RUNTIME_SRC
        report[RUNTIME_REL] = ["written"]
    else:
        report[RUNTIME_REL] = []
    if check_only:
        return report
    for path, text in plan.items():
        _write_atomic(path, text)
    return report


def revert(vllm_dir: Path) -> None:
    for rel, edits in TARGETS.items():
        path = vllm_dir / rel
        path.write_text(unpatch_text(path.read_text(), edits))
    (vllm_dir / RUNTIME_REL).unlink(missing_ok=True)


def status(vllm_dir: Path) -> dict[str, str]:
    out = {}
    for rel, edits in TARGETS.items():
        text = (vllm_dir / rel).read_text()
        out[rel] = (
            "patched"
            if all(e.replacement in text for e in edits)
            else (
                "unpatched"
                if not any(e.replacement in text for e in edits)
                else "PARTIAL"
            )
        )
    rt = vllm_dir / RUNTIME_REL
    out[RUNTIME_REL] = (
        "present" if rt.is_file() and rt.read_text() == RUNTIME_SRC else "missing/stale"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["apply", "status", "revert"])
    ap.add_argument(
        "--vllm-dir",
        help="the vllm package directory (default: where `import vllm` resolves, unimported)",
    )
    ap.add_argument(
        "--if-enabled",
        action="store_true",
        help=f"apply only when {ENV} is set (and validate its file)",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="apply: verify anchors and syntax, write nothing",
    )
    args = ap.parse_args(argv)
    try:
        if args.command == "apply" and args.if_enabled:
            path = os.environ.get(ENV)
            if path in (None, "", "0"):
                print(f"[vllm-ds-ablit] {ENV} unset: not patching")
                return 0
        vdir = find_vllm_dir(args.vllm_dir)
        print(f"[vllm-ds-ablit] vllm {vllm_version(vdir)} at {vdir}")
        if args.command == "status":
            for k, v in status(vdir).items():
                print(f"  {k}: {v}")
            return 0
        if args.command == "revert":
            revert(vdir)
            print("[vllm-ds-ablit] reverted")
            return 0
        path = os.environ.get(ENV)
        if path and path != "0":
            validate_edit_file(path)
        report = apply(vdir, check_only=args.check)
        for name, done in report.items():
            print(f"  {name}: {', '.join(done) if done else 'already applied'}")
        print("[vllm-ds-ablit] OK" + (" (check only)" if args.check else ""))
        return 0
    except PatchError as exc:
        print(f"[vllm-ds-ablit] FATAL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
