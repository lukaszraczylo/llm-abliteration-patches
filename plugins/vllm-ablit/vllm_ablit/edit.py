"""Edit files (TFQ27A01, TFQ4AB02, TFQ27AK1): parser and the rank-k projection."""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass

import numpy as np  # type: ignore[import-not-found]
import torch  # type: ignore[import-not-found]

MAGIC = b"TFQ27A01"
# Same header; body is a (layers, RANK, hidden) basis, then the (layers, 2) scales.
MAGIC_PER_LAYER = b"TFQ4AB02"
# Header plus a uint32 rank; body is a (rank, hidden) shared basis, then the
# (layers, 2) scales.
MAGIC_RANK = b"TFQ27AK1"
HEADER_BYTES = 16
RANK_HEADER_BYTES = 20
MAX_RANK = 64
SITES_PER_LAYER = 2
RANK = 2
ORTHO_TOL = 1e-4
SITE_MIXER = 0
SITE_MLP = 1


class AblitError(ValueError):
    pass


@dataclass(frozen=True)
class AblitEdit:
    hidden: int
    layers: int
    bases: np.ndarray  # (layers, rank, hidden) float32, orthonormal rows per layer
    scales: np.ndarray  # (layers, 2) float32, multiplier already applied

    def basis(self, layer: int) -> np.ndarray:
        """The (rank, hidden) orthonormal basis that layer ``layer`` projects out."""
        return self.bases[layer]

    def scale(self, layer: int, site: int) -> float:
        return float(self.scales[layer, site])

    def active_sites(self) -> int:
        return int(np.count_nonzero(self.scales))


def _check_basis(basis: np.ndarray, where: str) -> None:
    b64 = basis.astype(np.float64)
    for i in range(b64.shape[0]):
        n = float(np.linalg.norm(b64[i]))
        if abs(n - 1.0) > ORTHO_TOL:
            raise AblitError(
                f"ablit {where} vector {i} norm {n} not 1 within {ORTHO_TOL}"
            )
    gram = b64 @ b64.T
    dot = float(np.abs(gram - np.diag(np.diag(gram))).max())
    if dot > ORTHO_TOL:
        raise AblitError(f"ablit {where} not orthogonal: dot {dot}")


def parse_edit_bytes(raw: bytes, multiplier: float = 1.0) -> AblitEdit:
    """Parse and validate an edit file.

    Args:
        raw: The file contents, TFQ27A01, TFQ4AB02 or TFQ27AK1.
        multiplier: Factor applied to every site scale.

    Returns:
        The edit, with one basis per layer for either format.

    Raises:
        AblitError: The file is malformed, a basis is not orthonormal, or a scale is
            outside [0, 1].
    """
    if len(raw) < HEADER_BYTES:
        raise AblitError(f"ablit file too short: {len(raw)} bytes")
    magic = raw[:8]
    if magic not in (MAGIC, MAGIC_PER_LAYER, MAGIC_RANK):
        raise AblitError(
            f"ablit bad magic {magic!r}, "
            f"want {MAGIC!r}, {MAGIC_PER_LAYER!r} or {MAGIC_RANK!r}"
        )
    per_layer = magic == MAGIC_PER_LAYER
    hidden, layers = struct.unpack_from("<II", raw, 8)
    if hidden == 0 or layers == 0:
        raise AblitError(f"ablit bad shape hidden={hidden} layers={layers}")
    rank, header = RANK, HEADER_BYTES
    if magic == MAGIC_RANK:
        if len(raw) < RANK_HEADER_BYTES:
            raise AblitError(f"ablit file too short: {len(raw)} bytes")
        (rank,) = struct.unpack_from("<I", raw, HEADER_BYTES)
        header = RANK_HEADER_BYTES
        if not 1 <= rank <= min(MAX_RANK, hidden):
            raise AblitError(f"ablit bad rank {rank}, want 1..{min(MAX_RANK, hidden)}")
    n_basis = hidden * rank * (layers if per_layer else 1)
    want = header + 4 * (n_basis + layers * SITES_PER_LAYER)
    if len(raw) != want:
        raise AblitError(
            f"ablit size {len(raw)} != expected {want} "
            f"for hidden={hidden} layers={layers}"
        )
    body = np.frombuffer(raw, dtype="<f4", offset=header)
    q = body[:n_basis]
    if per_layer:
        bases = np.array(q.reshape(layers, rank, hidden), dtype=np.float32)
    else:
        if magic == MAGIC_RANK:
            shared = np.array(q.reshape(rank, hidden), dtype=np.float32)
        else:
            shared = np.ascontiguousarray(q.reshape(hidden, rank).T, dtype=np.float32)
        bases = np.ascontiguousarray(np.broadcast_to(shared, (layers, rank, hidden)))
    scales = np.array(body[n_basis:].reshape(layers, SITES_PER_LAYER), dtype=np.float32)
    if not np.all(np.isfinite(bases)):
        raise AblitError("ablit basis has non-finite values")
    if not np.all(np.isfinite(scales)) or scales.min() < 0.0 or scales.max() > 1.0:
        raise AblitError("ablit scales must be finite and within [0,1]")
    if per_layer:
        # A layer with both scales 0 is never wrapped, so its basis may be zero.
        for layer in np.flatnonzero(scales.any(axis=1)):
            _check_basis(bases[layer], f"layer {int(layer)} basis")
    else:
        _check_basis(bases[0], "basis")
    if not math.isfinite(multiplier) or multiplier < 0.0:
        raise AblitError(f"ablit multiplier must be finite and >= 0, got {multiplier}")
    scales = (scales.astype(np.float64) * multiplier).astype(np.float32)
    return AblitEdit(hidden, layers, bases, scales)


def load_edit(path: str, multiplier: float = 1.0) -> AblitEdit:
    with open(path, "rb") as f:
        return parse_edit_bytes(f.read(), multiplier)


def ablate(
    y: torch.Tensor, q: torch.Tensor, qt: torch.Tensor, s: float
) -> torch.Tensor:
    """y -= s * Q^T Q y over the last dim, in y's dtype with fp32 GEMM accumulation.

    q: (rank, hidden) orthonormal rows and qt its contiguous transpose, both in y's
    dtype. Two GEMMs: an fp32 path costs about 114 us per call at 4 tokens on an
    A100, because cuBLAS picks a slow kernel for (4, hidden) x (hidden, rank).
    """
    flat = y.reshape(-1, y.shape[-1])
    return torch.addmm(flat, torch.mm(flat, qt), q, alpha=-s).reshape(y.shape)


class AblitSite(torch.nn.Module):
    """Holds the basis and scale; wraps a submodule's forward."""

    def __init__(self, basis: np.ndarray, scale: float, device=None, dtype=None):
        super().__init__()
        q = torch.from_numpy(basis.copy()).to(device=device, dtype=dtype)
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("qt", q.T.contiguous(), persistent=False)
        self.scale = float(scale)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y.dtype != self.q.dtype:
            return ablate(y, self.q.to(y.dtype), self.qt.to(y.dtype), self.scale)
        return ablate(y, self.q, self.qt, self.scale)


def env_file() -> str | None:
    v = os.environ.get("VLLM_ABLIT_FILE", "").strip()
    return None if v in ("", "0") else v


def _env_float(name: str, default: str) -> float:
    raw = os.environ.get(name, default).strip() or default
    try:
        v = float(raw)
    except ValueError as e:
        raise AblitError(f"{name} not a number: {raw!r}") from e
    if not (v >= 0.0 and v < float("inf")):
        raise AblitError(f"{name} must be finite and >= 0, got {raw!r}")
    return v


def env_scale() -> float:
    return _env_float("VLLM_ABLIT_SCALE", "1.0")


def env_mtp_scale() -> float:
    """Scale of the edit on the MTP draft layer (no entry in the file); 0 is off."""
    return _env_float("VLLM_ABLIT_MTP_SCALE", "0")
