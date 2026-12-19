#!/usr/bin/env python3
"""Bake W <- W - s Q Q^T W into an F16 GGUF, in place on a copy of the base.

Usage: bake_gguf.py --gguf BASE.gguf --q q.npy --scales scales.json --out OUT.gguf

ggml 2-D weights have ne=[in, out]; gguf-py exposes data as numpy [out, in]
row-major, the same layout as a HF [out, in] weight. Q (dim=hidden) therefore
acts on axis 0 of blk.N.attn_output.weight and blk.N.ffn_down.weight.
Only the bytes of edited tensors change; everything else is copied as is.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader

SITE = re.compile(r"^blk\.(\d+)\.(attn_output|ffn_down)\.weight$")


def project_out(w: np.ndarray, q: np.ndarray, s: float) -> np.ndarray:
    """float64 math, one rounding back to the tensor dtype."""
    w64 = w.astype(np.float64)
    return (w64 - s * (q @ (q.T @ w64))).astype(w.dtype)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--scales", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.gguf == args.out:
        print("--out must differ from --gguf", file=sys.stderr)
        return 2

    q = np.load(args.q).astype(np.float64)
    with open(args.scales) as fh:
        per_layer = json.load(fh)["per_layer"]
    hidden = q.shape[0]

    reader = GGUFReader(args.gguf, "r")
    plan = []
    for t in reader.tensors:
        m = SITE.match(t.name)
        if not m:
            continue
        s = float(per_layer.get(str(int(m.group(1))), 0.0))
        if s == 0.0:
            continue
        if t.tensor_type != GGMLQuantizationType.F16:
            raise SystemExit(f"{t.name}: {t.tensor_type.name}, need F16 base")
        arr = np.asarray(t.data)
        if arr.ndim != 2 or arr.shape[0] != hidden:
            raise SystemExit(
                f"{t.name}: numpy shape {arr.shape}, axis 0 must be {hidden}"
            )
        plan.append((t.name, int(t.data_offset), arr.shape, s))
    if not plan:
        raise SystemExit("no tensor selected")
    del reader

    shutil.copyfile(args.gguf, args.out)
    with open(args.out, "r+b") as fh:
        for name, off, shape, s in plan:
            n = shape[0] * shape[1]
            fh.seek(off)
            w = np.frombuffer(fh.read(n * 2), dtype="<f2").reshape(shape)
            fh.seek(off)
            fh.write(np.ascontiguousarray(project_out(w, q, s)).tobytes())
    print(f"edited {len(plan)} tensors -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
