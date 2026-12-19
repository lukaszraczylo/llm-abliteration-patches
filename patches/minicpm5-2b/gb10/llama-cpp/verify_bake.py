#!/usr/bin/env python3
"""Check a baked GGUF against its F16 base.

Usage: verify_bake.py --base BASE-F16.gguf --baked BAKED-F16.gguf --q q.npy --scales scales.json

Checks, for the two edited tensor families (blk.N.attn_output, blk.N.ffn_down):
1. Only the byte ranges of the edited tensors differ, and the header is identical.
2. Every other tensor is byte-identical.
3. Q^T W' = (1 - s) Q^T W on every edited tensor, relative to the F16 rounding.
"""

import argparse
import json
import sys

import numpy as np
from gguf import GGUFReader

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--base", required=True)
ap.add_argument("--baked", required=True)
ap.add_argument("--q", required=True)
ap.add_argument("--scales", required=True)
a = ap.parse_args()

q = np.load(a.q).astype(np.float64)
pl = json.load(open(a.scales))["per_layer"]
tb = {t.name: t for t in GGUFReader(a.base, "r").tensors}
rbaked = GGUFReader(a.baked, "r")
to = {t.name: t for t in rbaked.tensors}
assert list(tb) == list(to) and all(
    tb[n].data_offset == to[n].data_offset for n in tb
), "tensor tables differ"

edited = [
    n
    for n in tb
    if n.startswith("blk.")
    and (".attn_output.weight" in n or ".ffn_down.weight" in n)
    and pl.get(n.split(".")[1], 0) != 0
]
ranges = [
    (int(tb[n].data_offset), int(tb[n].data_offset) + int(tb[n].n_bytes))
    for n in edited
]
mb, mo = np.memmap(a.base, np.uint8, "r"), np.memmap(a.baked, np.uint8, "r")
assert mb.shape == mo.shape, "file sizes differ"
diff = np.flatnonzero(mb != mo)
inside = np.zeros(len(diff), bool)
for lo, hi in ranges:
    inside |= (diff >= lo) & (diff < hi)
head = min(r[0] for r in ranges)
print(
    f"edited tensors {len(edited)}, differing bytes {len(diff)}, outside the edited ranges {int((~inside).sum())}"
)
print(
    "header, metadata and tensor table identical:", bool((mb[:head] == mo[:head]).all())
)
rest = [n for n in tb if n not in set(edited)]
same = all(np.array_equal(np.asarray(tb[n].data), np.asarray(to[n].data)) for n in rest)
print(f"untouched tensors {len(rest)}, all byte-identical: {same}")

worst = 0.0
for n in edited:
    s = pl[n.split(".")[1]]
    wb = np.asarray(tb[n].data).astype(np.float64)
    wo = np.asarray(to[n].data).astype(np.float64)
    worst = max(
        worst, np.abs(q.T @ wo - (1 - s) * (q.T @ wb)).max() / np.abs(q.T @ wb).max()
    )
print(f"max |Q^T W' - (1-s) Q^T W| / max |Q^T W| over the edited tensors: {worst:.2e}")
ok = int((~inside).sum()) == 0 and same and worst < 5e-3
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
