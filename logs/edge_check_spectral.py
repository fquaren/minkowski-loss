"""Patch-edge check: how often does a model put its patch maximum within B px of the patch edge?

FFT-based losses see the patch as periodic, so a model can satisfy them with spikes at the
boundary (the unwindowed-spectral failure). Under a spatially uniform argmax the expected share
is 1 - ((128-2B)/128)^2 (6.1% for B=2); the target sets the real baseline.
"""
import sys
import numpy as np

B, U = 2, 50.1
d = np.load(sys.argv[1])
tgt, preds, labels = d["target"], d["preds"], list(d["labels"])
n, H, W = tgt.shape


def at_edge(fields):
    flat = fields.reshape(len(fields), -1).argmax(1)
    r, c = np.unravel_index(flat, (H, W))
    return (r < B) | (r >= H - B) | (c < B) | (c >= W - B)


def border_over_interior(fields):
    # patch-median of (max in the B-px border) / (max in the interior)
    inner = fields[:, B:H - B, B:W - B].max(axis=(1, 2))
    mask = np.ones((H, W), bool)
    mask[B:H - B, B:W - B] = False
    border = fields[:, mask].max(axis=1)
    ok = inner > 1.0
    return np.median(border[ok] / inner[ok])


tmax = tgt.max(axis=(1, 2))
print(f"n = {n} patches, border B = {B} px, uniform expectation {100 * (1 - ((H - 2 * B) / H) ** 2):.1f}%")
print(f"{'model':16s} {'edge% all':>9s} {'edge% pred>=u':>14s} {'n pred>=u':>9s} "
      f"{'edge% false alarm':>17s} {'n FA':>5s} {'border/inner med':>16s}")
rows = [("target", tgt)] + [(lab, preds[i]) for i, lab in enumerate(labels)]
for lab, f in rows:
    e = at_edge(f)
    pmax = f.max(axis=(1, 2))
    hi = pmax >= U
    fa = hi & (tmax < U)
    s_hi = f"{100 * e[hi].mean():.1f}" if hi.any() else "-"
    s_fa = f"{100 * e[fa].mean():.1f}" if fa.any() else "-"
    print(f"{lab:16s} {100 * e.mean():9.1f} {s_hi:>14s} {hi.sum():9d} {s_fa:>17s} {fa.sum():5d} "
          f"{border_over_interior(f):16.2f}")
