"""H7 (MASTER_PLAN §4): b* grows by ≈ ½ bit per doubling of N. F-MNIST, N ∈ {16, 32, 64}, from E1/E2/E5 (no new runs).

    .venv/bin/python -m analysis.h7_report results_kaggle  ->  prints, writes results/H7_summary.json

Slope of b* against log2 N by least squares on the three seed-mean b*, 95 % bootstrap CI over seeds (rows resampled
independently per N). Falsifier: slope CI outside [0.25, 1.0] or including 0. b* censored at 8 (PTQ) is clamped to 8, so a
PTQ slope is a bound; QAT b* is uncensored. Mesh × regime each get a slope.
"""
import json
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from analysis.e2_report import _bstars, _num, _rows
from sweep import MESHES

NS = (16, 32, 64)


def slope(bs):
    return float(np.polyfit(np.log2(NS), [_num(b) for b in bs], 1)[0])


def report(e1, e2, e5, n_boot=10000, seed=0):
    rng, out = np.random.default_rng(seed), {}
    for mesh in MESHES:
        x = {n: _rows(e1, e5 if n != 32 else e2, "fmnist", mesh, "E5" if n != 32 else "E2", n) for n in NS}
        for j, reg in enumerate(("ptq", "qat")):
            bs = [_bstars(x[n])[j] for n in NS]
            sl = []
            for _ in range(n_boot):
                sl.append(slope([_bstars(x[n][rng.integers(0, len(x[n]), len(x[n]))])[j] for n in NS]))
            lo, hi = np.percentile(sl, [2.5, 97.5])
            out[f"{mesh} {reg}"] = {"b_star": {str(n): b for n, b in zip(NS, bs)}, "slope": slope(bs),
                                    "ci": [float(lo), float(hi)], "bound": any(isinstance(b, str) for b in bs),
                                    "supported": bool(0.25 <= lo and hi <= 1.0)}
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    s = report(load(root, "E1"), load(root, "E2"), load(root, "E5"))
    Path("results").mkdir(exist_ok=True)
    Path("results/H7_summary.json").write_text(json.dumps(s, indent=1))
    for k, v in s.items():
        print(f"{k:14s} b* {v['b_star']}  slope {v['slope']:+.2f} bit/doubling [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
              f"{'  (bound)' if v['bound'] else ''}  H7 {'supported' if v['supported'] else 'NOT supported'}")
