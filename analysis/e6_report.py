"""E6 report (MASTER_PLAN §4 H6): per-MZI mixed-precision PTQ, Clements N = 32, MNIST and F-MNIST, budgets 4 and 5 bits.

    .venv/bin/python -m analysis.e6_report results_kaggle  ->  prints, writes results/E6_summary.json

σ = 0 test accuracy (%) per allocator (uniform, random, sens, alpha). Paired over seeds (t-CI, exact Wilcoxon, Holm within
each dataset × budget over the comparisons): sens − uniform, sens − random, alpha − uniform, alpha − random, and
sens − uniform at 6 bits (E1 PTQ, the H6 target "matches uniform 6 bits"). Spearman ρ(sensitivity, α) per seed (H6: ≥ 0.5).
"""
import json
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from sim.stats import holm, paired
from sweep import DATASETS, SEEDS

ALLOCS = ("uniform", "random", "sens", "alpha")
PAIRS = [("sens", "uniform"), ("sens", "random"), ("alpha", "uniform"), ("alpha", "random"), ("sens", "uniform6")]


def report(e1, e6, rho):
    out = {"missing": [], "cells": {}}
    for ds in DATASETS:
        for B in (4, 5):
            k = lambda a, s: f"E6-{ds}-n32-clements-s{s}-{a}-B{B}"
            miss = [k(a, s) for a in ALLOCS for s in SEEDS if k(a, s) not in e6]
            if miss:
                out["missing"] += miss
                continue
            x = {a: np.array([e6[k(a, s)][0]["clements"][str(B)] for s in SEEDS]) for a in ALLOCS}
            x["uniform6"] = np.array([e1[f"E1-{ds}-n32-s{s}"][0]["clements"]["6"] for s in SEEDS])
            c = {"acc": {a: float(v.mean()) for a, v in x.items()},
                 "diff": {f"{a} - {b}": paired(x[a], x[b]) for a, b in PAIRS}}
            for v, ph in zip(c["diff"].values(), holm([v["p_wilcoxon"] for v in c["diff"].values()])):
                v["p_holm"] = float(ph)
            r = [rho[k("sens", s)] for s in SEEDS if k("sens", s) in rho]
            c["spearman_sens_alpha"] = {"median": float(np.median(r)), "min": float(min(r)), "max": float(max(r))} if r else None
            out["cells"][f"{ds} B{B}"] = c
    return out


def rhos(root):
    out = {}
    for f in Path(root).rglob("E6-*-sens-*.json"):
        d = json.loads(f.read_text())
        out[d["cfg"]["run_id"]] = d["metrics"]["alloc"].get("spearman_sens_alpha")
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    s = report(load(root, "E1"), load(root, "E6"), rhos(root))
    Path("results").mkdir(exist_ok=True)
    Path("results/E6_summary.json").write_text(json.dumps(s, indent=1))
    print(f"missing {len(s['missing'])}")
    for n, c in s["cells"].items():
        print(n, {a: round(v, 2) for a, v in c["acc"].items()}, "ρ(sens, α)", c["spearman_sens_alpha"])
        for p, v in c["diff"].items():
            print(f"   {p:18s} {v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  Holm p {v['p_holm']:.3g}")
