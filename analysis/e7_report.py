"""E7 report (MASTER_PLAN §4 H8): STE oscillation interventions, F-MNIST N = 32 Clements, b ∈ {2, 3, 4}, 10 seeds.

    .venv/bin/python -m analysis.e7_report results_kaggle  ->  prints, writes results/E7_summary.json

Each arm (freeze, damp, soft) against E2's plain QAT at the same b and seed: σ = 0 test accuracy difference (pp; t-CI,
exact Wilcoxon, Holm over the 3 b within an arm) and the final-epoch flip rate (seed mean), with QAT's for reference.
Gate context (descriptive, E2): QAT's flip rate decays 8–50× over training at b ≥ 6 but not at b ≤ 4 (last/first 0.45–1.22).
"""
import json
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from sim.stats import holm, paired
from sweep import SEEDS

ARMS, BS = ("freeze", "damp", "soft"), (2, 3, 4)


def flips(root, exp):
    return {json.loads(f.read_text())["cfg"]["run_id"]: json.loads(f.read_text())["metrics"]["flip_rate"]
            for f in Path(root).rglob(f"{exp}-*.json")}


def report(e2, e7, f2, f7):
    key = lambda exp, tag, s: f"{exp}-fmnist-n32-clements-s{s}-{tag}"
    out = {"missing": [], "arms": {}}
    for a in ARMS:
        per_b = {}
        for b in BS:
            ks = [(key("E7", f"{a}-b{b}", s), key("E2", f"qat-b{b}", s)) for s in SEEDS]
            if any(k not in e7 or q not in e2 for k, q in ks):
                out["missing"] += [k for k, _ in ks if k not in e7]
                continue
            x = np.array([e7[k][0]["clements"][str(b)] for k, _ in ks])
            y = np.array([e2[q][0]["clements"][str(b)] for _, q in ks])
            per_b[str(b)] = dict(paired(x, y), acc=float(x.mean()), acc_qat=float(y.mean()),
                                 flip_last=float(np.mean([f7[k][-1] for k, _ in ks])),
                                 flip_last_qat=float(np.mean([f2[q][-1] for _, q in ks])))
        for v, ph in zip(per_b.values(), holm([v["p_wilcoxon"] for v in per_b.values()])):
            v["p_holm"] = float(ph)
        out["arms"][a] = per_b
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    s = report(load(root, "E2"), load(root, "E7"), flips(root, "E2"), flips(root, "E7"))
    Path("results").mkdir(exist_ok=True)
    Path("results/E7_summary.json").write_text(json.dumps(s, indent=1))
    print(f"missing {len(s['missing'])}")
    for a, per_b in s["arms"].items():
        for b, v in per_b.items():
            print(f"{a:6s} b{b}: acc {v['acc']:.2f} vs QAT {v['acc_qat']:.2f}  Δ {v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
                  f" Holm p {v['p_holm']:.3g}  flips last {v['flip_last']:.2e} vs {v['flip_last_qat']:.2e}")
