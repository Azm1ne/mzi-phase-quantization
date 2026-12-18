"""E2 report (MASTER_PLAN §6 E2): H1, H2d and H3b–c on σ = 0 test accuracy (%).

    .venv/bin/python -m analysis.e2_report results_kaggle [E5]  ->  prints the table, writes results/<exp>_summary.json

E5 (F-MNIST N = 16 / 64, FT + QAT only) gets the same per-cell analysis and H3, without H2d.

PTQ = the E1 FP32 net of the same seed quantized in the run's mesh; T = FP32 − 1 pp (§5.8). b* on seed-mean
curves, 95 % bootstrap CI over seeds. Censored b* ("> 8", "<= 2") is clamped to 8 / 2 in differences, so Δb*
(PTQ − QAT) is a conservative lower bound. Paired tests per §5.9: mean, t-CI, exact Wilcoxon, Holm within
each family (H1 per dataset × mesh; H2d over all its tests); H2d equivalence by TOST ±1 pp.
"""
import json
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from sim.stats import b_star, bootstrap_ci, holm, paired, tost
from sweep import BITS, DATASETS, MESHES, SEEDS, runs

NB = len(BITS)


def _num(v):
    return float(v.split()[-1]) if isinstance(v, str) else v


CELLS = {"E2": [(ds, 32) for ds in DATASETS], "E5": [("fmnist", 16), ("fmnist", 64)], "E8": [("cifar10", 64)]}


def _rows(e1, e2, ds, mesh, exp="E2", n=32):
    """Per seed: [FP32, PTQ b = 2..8, QAT b = 2..8, FT, (E2 only) NAT@σ_q(b) quantized at b = 3..8]."""
    out = []
    for s in SEEDS:
        fp = e1[f"{'E8f' if exp == 'E8' else 'E1'}-{ds}-n{n}-s{s}"][0][mesh]  # E8: FP32/PTQ from the joint CNN runs
        run = lambda tag: e2[f"{exp}-{ds}-n{n}-{mesh}-s{s}-{tag}"][0][mesh]
        natq = [run(f"natq-b{b}")[str(b)] for b in range(3, 9)] if exp == "E2" else []
        out.append([fp["fp"], *(fp[str(b)] for b in BITS), *(run(f"qat-b{b}")[str(b)] for b in BITS),
                    run("ft")["fp"], *natq])
    return np.asarray(out)


def _bstars(x):
    m = np.asarray(x).mean(0)
    return b_star(dict(zip(BITS, m[1:1 + NB])), m[0]), b_star(dict(zip(BITS, m[1 + NB:1 + 2 * NB])), m[0])


def _saving(x):
    p, q = _bstars(x)
    return _num(p) - _num(q)


def report(e1, e2, exp="E2"):
    want = [r["run_id"] for r in runs(exp)]
    out = {"missing": sorted(set(want) - set(e2)), "cells": {}, "h3": {}}
    rows = {}
    for ds, n in CELLS[exp]:
        for mesh in MESHES:
            try:
                x = rows[ds, n, mesh] = _rows(e1, e2, ds, mesh, exp, n)
            except KeyError:  # an incomplete cell is reported as missing, not analysed
                continue
            p, q = _bstars(x)
            c = {"fp32": float(x[:, 0].mean()), "b_star_ptq": p, "b_star_qat": q,
                 "b_star_ptq_ci": bootstrap_ci(lambda r: _bstars(r)[0], x),
                 "b_star_qat_ci": bootstrap_ci(lambda r: _bstars(r)[1], x),
                 "delta_b_star": _saving(x), "delta_b_star_ci": bootstrap_ci(_saving, x),
                 "ft_minus_fp32": paired(x[:, 1 + 2 * NB], x[:, 0])}
            per_b = {str(b): paired(x[:, 1 + NB + i], x[:, 1 + i]) for i, b in enumerate(BITS)}
            for v, ph in zip(per_b.values(), holm([v["p_wilcoxon"] for v in per_b.values()])):
                v["p_holm"] = float(ph)
            c["qat_minus_ptq"] = per_b
            if exp == "E2":
                c["h2d"] = {str(b): dict(paired(x[:, 2 + 2 * NB + i], x[:, 1 + NB + BITS.index(b)]),
                                         p_tost=tost(x[:, 2 + 2 * NB + i], x[:, 1 + NB + BITS.index(b)]))
                            for i, b in enumerate(range(3, 9))}  # NAT@σ_q(b) − QAT-b
            out["cells"][f"{ds} N={n} {mesh}"] = c
    h2d = [v for c in out["cells"].values() for v in c.get("h2d", {}).values()]
    for v, ph in zip(h2d, holm([v["p_wilcoxon"] for v in h2d]) if h2d else []):
        v["p_holm"] = float(ph)
    for ds, n in CELLS[exp]:
        if (ds, n, "clements") in rows and (ds, n, "reck") in rows:
            both = np.hstack([rows[ds, n, "clements"], rows[ds, n, "reck"]])  # seeds paired across meshes
            w = rows[ds, n, "clements"].shape[1]
            d_ptq = lambda r: _num(_bstars(r[:, w:])[0]) - _num(_bstars(r[:, :w])[0])
            d_sav = lambda r: _saving(r[:, w:]) - _saving(r[:, :w])
            out["h3"][f"{ds} N={n}"] = {"ptq_reck_minus_clements": d_ptq(both), "ptq_ci": bootstrap_ci(d_ptq, both),
                             "saving_reck_minus_clements": d_sav(both), "saving_ci": bootstrap_ci(d_sav, both)}
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    exp = sys.argv[2] if len(sys.argv) > 2 else "E2"
    s = report(load(root, "E8f" if exp == "E8" else "E1"), load(root, exp), exp)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{exp}_summary.json").write_text(json.dumps(s, indent=1, default=float))
    f = lambda v: v if isinstance(v, str) else f"{v:.2f}"
    print(f"missing: {len(s['missing'])}", s["missing"][:5])
    for k, c in s["cells"].items():
        print(f"{k:22s} FP32 {c['fp32']:.2f}  FT−FP32 {c['ft_minus_fp32']['mean']:+.2f}  "
              f"b*_PTQ {f(c['b_star_ptq'])} [{f(c['b_star_ptq_ci'][0])}, {f(c['b_star_ptq_ci'][1])}]  "
              f"b*_QAT {f(c['b_star_qat'])} [{f(c['b_star_qat_ci'][0])}, {f(c['b_star_qat_ci'][1])}]  "
              f"Δb* ≥ {c['delta_b_star']:.2f} [{f(c['delta_b_star_ci'][0])}, {f(c['delta_b_star_ci'][1])}]")
        print("   QAT−PTQ pp (Holm p):", {b: f"{v['mean']:+.1f} ({v['p_holm']:.3f})" for b, v in c["qat_minus_ptq"].items()})
        if "h2d" in c:
            print("   H2d NAT@σq−QAT pp (TOST p):", {b: f"{v['mean']:+.2f} ({v['p_tost']:.3f})" for b, v in c["h2d"].items()})
    for ds, h in s["h3"].items():
        print(f"H3 {ds}: b*_PTQ Reck−Clements {h['ptq_reck_minus_clements']:+.2f} {h['ptq_ci']}; "
              f"saving Reck−Clements {h['saving_reck_minus_clements']:+.2f} {h['saving_ci']}")
