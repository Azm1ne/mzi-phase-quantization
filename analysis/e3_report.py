"""E3 report (MASTER_PLAN §4 H5, §6 E3): DAC grids, F-MNIST N = 32, σ = 0 test accuracy (%).

    .venv/bin/python -m analysis.e3_report results_kaggle  ->  prints the table, writes results/E3_summary.json

PTQ (E3p, both meshes): the E1 net of each seed under every grid setting, against EPS (E1 itself) and evsanti
against evs. b* on seed-mean curves (T = FP32 − 1 pp), 95 % bootstrap CI over seeds; Δb* with censored b* clamped
to 2 / 8, so a Δb* flagged censored is a bound. Per b: paired difference (t-CI, exact Wilcoxon), Holm within each
comparison: at 10 seeds the smallest exact p is 2/1024, so one family over all ~100 tests could reject nothing.
QAT (E3, Clements, b = 3–6): b* of EVS aligned and anti-aligned (censored outside 3–6), anti − aligned (H5c
falsifier: < 0.25 bit); with E2 present, QAT-EVS − QAT-EPS per b and the share of the PTQ EVS gap that QAT
recovers, 1 − gap_QAT / gap_PTQ on seed means (H5a: ≥ 50 % predicted).
"""
import json
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from analysis.e2_report import _num
from sim.stats import b_star, bootstrap_ci, holm, paired
from sweep import BITS, MESHES, SEEDS, runs

GRIDS = ("litth", "evsphi", "evs", "evsanti", "kmeans", "compand", "roq")
PAIRS = [(g, "eps") for g in GRIDS] + [("evsanti", "evs")]
QB = (3, 4, 5, 6)


def _b(x, start, bits):
    """b* of the seed-mean curve in columns start.. (one per bit); FP32 in column 0."""
    m = np.asarray(x).mean(0)
    return b_star(dict(zip(bits, m[start:start + len(bits)])), m[0])


def _holm(per_b):
    for v, ph in zip(per_b.values(), holm([v["p_wilcoxon"] for v in per_b.values()])):
        v["p_holm"] = float(ph)
    return per_b


def _compare(x, bits):
    """x: seeds × [FP32, base per bit, grid per bit]; grid − base."""
    n = len(bits)
    base, grid = (lambda r: _b(r, 1, bits)), (lambda r: _b(r, 1 + n, bits))
    d = lambda r: _num(grid(r)) - _num(base(r))
    return {"b_star_base": base(x), "b_star": grid(x), "b_star_ci": bootstrap_ci(grid, x),
            "delta_b_star": d(x), "delta_b_star_ci": bootstrap_ci(d, x),
            "censored": isinstance(base(x), str) or isinstance(grid(x), str),
            "acc": dict(zip(map(str, bits), x[:, 1 + n:].mean(0).tolist())),
            "minus_base": _holm({str(b): paired(x[:, 1 + n + i], x[:, 1 + i]) for i, b in enumerate(bits)})}


def report(e1, e3p, e3, e2=None):
    want = [r["run_id"] for r in runs("E3p") + runs("E3")]
    out = {"missing": sorted(set(want) - set(e3p) - set(e3)), "ptq": {}, "qat": None}
    ptq = lambda s, g, mesh: (e1[f"E1-fmnist-n32-s{s}"] if g == "eps" else e3p[f"E3p-fmnist-n32-s{s}-{g}"])[0][mesh]
    out["fp_max_diff_pp"] = max((abs(ptq(s, g, m)["fp"] - ptq(s, "eps", m)["fp"]) for g in GRIDS for s in SEEDS
                                 for m in MESHES if f"E3p-fmnist-n32-s{s}-{g}" in e3p), default=0.0)
    for mesh in MESHES:
        for g, base in PAIRS:
            try:
                x = np.asarray([[ptq(s, "eps", mesh)["fp"], *(ptq(s, base, mesh)[str(b)] for b in BITS),
                                 *(ptq(s, g, mesh)[str(b)] for b in BITS)] for s in SEEDS])
            except KeyError:  # an incomplete comparison is reported as missing, not analysed
                continue
            out["ptq"][f"{mesh} {g} - {base}"] = _compare(x, BITS)
    qat = lambda e, k, b: e[k][0]["clements"][str(b)]
    try:
        x = np.asarray([[e1[f"E1-fmnist-n32-s{s}"][0]["clements"]["fp"],
                         *(qat(e3, f"E3-fmnist-n32-clements-s{s}-{g}-b{b}", b) for g in ("evs", "evsanti") for b in QB)]
                        for s in SEEDS])
    except KeyError:
        return out
    q = out["qat"] = _compare(x, QB)  # evsanti − evs
    try:
        eps = np.asarray([[qat(e2 or {}, f"E2-fmnist-n32-clements-s{s}-qat-b{b}", b) for b in QB] for s in SEEDS])
    except KeyError:
        return out
    q["evs_minus_eps"] = _holm({str(b): paired(x[:, 1 + i], eps[:, i]) for i, b in enumerate(QB)})
    gap = out["ptq"].get("clements evs - eps", {}).get("minus_base", {})
    q["recovered"] = {b: (1 - v["mean"] / gap[b]["mean"] if b in gap and gap[b]["mean"] else None)
                      for b, v in q["evs_minus_eps"].items()}
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    s = report(load(root), load(root, "E3p"), load(root, "E3"), load(root, "E2"))
    Path("results").mkdir(exist_ok=True)
    Path("results/E3_summary.json").write_text(json.dumps(s, indent=1))
    fmt = lambda v: v if isinstance(v, str) else f"{v:.2f}"
    print(f"missing {len(s['missing'])}: {s['missing'][:4]}{' …' if len(s['missing']) > 4 else ''}"
          f"   E3p FP vs E1 FP max diff {s['fp_max_diff_pp']:.4f} pp")
    rows = list(s["ptq"].items()) + ([("QAT clements evsanti - evs", s["qat"])] if s["qat"] else [])
    for k, c in rows:
        print(f"{k:28s} b* {fmt(c['b_star'])} [{fmt(c['b_star_ci'][0])}, {fmt(c['b_star_ci'][1])}] (base "
              f"{fmt(c['b_star_base'])})  Δb* {c['delta_b_star']:+.2f} [{fmt(c['delta_b_star_ci'][0])}, "
              f"{fmt(c['delta_b_star_ci'][1])}]{'  censored' if c['censored'] else ''}")
        print("    Δacc pp by b:", "  ".join(f"{b}:{v['mean']:+.2f}{'*' if v['p_holm'] < 0.05 else ''}"
                                             for b, v in c["minus_base"].items()))
    if s["qat"] and "evs_minus_eps" in s["qat"]:
        print("QAT-EVS − QAT-EPS pp:", {b: round(v["mean"], 2) for b, v in s["qat"]["evs_minus_eps"].items()},
              " recovered:", {b: v if v is None else round(v, 2) for b, v in s["qat"]["recovered"].items()})
