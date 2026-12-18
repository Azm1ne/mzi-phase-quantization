"""E3x report (H5 size follow-up, owner option a): same-machine PTQ at b = 6..10 and anti-aligned QAT at b = 7.

    .venv/bin/python -m analysis.e3x_report results_kaggle  ->  prints the table, writes results/E3x_summary.json

PTQ: every grid setting against EPS/EPS run in the same kernels, so b* is no longer censored at 8 and cross-machine noise
cancels; evseps (aligned EVS θ, EPS φ) against EPS is H5c(ii)'s first half. Same statistics as e3_report.
QAT: b* of anti-aligned EVS from E3 (b = 3–6) + E3x (b = 7) against aligned b* (E3, b = 3–6): the H5c falsifier (< 0.25 bit).
"""
import json
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from analysis.e2_report import _num
from analysis.e3_report import GRIDS, _compare
from sim.stats import b_star, bootstrap_ci
from sweep import MESHES, PTQ_BITS_X, SEEDS, runs

PAIRS = [(g, "eps") for g in GRIDS + ("evseps", "haar")] + [("evsanti", "evs")]


def report(e1, e3x, e3):
    out = {"missing": sorted({r["run_id"] for r in runs("E3x")} - set(e3x)), "ptq": {}, "qat": None}
    ptq = lambda s, g, mesh: e3x[f"E3x-fmnist-n32-s{s}-{g}"][0][mesh]
    out["fp_max_diff_pp"] = max((abs(ptq(s, "eps", m)["fp"] - e1[f"E1-fmnist-n32-s{s}"][0][m]["fp"])
                                 for s in SEEDS for m in MESHES if f"E3x-fmnist-n32-s{s}-eps" in e3x), default=0.0)
    for mesh in MESHES:
        for g, base in PAIRS:
            try:
                x = np.asarray([[ptq(s, "eps", mesh)["fp"], *(ptq(s, base, mesh)[str(b)] for b in PTQ_BITS_X),
                                 *(ptq(s, g, mesh)[str(b)] for b in PTQ_BITS_X)] for s in SEEDS])
            except KeyError:  # an incomplete comparison is reported as missing, not analysed
                continue
            out["ptq"][f"{mesh} {g} - {base}"] = _compare(x, PTQ_BITS_X)
    q = lambda e, k, b: e[k][0]["clements"][str(b)]
    try:
        x = np.asarray([[e1[f"E1-fmnist-n32-s{s}"][0]["clements"]["fp"],
                         *(q(e3, f"E3-fmnist-n32-clements-s{s}-evs-b{b}", b) for b in range(3, 7)),
                         *(q(e3 if b < 7 else e3x, f"{'E3' if b < 7 else 'E3x'}-fmnist-n32-clements-s{s}-evsanti-b{b}", b)
                           for b in range(3, 8))] for s in SEEDS])
    except KeyError:
        return out
    al = lambda r: b_star(dict(zip(range(3, 7), r.mean(0)[1:5])), r.mean(0)[0])
    an = lambda r: b_star(dict(zip(range(3, 8), r.mean(0)[5:])), r.mean(0)[0])
    d = lambda r: _num(an(r)) - _num(al(r))
    out["qat"] = {"b_star_aligned": al(x), "b_star_anti": an(x), "b_star_anti_ci": bootstrap_ci(an, x),
                  "delta_b_star": d(x), "delta_b_star_ci": bootstrap_ci(d, x),
                  "censored": isinstance(al(x), str) or isinstance(an(x), str)}
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    s = report(load(root), load(root, "E3x"), load(root, "E3"))
    Path("results").mkdir(exist_ok=True)
    Path("results/E3x_summary.json").write_text(json.dumps(s, indent=1))
    fmt = lambda v: v if isinstance(v, str) else f"{v:.2f}"
    print(f"missing {len(s['missing'])}: {s['missing'][:4]}   E3x FP vs E1 FP max diff {s['fp_max_diff_pp']:.4f} pp")
    for k, c in s["ptq"].items():
        print(f"{k:28s} b* {fmt(c['b_star'])} [{fmt(c['b_star_ci'][0])}, {fmt(c['b_star_ci'][1])}] (base "
              f"{fmt(c['b_star_base'])})  Δb* {c['delta_b_star']:+.2f} [{fmt(c['delta_b_star_ci'][0])}, "
              f"{fmt(c['delta_b_star_ci'][1])}]{'  censored' if c['censored'] else ''}")
        print("    Δacc pp by b:", "  ".join(f"{b}:{v['mean']:+.2f}{'*' if v['p_holm'] < 0.05 else ''}"
                                             for b, v in c["minus_base"].items()))
    if s["qat"]:
        c = s["qat"]
        print(f"QAT clements: b* aligned {fmt(c['b_star_aligned'])}, anti {fmt(c['b_star_anti'])} "
              f"[{fmt(c['b_star_anti_ci'][0])}, {fmt(c['b_star_anti_ci'][1])}]  Δb* {c['delta_b_star']:+.2f} "
              f"[{fmt(c['delta_b_star_ci'][0])}, {fmt(c['delta_b_star_ci'][1])}]{'  censored' if c['censored'] else ''}")
