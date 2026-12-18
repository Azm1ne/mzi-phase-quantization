"""E1 report (MASTER_PLAN §6): FP32 W-space nets, MNIST/F-MNIST × N ∈ {16, 32, 64} × 10 seeds.

    .venv/bin/python -m analysis.e1_report results_kaggle  ->  prints the table, writes results/E1_summary.json

Checks: every E1 run present (copies of one run, e.g. P1b's E1 trainings, must agree); G1 per run
(|Clements − Reck| FP test acc < 0.05 pp); E2 gate (MNIST N = 16 FP32 ≥ 92.9 %, Banerjee − 1 pp);
PTQ b* at σ = 0 per dataset × N × mesh on seed means (T = FP − 1 pp), 95 % bootstrap CI over seeds.
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from sim.stats import b_star, bootstrap_ci
from sweep import BITS, MESHES, runs

G1_PP, E2_GATE = 0.05, 92.9


def load(root, exp="E1"):
    """run_id -> list of σ = 0 test acc tables {mesh: {"fp"|"2".."8": acc %}}, one per copy found."""
    res = {}
    for f in sorted(Path(root).rglob(f"{exp}-*.json")):
        d = json.loads(f.read_text())
        acc = {m: {b: 100 * statistics.mean(by_s["0.0"]) for b, by_s in t.items()} for m, t in d["metrics"]["test"].items()}
        res.setdefault(d["cfg"]["run_id"], []).append(acc)
    return res


def _bstar(rows):
    """rows: seeds × [fp, b = 2..8] in %; b* of the seed-mean curve."""
    m = np.asarray(rows).mean(0)
    return b_star(dict(zip(BITS, m[1:])), m[0])


def report(res):
    want = {r["run_id"]: r for r in runs("E1")}
    out = {"missing": sorted(set(want) - set(res)), "unexpected": sorted(set(res) - set(want)),
           "copy_max_diff_pp": max((abs(c[m][b] - cs[0][m][b]) for cs in res.values() for c in cs[1:]
                                    for m in c for b in c[m]), default=0.0)}
    g1 = {k: abs(cs[0]["clements"]["fp"] - cs[0]["reck"]["fp"]) for k, cs in res.items() if k in want}
    out["g1_max_pp"], out["g1_pass"] = max(g1.values()), max(g1.values()) < G1_PP
    cells = {}
    for k, cs in res.items():
        if k in want:
            r = want[k]
            cells.setdefault(f"{r['dataset']} N={r['n']}", []).append(cs[0])
    out["cells"] = {}
    for cell, accs in sorted(cells.items()):
        fp = [a["clements"]["fp"] for a in accs]
        c = {"seeds": len(accs), "fp_mean": statistics.mean(fp), "fp_sd": statistics.stdev(fp) if len(fp) > 1 else 0.0}
        for mesh in MESHES:
            rows = [[a[mesh]["fp"]] + [a[mesh][str(b)] for b in BITS] for a in accs]
            c[f"ptq_{mesh}"] = dict(zip(["fp", *map(str, BITS)], np.asarray(rows).mean(0).tolist()))
            c[f"b_star_{mesh}"], c[f"b_star_ci_{mesh}"] = _bstar(rows), bootstrap_ci(_bstar, rows)
        out["cells"][cell] = c
    gate = out["cells"].get("mnist N=16")
    out["e2_gate"] = {"fp_mean": gate and gate["fp_mean"], "pass": bool(gate) and gate["fp_mean"] >= E2_GATE}
    return out


if __name__ == "__main__":
    s = report(load(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"))
    Path("results").mkdir(exist_ok=True)
    Path("results/E1_summary.json").write_text(json.dumps(s, indent=1))
    print("missing:", s["missing"], "unexpected:", s["unexpected"], f"copy max diff {s['copy_max_diff_pp']:.3f} pp")
    print(f"G1 max |Clements − Reck| FP acc {s['g1_max_pp']:.3f} pp  pass {s['g1_pass']}")
    print(f"E2 gate MNIST N=16 FP32 {s['e2_gate']['fp_mean']:.2f} % (≥ {E2_GATE})  pass {s['e2_gate']['pass']}")
    fmt = lambda v: v if isinstance(v, str) else f"{v:.2f}"
    for cell, c in s["cells"].items():
        print(f"{cell:12s} seeds {c['seeds']}  FP {c['fp_mean']:.2f} ± {c['fp_sd']:.2f} %  "
              + "  ".join(f"b*_{m} {fmt(c[f'b_star_{m}'])} [{fmt(c[f'b_star_ci_{m}'][0])}, {fmt(c[f'b_star_ci_{m}'][1])}]"
                          for m in MESHES))
        print("   PTQ clements σ=0:", {b: round(v, 2) for b, v in c["ptq_clements"].items()})
