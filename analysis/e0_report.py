"""E0 gate report (MASTER_PLAN §6 P1 gate; ruling in docs/BUILD_LEDGER.md).

    .venv/bin/python -m analysis.e0_report results_kaggle   ->  prints the table, writes results/E0_summary.json

Gate per mesh and b ∈ 4…8: slope of log E vs log N (N ≥ 8) within 0.5 ± 0.05, and E / first-order
prediction within ±10 % at every N. Also: noise E/(σ√N), Reck/Clements ratio (H3a, ±5 %), Pai KS,
H5c |measured − theory| for b ≥ 5. Per-α checks use only bins with ≥ MIN_BIN samples (a 20-sample bin
has KS ≈ 0.3 by chance); the KS 5 % critical value 1.36/√n is reported beside each maximum.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

MIN_BIN = 1000


def fit_power(ns, es):
    """Least-squares E = c·N^slope in log–log; returns (slope, c)."""
    slope, icpt = np.polyfit(np.log(ns), np.log(es), 1)
    return float(slope), float(math.exp(icpt))


def gate(slope, ratios):
    return abs(slope - 0.5) <= 0.05 and all(abs(r - 1) <= 0.10 for r in ratios)


def load(root):
    res = {}
    for f in sorted(Path(root).rglob("E0-s*.json")):
        for mesh, by_n in json.loads(f.read_text()).items():
            res.setdefault(mesh, {}).update({int(n): v for n, v in by_n.items()})
    return res


def report(res):
    out = {"gate": {}, "noise": {}, "h3a": {}, "pai_ks_max": {}, "h5c_max_abs_dev_b5plus": {}}
    for mesh, by_n in res.items():
        ns = sorted(n for n in by_n if n >= 8)
        for b in map(str, range(2, 9)):
            q = [by_n[n]["quant"][b] for n in ns]
            ratios = [v["E_mean"] / v["pred"] for v in q]
            slope, _ = fit_power(ns, [v["E_mean"] for v in q])
            out["gate"][f"{mesh} b={b}"] = {"slope": slope, "ratio_min": min(ratios), "ratio_max": max(ratios),
                                            "pass": gate(slope, ratios) if int(b) >= 4 else None}
        out["noise"][mesh] = {f"N={n} s={s}": v["E_mean"] / v["pred"] for n in ns
                              for s, v in by_n[n]["noise"].items() if float(s) <= 0.02}
        big = {n: {a for a, v in by_n[n]["pai"].items() if v["n"] >= MIN_BIN} for n in by_n}
        out["pai_ks_max"][mesh] = {n: max(by_n[n]["pai"][a]["ks"] for a in big[n]) for n in sorted(by_n) if big[n]}
        out.setdefault("pai_ks_crit", {})[mesh] = {n: 1.36 / math.sqrt(min(by_n[n]["pai"][a]["n"] for a in big[n]))
                                                   for n in sorted(by_n) if big[n]}
        dev = [abs(g[k] - by_n[n]["pai"][a]["theory"][k])
               for n in ns for b, per_a in by_n[n]["h5c"].items() if int(b) >= 5
               for a, g in per_a.items() if a in big[n] for k in ("evs", "evs_anti", "compand")]
        out["h5c_max_abs_dev_b5plus"][mesh] = max(dev) if dev else None
    if {"clements", "reck"} <= set(res):
        for n in sorted(set(res["clements"]) & set(res["reck"])):
            c, r = res["clements"][n], res["reck"][n]
            out["h3a"][n] = {"quant": {b: r["quant"][b]["E_mean"] / c["quant"][b]["E_mean"] for b in r["quant"]},
                             "noise": {s: r["noise"][s]["E_mean"] / c["noise"][s]["E_mean"] for s in r["noise"]}}
    return out


if __name__ == "__main__":
    s = report(load(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"))
    Path("results").mkdir(exist_ok=True)
    Path("results/E0_summary.json").write_text(json.dumps(s, indent=1))
    for k, v in s["gate"].items():
        print(f"{k:16s} slope {v['slope']:.3f}  E/pred {v['ratio_min']:.3f}–{v['ratio_max']:.3f}  gate {v['pass']}")
    print("noise E/(σ√N) min–max:", {m: (round(min(d.values()), 3), round(max(d.values()), 3)) for m, d in s["noise"].items()})
    print("H3a Reck/Clements quant:", {n: (round(min(v["quant"].values()), 3), round(max(v["quant"].values()), 3)) for n, v in s["h3a"].items()})
    print("H3a Reck/Clements noise:", {n: (round(min(v["noise"].values()), 3), round(max(v["noise"].values()), 3)) for n, v in s["h3a"].items()})
    print("Pai KS max per N (bins ≥ MIN_BIN):", s["pai_ks_max"], "critical:", s.get("pai_ks_crit"))
    print("H5c |measured − theory| max (b ≥ 5):", s["h5c_max_abs_dev_b5plus"])
