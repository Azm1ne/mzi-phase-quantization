"""E4 report (MASTER_PLAN §4 H4, §6 E4): crosstalk after precompensation, F-MNIST N = 32, σ_n = 0, test accuracy (%).

    .venv/bin/python -m analysis.e4_report results_kaggle  ->  prints the tables, writes results/E4_summary.json

Arms A1 PTQ, A2 PTQ + precompensation, A3 E2-QAT + precompensation (eval-only, stored in each A4 run), A4 XT-QAT,
A5 XT-rand QAT (r = 0.3), A6 QAT + NAT at matched variance (precompensated); each evaluated at Ω mismatch r ∈ {0, 0.1, 0.3}
(mean over 30 device draws, then over seeds). Clements cells b ∈ {3, 4, 6} × ε ∈ {0.01, 0.03, 0.05, 0.1}, Reck at ε = 0.03.
H4(ii): A5 − A6 at r = 0.3, paired over seeds, Holm over the Clements cells (prediction ≥ 1 pp at b ≤ 4; falsifier A5 ≤ A6
within CI everywhere). H4(iii): A2 at r = 0 against crosstalk-free PTQ of the same E1 net (prediction within 0.5 pp).
H4(i) needs E4x (DECISIONS #27a): the same A2/A3/A6 nets under i.i.d. heater noise of the residual's matched σ after perfect
precompensation; h4i = acc(i.i.d.) − acc(residual crosstalk) per r ∈ {0.1, 0.3} (prediction > 0, falsifier < 1 pp at every
ε ≤ 0.05), Holm over the Clements cells within each arm × r. Also given: the residual cost of each arm, acc(r = 0.3) − acc(r = 0),
and the logged precompensation residual (rms rad).
DECISIONS #29: E4 precompensated A3/A6 toward their latent p (kept, "as run"); each E4x run re-evaluates them toward
their trained program q(p) (metrics.xt). H4(i) for A3/A6 uses only that q(p) eval; h4ii_q is H4(ii) with the q(p) A6.
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from analysis.e1_report import load
from sim.stats import holm, paired
from sweep import EPS, R_EVAL, SEEDS, runs

ARMS = ("a1", "a2", "a3", "a4", "a5", "a6")
BS = (3, 4, 6)


def load_e4(root):
    """(mesh, b, eps, seed) -> {arm: {r: acc %}}, residual rms {arm: rad}."""
    acc, res = {}, {}
    for f in sorted(Path(root).rglob("E4-*.json")):
        d = json.loads(f.read_text())
        c, k = d["cfg"], None
        k = (c["mesh"], c["b"], c["eps"], c["seed"])
        for arm, v in d["metrics"]["test"].items():
            acc.setdefault(k, {})[arm] = {r: 100 * statistics.mean(v[r]) for r in map(str, R_EVAL)}
            if "residual" in v:
                res.setdefault(k, {})[arm] = v["residual"]["rms"]
    return acc, res


def load_e4x(root):
    """(mesh, b, eps, seed) -> {arm: {r: acc %}} under matched i.i.d. noise."""
    out = {}
    for f in sorted(Path(root).rglob("E4x-*.json")):
        d = json.loads(f.read_text())
        c = d["cfg"]
        out[(c["mesh"], c["b"], c["eps"], c["seed"])] = {a: {r: 100 * statistics.mean(v["acc"]) for r, v in t.items()}
                                                         for a, t in d["metrics"]["test"].items()}
    return out


def load_e4x_xt(root):
    """(mesh, b, eps, seed) -> {a3|a6: {r: acc %}}: E4's residual-crosstalk eval of the QAT-trained arms precompensated
    toward their trained program q(p) (DECISIONS #29), stored by each E4x run under metrics.xt."""
    out = {}
    for f in sorted(Path(root).rglob("E4x-*.json")):
        d = json.loads(f.read_text())
        if "xt" in d["metrics"]:
            c = d["cfg"]
            out[(c["mesh"], c["b"], c["eps"], c["seed"])] = {a: {r: 100 * statistics.mean(v[r]) for r in map(str, R_EVAL)}
                                                             for a, v in d["metrics"]["xt"].items()}
    return out


def report(acc, res, e1, e4x=None, xtq=None):
    cells = [("clements", b, e) for b in BS for e in EPS] + [("reck", b, 0.03) for b in BS]
    want = [r["run_id"] for r in runs("E4")]
    got = {(m, b, e, s) for m, b, e, s in acc}
    out = {"missing_cells": [f"{m} b{b} e{e}: seeds {sorted(set(SEEDS) - {s for *c, s in got if tuple(c) == (m, b, e)})}"
                             for m, b, e in cells if any((m, b, e, s) not in got for s in SEEDS)],
           "n_runs_expected": len(want), "cells": {}, "h4ii": {}, "h4ii_q": {}, "h4iii": {}, "h4i": {}}
    for m, b, e in cells:
        ks = [(m, b, e, s) for s in SEEDS if all(a in acc.get((m, b, e, s), {}) for a in ARMS)]
        if len(ks) < len(SEEDS):
            continue
        x = lambda a, r: np.array([acc[k][a][r] for k in ks])
        name = f"{m} b{b} e{e:g}"
        out["cells"][name] = {"acc": {a: {r: float(x(a, r).mean()) for r in map(str, R_EVAL)} for a in ARMS},
                              "residual_cost": {a: float((x(a, "0.3") - x(a, "0.0")).mean()) for a in ARMS},
                              "precomp_rms": {a: float(np.mean([res[k][a] for k in ks])) for a in ("a2", "a3", "a6")
                                              if all(a in res.get(k, {}) for k in ks)}}
        out["h4ii"][name] = paired(x("a5", "0.3"), x("a6", "0.3"))
        base = np.array([e1[f"E1-fmnist-n32-s{s}"][0][m][str(b)] for s in SEEDS])
        out["h4iii"][name] = paired(x("a2", "0.0"), base)
        has_q = bool(xtq) and all(k in xtq for k in ks)
        if has_q:  # DECISIONS #29: A3/A6 precompensated toward q(p)
            q = lambda a, r: np.array([xtq[k][a][r] for k in ks])
            out["cells"][name]["acc_q"] = {a: {r: float(q(a, r).mean()) for r in map(str, R_EVAL)} for a in ("a3", "a6")}
            out["h4ii_q"][name] = paired(x("a5", "0.3"), q("a6", "0.3"))
        if e4x and has_q and all(k in e4x for k in ks):  # i.i.d. and crosstalk on the same (q(p)-targeted) nets
            for a in ("a2", "a3", "a6"):
                for r in ("0.1", "0.3"):
                    base = x(a, r) if a == "a2" else q(a, r)
                    out["h4i"].setdefault(f"{a} r{r}", {})[name] = paired(np.array([e4x[k][a][r] for k in ks]), base)
    for key in ("h4ii", "h4ii_q", "h4iii"):
        pick = lambda n: n.startswith("clements")
        names = [n for n in out[key] if pick(n)]
        for n, ph in zip(names, holm([out[key][n]["p_wilcoxon"] for n in names])):
            out[key][n]["p_holm"] = float(ph)
    for fam in out["h4i"].values():
        names = [n for n in fam if n.startswith("clements")]
        for n, ph in zip(names, holm([fam[n]["p_wilcoxon"] for n in names])):
            fam[n]["p_holm"] = float(ph)
    return out


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    acc, res = load_e4(root)
    s = report(acc, res, load(root), load_e4x(root), load_e4x_xt(root))
    Path("results").mkdir(exist_ok=True)
    Path("results/E4_summary.json").write_text(json.dumps(s, indent=1))
    print(f"E4 files loaded for {len(acc)} (cell, seed) groups; incomplete cells: {s['missing_cells'] or 'none'}")
    for n, c in s["cells"].items():
        print(n, " ".join(f"{a}:" + "/".join(f"{c['acc'][a][r]:.1f}" for r in map(str, R_EVAL)) for a in ARMS),
              "| rms", {a: round(v, 4) for a, v in c["precomp_rms"].items()})
    star = lambda v: "*" if v.get("p_holm", 1) < 0.05 else ""
    print("H4(ii) A5 − A6 at r = 0.3 (pp):", {n: f"{v['mean']:+.2f}{star(v)}" for n, v in s["h4ii"].items()})
    if s["h4ii_q"]:
        print("A3/A6 with q(p) target (DECISIONS #29):", {n: "a3 " + "/".join(f"{c['acc_q']['a3'][r]:.1f}" for r in map(str, R_EVAL))
              + " a6 " + "/".join(f"{c['acc_q']['a6'][r]:.1f}" for r in map(str, R_EVAL)) for n, c in s["cells"].items() if "acc_q" in c})
        print("H4(ii) with q(p)-target A6, A5 − A6 at r = 0.3 (pp):", {n: f"{v['mean']:+.2f}{star(v)}" for n, v in s["h4ii_q"].items()})
    print("H4(iii) A2(r = 0) − crosstalk-free PTQ (pp):", {n: f"{v['mean']:+.2f}{star(v)}" for n, v in s["h4iii"].items()})
    for fam, v in s["h4i"].items():
        print(f"H4(i) {fam} i.i.d. − crosstalk (pp):", {n: f"{x['mean']:+.2f}{star(x)}" for n, x in v.items()})
