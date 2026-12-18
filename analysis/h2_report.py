"""H2b / H2c report (MASTER_PLAN §4 H2): does PTQ accuracy at (b, σ_n) collapse onto one curve in σ_eff, and where does
it break? Eval data only: the E1 PTQ grid (b = 2..8 × σ_n ∈ SIGMAS, 30 draws) and the E1 checkpoints.

    .venv/bin/python -m analysis.h2_report results_kaggle  ->  prints, writes results/H2_summary.json

Build rulings (not fixed by MASTER_PLAN; a reviewer may question them):
- σ_eff is one scalar per (b, σ_n): the rms over every quantized phase of the net, each phase type with its own σ_q
  (θ-type: mesh θ and Σ, step π/(2^b − 1); φ-type: mesh φ and output screen, step 2π/2^b; σ_q = step/√12) and the
  same σ_n on both (sim.train.make_transform). For a fixed net this is a monotone map of the first-order matrix error.
- H2b fit: isotonic (non-increasing) regression of seed-mean accuracy on σ_eff over b ∈ {4, 6, 8} × all σ_n; held-out
  b ∈ {5, 7} predicted by linear interpolation of the fit (clamped outside its range). R² over the held-out seed-mean
  points. b term: per seed, the mean residual over the σ_n grid, per held-out b, exact Wilcoxon vs 0, Holm over the
  4 core cells × 2 b (8 tests; per-(b, σ_n) tests would be 72 and the exact n = 10 Wilcoxon could never pass Holm).
- H2c: residual at σ_n = 0 (rounding only) for b ∈ {2, 3}, from the same fit. Predictors per net and b: fraction of
  internal mesh θ that round to the level 0, and mean Pai α of those MZIs. Spearman over the 80 nets × b of the core
  cells after removing each (cell, b) group mean from residual and predictor (b alone would otherwise drive ρ).
Core cells: N = 32 × {MNIST, F-MNIST} × {Clements, Reck} (E2's grid). N = 16 / 64 are reported as exploratory.
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import isotonic_regression
from scipy.stats import spearmanr

from sim.evaluate import SIGMAS
from sim.mesh import alpha_index
from sim.model import part_of
from sim.quant import grid, quantize
from sim.stats import holm, paired
from sim.train import Net
from sweep import BITS, DATASETS, MESHES, SEEDS, _load, sigma_q

FIT, HELD, LOW = (4, 6, 8), (5, 7), (2, 3)
CORE = [(ds, 32) for ds in DATASETS]
EXPLORE = [(ds, n) for ds in DATASETS for n in (16, 64)]


def load_grid(root, exp="E1"):
    """run_id -> (path dir, {mesh: {b: {σ: mean acc %}}}), first copy found."""
    out = {}
    for f in sorted(Path(root).rglob(f"{exp}-*.json")):
        d = json.loads(f.read_text())
        rid = d["cfg"]["run_id"]
        if rid not in out:
            out[rid] = (f.parent, {m: {b: {float(s): 100 * statistics.mean(v) for s, v in t.items()} for b, t in tb.items()}
                                   for m, tb in d["metrics"]["test"].items()})
    return out


def phase_counts(n, mesh):
    """Number of θ-type and φ-type quantized phases in one net (both layers)."""
    c = {"theta": 0, "phi": 0}
    for k, v in Net(mesh, n).l1.named_parameters():
        if k != "s":  # the layer's scalar gain is not a phase and is not quantized (sim.train.grid_levels)
            c[part_of(k)] += 2 * v.numel()
    return c


def sigma_eff(b, sn, counts):
    q = sigma_q(b)
    tot = sum(counts.values())
    return math.sqrt(sum(counts[p] * (q[p] ** 2 + sn ** 2) for p in counts) / tot)


def fit(x, y):
    """Non-increasing isotonic fit of y on x; returns a predictor (linear interpolation, clamped)."""
    o = np.argsort(x)
    xs, ys = np.asarray(x)[o], isotonic_regression(np.asarray(y)[o], increasing=False).x
    return lambda q: np.interp(q, xs, ys)


def theta_stats(ckpt, mesh, n, b):
    """Fraction of internal θ rounded to level 0 and the mean Pai α of those MZIs (NaN if none)."""
    from sim.train import net_from_ckpt
    net, a, lv = net_from_ckpt(ckpt, mesh), alpha_index(mesh, n).double(), grid("eps", b, "theta")
    zero, al = [], []
    for layer in (net.l1, net.l2):
        for m in "uv":
            z = quantize(getattr(layer, f"{m}_theta").detach().double(), lv, True) == 0
            zero.append(z)
            al.append(a[z])
    z, al = torch.cat(zero), torch.cat(al)
    return float(z.double().mean()), float(al.mean()) if len(al) else float("nan")


def cell(g, ds, n, mesh, with_h2c):
    counts = phase_counts(n, mesh)
    acc = {s: g[f"E1-{ds}-n{n}-s{s}"][1][mesh] for s in SEEDS}
    se = {(b, sn): sigma_eff(b, sn, counts) for b in BITS for sn in SIGMAS}
    mean = lambda b, sn: float(np.mean([acc[s][str(b)][sn] for s in SEEDS]))
    f = fit([se[b, sn] for b in FIT for sn in SIGMAS], [mean(b, sn) for b in FIT for sn in SIGMAS])
    held = [(mean(b, sn), float(f(se[b, sn]))) for b in HELD for sn in SIGMAS]
    y, p = np.array(held).T
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    res = lambda s, b, sn: acc[s][str(b)][sn] - float(f(se[b, sn]))
    out = {"counts": counts, "r2_heldout": float(r2), "fit_range_sigma_eff": [min(se[b, sn] for b in FIT for sn in SIGMAS),
                                                                          max(se[b, sn] for b in FIT for sn in SIGMAS)],
           "b_term": {}, "max_abs_resid_heldout": float(np.abs(y - p).max())}
    for b in HELD:
        r = [statistics.mean(res(s, b, sn) for sn in SIGMAS) for s in SEEDS]
        out["b_term"][str(b)] = paired(r, [0.0] * len(r))
    out["resid_sigma0"] = {str(b): paired([res(s, b, 0.0) for s in SEEDS], [0.0] * len(SEEDS)) for b in (*LOW, *HELD)}
    if with_h2c:
        rows = []
        for s in SEEDS:
            ck = _load(g[f"E1-{ds}-n{n}-s{s}"][0], f"E1-{ds}-n{n}-s{s}")
            for b in LOW:
                fz, al = theta_stats(ck, mesh, n, b)
                rows.append({"seed": s, "b": b, "resid": res(s, b, 0.0), "frac_zero": fz, "alpha_zero": al})
        out["h2c_rows"] = rows
    return out


def h2c(cells):
    """Within-(cell, b) demeaned Spearman of σ_n = 0 residual vs each predictor, pooled over the core cells."""
    r, fz, al = [], [], []
    for c in cells.values():
        for b in LOW:
            rows = [x for x in c["h2c_rows"] if x["b"] == b]
            for key, acc in (("resid", r), ("frac_zero", fz), ("alpha_zero", al)):
                v = np.array([x[key] for x in rows], float)
                acc.extend(v - np.nanmean(v))
    r, fz, al = map(np.asarray, (r, fz, al))
    ok = ~np.isnan(al)
    return {"n": int(len(r)), "rho_frac_zero": float(spearmanr(r, fz)[0]),
            "rho_alpha_zero": float(spearmanr(r[ok], al[ok])[0]), "n_alpha": int(ok.sum())}


def report(g):
    out = {"core": {}, "exploratory": {}}
    for group, cells, h in (("core", CORE, True), ("exploratory", EXPLORE, False)):
        for ds, n in cells:
            for mesh in MESHES:
                out[group][f"{ds} N={n} {mesh}"] = cell(g, ds, n, mesh, h)
    tests = [(k, b) for k, c in out["core"].items() for b in HELD]
    for (k, b), ph in zip(tests, holm([out["core"][k]["b_term"][str(b)]["p_wilcoxon"] for k, b in tests])):
        out["core"][k]["b_term"][str(b)]["p_holm"] = float(ph)
    out["h2b_falsified"] = any(abs(out["core"][k]["b_term"][str(b)]["mean"]) > 1 and
                               out["core"][k]["b_term"][str(b)]["p_holm"] < 0.05 for k, b in tests)
    out["h2c"] = h2c(out["core"])
    return out


def show(out):
    print("H2b (fit b ∈ {4,6,8}, predict {5,7}); b term = per-seed mean residual over σ_n (pp)")
    for group in ("core", "exploratory"):
        for k, c in out[group].items():
            bt = "  ".join(f"b{b}: {v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
                           + (f" p_holm {v['p_holm']:.3f}" if "p_holm" in v else "") for b, v in c["b_term"].items())
            r0 = "  ".join(f"b{b} {v['mean']:+.1f}" for b, v in c["resid_sigma0"].items())
            print(f"{group[:4]} {k:24s} R² {c['r2_heldout']:.3f}  max|res| {c['max_abs_resid_heldout']:.1f}  {bt}\n"
                  f"     σ_n=0 residual: {r0}")
    print("H2b falsified:", out["h2b_falsified"])
    print("H2c:", out["h2c"])


if __name__ == "__main__":
    o = report(load_grid(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"))
    show(o)
    Path("results/H2_summary.json").write_text(json.dumps(o, indent=1, default=float))
