"""E0 (MASTER_PLAN §6): matrix-level checks on Haar-random unitaries, both meshes, no training.

    python e0.py --shard 0/1 --out results        ->  results/E0-s0of1.json

Per (mesh, N): PTQ matrix error E = ‖Û − U‖_F/√N at every b against the first-order prediction for
this convention, E² = (K·σ_θ² + (K+N)·σ_φ²)/N (each phase error δ adds |δ| to ‖ΔU‖_F; Hamerly
2106.03249 uses the same E but a [0, 2π] DAC range for every phase, hence a different prefactor);
E under i.i.d. phase noise against σ√N (H2a/H3a → gate G0); the Haar θ law per Pai index α
(KS distance); and H5c per-MZI rounding-MSE gains of EVS / anti-aligned EVS / Haar compander over EPS.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import unitary_group

from sim.evaluate import matrix_error, crn_generator
from sim.mesh import layout, decompose, build_unitary, alpha_index  # alpha_index re-exported: tests import it from here
from sim.noise import iid
from sim.quant import grid, quantize, pai_pdf

NS = (4, 8, 16, 32, 64, 128)
BITS = tuple(range(2, 9))
SIGMAS = (0.005, 0.01, 0.02, 0.05, 0.1)
COUNT = 200


def first_order_E(n, b):
    k = n * (n - 1) // 2
    st, sp = math.pi / (2 ** b - 1) / math.sqrt(12), 2 * math.pi / 2 ** b / math.sqrt(12)
    return math.sqrt((k * st ** 2 + (k + n) * sp ** 2) / n)


def ks_pai(theta, a):
    """Kolmogorov–Smirnov distance between θ samples and Pai's P_α (CDF 1 − cos^{2α}(θ/2))."""
    x = np.sort(np.asarray(theta, float))
    F = 1 - np.cos(x / 2) ** (2 * a)
    m = len(x)
    return float(max((np.arange(1, m + 1) / m - F).max(), (F - np.arange(m) / m).max()))


def theory_gains(a):
    """High-resolution gains over EPS-θ (bits), MASTER_PLAN §4 H5c."""
    t = torch.linspace(0, math.pi, 200001, dtype=torch.float64)
    p = pai_pdf(t, a)
    m = torch.trapezoid(t * p, t).item()
    c = torch.trapezoid(p.clamp(min=0) ** (1 / 3), t).item()
    return {"mean_theta": m, "evs": 0.5 * math.log2(math.pi / (4 * m)),
            "evs_anti": 0.5 * math.log2(math.pi / (4 * (math.pi - m))),
            "compand": 0.5 * math.log2(math.pi ** 2 / c ** 3)}


def _q(th, ph, sc, b):
    return (quantize(th, grid("eps", b, "theta"), False), quantize(ph, grid("eps", b, "phi"), True),
            quantize(sc, grid("eps", b, "phi"), True))


def _stats(es, fs=None):
    out = {"E_mean": float(np.mean(es)), "E_sd": float(np.std(es, ddof=1)) if len(es) > 1 else 0.0}
    if fs is not None:
        out["F_mean"] = float(np.mean(fs))
    return out


def analyse(kind, n, count=COUNT, bits=BITS, sigmas=SIGMAS):
    q = {b: ([], []) for b in bits}
    z = {s: [] for s in sigmas}
    thetas = []
    for k in range(count):
        U = torch.from_numpy(unitary_group.rvs(n, random_state=1000 * n + k))
        th, ph, sc = decompose(kind, U)
        thetas.append(th)
        for b in bits:
            E, F = matrix_error(build_unitary(kind, n, *_q(th, ph, sc, b)), U)
            q[b][0].append(E)
            q[b][1].append(F)
        for j, s in enumerate(sigmas):
            g = crn_generator(j, k)
            z[s].append(matrix_error(build_unitary(kind, n, iid(th, s, g), iid(ph, s, g), iid(sc, s, g)), U)[0])
    th, al = torch.cat(thetas), alpha_index(kind, n).repeat(count)
    pai, h5c = {}, {b: {} for b in bits}
    for a in range(1, n):
        x = th[al == a]
        pai[a] = {"n": len(x), "ks": ks_pai(x, a), "mean_theta": float(x.mean()), "theory": theory_gains(a)}
        for b in bits:
            mse = {g: (quantize(x, lv, False) - x).pow(2).mean().item() for g, lv in
                   (("eps", grid("eps", b, "theta")), ("evs", grid("evs", b, "theta")),
                    ("evs_anti", grid("evs_anti", b, "theta")), ("compand", grid("compand", b, "theta", alpha=a)))}
            h5c[b][a] = {g: 0.5 * math.log2(mse["eps"] / mse[g]) for g in ("evs", "evs_anti", "compand")}
    return {"quant": {b: dict(_stats(*q[b]), pred=first_order_E(n, b)) for b in bits},
            "noise": {s: dict(_stats(z[s]), pred=s * math.sqrt(n)) for s in sigmas},
            "pai": pai, "h5c": h5c}


def run_quant(kind, n, bits=BITS, count=COUNT):
    return analyse(kind, n, count, bits, sigmas=())["quant"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=COUNT)
    a = ap.parse_args(argv)
    i, k = map(int, a.shard.split("/"))
    jobs = [(kind, n) for n in NS for kind in ("clements", "reck")][i::k]
    res = {}
    for kind, n in jobs:
        res.setdefault(kind, {})[n] = analyse(kind, n, a.count)
        print(kind, n, "E(b=6)", res[kind][n]["quant"][6], flush=True)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"E0-s{i}of{k}.json").write_text(json.dumps(res, indent=1))  # after every job: a kill keeps the rest


if __name__ == "__main__":
    main()
