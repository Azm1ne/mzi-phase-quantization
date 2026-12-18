"""Review round 1 re-analysis (session 12, POST HOC): numbers the reviewers asked for, from data already on disk.

    PYTHONPATH=. .venv/bin/python -m analysis.r1_reanalysis results_kaggle

R4  equal-voltage (EVS) grid, F-MNIST N = 32 Clements: QAT b* (E3, b = 3..6), PTQ b* (E3x, b = 6..10), the EVS
    saving and QAT EVS − EPS, with the bootstrap of sim.stats (thresholds from the E1 FP32 net, as everywhere).
R7  the one censored PTQ cell (F-MNIST N = 32 Reck, "> 8"): PTQ b* from E3x's EPS re-evaluation at b = 6..10.
R8  b* under a second monotone interpolant (PCHIP through the seed-mean curve) next to the linear one, all ten cells.
R6  held-out σ_eff residuals of the H2b fit expressed in bits: log2(σ_eff at which the fit gives the observed accuracy
    / σ_eff of the point); only points whose accuracy lies strictly inside the fit's range (invertible).
"""
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

from analysis import h2_report as h2
from analysis.e1_report import load
from analysis.e2_report import CELLS, _num
from analysis.ft_matched import NB, rows
from sim.evaluate import SIGMAS
from sim.stats import b_star, bootstrap_ci
from sweep import BITS, MESHES, PTQ_BITS_X, SEEDS


def bstar_pchip(curve, fp32, thr=1.0):
    """As sim.stats.b_star, but the crossing inside [b − 1, b] is found on a PCHIP through all integer points."""
    lin = b_star(curve, fp32, thr)
    if isinstance(lin, str):
        return lin
    bs = sorted(curve)
    f, lo = PchipInterpolator(bs, [curve[b] for b in bs]), int(np.floor(lin))
    g = np.linspace(lo, lo + 1, 2001)
    ok = f(g) >= fp32 - thr
    return float(g[np.argmax(ok)]) if ok.any() else lin


def ci(fn, x):
    a, b = bootstrap_ci(fn, x)
    return f"[{_num(a):.2f}, {_num(b):.2f}]"


def ptq_uncensored(root, mesh):
    """F-MNIST N = 32 PTQ b* of the E1 net from E3x's EPS re-evaluation at b = 6..10: (b*, (lo, hi)). Used by
    analysis.figures for the one cell whose E1 b* is censored at 8 (Reck)."""
    e1, e3x = load(root), load(root, "E3x")
    x = np.asarray([[e1[f"E1-fmnist-n32-s{s}"][0][mesh]["fp"],
                     *(e3x[f"E3x-fmnist-n32-s{s}-eps"][0][mesh][str(b)] for b in PTQ_BITS_X)] for s in SEEDS])
    f = lambda r: b_star(dict(zip(PTQ_BITS_X, r.mean(0)[1:])), r.mean(0)[0])
    return f(x), bootstrap_ci(f, x)


def r4_r7(e1, e2, e3, e3x):
    fp = lambda s, m: e1[f"E1-fmnist-n32-s{s}"][0][m]["fp"]
    ptqx = lambda s, g, m: [e3x[f"E3x-fmnist-n32-s{s}-{g}"][0][m][str(b)] for b in PTQ_BITS_X]
    qat = lambda s, m: [e2[f"E2-fmnist-n32-{m}-s{s}-qat-b{b}"][0][m][str(b)] for b in BITS]
    k = len(PTQ_BITS_X)
    bx = lambda r, i: b_star(dict(zip(PTQ_BITS_X, r.mean(0)[1 + i * k:1 + (i + 1) * k])), r.mean(0)[0])
    bq = lambda r, j, bits: b_star(dict(zip(bits, r.mean(0)[j:j + len(bits)])), r.mean(0)[0])
    whole = lambda a, bits, t: next((bits[j] for j in range(len(bits)) if all(a[j:] >= t)), f"> {bits[-1]}")
    print("R7  F-MNIST N = 32, PTQ of the E1 net on EPS at b = 6..10 (E3x) vs QAT (E2)")
    for m in MESHES:
        x = np.asarray([[fp(s, m), *ptqx(s, "eps", m), *qat(s, m)] for s in SEEDS])
        p, q = (lambda r: bx(r, 0)), (lambda r: bq(r, 1 + k, BITS))
        sav = lambda r: _num(p(r)) - _num(q(r))
        mu = x.mean(0)
        print(f"  {m:8s} PTQ b* {_num(p(x)):.2f} {ci(p, x)}  QAT {_num(q(x)):.2f}  saving {sav(x):.2f} {ci(sav, x)}  "
              f"whole-bit PTQ {whole(mu[1:1 + k], PTQ_BITS_X, mu[0] - 1)}  "
              f"acc b=8/9/10 {mu[3]:.2f}/{mu[4]:.2f}/{mu[5]:.2f}  T {mu[0] - 1:.2f}")
    # H3 at F-MNIST N = 32 with the uncensored PTQ: Reck − Clements PTQ b*, and the pre-registered saving gap
    x = np.asarray([[fp(s, "clements"), *ptqx(s, "eps", "clements"), *ptqx(s, "eps", "reck"), *qat(s, "clements"),
                     *qat(s, "reck")] for s in SEEDS])
    gap = lambda r: _num(bx(r, 1)) - _num(bx(r, 0))
    sgap = lambda r: (_num(bx(r, 1)) - _num(bq(r, 1 + 2 * k + len(BITS), BITS))) - (_num(bx(r, 0)) - _num(bq(r, 1 + 2 * k, BITS)))
    print(f"  H3 PTQ Reck − Clements {gap(x):.2f} {ci(gap, x)}; saving Reck − Clements {sgap(x):.2f} {ci(sgap, x)}")
    print("R4  EVS (θ and φ equal-voltage, aligned), F-MNIST N = 32 Clements")
    ev = lambda s: [e3[f"E3-fmnist-n32-clements-s{s}-evs-b{b}"][0]["clements"][str(b)] for b in range(3, 7)]
    x = np.asarray([[fp(s, "clements"), *ptqx(s, "evs", "clements"), *ptqx(s, "eps", "clements"), *ev(s),
                     *qat(s, "clements")] for s in SEEDS])
    pe, pp = (lambda r: bx(r, 0)), (lambda r: bx(r, 1))
    qe, qp = (lambda r: bq(r, 1 + 2 * k, range(3, 7))), (lambda r: bq(r, 1 + 2 * k + 4, BITS))
    d = lambda f, g: (lambda r: _num(f(r)) - _num(g(r)))
    mu = x.mean(0)
    for name, f in (("PTQ EVS", pe), ("PTQ EPS", pp), ("QAT EVS", qe), ("QAT EPS", qp)):
        print(f"  {name} b* {_num(f(x)):.2f} {ci(f, x)}")
    for name, f in (("saving on EVS (PTQ EVS − QAT EVS)", d(pe, qe)), ("QAT EVS − QAT EPS", d(qe, qp)),
                    ("PTQ EVS − QAT EPS", d(pe, qp))):
        print(f"  {name} {f(x):.2f} {ci(f, x)}")
    print(f"  whole-bit PTQ EVS {whole(mu[1:1 + k], PTQ_BITS_X, mu[0] - 1)}, QAT EVS (b = 3..6) "
          f"{whole(mu[1 + 2 * k:5 + 2 * k], (3, 4, 5, 6), mu[0] - 1)}; QAT EVS acc b=6 {mu[4 + 2 * k]:.2f}, T {mu[0] - 1:.2f}")


def r8(root):
    print("R8  b* linear vs PCHIP (PTQ E1 / PTQ FT / QAT), epoch-matched saving linear vs PCHIP")
    for exp in ("E2", "E5", "E8"):
        e1, e2 = load(root, "E8f" if exp == "E8" else "E1"), load(root, exp)
        for ds, n in CELLS[exp]:
            for m in MESHES:
                mu = rows(e1, e2, exp, ds, n, m).mean(0)
                cur = lambda i: dict(zip(BITS, mu[1 + i * NB:1 + (i + 1) * NB]))
                lin = [_num(b_star(cur(i), mu[0])) for i in range(3)]
                pch = [_num(bstar_pchip(cur(i), mu[0])) for i in range(3)]
                # S26: PTQ (FT net) b* with T from the FT net's own FP accuracy instead of the original FP32 net's
                ftfp = np.mean([e2[f"{exp}-{ds}-n{n}-{m}-s{s}-ft"][0][m]["fp"] for s in SEEDS])
                own = _num(b_star(cur(1), ftfp))
                print(f"  {exp} {ds:7s} N={n} {m:8s} lin {lin[0]:.2f}/{lin[1]:.2f}/{lin[2]:.2f}  "
                      f"pchip {pch[0]:.2f}/{pch[1]:.2f}/{pch[2]:.2f}  saving {lin[1] - lin[2]:.2f} -> {pch[1] - pch[2]:.2f}  "
                      f"| FT FP {ftfp:.2f} vs FP32 {mu[0]:.2f}: PTQ(FT) b* own-T {own:.2f}, saving {own - lin[2]:.2f}")


def r6(root):
    print("R6  held-out H2b residuals in bits, |log2(σ_eff,fit / σ_eff)| (invertible points only)")
    g = h2.load_grid(root)
    for ds, n in h2.CORE:
        for m in MESHES:
            c = h2.phase_counts(n, m)
            acc = {s: g[f"E1-{ds}-n{n}-s{s}"][1][m] for s in SEEDS}
            se = lambda b, sn: h2.sigma_eff(b, sn, c)
            mean = lambda b, sn: float(np.mean([acc[s][str(b)][sn] for s in SEEDS]))
            xs = np.array([se(b, sn) for b in h2.FIT for sn in SIGMAS])
            ys = np.array([mean(b, sn) for b in h2.FIT for sn in SIGMAS])
            o = np.argsort(xs)
            xs, ys = xs[o], h2.isotonic_regression(ys[o], increasing=False).x
            inv = lambda y: float(np.interp(-y, -ys, xs))  # inverse of the non-increasing fit
            pts = [(abs(np.log2(inv(mean(b, sn)) / se(b, sn))), b, sn) for b in h2.HELD for sn in SIGMAS
                   if ys.min() < mean(b, sn) < ys.max()]
            e = [p[0] for p in pts]
            w = max(pts)
            b0 = [p[0] for p in pts if p[2] == 0.0]
            print(f"  {ds:7s} {m:8s} n={len(e)} median {np.median(e):.3f} max {w[0]:.3f} bit (b={w[1]}, σn={w[2]}); "
                  f"σn = 0: {', '.join(f'{v:.3f}' for v in b0)}")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle"
    r4_r7(load(root), load(root, "E2"), load(root, "E3"), load(root, "E3x"))
    r8(root)
    r6(root)
