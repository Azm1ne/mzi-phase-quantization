"""POST HOC (session 8, not pre-registered): is the QAT bit saving just the extra 10 epochs?

    PYTHONPATH=. .venv/bin/python -m analysis.ft_matched results_kaggle

The FT control (sweep._core) fine-tunes the same E1/E8f FP32 net for QAT's 10 epochs at QAT's lr, with no quantizer,
and its runs store PTQ evaluations at b = 2..8. Per cell this prints, with the same b_star, T = FP32(E1) − 1 pp and
bootstrap as analysis.e2_report: (a) PTQ b*(E1 net) − PTQ b*(FT net), the bits that extra training alone saves;
(b) PTQ b*(FT net) − QAT b*, the epoch-matched saving. Censored "> 8" is clamped to 8 (lower bound), as in e2_report.
Stress-test extras (plan.md Step 3): the savings at T = FP32 − 0.5 / 2 pp, the whole-bit b (smallest integer b whose
seed-mean accuracy, and that of every larger b, reaches T; "> 8" if none), and whether QAT beats both PTQs at every b.
"""
import sys

import numpy as np

from analysis.e1_report import load
from analysis.e2_report import CELLS, _num
from sim.stats import b_star, bootstrap_ci
from sweep import BITS, MESHES, SEEDS

NB = len(BITS)


def rows(e1, e2, exp, ds, n, mesh):
    """Per seed: [FP32, PTQ(E1) b = 2..8, PTQ(FT) b = 2..8, QAT b = 2..8]."""
    f = "E8f" if exp == "E8" else "E1"
    out = []
    for s in SEEDS:
        fp = e1[f"{f}-{ds}-n{n}-s{s}"][0][mesh]
        run = lambda tag: e2[f"{exp}-{ds}-n{n}-{mesh}-s{s}-{tag}"][0][mesh]
        out.append([fp["fp"], *(fp[str(b)] for b in BITS), *(run("ft")[str(b)] for b in BITS),
                    *(run(f"qat-b{b}")[str(b)] for b in BITS)])
    return np.asarray(out)


def bstars(x, thr=1.0):
    """(PTQ E1, PTQ FT, QAT) b* on seed-mean curves, censored values clamped."""
    m = np.asarray(x).mean(0)
    return [_num(b_star(dict(zip(BITS, m[1 + k * NB:1 + (k + 1) * NB])), m[0], thr)) for k in range(3)]


def whole_bits(x, thr=1.0):
    """(PTQ E1, PTQ FT, QAT) smallest integer b with seed-mean acc >= T at b and every larger b; "> 8" if none."""
    m = np.asarray(x).mean(0)
    out = []
    for k in range(3):
        a = m[1 + k * NB:1 + (k + 1) * NB]
        ok = [all(a[j:] >= m[0] - thr) for j in range(NB)]
        out.append(next((BITS[j] for j in range(NB) if ok[j]), "> 8"))
    return out


def main(root):
    for exp in ("E2", "E5", "E8"):
        e1, e2 = load(root, "E8f" if exp == "E8" else "E1"), load(root, exp)
        for ds, n in CELLS[exp]:
            for mesh in MESHES:
                x = rows(e1, e2, exp, ds, n, mesh)
                p, f, q = bstars(x)
                ft = lambda r: bstars(r)[0] - bstars(r)[1]
                sav = lambda r: bstars(r)[1] - bstars(r)[2]
                (a, b), (c, d) = bootstrap_ci(ft, x), bootstrap_ci(sav, x)
                print(f"{exp} {ds:7s} N={n} {mesh:8s} PTQ {p:.2f} PTQ(FT) {f:.2f} QAT {q:.2f}  "
                      f"FT alone {p - f:+.2f} [{a:.2f}, {b:.2f}]  epoch-matched saving {f - q:.2f} [{c:.2f}, {d:.2f}]")
                m = x.mean(0)
                beats = all(m[1 + 2 * NB + j] > max(m[1 + j], m[1 + NB + j]) for j in range(NB))
                thr = "  ".join(f"T−{t:g}: {bstars(x, t)[0] - bstars(x, t)[2]:.2f} / {bstars(x, t)[1] - bstars(x, t)[2]:.2f}"
                                for t in (0.5, 2.0))
                print(f"    whole b (PTQ, PTQ FT, QAT) {whole_bits(x)}  QAT > both PTQs at every b: {beats}  "
                      f"saving pre-reg / matched at {thr}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle")
