"""One committed markdown report from the experiment summaries (layout after induction_head_under_precision/results/*_report.md).

    .venv/bin/python -m analysis.md_report  ->  results/ONN_report.md

Reads results/{E2,E5,E3,E3x,H2,E4,…}_summary.json (whichever exist; rerun the e*_report modules first). One section per hypothesis,
every table gives n seeds, mean difference with its 95 % CI, raw exact-Wilcoxon p and Holm p; the header fixes the sign
convention, the censoring rule and the status of each metric (pre-registered / post hoc).
"""
import json
from pathlib import Path

R = Path("results")
HEAD = """# ONN quantization report: F-MNIST / MNIST, 10 seeds per cell, σ = 0 test accuracy
Diffs are A minus B in accuracy points (pp) unless a column says bits. b* = smallest b whose seed-mean accuracy stays ≥ FP32 − 1 pp for
every larger b, linearly interpolated; a b* shown as "> b_max" or "<= b_min" is censored, and a Δb* involving one is a bound
(flagged `bound`). CIs: 95 %; b* by bootstrap over seeds, paired differences by t-interval. p: exact two-sided Wilcoxon signed-rank;
the smallest attainable p at 10 seeds is 0.002, so Holm p is taken within each table's comparison family (the floor is 0.0078 for 4 tests).
Status: **pre-registered** = metric fixed in MASTER_PLAN before the data; **post hoc** = chosen after seeing data (not used for a verdict).
"""


def f(v, d=2):
    return v if isinstance(v, str) else f"{v:.{d}f}"


def ci(c, d=2):
    return f"[{f(c[0], d)}, {f(c[1], d)}]"


def pr(v):
    return f"{v['mean']:+.2f} {ci(v['ci'])} | {v['p_wilcoxon']:.3g} | {v['p_holm']:.3g}" if "p_holm" in v else \
        f"{v['mean']:+.2f} {ci(v['ci'])} | {v['p_wilcoxon']:.3g} | (n/a)"


def load(n):
    p = R / f"{n}_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def e2_like(name, d, h2d=True):
    o = [f"## {name}: PTQ vs QAT (H1, H2, H3) — pre-registered b*", "",
         "| cell | FP32 | b* PTQ | b* QAT | Δb* PTQ−QAT (bits) | FT − FP32 (pp) [CI] | p |", "|---|---|---|---|---|---|---|"]
    for k, c in d["cells"].items():
        b = "bound " if "> " in str(c["b_star_ptq"]) else ""
        o.append(f"| {k} | {c['fp32']:.2f} | {f(c['b_star_ptq'])} {ci(c['b_star_ptq_ci'])} | {f(c['b_star_qat'])} "
                 f"{ci(c['b_star_qat_ci'])} | {b}{c['delta_b_star']:+.2f} {ci(c['delta_b_star_ci'])} | "
                 f"{c['ft_minus_fp32']['mean']:+.2f} {ci(c['ft_minus_fp32']['ci'])} | {c['ft_minus_fp32']['p_wilcoxon']:.2g} |")
    o += ["", f"### {name}: QAT − PTQ per bit width (A = QAT, B = PTQ)", "",
          "| cell | b | mean diff [CI] | p | Holm p |", "|---|---|---|---|---|"]
    o += [f"| {k} | {b} | {pr(v)} |" for k, c in d["cells"].items() for b, v in c["qat_minus_ptq"].items()]
    if h2d:
        o += ["", "### H2d: NAT at σ_q(b) − QAT (A = NAT, B = QAT)", "", "| cell | b | mean diff [CI] | p | Holm p | TOST p |",
              "|---|---|---|---|---|---|"]
        o += [f"| {k} | {b} | {pr(v)} | {v['p_tost']:.3g} |" for k, c in d["cells"].items() for b, v in c.get("h2d", {}).items()]
    o += ["", f"### {name}: H3 Reck − Clements (bits)", "", "| cell | Δb* PTQ [CI] | Δ saving [CI] |", "|---|---|---|"]
    o += [f"| {k} | {v['ptq_reck_minus_clements']:+.2f} {ci(v['ptq_ci'])} | {v['saving_reck_minus_clements']:+.2f} "
          f"{ci(v['saving_ci'])} |" for k, v in d["h3"].items()]
    return o


def e3_like(name, d):
    o = [f"## {name}: DAC grids (H5), PTQ — pre-registered b*", "",
         "| mesh, A − B | b* B | b* A [CI] | Δb* (bits) [CI] | |", "|---|---|---|---|---|"]
    o += [f"| {k} | {f(c['b_star_base'])} | {f(c['b_star'])} {ci(c['b_star_ci'])} | {c['delta_b_star']:+.2f} "
          f"{ci(c['delta_b_star_ci'])} | {'bound' if c['censored'] else ''} |" for k, c in d["ptq"].items()]
    o += ["", f"### {name}: accuracy A − B per bit width (pp)", "", "| mesh, A − B | b | mean diff [CI] | p | Holm p |",
          "|---|---|---|---|---|"]
    o += [f"| {k} | {b} | {pr(v)} |" for k, c in d["ptq"].items() for b, v in c["minus_base"].items()]
    q = d.get("qat")
    if q:
        o += ["", f"### {name}: QAT, anti-aligned − aligned EVS (H5c falsifier: < 0.25 bit)", ""]
        o += [f"- b* aligned {f(q.get('b_star_aligned', q.get('b_star_base')))}, anti {f(q.get('b_star_anti', q.get('b_star')))}; "
              f"Δb* {q['delta_b_star']:+.2f} {ci(q['delta_b_star_ci'])}{' (bound)' if q['censored'] else ''}"]
    return o


def e4(d):
    o = ["## E4: crosstalk after precompensation (H4)", "", "Accuracy (%) at Ω mismatch r = 0 / 0.1 / 0.3, seed means.", "",
         "| cell | A1 | A2 | A3 | A4 | A5 | A6 |", "|---|---|---|---|---|---|---|"]
    o += [f"| {k} | " + " | ".join("/".join(f"{c['acc'][a][r]:.1f}" for r in ("0.0", "0.1", "0.3"))
                                   for a in ("a1", "a2", "a3", "a4", "a5", "a6")) + " |" for k, c in d["cells"].items()]
    o += ["", "A3/A6 above are as run (precompensated toward their latent phases; DECISIONS #29 makes that invalid)."]
    q = {k: c["acc_q"] for k, c in d["cells"].items() if "acc_q" in c}
    if q:
        o += ["", "### A3 / A6 precompensated toward their trained program q(p) (DECISIONS #29, from E4x)", "",
              "| cell | A3 | A6 |", "|---|---|---|"]
        o += [f"| {k} | " + " | ".join("/".join(f"{c[a][r]:.1f}" for r in ("0.0", "0.1", "0.3")) for a in ("a3", "a6")) + " |"
              for k, c in q.items()]
    for key, t in (("h4ii", "H4(ii) as run: A5 − A6 at r = 0.3 — invalid A6 (DECISIONS #29)"),
                   ("h4ii_q", "H4(ii): A5 − A6 (q(p) target) at r = 0.3 (prediction ≥ 1 pp at b ≤ 4; Holm over Clements cells)"),
                   ("h4iii", "H4(iii): A2 at r = 0 − crosstalk-free PTQ (prediction within 0.5 pp)")):
        if not d.get(key):
            continue
        o += ["", f"### {t}", "", "| cell | mean diff [CI] | p | Holm p |", "|---|---|---|---|"]
        o += [f"| {k} | {pr(v)} |" for k, v in d[key].items()]
    for fam, v in d.get("h4i", {}).items():
        o += ["", f"### H4(i) {fam}: matched i.i.d. noise − residual crosstalk (prediction > 0; falsifier < 1 pp at every ε ≤ 0.05)", "",
              "| cell | mean diff [CI] | p | Holm p |", "|---|---|---|---|"]
        o += [f"| {k} | {pr(x)} |" for k, x in v.items()]
    return o


def e6(d):
    o = ["## E6: per-MZI mixed precision (H6), PTQ, Clements N = 32", "", "| cell | uniform | random | sens | alpha | uniform 6 b | ρ(sens, α) median [min, max] |",
         "|---|---|---|---|---|---|---|"]
    for k, c in d["cells"].items():
        r = c["spearman_sens_alpha"]
        o.append(f"| {k} | " + " | ".join(f"{c['acc'][a]:.2f}" for a in ("uniform", "random", "sens", "alpha", "uniform6"))
                 + (f" | {r['median']:.2f} [{r['min']:.2f}, {r['max']:.2f}] |" if r else " | – |"))
    o += ["", "| cell | A − B | mean diff [CI] | p | Holm p |", "|---|---|---|---|---|"]
    o += [f"| {k} | {p} | {pr(v)} |" for k, c in d["cells"].items() for p, v in c["diff"].items()]
    return o


def e7(d):
    o = ["## E7: STE oscillation interventions (H8), F-MNIST N = 32 Clements (A = arm, B = E2 QAT)", "",
         "| arm | b | acc A | acc QAT | mean diff [CI] | p | Holm p | final flip rate A / QAT |", "|---|---|---|---|---|---|---|---|"]
    o += [f"| {a} | {b} | {v['acc']:.2f} | {v['acc_qat']:.2f} | {pr(v)} | {v['flip_last']:.1e} / {v['flip_last_qat']:.1e} |"
          for a, per_b in d["arms"].items() for b, v in per_b.items()]
    return o


def h2(d):
    o = ["## H2b / H2c: σ_eff collapse of PTQ accuracy (fit b = 4/6/8 × all σ_n, predict b = 5/7; E1 grid)", "",
         "| cell | R² held-out | max abs resid (pp) | b-term b = 5 [CI] Holm p | b-term b = 7 [CI] Holm p | σ_n = 0 resid b = 2 / 3 |",
         "|---|---|---|---|---|---|"]
    bt = lambda v: f"{v['mean']:+.2f} {ci(v['ci'])}" + (f" {v['p_holm']:.3f}" if "p_holm" in v else "")
    o += [f"| {g[:4]} {k} | {c['r2_heldout']:.3f} | {c['max_abs_resid_heldout']:.1f} | {bt(c['b_term']['5'])} | "
          f"{bt(c['b_term']['7'])} | {c['resid_sigma0']['2']['mean']:+.1f} / {c['resid_sigma0']['3']['mean']:+.1f} |"
          for g in ("core", "exploratory") for k, c in d[g].items()]
    h = d["h2c"]
    o += ["", f"H2b falsified: {d['h2b_falsified']}. H2c (core, within-(cell, b) demeaned, n = {h['n']}): "
              f"ρ(resid, θ→0 fraction) {h['rho_frac_zero']:+.2f}, ρ(resid, α of those MZIs) {h['rho_alpha_zero']:+.2f}; "
              "PTQ at b ≤ 3 is at chance, so H2c is untestable at accuracy level."]
    return o


def h7(d):
    o = ["## H7: b* against log2 N (F-MNIST N = 16 / 32 / 64; prediction +0.5 bit per doubling, falsifier CI outside [0.25, 1] or including 0)",
         "", "| mesh, regime | b* N = 16 / 32 / 64 | slope (bit per doubling) [CI] | verdict |", "|---|---|---|---|"]
    o += [f"| {k} | {' / '.join(f(v['b_star'][n]) for n in ('16', '32', '64'))} | {v['slope']:+.2f} {ci(v['ci'])}"
          f"{' (bound)' if v['bound'] else ''} | {'supported' if v['supported'] else 'not supported'} |" for k, v in d.items()]
    return o


if __name__ == "__main__":
    out = [HEAD]
    for n, fn in (("E2", lambda d: e2_like("E2", d)), ("E5", lambda d: e2_like("E5", d, h2d=False)),
                  ("E3p/E3", lambda d: e3_like("E3 (E3p evals, E1 baseline)", d)), ("E3x", lambda d: e3_like("E3x (same-machine, b ≤ 10)", d)),
                  ("H2", h2), ("E4", e4), ("E6", e6), ("E7", e7), ("H7", h7), ("E8", lambda d: e2_like("E8 (CIFAR-10 head)", d, h2d=False))):
        d = load("E3" if n == "E3p/E3" else n)
        if d:
            out += fn(d) + [""]
    R.joinpath("ONN_report.md").write_text("\n".join(out))
    print(f"wrote results/ONN_report.md ({len(out)} blocks)")
