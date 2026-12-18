"""Paper figures (MASTER_PLAN §9) from the pulled per-run results; every number traces to analysis.e*_report loaders.

    .venv/bin/python -m analysis.figures results_kaggle  ->  paper/figs/fig{1..7}.pdf (+ .png previews), table2.tex

Fig. 2 (H1, H3): σ = 0 test accuracy vs b for PTQ, QAT and QAT+NAT (σ = 0.02), both meshes, seed mean ± 95 %
bootstrap CI over 10 seeds; dotted line = T = FP32 − 1 pp (§5.8), the b* threshold.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.e1_report import load
from sim.stats import bootstrap_ci
from sweep import BITS, DATASETS, MESHES, SEEDS

OUT = Path("paper/figs")
# figures4papers house style (scientific-figure-making/references/design-theory.md): semantic palette,
# Arial-metric sans, top/right spines off, frameless legends. Sizes scaled to IEEE widths (7.16 in / 3.5 in):
# their 16 pt at ~14 in becomes 8 pt here.
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_1": "#DDF3DE", "green_3": "#8BCF8B",
           "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342", "neutral": "#CFCECE",
           "gray": "#767676", "dark": "#272727", "teal": "#42949E", "violet": "#9A4D8E"}
# one colour/marker/line per regime in every figure: key method blue, baseline red (design-theory §3)
REGIMES = {"PTQ": (PALETTE["red_strong"], "o", "-"), "QAT": (PALETTE["blue_main"], "s", "--"),
           "QAT+NAT": (PALETTE["teal"], "^", ":")}
TITLE = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "clements": "Clements", "reck": "Reck"}
# Liberation Sans = free, Arial-metric; an explicit family list (not "sans-serif") gives per-glyph fallback (∈, ℂ)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans:italic",
                     "mathtext.fallback": "stixsans",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def fig2_data(e1, e2, ds, mesh):
    """seeds × b arrays per regime (σ = 0 test acc %), plus the seed-mean FP32 accuracy."""
    fp = [e1[f"E1-{ds}-n32-s{s}"][0][mesh] for s in SEEDS]
    run = lambda s, tag, b: e2[f"E2-{ds}-n32-{mesh}-s{s}-{tag}-b{b}"][0][mesh][str(b)]
    rows = {"PTQ": [[f[str(b)] for b in BITS] for f in fp],
            "PTQ (FT net)": [[e2[f"E2-{ds}-n32-{mesh}-s{s}-ft"][0][mesh][str(b)] for b in BITS] for s in SEEDS],
            "QAT": [[run(s, "qat", b) for b in BITS] for s in SEEDS],
            "QAT+NAT": [[run(s, "qatnat", b) for b in BITS] for s in SEEDS]}
    return {k: np.asarray(v) for k, v in rows.items()}, float(np.mean([f["fp"] for f in fp]))


def _mean_ci(x):
    """x: seeds × b → (mean, lo, hi) per column."""
    m = x.mean(0)
    ci = np.asarray([bootstrap_ci(lambda r: r.mean(), x[:, j], n=2000) for j in range(x.shape[1])], dtype=float)
    return m, ci[:, 0], ci[:, 1]


def fig2(e1, e2):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    for i, ds in enumerate(DATASETS):
        for j, mesh in enumerate(MESHES):
            ax, (rows, fp32) = axes[i, j], fig2_data(e1, e2, ds, mesh)
            for name, (c, mk, ls) in {**REGIMES, "PTQ (FT net)": (PALETTE["red_2"], "D", "-")}.items():
                m, lo, hi = _mean_ci(rows[name])
                ax.fill_between(BITS, lo, hi, color=c, alpha=0.18, lw=0)
                ax.plot(BITS, m, color=c, marker=mk, ls=ls, lw=1.4, ms=4, label=name)
            ax.axhline(fp32 - 1, color="0.35", lw=0.8, ls=(0, (1, 2)))
            ax.set_title(f"{TITLE[ds]}, {TITLE[mesh]} (FP32 {fp32:.1f} %)", fontsize=10)
            ax.tick_params(labelsize=9.5)
            ax.grid(axis="y", color="0.9", lw=0.5)
            ax.set_ylim(0, 100)
            if i == 1:
                ax.set_xlabel("phase bits b", fontsize=10)
            if j == 0:
                ax.set_ylabel("test accuracy (%)", fontsize=10)
    axes[0, 0].legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    return fig


# QAT b = 4, 5, 6, 8 (Fig. 6): one hue, light to dark, OKLab L 0.72/0.59/0.46/0.32 (steps ~0.13, legible in print),
# plus a marker per b so identity never rests on shade alone
QAT_B = {4: ("#6aaed6", "o"), 5: ("#3383be", "s"), 6: ("#0e59a2", "^"), 8: ("#08306b", "D")}


def fig3(g):
    """H2b/H2c collapse: seed-mean PTQ accuracy vs σ_eff (analysis.h2_report), every b × σ_n; line = isotonic fit
    on b ∈ {4, 6, 8}; diamonds = held-out b ∈ {5, 7}; hollow = b ≤ 3 (H2c region); dotted = 10 % chance."""
    from analysis.h2_report import FIT, fit, phase_counts, sigma_eff
    from sim.evaluate import SIGMAS
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    for i, ds in enumerate(DATASETS):
        for j, mesh in enumerate(MESHES):
            ax, c = axes[i, j], phase_counts(32, mesh)
            acc = lambda b, sn: float(np.mean([g[f"E1-{ds}-n32-s{s}"][1][mesh][str(b)][sn] for s in SEEDS]))
            pts = {b: ([sigma_eff(b, sn, c) for sn in SIGMAS], [acc(b, sn) for sn in SIGMAS]) for b in BITS}
            f = fit(sum((pts[b][0] for b in FIT), []), sum((pts[b][1] for b in FIT), []))
            xs = np.geomspace(5e-3, 0.4, 200)
            ax.plot(xs, f(xs), color="0.25", lw=1.0, zorder=1, label="fit, b ∈ {4, 6, 8}")
            # colour by the caption's three groups (fit set / held out / b ≤ 3), not by b: 7 shades are unreadable
            for b in BITS:
                col, mk, lab = (PALETTE["gray"], "o", "b ≤ 3") if b <= 3 else \
                    (PALETTE["violet"], "D", "b ∈ {5, 7} (held out)") if b in (5, 7) else \
                    (PALETTE["blue_main"], "o", "b ∈ {4, 6, 8} (fit set)")
                ax.scatter(*pts[b], s=16, color=col if b > 3 else "white", edgecolors=col, lw=0.9, zorder=2, marker=mk,
                           label=lab if b in (2, 4, 5) else "_nolegend_")
            ax.axhline(10, color="0.6", lw=0.6, ls=(0, (1, 2)))
            ax.set_xscale("log")
            ax.set_title(f"{TITLE[ds]}, {TITLE[mesh]}, N = 32", fontsize=8)
            ax.grid(axis="y", color="0.9", lw=0.5)
            if i == 1:
                ax.set_xlabel(r"$\sigma_\mathrm{eff}$ (rad, rms over phases)")
            if j == 0:
                ax.set_ylabel("PTQ test accuracy (%)")
    axes[0, 1].legend(loc="upper right", fontsize=6.5, ncol=1, handletextpad=0.3)
    fig.tight_layout()
    return fig


def fig5(root, e1, e2):
    """H4 (Clements, F-MNIST, N = 32, Ω mismatch r = 0.3): test accuracy under residual crosstalk vs ε for four arms,
    seed mean ± 95 % bootstrap CI over 10 seeds. A3 and A6 are precompensated toward their trained program q(p)
    (DECISIONS #29; the as-run A6 is struck). ★: A5 − A6 Holm p < 0.05 (E4_summary h4ii_q). Dotted: QAT at the same b
    without crosstalk (E2)."""
    import json
    from analysis.e4_report import BS, load_e4, load_e4x_xt
    from sweep import EPS
    acc, _ = load_e4(root)
    xtq = load_e4x_xt(root)
    h4ii = json.loads(Path("results/E4_summary.json").read_text())["h4ii_q"]
    arms = (("A2  PTQ + precomp.", acc, "a2", PALETTE["red_strong"], "o", "-"),
            ("A3  QAT + precomp.", xtq, "a3", PALETTE["blue_main"], "s", "--"),
            ("A5  randomized-Ω QAT", acc, "a5", PALETTE["violet"], "P", "-"),
            ("A6  QAT+NAT, matched σ", xtq, "a6", PALETTE["teal"], "^", ":"))
    qat = fig2_data(e1, e2, "fmnist", "clements")[0]["QAT"]
    x = np.arange(len(EPS))
    fig, axes = plt.subplots(1, len(BS), figsize=(7.0, 2.45), sharey=True)
    for ax, b in zip(axes, BS):
        ax.axhline(qat[:, BITS.index(b)].mean(), color=PALETTE["gray"], lw=0.8, ls=(0, (1, 2)),
                   label="QAT, no crosstalk")
        for j, (lab, src, arm, c, mk, ls) in enumerate(arms):
            rows = np.array([[src[("clements", b, e, s)][arm]["0.3"] for e in EPS] for s in SEEDS])
            m, lo, hi = _mean_ci(rows)
            xx = x + (j - 1.5) * 0.09
            ax.errorbar(xx, m, yerr=[m - lo, hi - m], color=c, marker=mk, ls=ls, lw=1.1, ms=3.6, capsize=0,
                        elinewidth=0.8, label=lab)
            if arm == "a5":
                for xi, e, top in zip(xx, EPS, hi):
                    if h4ii[f"clements b{b} e{e:g}"]["p_holm"] < 0.05:
                        ax.text(xi, top + 2, "★", ha="center", va="bottom", fontsize=6, color=c)
        ax.set_xticks(x, [f"{e:g}" for e in EPS])
        ax.set_xlabel("crosstalk ε"), ax.set_title(f"b = {b}", fontsize=8)
        ax.set_ylim(0, 100), ax.grid(axis="y", color="0.9", lw=0.5)
    axes[0].set_ylabel("test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], l[1:] + l[:1], loc="upper center", ncol=5, fontsize=6.8, handlelength=2.2,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def fig6(g1, g2):
    """Discussion (interpretation, not a pre-registered test): QAT nets placed on the PTQ noise picture of Fig. 3, N = 32.
    Red line: the PTQ σ_eff fit (b ∈ {4, 6, 8}, as Fig. 3); markers (one per b) joined over σ_n: seed-mean QAT accuracy at
    σ_eff(b, σ_n), b = 4, 5, 6, 8. QAT sits above the PTQ curve while σ_q dominates and rejoins it as σ_n grows."""
    from analysis.h2_report import FIT, fit, phase_counts, sigma_eff
    from sim.evaluate import SIGMAS
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.42), sharey=True)
    xs = np.geomspace(5e-3, 0.4, 200)
    for ax, (ds, mesh) in zip(axes, [(d, m) for d in DATASETS for m in MESHES]):
        c = phase_counts(32, mesh)
        acc = lambda g, rid, b, sn: float(np.mean([g[rid(s)][1][mesh][str(b)][sn] for s in SEEDS]))
        f = fit([sigma_eff(b, sn, c) for b in FIT for sn in SIGMAS],
                [acc(g1, lambda s: f"E1-{ds}-n32-s{s}", b, sn) for b in FIT for sn in SIGMAS])
        ax.plot(xs, f(xs), color=PALETTE["red_strong"], lw=1.2, label="PTQ, all b (fit)")
        for b, (col, mk) in QAT_B.items():
            ax.plot([sigma_eff(b, sn, c) for sn in SIGMAS],
                    [acc(g2, lambda s: f"E2-{ds}-n32-{mesh}-s{s}-qat-b{b}", b, sn) for sn in SIGMAS],
                    color=col, marker=mk, ms=3, lw=0.9, ls="--", label=f"QAT, b = {b}")
        ax.axhline(10, color="0.6", lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale("log"), ax.set_xlabel(r"$\sigma_\mathrm{eff}$ (rad)")
        ax.set_title(f"{TITLE[ds]}, {TITLE[mesh]}", fontsize=8), ax.grid(axis="y", color="0.9", lw=0.5)
    axes[0].set_ylabel("test accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=8, handlelength=2.2,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


# Phase bit widths in prior work (lit/EXTRACTION.md, lit/txt): (label, N, bits, measured?). Banerjee: PTQ reaches FP32
# at 7 bits, MNIST, Clements N = 16 (2207.10835 l.2426-2429). Yu: Q = 6 and 7 phase bits chosen (8-bit DAC), N = 64
# (oe.607573 l.659-660, 694). UH-NAS: 8 bits fixed, Clements 4 x 4 blocks (2606.10294 l.1046-1108).
PRIOR = (("Banerjee et al. (MNIST)", 16, (7,), True), ("Yu et al.", 64, (6, 7), False), ("UH-NAS", 4, (8,), False))


def fig7(root):
    """Discussion. (a) b* against N, Fashion-MNIST (E5 at N = 16, 64; E2 at N = 32): PTQ, PTQ (FT net) and QAT, 95 %
    bootstrap CI (same b* and bootstrap as analysis.ft_matched; Reck N = 32 PTQ, censored at 8 in E1, from E3x b = 6..10); grey: phase bit widths in
    prior work (filled = measured PTQ b*, hollow = chosen, no b* measured). (b) DAC power under Banerjee's cited model
    P ∝ 2^b/(b + 1), relative to b = 8, with the QAT and PTQ (FT net) b* ranges over all ten cells: implied, not measured."""
    from analysis.e2_report import CELLS
    from analysis.ft_matched import bstars, rows
    from sim.stats import b_star
    fig, (a, p) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    styles = (("PTQ", PALETTE["red_strong"], "o", "-"), ("PTQ (FT net)", PALETTE["red_2"], "D", "-"),
              ("QAT", PALETTE["blue_main"], "s", "--"))
    rng = {k: [] for k in range(3)}  # b* over all ten cells, for panel (b)
    e1 = load(root, "E1")
    curves = {}
    for exp in ("E2", "E5", "E8"):
        e1x, e2 = (load(root, "E8f") if exp == "E8" else e1), load(root, exp)
        for ds, n in CELLS[exp]:
            for mesh in MESHES:
                x = rows(e1x, e2, exp, ds, n, mesh)
                for k, v in enumerate(bstars(x)):
                    rng[k].append(v)
                if ds == "fmnist":
                    curves[mesh, n] = (bstars(x), [bootstrap_ci(lambda r: bstars(r)[k], x) for k in range(3)])
                    # censored at 8 (Reck N = 32): E3x evaluated the same PTQ up to b = 10
                    if isinstance(b_star(dict(zip(BITS, x.mean(0)[1:1 + len(BITS)])), x.mean(0)[0]), str):
                        from analysis.r1_reanalysis import ptq_uncensored
                        v, c = ptq_uncensored(root, mesh)
                        curves[mesh, n][0][0], curves[mesh, n][1][0] = v, c
    ns = sorted({n for _, n in curves})
    for mesh, dx, fill in (("clements", 0.97, True), ("reck", 1.03, False)):
        for k, (lab, col, mk, ls) in enumerate(styles):
            m = np.array([curves[mesh, n][0][k] for n in ns])
            lo, hi = np.array([curves[mesh, n][1][k] for n in ns], dtype=float).T
            a.errorbar(np.array(ns) * dx, m, yerr=[m - lo, hi - m], color=col, marker=mk, ls=ls, lw=1.1 if fill else 0.7,
                       ms=4.6, mfc=col if fill else "white", capsize=0, elinewidth=0.8,
                       label=lab if fill else None)
    for lab, n, bits, measured in PRIOR:  # star = measured PTQ b*; bar = bit width chosen without a b* measurement
        a.plot([n] * len(bits), bits, color="0.45", ls="none", marker="*" if measured else "_", ms=7 if measured else 11,
               mew=1.4)
        a.annotate(lab, (n, max(bits)), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8, color="0.3")
    a.set_xscale("log", base=2), a.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    a.set_xlim(2.8, 80), a.set_ylim(4.5, 8.9), a.set_yticks([5, 6, 7, 8])
    a.set_xlabel("mesh size N"), a.set_ylabel("phase bits")
    a.grid(axis="y", color="0.9", lw=0.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=col, marker=mk, ls=ls, lw=1.1, ms=4.6) for _, col, mk, ls in styles]
    hs += [Line2D([], [], color="0.3", marker="o", ls="none", ms=4.6),
           Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", ms=4.6)]
    a.legend(hs, [s[0] for s in styles] + ["Clements", "Reck"], loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5,
             fontsize=8, handlelength=1.8, handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
    b = np.linspace(3.5, 9, 200)
    rel = lambda b: (2 ** b / (b + 1)) / (2 ** 8 / 9)
    for k, col, lab in ((2, PALETTE["blue_main"], "QAT b*"), (1, PALETTE["red_strong"], "PTQ (FT net) b*")):
        p.axvspan(min(rng[k]), max(rng[k]), color=col, alpha=0.15, lw=0)
        p.text((min(rng[k]) + max(rng[k])) / 2, 0.97, f"{lab}\nall cells", transform=p.get_xaxis_transform(),
               ha="center", va="top", fontsize=8, color=col, linespacing=1.1)
    p.plot(b, rel(b), color="0.2", lw=1.2)
    for bb in (6, 8):
        p.plot(bb, rel(bb), "o", color="0.2", ms=3.5)
    p.annotate(f"6 vs 8 bits: ≈{rel(8) / rel(6):.1f}×\n(implied, DAC switching only)", (6, rel(6)), xytext=(-12, 40),
               textcoords="offset points", fontsize=8, ha="center", bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1},
               arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.6})
    p.set_yscale("log"), p.set_xticks(range(4, 10)), p.set_xlabel("phase bits b"), p.set_ylabel(r"DAC switching power rel. to $b = 8$")
    p.grid(axis="y", color="0.9", lw=0.5)
    for ax, t in zip((a, p), "ab"):
        ax.text(-0.16, 1.02, f"({t})", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, weight="bold")
        ax.xaxis.label.set_size(9.5), ax.yaxis.label.set_size(9.5), ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    print("fig7 ranges: QAT b* %.2f-%.2f, PTQ (FT net) b* %.2f-%.2f, PTQ b* %.2f-%.2f"
          % (min(rng[2]), max(rng[2]), min(rng[1]), max(rng[1]), min(rng[0]), max(rng[0])))
    return fig


def main(root):
    from analysis.h2_report import load_grid
    OUT.mkdir(parents=True, exist_ok=True)
    e1, e2 = load(root, "E1"), load(root, "E2")
    g1 = load_grid(root)
    for name, f in (("fig2", fig2(e1, e2)), ("fig3", fig3(g1)), ("fig4", fig4(root)),
                    ("fig6", fig6(g1, load_grid(root, "E2"))), ("fig7", fig7(root))):
        f.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})  # byte-reproducible (MANIFEST.sha256)
        f.savefig(OUT / f"{name}.png", dpi=200)
        print(OUT / f"{name}.pdf")
    print("\n".join(table2(root)))
    f = fig5(root, e1, e2)
    f.savefig(OUT / "fig5.pdf", metadata={"CreationDate": None})
    f.savefig(OUT / "fig5.png", dpi=200)
    print(OUT / "fig5.pdf")
    from analysis import fig1  # methods diagram; imports this module's style
    fig1.main(root)



GRIDS4 = [("litth", "lit. θ grid"), ("evsphi", "EVS φ"), ("evs", "EVS θ+φ"), ("evseps", "EVS θ, EPS φ"),
          ("evsanti", "anti-aligned EVS θ"), ("kmeans", "k-means"), ("compand", "compander (KDE)"),
          ("haar", "per-MZI Haar compander"), ("roq", "ROQ")]


def fig4(root):
    """H5c. (a) mean internal θ vs Pai α, theory vs E0 (Haar U, N = 32); (b) high-resolution grid gain over EPS-θ per α
    (bits, > 0 = saves bits; theory lines, E0 Clements measured at b = 6 dots; bins with ≥ 1000 MZIs); (c) network-level PTQ Δb* vs EPS (E3x,
    F-MNIST N = 32, bootstrap 95 % CI; > 0 = needs more bits), both meshes."""
    import json
    from analysis.e0_report import MIN_BIN
    e0 = {}
    for f in sorted(Path(root).rglob("E0-*.json")):
        e0.update(json.loads(f.read_text()))
    e3x = json.loads(Path("results/E3x_summary.json").read_text())["ptq"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [0.85, 1, 1.35]})
    mk = {"clements": (PALETTE["blue_main"], "o"), "reck": ("#4D4D4D", "s")}  # meshes: blue vs dark neutral (hues = regimes)
    for mesh, (col, m) in mk.items():
        pai = {int(k): v for k, v in e0[mesh]["32"]["pai"].items() if v["n"] >= MIN_BIN}
        al = sorted(pai)
        a.scatter(al, [pai[x]["mean_theta"] for x in al], s=10, color=col, marker=m, label=f"measured, {TITLE[mesh]}", zorder=2)
        if mesh == "clements":
            a.plot(al, [pai[x]["theory"]["mean_theta"] for x in al], color="0.25", lw=1, label="Pai law", zorder=1)
            for kind, ls, lab in (("evs", "-", "EVS"), ("evs_anti", "--", "anti-EVS"), ("compand", ":", "compander")):
                th = [pai[x]["theory"][kind] for x in al]
                b.plot(al, th, color="0.25", ls=ls, lw=1)
                b.annotate(lab, (al[-1], th[-1]), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
                b.scatter(al, [e0[mesh]["32"]["h5c"]["6"][str(x)][kind] for x in al], s=9, color=col, marker=m, zorder=2)
    a.set_xlabel("Pai α"), a.set_ylabel("mean θ (rad)"), a.legend(fontsize=6.5)
    b.axhline(0, color="0.7", lw=0.5)
    b.set_xlabel("Pai α"), b.set_ylabel("gain over EPS-θ (bit)")
    b.set_xlim(right=al[-1] + 12)
    y = np.arange(len(GRIDS4))
    for k, (mesh, (col, m)) in enumerate(mk.items()):
        v = [e3x[f"{mesh} {g} - eps"] for g, _ in GRIDS4]
        d = np.array([x["delta_b_star"] for x in v])
        lo, hi = np.array([x["delta_b_star_ci"] for x in v], dtype=float).T
        c.errorbar(d, y + (k - 0.5) * 0.3, xerr=[d - lo, hi - d], fmt=m, color=col, ms=3.5, lw=1, capsize=0,
                   label=TITLE[mesh])
    c.axvline(0, color="0.6", lw=0.6)
    c.set_yticks(y, [lab for _, lab in GRIDS4], fontsize=7)
    c.invert_yaxis()
    c.set_xlabel("PTQ Δb* vs EPS (bit)"), c.set_xlim(-0.6, 2.1), c.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.33))
    for ax, t in zip((a, b, c), "abc"):
        ax.set_title(f"({t})", loc="left", fontsize=8)
    fig.tight_layout()
    return fig


# "PTQ (FT net)": PTQ of the FP32 net after QAT's 10 extra epochs without the quantizer (POST HOC epoch-matched
# baseline, DECISIONS #34; same numbers as analysis.ft_matched)
REG2 = {"PTQ": None, "PTQ (FT net)": "ft", "NAT": "nat-0.02", "QAT": "qat", "QAT+NAT": "qatnat"}
AUC_B = (4, 6)


def table2(root):
    """Table II: σ = 0 b* [95 % bootstrap CI] per dataset × mesh × regime (PTQ, PTQ (FT net), NAT σ = 0.02, QAT, QAT+NAT σ = 0.02; N = 16/64 from E5; Reck F-MNIST N = 32 PTQ from E3x (†); same b_star and
    bootstrap as analysis.e2_report, T = FP32 − 1 pp) and robustness AUC (§5: trapezoid of seed-mean acc over
    σ_n ∈ [0, 0.1] / 0.1, in %) at b = 4 and 6 (build ruling: the E4 bit widths; AUC is not defined per b in §5).
    Returns markdown lines and writes paper/figs/table2.tex."""
    from analysis.h2_report import load_grid
    from sim.stats import b_star
    from analysis.r1_reanalysis import ptq_uncensored
    g = {e: load_grid(root, e) for e in ("E1", "E2", "E5", "E8f", "E8")}
    sig = [s for s in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1)]
    fmt = lambda v: v if isinstance(v, str) else f"{v:.2f}"
    md = ["| dataset, mesh | regime | b* [CI] | AUC b = 4 | AUC b = 6 |", "|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{llccc}", r"\toprule", r"dataset, mesh & regime & $b^*$ [95\,\% CI] & AUC$_{b=4}$ & AUC$_{b=6}$ \\",
           r"\midrule"]
    # E8 (CIFAR-10, N = 64; CNN overfits): QAT+NAT exists only at b = 3, 4, 6, so it gets no b*
    # NAT (σ = 0.02, no quantizer) exists only in E2 and QAT+NAT not in E5: those rows are left out there
    cells = ([(ds, 32, "E1", "E2") for ds in DATASETS] + [("fmnist", n, "E1", "E5") for n in (16, 64)]
             + [("cifar10", 64, "E8f", "E8")])
    for ds, n, fe, qe in cells:
        for mesh in MESHES:
            fp = np.array([g[fe][f"{fe}-{ds}-n{n}-s{s}"][1][mesh]["fp"][0.0] for s in SEEDS])
            for name, tag in REG2.items():
                every_b = tag in (None, "ft", "nat-0.02")  # evaluated at every b, not trained at one
                acc = lambda s, b: (g[fe][f"{fe}-{ds}-n{n}-s{s}"][1][mesh][str(b)] if tag is None
                                    else g[qe][f"{qe}-{ds}-n{n}-{mesh}-s{s}-{tag}"][1][mesh][str(b)] if every_b
                                    else g[qe][f"{qe}-{ds}-n{n}-{mesh}-s{s}-{tag}-b{b}"][1][mesh][str(b)])
                if tag is not None and not any(k.startswith(f"{qe}-{ds}-n{n}-{mesh}-s0-{tag}") for k in g[qe]):
                    continue
                if every_b or all(f"{qe}-{ds}-n{n}-{mesh}-s0-{tag}-b{b}" in g[qe] for b in BITS):
                    x = np.array([[fp[i], *(acc(s, b)[0.0] for b in BITS)] for i, s in enumerate(SEEDS)])
                    bs = lambda r: b_star(dict(zip(BITS, r.mean(0)[1:])), r.mean(0)[0])
                    v, (lo, hi), mark = bs(x), bootstrap_ci(bs, x), ""
                    if tag is None and isinstance(v, str) and (ds, n) == ("fmnist", 32):  # E3x: same PTQ, b = 6..10
                        v, (lo, hi), mark = *ptq_uncensored(root, mesh), r"$^\dagger$"
                    bcell = f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]{mark}"
                else:
                    bcell = "—"
                auc = [np.trapezoid([np.mean([acc(s, b)[sg] for s in SEEDS]) for sg in sig], sig) / 0.1 for b in AUC_B]
                lab = TITLE[ds] + (f" $N = {n}$" if ds == "fmnist" and n != 32 else "")
                md.append(f"| {lab}, {TITLE[mesh]} | {name} | {bcell} | {auc[0]:.1f} | {auc[1]:.1f} |")
                tex.append(f"{lab}, {TITLE[mesh]} & {name} & {bcell} & "
                           f"{auc[0]:.1f} & {auc[1]:.1f} \\\\".replace(">", "$>$").replace("—", "---"))
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table2.tex").write_text("\n".join(tex) + "\n")
    return md


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle")
