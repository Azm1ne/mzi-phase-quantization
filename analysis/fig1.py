"""Fig. 1, methods overview. (a) the simulated photonic network and where phase errors enter; (b) the paired
protocol. Nothing is drawn by hand that the code defines: mesh glyphs come from sim.mesh.layout, DAC levels from
sim.quant.grid, the FFT bins from sim.model.freq_order; the two insets in (b) plot released E2 runs.

    .venv/bin/python -m analysis.fig1 results_kaggle  ->  paper/figs/fig1.pdf (+ .png preview)
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from analysis.e1_report import load
from analysis.figures import OUT, PALETTE as P, REGIMES, fig2_data, plt
from sim.evaluate import SIGMAS
from sim.mesh import layout
from sim.model import freq_order
from sim.quant import grid
from sim.stats import b_star
from sweep import BITS

W, H = 7.16, 4.95                     # IEEE double-column width (in)
FS, FS_S, FS_T = 8, 7.3, 9.5          # body, annotation, panel title (pt)
BLUE_FILL = "#E4ECF5"                 # blue_main at ~12 % on white: programmable (quantized) phases
GRAY_FILL = "#EFEFEF"                 # digital FP32 operations
RED_FILL = P["red_1"]                 # phase-error sources
EXAMPLE = ("fmnist", "clements")      # inset data: Fashion-MNIST, Clements, N = 32 (E2)


def box(ax, x, y, w, h, text="", fc="white", ec=P["dark"], lw=0.7, ls="-", fs=FS, r=0.03, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15, **kw)


def arrow(ax, p, q, color=P["dark"], lw=0.7):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=6,
                                          shrinkA=0, shrinkB=0))


def frame(ax, x, y, w, h, title, color, fs=FS):
    """Dashed group frame with its title inside the top edge."""
    box(ax, x, y, w, h, fc="none", ec=color, lw=0.8, ls=(0, (3, 2)), r=0.05)
    ax.text(x + 0.07, y + h - 0.06, title, ha="left", va="top", fontsize=fs, color=color)


def mesh_glyph(ax, kind, n, x0, y0, px, py, lw=0.5):
    """MZIs of sim.mesh.layout(kind, n) on n mode lines (mode 0 on top) plus the output phase screen."""
    cols = layout(kind, n)
    for m in range(n):
        ax.plot([x0 - 0.25 * px, x0 + (len(cols) + 0.9) * px], [y0 - m * py] * 2, color=P["gray"], lw=0.45, zorder=1)
    for c, col in enumerate(cols):
        for m in col:
            ax.add_patch(FancyBboxPatch((x0 + (c + 0.12) * px, y0 - (m + 1) * py - 0.22 * py), 0.76 * px, 1.44 * py,
                                        boxstyle=f"round,pad=0,rounding_size={0.12 * px}", fc=BLUE_FILL,
                                        ec=P["blue_main"], lw=lw, zorder=2))
    for m in range(n):  # output phase screen: one phase per mode
        ax.add_patch(Rectangle((x0 + (len(cols) + 0.2) * px, y0 - m * py - 0.18 * py), 0.36 * px, 0.36 * py,
                               fc=P["blue_main"], ec="none", zorder=3))


def coupler(ax, x, yt, yb, L, lw=0.9):
    """50:50 directional coupler B: the two waveguides approach and separate (raised-cosine S-bends)."""
    s = np.linspace(0, 1, 60)
    bend = ((yt - yb) / 2 - 0.035) * (1 - np.cos(2 * np.pi * s)) / 2
    ax.plot(x + L * s, yt - bend, color=P["dark"], lw=lw, zorder=2)
    ax.plot(x + L * s, yb + bend, color=P["dark"], lw=lw, zorder=2)


def heater(ax, x, y, label, w=0.17, h=0.075):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=P["blue_main"], ec="none", zorder=3))
    ax.text(x, y + 0.075, label, ha="center", va="bottom", fontsize=FS + 0.5, color=P["blue_main"])


def level_ticks(ax, x0, y, w, levels, label, color):
    """DAC levels on θ ∈ [0, π] drawn to scale on a number line of width w."""
    ax.plot([x0, x0 + w], [y, y], color=P["gray"], lw=0.5)
    for v in levels:
        xv = x0 + w * float(v) / np.pi
        ax.plot([xv, xv], [y - 0.028, y + 0.028], color=color, lw=0.8)
    ax.text(x0 - 0.05, y, label, ha="right", va="center", fontsize=FS_S)


def panel_a(ax, fig, y_min=0.0, h_fig=H, include_crosstalk=True):
    if include_crosstalk:
        ax.text(0.08, 4.86, "(a)", fontsize=FS_T, weight="bold", va="center")
        ax.text(0.34, 4.86, "Simulated network", fontsize=FS_T, va="center")
    yc, h = 4.17, 0.40

    # input: complex 2-D FFT of a 28×28 image; the N = 32 lowest-|k| bins are the features (sim.model.freq_order)
    sel = np.zeros((28, 28))
    for ky, kx in freq_order(28, 28, 32):
        sel[ky + 14, kx + 14] = 1
    c = 5  # show the centre (|k_x|, |k_y| ≤ 5) of the 28×28 spectrum; all 32 bins lie inside it
    assert sel.sum() == sel[14 - c:15 + c, 14 - c:15 + c].sum() == 32
    ia = fig.add_axes([0.12 / W, (yc - 0.22 - y_min) / h_fig, 0.44 / W, 0.44 / h_fig])
    ia.imshow(sel[14 - c:15 + c, 14 - c:15 + c], cmap=ListedColormap(["white", P["blue_main"]]), interpolation="nearest")
    for g in np.arange(-0.5, 2 * c + 1, 1):
        ia.axhline(g, color=P["neutral"], lw=0.3), ia.axvline(g, color=P["neutral"], lw=0.3)
    ia.set_xticks([]), ia.set_yticks([])
    for s in ia.spines.values():
        s.set_visible(True), s.set_linewidth(0.6), s.set_color(P["gray"])
    ax.text(0.34, yc + 0.30, "FFT, centered", ha="center", fontsize=FS_S)
    ax.text(0.38, yc - 0.24, "N = 32 lowest\n|k| bins,\nunit norm", ha="center", va="top", fontsize=FS_S, linespacing=1.05)
    ax.text(0.70, yc - 0.01, r"$x_0$", ha="center", va="bottom", fontsize=FS_S)
    arrow(ax, (0.60, yc - 0.04), (0.80, yc - 0.04))

    for i, x in enumerate((0.80, 3.60)):
        k = i + 1
        frame(ax, x, 3.86, 2.22, 0.78, rf"Photonic layer  $W_{k}=s_{k}\,U_{k}\,\mathrm{{diag}}(t_{k})\,V_{k}^{{\dagger}}$",
              P["blue_main"])
        box(ax, x + 0.10, yc - h / 2 - 0.04, 0.48, h, rf"$V_{k}^{{\dagger}}$" + "\nmesh", fc=BLUE_FILL, ec=P["blue_main"])
        box(ax, x + 0.66, yc - h / 2 - 0.04, 0.58, h, rf"$\Sigma_{k}$" + "\nattenuators", fc=BLUE_FILL,
            ec=P["blue_main"], fs=FS_S)
        box(ax, x + 1.36, yc - h / 2 - 0.04, 0.52, h, rf"$U_{k}$" + "\nmesh", fc=BLUE_FILL, ec=P["blue_main"])
        ax.add_patch(Circle((x + 2.04, yc - 0.04), 0.115, fc=GRAY_FILL, ec=P["dark"], lw=0.7))
        ax.text(x + 2.04, yc - 0.04, rf"$\times s_{k}$", ha="center", va="center", fontsize=FS_S)
        for a, b in ((0.58, 0.66), (1.24, 1.36), (1.88, 1.925)):
            arrow(ax, (x + a, yc - 0.04), (x + b, yc - 0.04))
    arrow(ax, (3.02, yc - 0.04), (3.16, yc - 0.04))
    ax.add_patch(Circle((3.30, yc - 0.04), 0.13, fc=GRAY_FILL, ec=P["dark"], lw=0.7))
    ax.text(3.30, yc - 0.04, r"$|\cdot|$", ha="center", va="center", fontsize=FS)
    arrow(ax, (3.43, yc - 0.04), (3.60, yc - 0.04))
    arrow(ax, (5.82, yc - 0.04), (5.96, yc - 0.04))
    ax.text(5.905, yc - 0.01, r"$y_2$", ha="center", va="bottom", fontsize=FS_S)
    box(ax, 5.96, yc - h / 2 - 0.04, 0.66, h, r"$\tau\,|y_{2,k}|^2$" + "\n" + r"$k=1,\ldots,10$", fc=GRAY_FILL, fs=FS_S)
    arrow(ax, (6.62, yc - 0.04), (6.74, yc - 0.04))
    for j, lab in enumerate((r"$z_1$", r"$z_2$", r"$\vdots$", r"$z_{10}$")):
        y0 = yc + 0.14 - 0.10 * (j + 1)
        ax.add_patch(Rectangle((6.76, y0), 0.24, 0.10, fc="white", ec=P["dark"], lw=0.6))
        ax.text(6.88, y0 + 0.05, lab, ha="center", va="center", fontsize=FS_S)
    ax.text(6.88, yc + 0.20, "logits", ha="center", va="bottom", fontsize=FS_S)

    # legend for the two kinds of operation
    for x, fc, ec, lab in ((3.62, BLUE_FILL, P["blue_main"], "quantized, perturbed phases"),
                           (5.40, GRAY_FILL, P["dark"], "digital FP32, not quantized")):
        ax.add_patch(Rectangle((x, 3.66), 0.13, 0.09, fc=fc, ec=ec, lw=0.6))
        ax.text(x + 0.19, 3.705, lab, va="center", fontsize=FS_S)

    # zoom from U₁ to the mesh details
    for xa, xb in ((2.16, 1.76), (2.68, 3.60)):
        ax.plot([xa, xb], [3.93, 3.55], color=P["gray"], lw=0.5, ls=(0, (2, 2)))

    # (a1) one MZI: T(θ, φ) = B·diag(e^{iθ}, 1)·B·diag(e^{iφ}, 1); light runs left to right
    frame(ax, 0.10, 2.50, 1.56, 1.05, "One MZI (cross state at θ = 0)", P["dark"], fs=FS_S)
    yt, yb = 3.12, 2.86
    for xs, xe in ((0.20, 0.62), (0.94, 1.08), (1.40, 1.56)):
        ax.plot([xs, xe], [yt, yt], color=P["dark"], lw=0.9)
        ax.plot([xs, xe], [yb, yb], color=P["dark"], lw=0.9)
    coupler(ax, 0.62, yt, yb, 0.32)
    coupler(ax, 1.08, yt, yb, 0.32)
    heater(ax, 0.40, yt, r"$\varphi$")
    heater(ax, 1.01, yt, r"$\theta$", w=0.10)
    ax.text(0.78, yb - 0.03, "B", ha="center", va="top", fontsize=FS_S)
    ax.text(1.24, yb - 0.03, "B", ha="center", va="top", fontsize=FS_S)
    ax.text(0.88, 2.625, r"$\theta\in[0,\pi]$ internal" + "\n" + r"$\varphi\in[0,2\pi)$ external", ha="center", va="center",
            fontsize=FS_S, linespacing=1.05)

    # (a2) the two topologies from sim.mesh.layout, N = 6
    frame(ax, 1.76, 2.50, 1.84, 1.05, "Mesh topologies (N = 6 shown)", P["dark"], fs=FS_S)
    px, py = 0.110, 0.052
    mesh_glyph(ax, "clements", 6, 2.50, 3.33, px, py)
    mesh_glyph(ax, "reck", 6, 2.50, 2.92, px, py)
    ax.text(1.83, 3.20, "Clements\ndepth N", va="center", fontsize=FS_S, linespacing=1.1)
    ax.text(1.83, 2.79, "Reck\ndepth 2N−3", va="center", fontsize=FS_S, linespacing=1.1)
    # glyph key: rounded box = one MZI, small square = one output-screen phase
    ax.add_patch(FancyBboxPatch((1.92, 2.565), 0.08, 0.055, boxstyle=f"round,pad=0,rounding_size={0.12 * px}",
                                fc=BLUE_FILL, ec=P["blue_main"], lw=0.5))
    ax.text(2.04, 2.592, "N(N−1)/2 MZIs", va="center", fontsize=FS_S - 0.4, color=P["gray"])
    ax.add_patch(Rectangle((2.76, 2.574), 0.04, 0.036, fc=P["blue_main"], ec="none"))
    ax.text(2.84, 2.592, "N output phases", va="center", fontsize=FS_S - 0.4, color=P["gray"])

    # (a3) the evaluation-time error chain, in the order of sim.evaluate.eval_transform
    frame(ax, 3.70, 2.50, 3.36, 1.05, "Evaluation steps, in order", P["red_strong"], fs=FS_S)
    if include_crosstalk:
        xs, ws, yb0, hb = (3.75, 4.61, 5.43, 6.25), (0.78, 0.74, 0.74, 0.74), 3.00, 0.34  # first box fits "Precompensate"
        labels = ("Precompensate\n" + r"with $\Omega_{est}$", "Quantize " + r"$Q_b$" + "\n(DAC grid)",
                  "Crosstalk\n" + r"$(I+\Omega_{true})$", "Phase noise\n" + r"$+\,\mathcal{N}(0,\sigma_n^2)$")
        for j, (x, w, lab) in enumerate(zip(xs, ws, labels)):
            box(ax, x, yb0, w, hb, lab, fc=RED_FILL if j else "white", ec=P["red_strong"], ls="-" if j else (0, (2, 1.5)),
                fs=FS_S)
            if j:
                arrow(ax, (xs[j - 1] + ws[j - 1], yb0 + hb / 2), (x, yb0 + hb / 2), color=P["red_strong"])
        notes = ("crosstalk\nruns only",
                 None,
                 r"$\Omega_{ij}=\varepsilon$ for adjacent" + "\nsame-type heaters;\n"
                 + r"$\Omega_{true}=\Omega_{est}\circ(1+r z)$",
                 r"$\sigma_n\leq 0.21$ rad;" + "\n30 draws,\nshared by all\nmodels")
        for x, w, nt in zip(xs, ws, notes):
            if nt:
                ax.text(x + w / 2, yb0 - 0.04, nt, ha="center", va="top", fontsize=FS_S - 0.6, linespacing=1.1)
        # the DAC grids under Q_b, θ part at b = 3, drawn to scale (sim.quant.grid)
        level_ticks(ax, xs[1] + 0.18, 2.88, 0.50, grid("eps", 3, "theta"), "EPS", P["blue_main"])
        level_ticks(ax, xs[1] + 0.18, 2.78, 0.50, grid("evs", 3, "theta"), "EVS", P["blue_main"])
        ax.text(xs[1] + 0.43, 2.69, r"θ levels, $b=3$", ha="center", va="top", fontsize=FS_S - 0.6)
    else:
        xs, ws, yb0, hb = (3.86, 5.56), (1.34, 1.34), 3.00, 0.34
        labels = ("Quantize " + r"$Q_b$" + "\n(DAC grid)", "Phase noise\n" + r"$+\,\mathcal{N}(0,\sigma_n^2)$")
        for j, (x, w, lab) in enumerate(zip(xs, ws, labels)):
            box(ax, x, yb0, w, hb, lab, fc=RED_FILL, ec=P["red_strong"], fs=FS_S)
        arrow(ax, (xs[0] + ws[0], yb0 + hb / 2), (xs[1], yb0 + hb / 2), color=P["red_strong"])
        level_ticks(ax, xs[0] + 0.30, 2.86, 0.90, grid("eps", 3, "theta"), "EPS", P["blue_main"])
        level_ticks(ax, xs[0] + 0.30, 2.74, 0.90, grid("evs", 3, "theta"), "EVS", P["blue_main"])
        ax.text(xs[0] + 0.75, 2.64, r"$\theta$ levels, $b=3$", ha="center", va="top", fontsize=FS_S - 0.4)
        ax.text(xs[1] + ws[1] / 2, yb0 - 0.06, r"$\sigma_n\leq 0.21$ rad;" + "\n30 draws, common\nrandom numbers",
                ha="center", va="top", fontsize=FS_S - 0.3, linespacing=1.15)


def _draws(root, run_id, mesh, b):
    """{σ: [accuracy per draw]} of one released run (σ keys as stored: '0.0', '0.005', …)."""
    path = next(Path(root).rglob(f"{run_id}.json"))
    return json.loads(path.read_text())["metrics"]["test"][mesh][str(b)]


def panel_b(ax, fig, root):
    ax.text(0.08, 2.36, "(b)", fontsize=FS_T, weight="bold", va="center")
    ax.text(0.34, 2.36, "Paired protocol",
            fontsize=FS_T, va="center")
    x0, step, cw = 0.10, 1.41, 1.27
    heads = ("Train in W-space", "Decompose into\nboth meshes", "Apply each regime",
             "Monte Carlo accuracy", "Interpolated b*,\npaired Δb*")
    for i, hd in enumerate(heads):
        x = x0 + i * step
        ax.text(x, 2.17, f"{i + 1}", fontsize=FS + 1, weight="bold", va="top", color=P["blue_main"])
        ax.text(x + 0.14, 2.17, hd, fontsize=FS, va="top", linespacing=1.1)
        if i:
            arrow(ax, (x - 0.13, 1.12), (x - 0.03, 1.12), lw=0.9)

    # 1: FP32 in W-space
    x = x0
    box(ax, x, 1.30, cw - 0.06, 0.48, r"$W_1, W_2\in\mathbb{C}^{N\times N}$" + "\nunconstrained,\n30 epochs",
        fc=GRAY_FILL, fs=FS_S)
    ax.text(x, 1.18, "MNIST, F-MNIST:\nFFT features,\nN = 16, 32, 64\nCIFAR-10: frozen\nCNN features, N = 64\n10 seeds per cell",
            va="top", fontsize=FS_S, linespacing=1.2)

    # 2: SVD + exact decomposition into both meshes
    x = x0 + step
    ax.text(x, 1.86, r"SVD: $W=s\,U\,\mathrm{diag}(t)\,V^{\dagger}$" + "\nexact, double precision", va="top", fontsize=FS_S,
            linespacing=1.2)
    mesh_glyph(ax, "clements", 6, x + 0.56, 1.42, 0.068, 0.035, lw=0.4)
    mesh_glyph(ax, "reck", 6, x + 0.56, 1.10, 0.068, 0.035, lw=0.4)
    ax.text(x, 1.33, "Clements", va="center", fontsize=FS_S)
    ax.text(x, 1.01, "Reck", va="center", fontsize=FS_S)
    ax.text(x, 0.78, "same W, same function:\nFP32 accuracies equal\nwithin 0.01 pp (60/60)\n"
            "so mesh differences come\nfrom topology alone", va="top", fontsize=FS_S, linespacing=1.2)

    # 3: regimes, all from the same checkpoint, same epochs (MASTER_PLAN §5.6); colours as in Figs. 2–4
    x = x0 + 2 * step
    rows = (("PTQ", REGIMES["PTQ"][0], "o", r"$Q_b(\varphi)$, no training"),
            ("FT", P["gray"], "D", r"$\varphi$, epoch control"),
            ("QAT", REGIMES["QAT"][0], "s", r"$Q_b(\varphi)$, STE"),
            ("NAT", P["green_3"], "v", r"$\varphi+\mathcal{N}(0,\sigma^2)$"),
            ("QAT+NAT", REGIMES["QAT+NAT"][0], "^", r"$Q_b(\varphi)+\mathcal{N}(0,0.02^2)$"),
            ("XT-QAT", P["violet"], "P", r"$(I+\tilde\Omega)\,Q_b(\varphi)$"))
    for j, (name, c, mk, fwd) in enumerate(rows):
        y = 1.82 - j * 0.215
        ax.plot([x + 0.04], [y], marker=mk, color=c, ms=3.6, mec=c, mew=0.3)
        ax.text(x + 0.11, y, name, va="center", fontsize=FS_S, weight="bold", color=c)
        ax.text(x + 0.11, y - 0.097, fwd, va="center", fontsize=FS_S - 0.5)
    ax.text(x, 0.48, "10 epochs each, b = 2,…,8;\n" + r"$\tilde\Omega=\Omega_{est}$ (A4) or jittered" + "\nper forward pass (A5)",
            va="top", fontsize=FS_S - 0.3, linespacing=1.2)

    ds, mesh = EXAMPLE
    # 4: one released run's per-draw accuracies (QAT, b = 5, seed 0) and its robustness AUC over σ ≤ 0.1
    x = x0 + 3 * step
    acc = _draws(root, f"E2-{ds}-n32-{mesh}-s0-qat-b5", mesh, 5)
    sig = [s for s in SIGMAS if s <= 0.1]
    per = [100 * np.asarray(acc[str(s)]) for s in sig]
    m = np.array([v.mean() for v in per])
    a4 = fig.add_axes([(x + 0.30) / W, 0.66 / H, (cw - 0.36) / W, 1.10 / H])
    a4.fill_between(sig, 0, m, color=P["blue_main"], alpha=0.10, lw=0)
    for s, v in zip(sig, per):
        a4.scatter(np.full(v.size, s), v, s=2.5, color=P["blue_secondary"], alpha=0.45, lw=0)
    a4.plot(sig, m, color=P["blue_main"], lw=1.1)
    a4.set_xlim(-0.004, 0.104), a4.set_ylim(0, 100)
    a4.set_xticks([0, 0.05, 0.1]), a4.set_xticklabels(["0", "0.05", "0.1"])
    a4.set_xlabel(r"$\sigma_n$ (rad)", fontsize=FS_S, labelpad=1)
    a4.set_ylabel("test acc. (%)", fontsize=FS_S, labelpad=1)
    a4.tick_params(labelsize=FS_S - 0.5, length=2, pad=1)
    a4.text(0.052, 30, "AUC", ha="center", fontsize=FS_S, color=P["blue_main"])
    ax.text(x, 0.30, "dots: 30 draws/σ (one run);\nline: mean; AUC = area/0.1", va="top", fontsize=FS_S - 0.3,
            linespacing=1.2)

    # 5: b* on seed means (F-MNIST, Clements), threshold T = FP32 − 1 pp, Δb* = b*_PTQ − b*_QAT
    x = x0 + 4 * step
    rows5, fp32 = fig2_data(load(root, "E1"), load(root, "E2"), ds, mesh)
    a5 = fig.add_axes([(x + 0.22) / W, 0.66 / H, (cw - 0.25) / W, 1.10 / H])
    bs = {}
    for name in ("PTQ", "QAT"):
        c, mk, ls = REGIMES[name]
        mean = rows5[name].mean(0)
        a5.plot(BITS, mean, color=c, marker=mk, ls=ls, lw=1.0, ms=2.6, label=name)
        bs[name] = b_star(dict(zip(BITS, mean)), fp32)
        a5.plot([bs[name]] * 2, [0, fp32 - 1], color=c, lw=0.6, ls=(0, (2, 1.5)))
    a5.axhline(fp32 - 1, color=P["gray"], lw=0.6, ls=(0, (1, 1.5)))
    a5.annotate("", (bs["QAT"], 30), (bs["PTQ"], 30),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=P["dark"], mutation_scale=5, shrinkA=0, shrinkB=0))
    a5.text((bs["PTQ"] + bs["QAT"]) / 2, 33, r"$\Delta b^*$", ha="center", va="bottom", fontsize=FS_S)
    a5.text(1.85, fp32 + 1, "T", ha="left", va="bottom", fontsize=FS_S, color=P["gray"])
    a5.set_xlim(1.7, 8.3), a5.set_ylim(0, 100), a5.set_xticks([2, 4, 6, 8])
    a5.set_xlabel("phase bits b", fontsize=FS_S, labelpad=1)
    a5.tick_params(labelsize=FS_S - 0.5, length=2, pad=1)
    a5.legend(fontsize=FS_S - 0.5, loc="lower right", handlelength=1.6, borderaxespad=0.1, frameon=True, framealpha=1,
              edgecolor="none")
    ax.text(x, 0.30, "T = FP32 − 1 pp; seed means\nover 10 paired seeds", va="top", fontsize=FS_S - 0.3,
            linespacing=1.2)
    return bs, fp32


def fig1(root):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.set_axis_off()
    panel_a(ax, fig)
    ax.plot([0.08, W - 0.08], [2.44, 2.44], color=P["neutral"], lw=0.6)
    bs, fp32 = panel_b(ax, fig, root)
    return fig, bs, fp32


def fig1_short():
    """Panel (a) only, without crosstalk boxes, for the 6-page conference version."""
    y_min, h_short = 2.46, 2.24
    fig = plt.figure(figsize=(W, h_short))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(y_min, y_min + h_short), ax.set_axis_off()
    panel_a(ax, fig, y_min=y_min, h_fig=h_short, include_crosstalk=False)
    return fig


def main(root):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, bs, fp32 = fig1(root)
    fig.savefig(OUT / "fig1.pdf", metadata={"CreationDate": None})  # byte-reproducible (MANIFEST.sha256)
    fig.savefig(OUT / "fig1.png", dpi=300)
    print(OUT / "fig1.pdf", f"inset b*: PTQ {bs['PTQ']:.2f}, QAT {bs['QAT']:.2f}, FP32 {fp32:.2f} %")


def main_short():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = fig1_short()
    fig.savefig(OUT / "fig1_short.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "fig1_short.png", dpi=300)
    print(OUT / "fig1_short.pdf")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--short":
        main_short()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle")
