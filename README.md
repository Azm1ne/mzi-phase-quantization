<h1 align="center">Phase Quantization in MZI-Mesh Optical Neural Networks</h1>

<h3 align="center">
How many phase bits does quantization-aware training save?<br>
Simulator, released runs and figures, reproducible byte for byte
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.15 CPU">
  <img src="https://img.shields.io/badge/tests-218%20passed-1A7F37" alt="218 tests passed">
  <img src="https://img.shields.io/badge/released%20runs-2%2C669-0F4D92" alt="2,669 released runs">
  <img src="https://img.shields.io/badge/reproduction-byte--identical-42949E" alt="Byte-identical reproduction">
  <img src="https://img.shields.io/badge/code-MIT-0969DA" alt="Code: MIT">
  <img src="https://img.shields.io/badge/data%20%26%20figures-CC%20BY%204.0-8250DF" alt="Data and figures: CC BY 4.0">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#study-design">Study design</a> ·
  <a href="#the-simulated-system">Model</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-results">Reproduce</a> ·
  <a href="#provenance-and-integrity">Provenance</a> ·
  <a href="#scope-and-limitations">Limitations</a>
</p>

---

> [!NOTE]
> This repository accompanies a research manuscript. The paper reference is added on publication.
> Every number, table and figure in the paper can be regenerated from the files here.

<p align="center">
  <img src="paper/figs/fig1.png" width="920"
       alt="Methods overview: the simulated two-layer photonic network, the MZI cell, the Clements and Reck mesh layouts, the order in which phase errors are applied, and the five-step paired protocol">
</p>
<p align="center"><sub><b>Fig. 1.</b> (a) The simulated network and where phase errors enter. (b) The paired protocol:
one FP32 network per seed, every regime starts from it, accuracy is measured over paired noise draws, and the bit
requirement b* is compared between regimes.</sub></p>

## Overview

Optical neural networks built from meshes of Mach–Zehnder interferometers (MZIs) compute matrix–vector products as
light crosses a photonic chip. An $N$-mode mesh holds $N(N-1)/2$ MZIs plus an output screen, $N^2$ phase shifters in
all, and every phase shifter is driven by its own digital-to-analog converter (DAC). The phase bit width is therefore a
hardware cost repeated across the whole chip: it sets DAC power, area and calibration effort.

Recent designs pick 6 to 8 phase bits without a controlled comparison of the two ways to get there. This repository
measures, in simulation, how many phase bits are needed to stay within 1 percentage point (pp) of full-precision
accuracy when the trained phases are simply rounded (**post-training quantization, PTQ**), and when the network is
fine-tuned with the quantizer in the loop (**quantization-aware training, QAT**), on both universal mesh layouts.

### At a glance

| Dimension | Scope |
|:---|:---|
| Mesh layouts | Clements (rectangular) and Reck (triangular), decomposed exactly from the same trained matrix |
| Mesh sizes | $N$ = 16, 32, 64 |
| Tasks | MNIST and Fashion-MNIST (Fourier features); CIFAR-10 through a 64-mode photonic head on a CNN front end |
| Training regimes | PTQ, FT (epoch control), QAT, noise-aware training (NAT), QAT+NAT, crosstalk-aware QAT |
| Phase bit widths | $b$ = 2 to 8 (PTQ also 9 and 10 where 8 bits was not enough) |
| DAC grids | equal-phase (default) and nine alternatives, including the equal-voltage grid of a linear DAC |
| Phase noise | 9 levels, $\sigma_n$ = 0 to 0.21 rad, 30 paired draws per level |
| Thermal crosstalk | nearest-neighbour coupling $\varepsilon$ = 0.01 to 0.1, coupling-estimate mismatch $r$ = 0, 0.1, 0.3 |
| Statistics | 10 paired seeds per configuration, percentile bootstrap (10,000 resamples), Holm-corrected tests |
| Released runs | 2,669 run records, 2,667 checkpoints, 55 Kaggle kernels, about 168 h of summed run time |

## Main results

> [!IMPORTANT]
> **QAT saves about 2 phase bits on the mesh-only networks and about 3 on the CIFAR-10 head.**
> Against PTQ of an equally trained network, QAT needs 1.85 to 2.70 fewer bits on MNIST and Fashion-MNIST and
> 3.15 to 3.43 fewer on CIFAR-10. In whole bits, QAT needs at most 6 where PTQ needs 7 to 9.

The bit requirement $b^*$ is the bit width at which the seed-mean accuracy reaches FP32 − 1 pp and stays there,
interpolated between integer bit widths. The saving compares QAT with **PTQ of the FT network**, which received the
same 10 extra training epochs without the quantizer, so that extra training is not credited to QAT. This epoch-matched
baseline was added after the data were in (post hoc); the pre-registered comparison against PTQ of the original
network gives 2.07 to 3.72 bits.

| Dataset | $N$ | Mesh | PTQ | PTQ (FT net) | QAT | Saving, 95 % CI | Whole bits |
|:---|:---:|:---|---:|---:|---:|:---:|:---:|
| MNIST | 32 | Clements | 6.93 | 6.85 | 4.68 | **2.17** [2.10, 2.24] | 7 → 5 |
| MNIST | 32 | Reck | 7.45 | 6.91 | 4.70 | **2.21** [2.15, 2.27] | 7 → 5 |
| Fashion-MNIST | 16 | Clements | 7.86 | 7.64 | 5.79 | **1.85** [1.69, 1.97] | 8 → 6 |
| Fashion-MNIST | 16 | Reck | 7.93 | 7.73 | 5.78 | **1.96** [1.75, 2.10] | 8 → 6 |
| Fashion-MNIST | 32 | Clements | 7.82 | 7.50 | 5.53 | **1.96** [1.70, 2.19] | 8 → 6 |
| Fashion-MNIST | 32 | Reck | 8.18 † | 7.83 | 5.76 | **2.06** [1.79, 2.30] | 8 → 6 |
| Fashion-MNIST | 64 | Clements | 7.90 | 7.67 | 5.09 | **2.59** [2.41, 2.73] | 8 → 6 |
| Fashion-MNIST | 64 | Reck | 7.95 | 7.72 | 5.02 | **2.70** [2.50, 2.87] | 8 → 6 |
| CIFAR-10 head | 64 | Clements | 7.26 | 7.15 | 4.00 | **3.15** [2.77, 3.45] | 8 → 4 |
| CIFAR-10 head | 64 | Reck | 7.76 | 7.47 | 4.04 | **3.43** [3.19, 3.59] | 8 → 5 |

<sub>PTQ, PTQ (FT net) and QAT give b* in bits; the saving is PTQ (FT net) minus QAT; whole bits (PTQ (FT net) → QAT)
are the smallest integer b that reaches the threshold and stays there (post hoc). † PTQ evaluated up to b = 10 for this configuration (experiment E3x), because 8 bits did not reach the
threshold. Every regime, NAT and QAT+NAT included, is in Table II (`paper/figs/table2.tex`); per-hypothesis tables
with tests are in `results/ONN_report.md`.</sub>

<p align="center">
  <img src="paper/figs/fig2.png" width="860"
       alt="Test accuracy against phase bits for PTQ, PTQ of the fine-tuned network, QAT and QAT+NAT on MNIST and Fashion-MNIST, both meshes, N = 32">
</p>
<p align="center"><sub><b>Fig. 2.</b> Test accuracy without phase noise against phase bits, N = 32. QAT (blue)
reaches the dotted FP32 − 1 pp threshold about two bits before either PTQ baseline (red). Bands: 95 % bootstrap CI
over 10 seeds.</sub></p>

**What else the runs show**

- **Mesh layout matters little.** The saving differs between Clements and Reck by 0.03 to 0.12 bit on the mesh-only
  networks, every interval including zero; on CIFAR-10 Reck saves slightly more (+0.28 [0.003, 0.57] bit, post hoc).
- **The saving grows with mesh size** on Fashion-MNIST (post hoc): 1.85 → 1.96 → 2.59 bits on Clements and
  1.96 → 2.06 → 2.70 on Reck for $N$ = 16, 32, 64. The growth comes from QAT needing fewer bits at larger $N$.
- **PTQ follows one noise law.** For $b \ge 4$, PTQ accuracy across every bit width and noise level collapses onto a
  single curve in the effective rms phase error $\sigma_\mathrm{eff}$ (held-out $R^2$ = 0.993 to 0.999, residuals
  within 0.2 bit). QAT does not: at $b$ = 4 it sits 58 to 71 pp above that curve.
- **A real DAC grid gives the same picture.** On the equal-voltage grid that a linear DAC produces on a thermo-optic
  phase shifter (one configuration, post hoc comparison), QAT needs 5.81 [5.68, 5.92] bits (6 whole bits) and PTQ 8.40
  (9 whole bits).
- **Training through randomized crosstalk is the best defense at low bit width.** With a 30 % error in the coupling
  estimate, QAT through a coupling redrawn in every forward pass beats QAT+NAT with matched noise by 7.9 to 51.5 pp at
  $b \le 4$ (Clements).

<p align="center">
  <img src="paper/figs/fig7.png" width="860"
       alt="(a) Bit requirement against mesh size for PTQ and QAT with bit widths chosen in prior work; (b) relative DAC switching power against bit width">
</p>
<p align="center"><sub><b>Fig. 7.</b> (a) b* against mesh size beside the bit widths chosen in prior work. (b) DAC
switching power relative to 8 bits under the cited model P ∝ 2<sup>b</sup>/(b + 1); an implication, not a measurement,
and it applies only to phases that are reprogrammed.</sub></p>

<details>
<summary><b>More figures: the noise law, QAT against the PTQ curve, grid choice, crosstalk</b></summary>
<br>

<table>
  <tr>
    <td width="50%" align="center">
      <a href="paper/figs/fig3.png"><img src="paper/figs/fig3.png" alt="PTQ accuracy against effective phase error"></a><br>
      <sub><b>Fig. 3.</b> PTQ accuracy against σ<sub>eff</sub> for every b and noise level. Isotonic fit on
      b ∈ {4, 6, 8}; the held-out b ∈ {5, 7} fall on it.</sub>
    </td>
    <td width="50%" align="center">
      <a href="paper/figs/fig6.png"><img src="paper/figs/fig6.png" alt="QAT networks against the PTQ accuracy curve"></a><br>
      <sub><b>Fig. 6.</b> QAT networks placed on the PTQ σ<sub>eff</sub> curve. They sit far above it while
      quantization error dominates and rejoin it as injected noise grows.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="paper/figs/fig4.png"><img src="paper/figs/fig4.png" alt="Grid choice"></a><br>
      <sub><b>Fig. 4.</b> Grid choice. (a) Haar phase statistics; (b) matrix-level gains of non-uniform grids;
      (c) network-level PTQ cost of nine grids against equal-phase.</sub>
    </td>
    <td width="50%" align="center">
      <a href="paper/figs/fig5.png"><img src="paper/figs/fig5.png" alt="Thermal crosstalk"></a><br>
      <sub><b>Fig. 5.</b> Thermal crosstalk with a 30 % coupling-estimate mismatch: four defenses at b = 3, 4, 6.
      ★: randomized-coupling QAT and QAT+NAT differ (Holm p &lt; 0.05).</sub>
    </td>
  </tr>
</table>

</details>

## Study design

Every network is trained once in full precision, mapped exactly onto both meshes, and only then quantized or
fine-tuned. All regimes of a seed start from the same checkpoint and are evaluated on the same random noise draws,
so every comparison is paired.

```mermaid
flowchart TB
    subgraph PREP["1 · Train once, map exactly"]
        direction LR
        D["Datasets<br/>MNIST, F-MNIST: FFT features<br/>CIFAR-10: CNN features"] --> T["FP32 training<br/>unconstrained complex W<br/>30 epochs · 10 seeds"] --> S["Exact mapping<br/>SVD, then Clements and<br/>Reck meshes in float64"]
    end
    subgraph REG["2 · Every regime starts from the same checkpoint"]
        direction LR
        P["PTQ<br/>round the<br/>trained phases"]
        F["FT, then PTQ<br/>10 epochs without<br/>the quantizer"]
        Q["QAT<br/>10 epochs, quantizer<br/>in the loop, STE"]
        N["NAT · QAT+NAT<br/>phase noise<br/>during training"]
        P ~~~ F ~~~ Q ~~~ N
    end
    subgraph MEAS["3 · Measure, paired"]
        direction LR
        E["Monte Carlo evaluation<br/>9 noise levels<br/>× 30 paired draws"] --> B["Bit requirement b*<br/>threshold<br/>FP32 − 1 pp"] --> O["Bit saving<br/>bootstrap<br/>95 % CI"]
    end
    PREP --> REG --> MEAS

    classDef data fill:#475569,stroke:#94A3B8,color:#FFFFFF,stroke-width:2px;
    classDef train fill:#272727,stroke:#767676,color:#FFFFFF,stroke-width:2px;
    classDef ptq fill:#B64342,stroke:#E9A6A1,color:#FFFFFF,stroke-width:2px;
    classDef ft fill:#767676,stroke:#CFCECE,color:#FFFFFF,stroke-width:2px;
    classDef qat fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef nat fill:#42949E,stroke:#8BCF8B,color:#FFFFFF,stroke-width:2px;
    classDef out fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    class D data;
    class T,S train;
    class P ptq;
    class F ft;
    class Q qat;
    class N nat;
    class E,B,O out;
    style PREP fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style REG fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style MEAS fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
```

The colours follow the figures: PTQ red, QAT blue, noise-aware regimes teal.

## The simulated system

Each MZI applies two 50:50 couplers and two phases, an internal $\theta \in [0, \pi]$ and an external
$\phi \in [0, 2\pi)$:

```math
T(\theta, \phi) = B \begin{pmatrix} e^{i\theta} & 0 \\ 0 & 1 \end{pmatrix} B \begin{pmatrix} e^{i\phi} & 0 \\ 0 & 1 \end{pmatrix},
\qquad B = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & i \\ i & 1 \end{pmatrix}
```

A photonic layer is a mesh, a column of attenuator MZIs and a second mesh, with a digital scale $s$ that is never
quantized:

```math
W = s\, U \operatorname{diag}(t)\, V^\dagger, \qquad t_k = \sin\!\left(\frac{\theta_{\Sigma,k}}{2}\right)
```

The network has two such layers, a modulus between them and an intensity read-out; the first ten outputs are the class
logits:

```math
\mathbf{z} = \tau \left| W_2 \left| W_1 \mathbf{x}_0 \right| \right|^2_{1:10}
```

Every phase is quantized: mesh $\theta$ and $\phi$, the output screen and the attenuators. Inputs, activations, $s$
and $\tau$ stay in FP32, so the study isolates phase precision. At evaluation the trained phases pass through these steps, in
this order:

```mermaid
flowchart LR
    C["Precompensate<br/>crosstalk runs only"] --> Q["Quantize Q<sub>b</sub><br/>on the DAC grid"] --> X["Crosstalk<br/>I + Ω<sub>true</sub>"] --> N["Phase noise<br/>σ<sub>n</sub>, 30 draws"] --> M["Test accuracy<br/>mesh forward pass"]

    classDef err fill:#B64342,stroke:#E9A6A1,color:#FFFFFF,stroke-width:2px;
    classDef opt fill:#475569,stroke:#94A3B8,color:#FFFFFF,stroke-width:2px,stroke-dasharray:5 4;
    classDef out fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    class C opt;
    class Q,X,N err;
    class M out;
    linkStyle default stroke:#8C959F,stroke-width:2px;
```

### Grids, effective phase error and the bit requirement

**Equal-phase grid (default).** External phases are periodic; internal and attenuator phases use the closed interval,
so both the cross and the bar state are exact levels:

```math
\phi_k = \frac{2\pi k}{2^b}, \qquad \theta_k = \frac{\pi k}{2^b - 1}, \qquad k = 0, \dots, 2^b - 1
```

**Equal-voltage grid.** A thermo-optic phase grows with the square of the heater voltage, so a linear $b$-bit voltage
DAC gives levels that crowd at small phases:

```math
\theta_k = \pi \left(\frac{k}{2^b - 1}\right)^2, \qquad \phi_k = 2\pi \left(\frac{k}{2^b}\right)^2
```

Nine grid settings besides equal-phase were evaluated under PTQ: equal-voltage on $\phi$, on $\theta$ or on both, with
the internal-phase heater aligned or on the opposite arm; the literature grid that spreads $\theta$ over $[0, 2\pi]$;
$k$-means; ROQ's voltage grid; a compander matched to the empirical phase density; and a per-MZI compander matched to
the Haar phase law. They live in `sim/quant.py`.

**Effective phase error.** Rounding to a grid of step $\Delta$ leaves an error with standard deviation
$\sigma_q = \Delta/\sqrt{12}$. Combining both phase types with injected noise gives one rms error over all $P$ phases:

```math
\sigma_\mathrm{eff}(b, \sigma_n) = \sqrt{\frac{P_\theta\, \sigma_{q,\theta}^2 + P_\phi\, \sigma_{q,\phi}^2}{P} + \sigma_n^2}
```

**Bit requirement.** With $\bar a(b)$ the seed-mean accuracy without phase noise and the threshold
$T = \bar a_\mathrm{FP32} - 1$ pp, take the smallest integer $b$ with $\bar a(b') \ge T$ for every
$b' \ge b$ and interpolate from $b - 1$:

```math
b^* = b - 1 + \frac{T - \bar a(b-1)}{\bar a(b) - \bar a(b-1)}
```

The saving's 95 % interval is a percentile bootstrap: 10,000 resamples of the 10 seeds, the same seeds for every regime
of a configuration, with $b^*$ recomputed from each resample's curves. A resample that never reaches $T$ counts as
$+\infty$, so an interval end shown as "> 8" means more than 2.5 % of resamples were censored. Other paired differences
use a mean with a 95 % $t$ interval and an exact Wilcoxon signed-rank test, Holm-corrected within each hypothesis family
(`sim/stats.py`).

## Experiments

Each experiment is a list of run configurations, defined in a few lines by `runs(exp)` in `sweep.py`. Fine-tunes start
from the FP32 checkpoints of E1 (or E8f for CIFAR-10), so the experiments form a small dependency graph:

```mermaid
flowchart LR
    P1["P1 · pilot<br/>learning rates"]
    E0["E0 · matrix level<br/>Haar unitaries, no training"]
    E1["E1 · FP32 networks<br/>MNIST, F-MNIST<br/>N = 16, 32, 64"]
    E2["E2 · core grid<br/>N = 32, all regimes"]
    E5["E5 · mesh size<br/>F-MNIST, N = 16, 64"]
    E3["E3 · E3p · E3x<br/>DAC grids"]
    E4["E4 · E4x<br/>thermal crosstalk"]
    E6["E6 · mixed precision<br/>not in the paper"]
    E7["E7 · STE oscillation<br/>not in the paper"]
    E8f["E8f · CIFAR-10 FP32<br/>CNN + photonic head, GPU"]
    E8["E8 · CIFAR-10 head<br/>N = 64"]

    P1 --> E1
    E1 --> E2 & E5 & E3 & E4 & E6 & E7
    E2 -.->|"PTQ arms evaluated<br/>on E2 checkpoints"| E4
    E2 -.->|"plain-QAT control"| E7
    E8f --> E8

    classDef pre fill:#767676,stroke:#CFCECE,color:#FFFFFF,stroke-width:2px;
    classDef base fill:#272727,stroke:#767676,color:#FFFFFF,stroke-width:2px;
    classDef core fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef hw fill:#9A4D8E,stroke:#D2A8FF,color:#FFFFFF,stroke-width:2px;
    classDef extra fill:#475569,stroke:#94A3B8,color:#FFFFFF,stroke-width:2px,stroke-dasharray:5 4;
    class P1,E0 pre;
    class E1,E8f base;
    class E2,E5,E8 core;
    class E3,E4 hw;
    class E6,E7 extra;
    linkStyle default stroke:#8C959F,stroke-width:2px;
```

| Experiment | Question | Runs | Analysis |
|:---|:---|---:|:---|
| E0 | Do the meshes, the rounding-error law and the Haar phase statistics behave as predicted at the matrix level? | 2 | `analysis.e0_report` |
| P1 | Which learning rates? Chosen once on validation accuracy, then fixed everywhere | 24 | `analysis.p1_report` |
| E1 | FP32 networks: MNIST and Fashion-MNIST at $N$ = 16, 32, 64, 10 seeds | 63 | `analysis.e1_report` |
| E2 | Core grid at $N$ = 32: FT, QAT, NAT and QAT+NAT at $b$ = 2 to 8, both meshes, both datasets | 920 | `analysis.e2_report`, `analysis.h2_report` |
| E3p · E3 · E3x | DAC grids: PTQ under the alternative grids; QAT on the equal-voltage grid; PTQ extended to $b$ = 10 | 70 · 80 · 110 | `analysis.e3_report`, `analysis.e3x_report` |
| E4 · E4x | Thermal crosstalk with precompensation and an imperfect coupling estimate; matched i.i.d. control | 450 · 150 | `analysis.e4_report` |
| E5 | Mesh size: Fashion-MNIST at $N$ = 16 and 64 | 320 | `analysis.e2_report`, `analysis.h7_report` |
| E6 | Per-MZI mixed-precision PTQ at a fixed bit budget (not in the paper) | 160 | `analysis.e6_report` |
| E7 | STE oscillation: freezing, dampening and soft rounding at $b \le 4$ (not in the paper) | 90 | `analysis.e7_report` |
| E8f · E8 | CIFAR-10: CNN front end with a 64-mode photonic head; FT, QAT and QAT+NAT on the head | 10 · 220 | `analysis.e2_report` |

## Repository layout

```text
.
├── sim/                       simulator
│   ├── mesh.py                MZI meshes, exact Clements and Reck decomposition
│   ├── quant.py               phase quantizers and DAC grids
│   ├── noise.py               phase noise and thermal crosstalk
│   ├── model.py               Fourier features, photonic layers, the two-layer network
│   ├── train.py               FP32 training and every fine-tuning regime, run provenance
│   ├── evaluate.py            Monte Carlo evaluation with common random numbers
│   ├── stats.py               b*, bootstrap intervals, paired tests
│   ├── mixed.py               per-MZI mixed precision (E6)
│   ├── data.py                dataset splits
│   └── cifar.py               CIFAR-10 front end and photonic head (E8)
├── sweep.py                   every experiment as run configs, and the runner used inside each kernel
├── e0.py                      matrix-level checks (E0)
├── analysis/                  one report per experiment, the markdown report, the figures, post hoc analyses
├── tests/                     pytest suite, 218 tests
├── kernels/
│   ├── make_kernel.py         build a Kaggle kernel for one shard of an experiment
│   ├── run_kernel.py          push, poll and pull a kernel
│   └── executed/<kernel>/     the exact script each of the 55 kernels ran, its code hash and metadata
├── results_kaggle/<kernel>/   per-run JSON records, checkpoints (.pt) and the kernel log
├── results/                   experiment summaries (*_summary.json) and ONN_report.md
├── paper/figs/                Figs. 1–7 (PDF and PNG) and Table II (table2.tex)
├── MANIFEST.sha256            SHA-256 of every file
├── requirements.txt
├── LICENSE                    MIT (code)
└── LICENSE-DATA               CC BY 4.0 (results and figures)
```

<details>
<summary><b>Figure index</b></summary>
<br>

| Figure | What it shows | Files | Made by |
|:---:|:---|:---:|:---|
| 1 | Methods: simulated network, error chain, paired protocol | [PNG](paper/figs/fig1.png) · [PDF](paper/figs/fig1.pdf) | `analysis.figures` |
| 1 (short) | Fig. 1 for the 6-page version, without crosstalk | [PNG](paper/figs/fig1_short.png) · [PDF](paper/figs/fig1_short.pdf) | `analysis.fig1 --short` |
| 2 | Accuracy against phase bits, $N$ = 32 | [PNG](paper/figs/fig2.png) · [PDF](paper/figs/fig2.pdf) | `analysis.figures` |
| 3 | PTQ accuracy against the effective phase error | [PNG](paper/figs/fig3.png) · [PDF](paper/figs/fig3.pdf) | `analysis.figures` |
| 4 | Grid choice, matrix and network level | [PNG](paper/figs/fig4.png) · [PDF](paper/figs/fig4.pdf) | `analysis.figures` |
| 5 | Thermal crosstalk defenses | [PNG](paper/figs/fig5.png) · [PDF](paper/figs/fig5.pdf) | `analysis.figures` |
| 6 | QAT networks against the PTQ noise curve | [PNG](paper/figs/fig6.png) · [PDF](paper/figs/fig6.pdf) | `analysis.figures` |
| 7 | $b^*$ against mesh size; implied DAC switching power | [PNG](paper/figs/fig7.png) · [PDF](paper/figs/fig7.pdf) | `analysis.figures` |
| Table II | $b^*$ and robustness AUC for every regime | [LaTeX](paper/figs/table2.tex) | `analysis.figures` |

</details>

## Quick start

```bash
git clone <repository-url> mzi-phase-quantization
cd mzi-phase-quantization
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests/ -q -W error                    # 218 passed
```

Everything runs on a CPU. The datasets are not redistributed; the code downloads MNIST, Fashion-MNIST and CIFAR-10
from their original sources into `data/` on first use.

## Reproducing the results

There are three levels, from re-deriving every number in minutes to re-running the experiments on Kaggle.

```mermaid
flowchart TB
    subgraph L1["Level 1 · minutes · no training"]
        direction LR
        a1["Released run records"] --> a2["Re-run every analysis"] --> a3["sha256sum -c MANIFEST.sha256<br/>byte-identical files"]
    end
    subgraph L2["Level 2 · about a minute per run · CPU"]
        direction LR
        b1["Released FP32 checkpoint"] --> b2["sweep.py --ids RUN_ID"] --> b3["Compare with the<br/>released record"]
    end
    subgraph L3["Level 3 · hours · Kaggle"]
        direction LR
        c1["make_kernel.py"] --> c2["run_kernel.py"] --> c3["Fresh run records"]
    end
    L1 ~~~ L2 ~~~ L3

    classDef s1 fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    classDef s2 fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef s3 fill:#9A4D8E,stroke:#D2A8FF,color:#FFFFFF,stroke-width:2px;
    class a1,a2,a3 s1;
    class b1,b2,b3 s2;
    class c1,c2,c3 s3;
    style L1 fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style L2 fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style L3 fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
```

### Level 1: re-derive every number and figure from the released runs

```bash
export MPLBACKEND=Agg
for m in "e0_report" "e1_report" "e2_report results_kaggle E2" "e2_report results_kaggle E5" \
         "e2_report results_kaggle E8" "e3_report" "e3x_report" "e4_report" "e6_report" \
         "e7_report" "h2_report" "h7_report"; do
  set -- $m; python -m analysis.$1 ${2:-results_kaggle} $3
done
python -m analysis.md_report                     # results/ONN_report.md
python -m analysis.figures results_kaggle        # Figs. 1-7 and Table II
python -m analysis.fig1 --short                  # Fig. 1 of the 6-page version
sha256sum -c MANIFEST.sha256 --quiet && echo "all files identical"
```

With the versions in `requirements.txt`, every regenerated summary, the report, the table and the figures are
byte-identical to the released ones. Two post hoc analyses print their numbers instead of writing files:

```bash
python -m analysis.ft_matched results_kaggle      # QAT saving against PTQ of an equally trained network
python -m analysis.r1_reanalysis results_kaggle   # equal-voltage grid, uncensored PTQ cell, residual tests
```

`ft_matched` evaluates PTQ only up to $b$ = 8, so its Fashion-MNIST Reck $N$ = 32 PTQ value is censored;
`r1_reanalysis` gives the uncensored value from the $b$ = 6 to 10 sweep (E3x).

### Level 2: re-run one released run locally

Fine-tunes and evaluations start from released checkpoints, which `--fp32 results_kaggle` finds. For example, one
crosstalk evaluation (about a minute, including the one-time Fashion-MNIST download):

```bash
python sweep.py E4x --ids E4x-fmnist-n32-clements-s0-b3-e0.01 --out rerun --data data --fp32 results_kaggle
```

Compare `rerun/<run_id>.json` with `results_kaggle/onn-e4x-s0of2/results/<run_id>.json`; a run's ID is its file name.
On a different machine or torch version, expect float-level differences: this example agrees except for one test image
in one of 30 noise draws (0.01 pp). PTQ at $b$ = 7 to 8 is the most sensitive case: two Kaggle machines gave per-seed
PTQ accuracies up to 0.34 pp apart. Compare seed means, not single seeds.

### Level 3: re-run on Kaggle

```bash
python kernels/make_kernel.py E1 0 4 <your_kaggle_user>          # -> kernels/onn-e1-s0of4/
KAGGLE_API_TOKEN=~/.kaggle/<name>_token KAGGLE_OWNER=<your_kaggle_user> \
  python kernels/run_kernel.py kernels/onn-e1-s0of4
```

E0 and E1 need no inputs. Experiments that start from earlier checkpoints (E2 onwards) need those `.json` and `.pt`
files uploaded as a private Kaggle dataset and passed as
`make_kernel(exp, i, n, owner, fp32_dataset="<your_kaggle_user>/<dataset>")`; see
`kernels/executed/<kernel>/kernel-metadata.json` for the dataset each released kernel mounted.

`run_kernel.py` pushes only with token names listed in an untracked `kernels/accounts.json`, for example
`{"allowed": ["<name>"], "cpu_only": ["<name>"]}`; without it every push is refused. The released runs used Kaggle CPU
kernels (torch 2.11.0+cpu, Python 3.13, 2 threads; the first line of each log); the CIFAR-10 front end (E8f) was
trained on a Kaggle GPU.

## Provenance and integrity

```mermaid
flowchart TB
    subgraph RUN["Run · once per configuration, on Kaggle"]
        direction LR
        SRC["sim/ sources"] --> K["kernels/executed/<br/>run.py, sources<br/>embedded"] --> KG["Kaggle kernel<br/>CPU, 2 threads"] --> J["Run record + .pt<br/>cfg · metrics ·<br/>provenance"]
        SRC --> H["sim_sha256<br/>code hash"] --> J
    end
    subgraph DERIVE["Derive · anyone, in minutes"]
        direction LR
        A["analysis<br/>reports"] --> S["summaries<br/>ONN_report.md"] --> M["MANIFEST.sha256<br/>byte-identical"]
        F["analysis.figures<br/>paper/figs/"] --> M
    end
    RUN --> DERIVE

    classDef code fill:#272727,stroke:#767676,color:#FFFFFF,stroke-width:2px;
    classDef run fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef ana fill:#42949E,stroke:#8BCF8B,color:#FFFFFF,stroke-width:2px;
    classDef seal fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    class SRC,H,K code;
    class KG,J run;
    class A,S,F ana;
    class M seal;
    style RUN fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style DERIVE fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    linkStyle default stroke:#8C959F,stroke-width:2px;
```

Every run writes one JSON record next to its checkpoint. An abridged example:

```jsonc
{
  "kind": "net",
  "cfg": {"run_id": "E2-fmnist-n32-clements-s0-qat-b5", "exp": "E2", "dataset": "fmnist", "n": 32, "seed": 0,
          "mesh": "clements", "regime": "qat", "b": 5, "grid": {"theta": "eps", "phi": "eps"},
          "lr": 0.003, "epochs": 10, "batch": 256, "fp32_from": "E1-fmnist-n32-s0"},
  "metrics": {"train_loss": [/* 10 epochs */], "flip_rate": [/* 10 epochs */], "val_acc": 0.8518,
              "test": {"clements": {"5": {"0.0": [0.8476], "0.005": [/* 30 draws */], "0.21": [/* 30 draws */]}}}},
  "provenance": {"sim_sha256": "219e3d12…", "git_commit": "d3b459f7…", "account": "kaggle-user-01",
                 "kernel": "onn-e2-s2of6", "wall_s": 112.3}
}
```

- **`sim_sha256`** is the SHA-256 of the simulator sources shipped to the kernel; together with
  `kernels/executed/<kernel>/run.py` it is the public anchor for each run.
- **`git_commit`** refers to the private development history and is kept for the record.
- **Kaggle account names** are replaced by `kaggle-user-NN` everywhere: records, logs and kernel metadata.
- **`MANIFEST.sha256`** lists the SHA-256 of every file in the repository. Level 1 above regenerates the derived files
  and checks them against it.

## Scope and limitations

The results hold for the simulated system described above. In particular:

- **Simulation only.** Fabrication variation enters only as injected phase noise and crosstalk. Optical loss, DAC
  nonlinearity, coupler imbalance and per-device phase offsets or $V_\pi$ spread are not modelled. A QAT network adapts
  to the exact level positions, so a chip whose levels sit elsewhere may lose part of the saving unless the network is
  retrained for it or the DACs carry trim bits.
- **Only the phases are quantized.** Scales, the modulus between layers and the input encoding stay in FP32, so the bit
  widths are a lower bound on what a complete system needs.
- **Baselines.** The epoch-matched baseline was added post hoc and holds at QAT's budget of 10 epochs. The PTQ baseline
  is round-to-nearest; an optimized rounding such as AdaRound was not tested. The default grid is equal-phase; QAT on
  the equal-voltage grid was run in one configuration.
- **Threshold.** The saving depends on the 1 pp threshold fixed in advance: 2.03 to 2.52 bits at 2 pp, and about 1.5
  to 2.4 bits at 0.5 pp, on the mesh-only networks.
- **Crosstalk model.** Only nearest-neighbour heaters of the same type are coupled.
- **Scale.** $N \le 64$; the CIFAR-10 front end is small and overfits (73.6 % FP32 test accuracy). CIFAR-10 tests
  whether the saving holds for a photonic head on harder features, not state-of-the-art accuracy.
- **DAC power** is never measured. Fig. 7b applies a cited model as an implication only.

## Citation

The paper reference will be added here on publication. Until then, please cite this repository by its URL.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Released results and figures: CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
MNIST, Fashion-MNIST and CIFAR-10 are not redistributed; the code downloads them from their original sources under
their own terms.

---

<p align="center">
  <b>Train once → map exactly → quantize, or train with the quantizer → measure b* → compare, paired</b>
</p>
<p align="center">
  <sub>Every number in the paper traces to a run record in this repository.</sub>
</p>
