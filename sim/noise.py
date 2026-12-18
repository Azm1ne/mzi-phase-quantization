"""Phase noise and thermal crosstalk, MASTER_PLAN §5.5.

Heater vector order: [θ of every MZI, φ of every MZI], each in layout order (sim.mesh).
Output-screen phases and Σ attenuators are not in the crosstalk model (they sit in no
MZI column).
"""
import math

import torch

from sim.mesh import layout, wrap


def iid(phases, sigma, gen):
    return phases + sigma * torch.randn(phases.shape, generator=gen, dtype=phases.dtype)


def gamma(phases, sigma, gen):
    """θ̃ = (1 + δ)·θ, δ ~ N(0, σ²) per phase."""
    return phases * (1 + sigma * torch.randn(phases.shape, generator=gen, dtype=phases.dtype))


def omega(kind, n, eps, model="nn"):
    """Sparse (2K, 2K) crosstalk matrix, K = n(n−1)/2. Couples same-type heaters of MZIs in
    the same column: "nn" only vertical neighbours (Ω = ε); "decay" all of them with
    Ω = ε·exp(−(d−1)), d in MZI pitches."""
    if model not in ("nn", "decay"):
        raise ValueError(f"unknown crosstalk model {model!r}")
    rows, cols, vals, s0 = [], [], [], 0
    cols_ = layout(kind, n)
    k = sum(len(c) for c in cols_)
    for col in cols_:
        for a, ma in enumerate(col):
            for b, mb in enumerate(col):
                d = abs(mb - ma) // 2
                if d == 0 or (model == "nn" and d != 1):
                    continue
                v = eps * math.exp(-(d - 1))
                for off in (0, k):
                    rows.append(s0 + a + off)
                    cols.append(s0 + b + off)
                    vals.append(v)
        s0 += len(col)
    return torch.sparse_coo_tensor([rows, cols], vals, (2 * k, 2 * k), dtype=torch.float64,
                                   check_invariants=True).coalesce()


def mismatch(omega_est, r, gen):
    """Ω_true = Ω_est ∘ (1 + r·z), z ~ N(0, 1) per nonzero entry (one device draw)."""
    o = omega_est.coalesce()
    z = torch.randn(o.values().shape, generator=gen, dtype=o.values().dtype)
    return torch.sparse_coo_tensor(o.indices(), o.values() * (1 + r * z), o.shape, check_invariants=True).coalesce()


def crosstalk(programmed, om):
    """Realized heater phases: programmed + Ω·programmed."""
    return programmed + torch.sparse.mm(om.to(programmed.dtype), programmed[:, None]).squeeze(1)


def residual(prog, target, om):
    """Circular error of the realized heater phases crosstalk(prog, Ω) − target, in [−π, π)."""
    return torch.remainder(crosstalk(prog, om) - target + math.pi, 2 * math.pi) - math.pi


def precompensate(target, omega_est, iters=20, quant=None):
    """Jacobi: prog ← Q(wrap(target − Ω_est·prog)), Q = quant (the DAC grid, applied inside the loop:
    owner Q1, DECISIONS #23) or the identity. Heater power cannot be negative, so programs stay in
    [0, 2π). Near the wrap point an exact solution may not exist and Jacobi can settle into a
    period-2 cycle; the better of the last two iterates (smaller squared circular residual) is
    returned, so the result does not depend on the parity of `iters`."""
    om = omega_est.to(target.dtype)
    q = quant if quant is not None else (lambda h: h)
    prev, prog = None, q(target.clone())
    for _ in range(iters):
        prev, prog = prog, q(wrap(target - torch.sparse.mm(om, prog[:, None]).squeeze(1)))
    if prev is None:
        return prog
    res = lambda p: residual(p, target, om).pow(2).sum()
    return prog if res(prog) <= res(prev) else prev
