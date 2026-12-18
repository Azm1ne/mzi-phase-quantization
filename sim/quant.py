"""Phase quantizers (DAC grids), MASTER_PLAN §5.4. Levels are float64 phase values."""
import math

import numpy as np
import torch

PI, TWO_PI = math.pi, 2 * math.pi
_RANGE = {"theta": PI, "phi": TWO_PI}
ROQ_VMAX, ROQ_VPI = 10.8, 4.36  # ROQ (Gu et al., DATE 2020) l.167, 218: DAC range [0, 10.8 V], φ = π(v/v_π)²


def pai_pdf(theta, alpha):
    """Pai et al. 2018 Haar law for an internal phase: α·sin(θ/2)·cos^{2α−1}(θ/2) on [0, π]."""
    return alpha * torch.sin(theta / 2) * torch.cos(theta / 2) ** (2 * alpha - 1)


def grid(kind, b, part, data=None, alpha=None):
    """2^b levels (roq: only its valid codes). kind ∈ {eps, eps_lit, evs, evs_anti, roq, kmeans, compand};
    part ∈ {theta, phi}.

    kmeans needs `data`; compand needs `data` (KDE, Scott's rule) or `alpha` (Pai law;
    a tensor of α gives one level row per MZI, shape (P, 2^b)).
    """
    if part not in _RANGE:
        raise ValueError(f"part must be theta or phi, got {part!r}")
    L = 2 ** b
    k = torch.arange(L, dtype=torch.float64)
    if kind == "eps":
        return TWO_PI * k / L if part == "phi" else PI * (k / (L - 1))  # k/(L−1) keeps the endpoint exactly π
    if kind == "eps_lit":
        return TWO_PI * k / (L - 1)
    if kind == "evs":
        return TWO_PI * (k / L) ** 2 if part == "phi" else PI * (k / (L - 1)) ** 2
    if kind == "evs_anti":
        if part != "theta":
            raise ValueError("anti-aligned EVS is defined for θ only (§5.4)")
        return PI - PI * (k / (L - 1)) ** 2
    if kind == "roq":  # codes with φ ≥ 2π are wrap-clipped to 0 (ROQ eq. 4): they add no level
        v = ROQ_VMAX * k / (L - 1)
        return PI * (v[v < math.sqrt(2) * ROQ_VPI] / ROQ_VPI) ** 2
    if kind == "kmeans":
        return _kmeans(data.detach().double().flatten(), L)
    if kind == "compand":
        return _compand(L, _RANGE[part], data, alpha)
    raise ValueError(f"unknown grid kind {kind!r}")


def _kmeans(x, L, iters=50):
    c = torch.quantile(x, (torch.arange(L, dtype=x.dtype) + 0.5) / L)
    for _ in range(iters):
        idx = (x[:, None] - c).abs().argmin(1)
        s = torch.zeros(L, dtype=x.dtype).index_add_(0, idx, x)
        n = torch.bincount(idx, minlength=L).to(x.dtype)
        c = torch.where(n > 0, s / n.clamp(min=1), c)
    return c.sort().values


def _compand(L, hi, data, alpha):
    """Panter–Dite: levels at the (k+½)/L quantiles of the density ∝ p^{1/3}."""
    t = torch.linspace(0, hi, 8193, dtype=torch.float64)
    if alpha is not None:
        p = pai_pdf(t, torch.as_tensor(alpha, dtype=torch.float64)[..., None])
    else:
        from scipy.stats import gaussian_kde
        p = torch.from_numpy(gaussian_kde(data.detach().double().flatten().numpy())(t.numpy()))
    cdf = torch.cumulative_trapezoid(p.clamp(min=0) ** (1 / 3), t, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    cdf = (cdf / cdf[..., -1:]).numpy()
    q = (np.arange(L) + 0.5) / L
    rows = [np.interp(q, c, t.numpy()) for c in cdf.reshape(-1, cdf.shape[-1])]
    return torch.from_numpy(np.stack(rows)).reshape(*cdf.shape[:-1], L)


def quantize(x, levels, circular):
    """Nearest level (circular distance for φ). levels: (L,) or (..., P, L) broadcast to x."""
    lv = levels.to(x.dtype)
    d = x[..., None] - lv
    if circular:
        d = torch.remainder(d + PI, TWO_PI) - PI
    idx = d.abs().argmin(-1, keepdim=True)
    return torch.gather(lv.expand(*x.shape, lv.shape[-1]), -1, idx).squeeze(-1)


def ste(x, levels, circular):
    """Straight-through estimator: forward Q(x), backward identity."""
    return x + (quantize(x.detach(), levels, circular) - x).detach()
