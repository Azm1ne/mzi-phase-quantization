"""FFT features, photonic layers and the two-layer network, MASTER_PLAN §5.1 and §5.3.

Layer: W = s·U·diag(t)·V†, t = sin(θ_Σ/2); U and V† are meshes; s is a digital FP32
scalar (trained, never quantized). Network: x₀ → W₁ → |·| → W₂ → τ·|y[0:10]|².
"""
import math
from functools import lru_cache

import torch
from torch import nn

from sim.mesh import build_unitary, decompose

PHASE_KEYS = ("u_theta", "u_phi", "u_screen", "v_theta", "v_phi", "v_screen", "sigma")
N_CLASSES = 10


def part_of(key):
    """Which grid a phase group uses: θ-type (closed [0, π]) or φ-type (circular)."""
    return "theta" if key.endswith("theta") or key == "sigma" else "phi"


def freq_order(h, w, n):
    """The n lowest-|k| frequencies (ky, kx) of an fftshift-ed h×w spectrum, ties by (ky, kx)."""
    ks = [(ky, kx) for ky in range(-(h // 2), h - h // 2) for kx in range(-(w // 2), w - w // 2)]
    return sorted(ks, key=lambda k: (math.hypot(*k), k[0], k[1]))[:n]


@lru_cache(maxsize=None)
def _freq_index(h, w, n):
    return torch.tensor([(ky + h // 2) * w + kx + w // 2 for ky, kx in freq_order(h, w, n)])


def fft_features(img, n):
    """(..., H, W) images → (B, n) complex64 features, unit L2 norm per sample."""
    h, w = img.shape[-2:]
    F = torch.fft.fftshift(torch.fft.fft2(img.reshape(-1, h, w).float()), dim=(-2, -1))
    f = F.reshape(-1, h * w)[:, _freq_index(h, w, n)].to(torch.complex64)
    return f / f.abs().pow(2).sum(1, keepdim=True).sqrt()


def _cn(n):
    return ((torch.randn(n, n) + 1j * torch.randn(n, n)) / math.sqrt(2 * n)).to(torch.complex64)


def _logits(y, tau):
    return tau * y[:, :N_CLASSES].abs().pow(2)


class PhotonicLinear(nn.Module):
    def __init__(self, kind, n):
        super().__init__()
        self.kind, self.n = kind, n
        k = n * (n - 1) // 2
        for m in "uv":
            setattr(self, f"{m}_theta", nn.Parameter(torch.zeros(k)))
            setattr(self, f"{m}_phi", nn.Parameter(torch.zeros(k)))
            setattr(self, f"{m}_screen", nn.Parameter(torch.zeros(n)))
        self.sigma = nn.Parameter(torch.full((n,), math.pi))
        self.s = nn.Parameter(torch.ones(()))

    @torch.no_grad()
    def from_W(self, W):
        """Exact realization of W: SVD, singular values normalized by the largest (→ s)."""
        U, S, Vh = torch.linalg.svd(W.detach().to(torch.complex128))
        for m, M in (("u", U), ("v", Vh)):
            for name, val in zip(("theta", "phi", "screen"), decompose(self.kind, M)):
                getattr(self, f"{m}_{name}").copy_(val)
        self.s.copy_(S[0])
        self.sigma.copy_(2 * torch.arcsin((S / S[0]).clamp(0, 1)))
        return self

    def forward(self, x, transform=None):
        """transform: dict of the PHASE_KEYS tensors → dict (quantization / noise hook)."""
        p = {k: getattr(self, k) for k in PHASE_KEYS}
        if transform is not None:
            p = transform(p)
        U = build_unitary(self.kind, self.n, p["u_theta"], p["u_phi"], p["u_screen"])
        Vh = build_unitary(self.kind, self.n, p["v_theta"], p["v_phi"], p["v_screen"])
        return self.s * ((x @ Vh.T) * torch.sin(p["sigma"] / 2)) @ U.T


class WNet(nn.Module):
    """FP32 W-space network (unconstrained complex W, init CN(0, 1/N))."""

    def __init__(self, n):
        super().__init__()
        if n < N_CLASSES:
            raise ValueError(f"n must be ≥ {N_CLASSES}")
        self.n = n
        self.W1, self.W2 = nn.Parameter(_cn(n)), nn.Parameter(_cn(n))
        self.tau = nn.Parameter(torch.tensor(float(n)))

    def forward(self, x):
        return _logits((x @ self.W1.T).abs().to(x.dtype) @ self.W2.T, self.tau)


class Net(nn.Module):
    """Two photonic layers of one mesh kind; the same function as the WNet it came from."""

    def __init__(self, kind, n):
        super().__init__()
        if n < N_CLASSES:
            raise ValueError(f"n must be ≥ {N_CLASSES}")
        self.l1, self.l2 = PhotonicLinear(kind, n), PhotonicLinear(kind, n)
        self.tau = nn.Parameter(torch.tensor(float(n)))

    @torch.no_grad()
    def from_wnet(self, wnet):
        self.l1.from_W(wnet.W1)
        self.l2.from_W(wnet.W2)
        self.tau.copy_(wnet.tau)
        return self

    def forward(self, x, transform=None):
        """transform: one hook for both layers, or a (layer1, layer2) pair."""
        t1, t2 = transform if isinstance(transform, (tuple, list)) else (transform, transform)
        return _logits(self.l2(self.l1(x, t1).abs().to(x.dtype), t2), self.tau)
