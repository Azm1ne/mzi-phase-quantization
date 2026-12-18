"""MZI meshes, MASTER_PLAN §5.2.

T(θ, φ) = B·diag(e^{iθ}, 1)·B·diag(e^{iφ}, 1), B = (1/√2)[[1, i], [i, 1]];
θ ∈ [0, π] (θ = 0 is the cross state), φ ∈ [0, 2π). A mesh is a list of columns
of mode pairs (m, m+1); light passes column 0 first, then the output phase screen.
Phases are flat tensors in layout order (column by column, pairs ascending).
"""
import math
from functools import lru_cache

import torch

TWO_PI = 2 * math.pi


def wrap(x):
    """Map phases into [0, 2π); remainder alone can return 2π for tiny negatives."""
    w = torch.remainder(x, TWO_PI)
    return torch.where(w >= TWO_PI, w - TWO_PI, w)


def mzi(theta, phi):
    """(..., 2, 2) transfer matrix, closed form i·e^{iθ/2}[[e^{iφ}s, c], [e^{iφ}c, −s]]."""
    e = torch.exp(1j * phi)
    s = torch.sin(theta / 2).to(e.dtype)
    c = torch.cos(theta / 2).to(e.dtype)
    g = (1j * torch.exp(1j * theta / 2))[..., None, None]
    return g * torch.stack([torch.stack([e * s, c], -1), torch.stack([e * c, -s], -1)], -2)


def layout(kind, n):
    """Columns of mode pairs m (acting on modes m, m+1); m ≡ column (mod 2)."""
    if kind == "clements":
        cols = [list(range(c % 2, n - 1, 2)) for c in range(n)]
    elif kind == "reck":
        cols = [list(range(c % 2, min(c, 2 * n - 4 - c) + 1, 2)) for c in range(2 * n - 3)]
    else:
        raise ValueError(f"unknown mesh kind {kind!r}")
    return [c for c in cols if c]


@lru_cache(maxsize=None)
def _col_index(kind, n):
    out, i = [], 0
    for col in layout(kind, n):
        out.append((i, i + len(col), torch.tensor(col)))
        i += len(col)
    return tuple(out)


def build_unitary(kind, n, theta, phi, screen):
    """U = diag(e^{i·screen}) · (columns applied in light order). Differentiable."""
    T = mzi(theta, phi)
    U = torch.eye(n, dtype=T.dtype)
    for i, j, m in _col_index(kind, n):
        t = T[i:j]
        a, b = U[m], U[m + 1]
        top = t[:, 0, 0, None] * a + t[:, 0, 1, None] * b
        bot = t[:, 1, 0, None] * a + t[:, 1, 1, None] * b
        U = U.index_copy(0, m, top).index_copy(0, m + 1, bot)
    return torch.exp(1j * screen).to(U.dtype)[:, None] * U


def decompose(kind, U):
    """Exact (θ, φ, screen) with build_unitary(kind, n, θ, φ, screen) = U, in complex128.

    Reck: null rows bottom-up by right-multiplying T⁻¹ (Reck et al. 1994).
    Clements: alternate right/left nulling, then move the left MZIs through the
    diagonal using T⁻¹(θ,φ)·diag(e^{iψ1}, e^{iψ2}) = diag(e^{iδ1}, e^{iδ2})·T(θ, ψ1−ψ2),
    δ1 = π − θ − φ + ψ2, δ2 = π − θ + ψ2 (Clements et al. 2016).
    """
    U = U.to(torch.complex128).clone()
    n = U.shape[0]
    right, left = [], []

    def null_right(r, m):  # U ← U·T⁻¹ on columns (m, m+1), zeroing U[r, m]
        a, b = U[r, m], U[r, m + 1]
        th, ph = 2 * torch.atan2(b.abs(), a.abs()), torch.angle(-a * b.conj())
        U[:, m:m + 2] = U[:, m:m + 2] @ mzi(th, ph).conj().T
        right.append((m, th, ph))

    def null_left(r, c):  # U ← T·U on rows (r−1, r), zeroing U[r, c]
        a, b = U[r - 1, c], U[r, c]
        th, ph = 2 * torch.atan2(a.abs(), b.abs()), torch.angle(b * a.conj())
        U[r - 1:r + 1, :] = mzi(th, ph) @ U[r - 1:r + 1, :]
        left.append((r - 1, th, ph))

    if kind == "reck":
        for r in range(n - 1, 0, -1):
            for m in range(r):
                null_right(r, m)
    elif kind == "clements":
        for i in range(n - 1):
            for j in range(i + 1):
                if i % 2 == 0:
                    null_right(n - 1 - j, i - j)
                else:
                    null_left(n + j - i - 1, j)
    else:
        raise ValueError(f"unknown mesh kind {kind!r}")

    psi = torch.angle(torch.diagonal(U)).clone()
    moved = []
    for m, th, ph in reversed(left):
        p1, p2 = psi[m].clone(), psi[m + 1].clone()
        moved.append((m, th, p1 - p2))
        psi[m], psi[m + 1] = math.pi - th - ph + p2, math.pi - th + p2

    # Schedule the light-order sequence into the layout's slots (earliest legal column).
    slot = {(c, m): k for k, (c, m) in enumerate((c, m) for c, col in enumerate(layout(kind, n)) for m in col)}
    theta = torch.full((len(slot),), float("nan"), dtype=torch.float64)
    phi = theta.clone()
    last = [-1] * n
    for m, th, ph in right + moved:
        c = max(last[m], last[m + 1]) + 1
        c += (c - m) % 2
        last[m] = last[m + 1] = c
        k = slot[(c, m)]
        assert torch.isnan(theta[k]), f"slot {(c, m)} filled twice"
        theta[k], phi[k] = th, ph
    assert not torch.isnan(theta).any(), "decomposition left layout slots empty"
    return theta, wrap(phi), wrap(psi)


def alpha_index(kind, n):
    """Pai et al. 2018 sensitivity index α = |I| + |O| − N − 1 per MZI (layout order): the numbers of
    input and output ports that can reach / be reached from the MZI."""
    cols = layout(kind, n)

    def reach(m, order):
        s = {m, m + 1}
        for c in order:
            for mm in cols[c]:
                if mm in s or mm + 1 in s:
                    s |= {mm, mm + 1}
        return len(s)

    return torch.tensor([reach(m, range(c + 1, len(cols))) + reach(m, range(c - 1, -1, -1)) - n - 1
                         for c, col in enumerate(cols) for m in col])
