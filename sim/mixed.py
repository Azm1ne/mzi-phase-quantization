"""E6 (H6): per-MZI mixed-precision PTQ on Clements (DECISIONS #27b; build rulings below).

- Unit: one MZI; its θ and φ share b ∈ [BMIN, BMAX]. Output screens and Σ phases stay at the budget's uniform b and are
  not counted in the budget (they are N per mesh, not N(N−1)/2).
- Budget: mean b over all MZIs of both layers and both meshes equals the budget exactly (an integer number of bits).
- Sensitivity (data-driven arm): central second difference of the validation loss of the FP32 net in each phase
  (δ = DELTA rad), clipped at 0; expected loss increase of quantizing an MZI at b ≈ ½ Σ_part s·step²/12 (EPS steps).
- Allocation: greedy marginal gain from BMIN (optimal for this separable convex cost), stopped at the exact budget.
- α arm (data-free): the same greedy with s = α + 1 (Pai index) for θ and φ. Random arm: a random permutation of the
  sensitivity arm's bits (same histogram and budget, placement only). Uniform arm: every MZI at the budget.
"""
import heapq
import math

import torch
import torch.nn.functional as F

from sim.mesh import alpha_index
from sim.quant import grid

BMIN, BMAX, DELTA = 2, 8, 0.05
KEYS = [(j, m) for j in (1, 2) for m in "uv"]


def _qvar(b):
    return (math.pi / (2 ** b - 1)) ** 2 / 12, (2 * math.pi / 2 ** b) ** 2 / 12


def sensitivity(net, x, y, delta=DELTA):
    """(sum over meshes of P, 2) curvature of the loss in θ and φ of each MZI, in KEYS order."""
    rows = []
    with torch.no_grad():
        loss = lambda: F.cross_entropy(net(x), y).item()
        l0 = loss()
        for j, m in KEYS:
            layer = getattr(net, f"l{j}")
            s = torch.zeros(getattr(layer, f"{m}_theta").numel(), 2, dtype=torch.float64)
            for c, part in enumerate(("theta", "phi")):
                p = getattr(layer, f"{m}_{part}")
                for i in range(p.numel()):
                    v = p[i].item()
                    p[i] = v + delta
                    a = loss()
                    p[i] = v - delta
                    b = loss()
                    p[i] = v
                    s[i, c] = (a + b - 2 * l0) / delta ** 2
            rows.append(s)
    return torch.cat(rows)


def allocate(s, budget):
    """Bits per MZI (int tensor), mean exactly `budget`, from curvature s (P, 2) by greedy marginal gain."""
    s = s.clamp(min=0).tolist()
    cost = lambda i, b: 0.5 * (s[i][0] * _qvar(b)[0] + s[i][1] * _qvar(b)[1])
    bits = [BMIN] * len(s)
    heap = [(-(cost(i, BMIN) - cost(i, BMIN + 1)), i) for i in range(len(s))]
    heapq.heapify(heap)
    for _ in range(round((budget - BMIN) * len(s))):
        _, i = heapq.heappop(heap)
        bits[i] += 1
        if bits[i] < BMAX:
            heapq.heappush(heap, (-(cost(i, bits[i]) - cost(i, bits[i] + 1)), i))
    return torch.tensor(bits)


def bits_for(alloc, budget, n, sens=None, seed=0):
    p = 4 * n * (n - 1) // 2
    if alloc == "uniform":
        return torch.full((p,), budget)
    if alloc == "alpha":
        a = alpha_index("clements", n).double().repeat(4) + 1
        return allocate(torch.stack([a, a], 1), budget)
    b = allocate(sens, budget)
    if alloc == "sens":
        return b
    if alloc == "random":
        return b[torch.randperm(p, generator=torch.Generator().manual_seed(seed))]
    raise ValueError(f"unknown allocator {alloc!r}")


def _pad(lv):  # equal-length rows for quantize's (P, L) form; repeated levels change nothing
    return lv[torch.arange(2 ** BMAX) % len(lv)]


def mixed_levels(net, bits, budget):
    """(layer-1 levels, layer-2 levels) with per-MZI rows for θ and φ."""
    rows = {(b, part): _pad(grid("eps", b, part)) for b in range(BMIN, BMAX + 1) for part in ("theta", "phi")}
    out, k = ({}, {}), 0
    for j, m in KEYS:
        layer = getattr(net, f"l{j}")
        pmzi = getattr(layer, f"{m}_theta").numel()
        bb = bits[k:k + pmzi].tolist()
        k += pmzi
        lv = out[j - 1]
        for part in ("theta", "phi"):
            lv[f"{m}_{part}"] = torch.stack([rows[(b, part)] for b in bb])
        lv[f"{m}_screen"] = grid("eps", budget, "phi")
        lv["sigma"] = grid("eps", budget, "theta")
    return out
