"""Monte Carlo evaluation, MASTER_PLAN §5.5 (common random numbers) and §5.8."""
import math

import torch

from sim.model import PHASE_KEYS
from sim.noise import iid, gamma, mismatch, residual
from sim.train import make_transform

CRN_BASE = 10 ** 6
DEVICE_BASE = 2 * 10 ** 6  # crosstalk-mismatch device draws: their own stream, so phase noise stays paired
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.21)  # §5.5; j = index in this grid


def crn_generator(j, d):
    """Draw d at σ index j: seed 10⁶ + 1000·j + d, identical for every model (§5.5)."""
    return torch.Generator().manual_seed(CRN_BASE + 1000 * j + d)


def device_generator(d):
    """Device draw d (crosstalk mismatch z): same device for every σ, independent of phase noise."""
    return torch.Generator().manual_seed(DEVICE_BASE + d)


def eval_transform(levels, sigma, gen, noise="iid", omega_est=None, r=0.0, precomp=False, dgen=None):
    """One layer's evaluation hook: [precompensate with Ω_est] → quantize → crosstalk with
    Ω_true = Ω_est∘(1 + r·z) (one device draw per mesh, from dgen) → phase noise from gen."""
    om = None
    if omega_est is not None:
        if r > 0 and dgen is None:
            raise ValueError("mismatch r > 0 needs a device generator (dgen)")
        om = (lambda: mismatch(omega_est, r, dgen)) if r > 0 else omega_est
    base = make_transform(levels=levels, omega=om, precomp=omega_est if precomp else None)
    f = {"iid": iid, "gamma": gamma}[noise]

    def t(p):
        p = base(p)
        return {k: f(v, sigma, gen) for k, v in p.items()} if sigma > 0 else p

    return t


def mc_accuracy(net, x, y, sigmas, draws=30, levels=None, noise="iid", omega_est=None, r=0.0, precomp=False):
    """{σ: [accuracy per draw]}; a single draw when nothing is random. levels: (layer1, layer2).
    σ must be on the §5.5 grid: its index there (not in `sigmas`) fixes the draws."""
    lv = levels if levels is not None else (None, None)
    out = {}
    with torch.no_grad():
        for s in sigmas:
            if s not in SIGMAS:
                raise ValueError(f"σ = {s} is not on the §5.5 grid {SIGMAS}")
            j = SIGMAS.index(s)
            random = s > 0 or (omega_est is not None and r > 0)
            accs = []
            for d in range(draws if random else 1):
                gen, dgen = crn_generator(j, d), device_generator(d)
                ts = tuple(eval_transform(l, s, gen, noise, omega_est, r, precomp, dgen) for l in lv)
                accs.append((net(x, ts).argmax(1) == y).float().mean().item())
            out[s] = accs
    return out


def precomp_residual(net, levels, omega_est):
    """Residual of the quantized precompensated program (owner Q1): circular error of the heater phases
    realized under Ω_est against the trained phases, over both layers and meshes. {"rms", "max"} in rad;
    with a perfect solve it is the DAC rounding error alone."""
    errs = []
    with torch.no_grad():
        for layer, lv in zip((net.l1, net.l2), levels):
            p = {k: getattr(layer, k).detach() for k in PHASE_KEYS}
            q = make_transform(levels=lv, precomp=omega_est)(p)
            for m in "uv":
                cat = lambda d: torch.cat([d[f"{m}_theta"], d[f"{m}_phi"]]).double()
                errs.append(residual(cat(q), cat(p), omega_est).abs())
    e = torch.cat(errs)
    return {"rms": e.pow(2).mean().sqrt().item(), "max": e.max().item()}


def matrix_error(U_hat, U):
    """E = ‖Û − U‖_F/√N and fidelity F = |Tr(U†Û)|²/N²."""
    n = U.shape[0]
    E = (torch.linalg.norm(U_hat - U) / math.sqrt(n)).item()
    F = (torch.abs(torch.trace(U.conj().T @ U_hat)) ** 2 / n ** 2).item()
    return E, F


def matched_iid_accuracy(net, x, y, sigma, levels, omega_est, draws=30, stream=0):
    """H4(i) control (E4x): perfect precompensation (Ω_true = Ω_est), then i.i.d. Gaussian noise σ on the heater phases
    θ and φ only (the phases crosstalk acts on). Draw d uses seed 3·10⁶ + 1000·stream + d, disjoint from the §5.5 CRN
    grid, so every arm evaluated with the same stream sees the same noise."""
    accs = []
    with torch.no_grad():
        for d in range(draws):
            gen = torch.Generator().manual_seed(3 * 10 ** 6 + 1000 * stream + d)

            def mk(lv):
                base = make_transform(levels=lv, omega=omega_est, precomp=omega_est)
                return lambda p: {k: iid(v, sigma, gen) if k[2:] in ("theta", "phi") else v for k, v in base(p).items()}

            accs.append((net(x, tuple(mk(l) for l in levels)).argmax(1) == y).float().mean().item())
    return accs
