"""FP32 W-space training and fine-tuning regimes, MASTER_PLAN §5.6–§5.7 and §7 provenance.

A checkpoint is a dict: kind ("wnet" | "net"), cfg, state (state_dict), metrics, provenance.
"""
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sim.mesh import alpha_index, wrap
from sim.model import WNet, Net, PHASE_KEYS, part_of
from sim.noise import iid, omega as make_omega, mismatch, crosstalk, precompensate
from sim.quant import grid, quantize, ste

REGIMES = ("ft", "qat", "nat", "qat_nat", "xt_qat", "xt_rand_qat", "qat_freeze", "qat_damp", "qat_soft")
QUANT_REGIMES = ("qat", "qat_nat", "xt_qat", "xt_rand_qat", "qat_freeze", "qat_damp", "qat_soft")
# E7 (H8) oscillation interventions, build rulings: freeze = snap phases to the grid and stop updating them for the last
# 20 % of epochs; damp = Nagel et al. 2022 dampening, loss + λ(t)·mean circ(p − Q(p))² with λ ramped linearly 0 → DAMP_MAX;
# soft = softmax rounding over levels at temperature τ (units of the grid step²), τ annealed 1 → 0.01 over the first 80 %,
# hard STE after. All three keep QAT's lr, epochs and grid.
OSC_FRAC, DAMP_MAX, TAU0, TAU1 = 0.8, 10.0, 1.0, 0.01
SIM = Path(__file__).resolve().parent
NOISE_SEED_OFFSET = 10 ** 9  # training-noise streams never collide with evaluation draws (§5.5)


def code_files():
    """Every source file a run's behaviour depends on: sim/*.py plus sweep.py and e0.py."""
    return sorted(SIM.glob("*.py")) + [f for f in (SIM.parent / "sweep.py", SIM.parent / "e0.py") if f.exists()]


def provenance(t0):
    h = hashlib.sha256()
    for f in code_files():
        h.update(f.name.encode())
        h.update(f.read_bytes())
    commit = os.environ.get("ONN_COMMIT")  # baked in at push time: Kaggle kernels have no git
    if commit is None:
        try:
            out = subprocess.run(["git", "-C", str(SIM), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
            commit = out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    return {"sim_sha256": h.hexdigest(), "git_commit": commit, "account": os.environ.get("ONN_ACCOUNT"),
            "kernel": os.environ.get("ONN_KERNEL"), "wall_s": time.time() - t0}


def save_run(ckpt, out_dir, run_id):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {k: ckpt[k] for k in ("kind", "cfg", "metrics", "provenance")}
    torch.save(ckpt["state"], out / f"{run_id}.pt")  # the .json marks a run done, so it is written last
    (out / f"{run_id}.json").write_text(json.dumps(meta, indent=1))


def net_from_ckpt(ckpt, kind):
    n = ckpt["cfg"]["n"]
    if ckpt["kind"] == "wnet":
        w = WNet(n)
        w.load_state_dict({k: v for k, v in ckpt["state"].items() if not k.startswith("cnn.")})  # E8: frozen CNN rides along
        return Net(kind, n).from_wnet(w)
    if ckpt["cfg"]["mesh"] != kind:
        raise ValueError(f"checkpoint is a {ckpt['cfg']['mesh']} net, not {kind}")
    net = Net(kind, n)
    net.load_state_dict(ckpt["state"])
    return net


def grid_levels(layer, cfg):
    """Levels per phase group of one layer. Data-dependent grids (kmeans, compand) are fitted per
    mesh: θ from that mesh's θ, φ from its φ and output screen; θ_Σ from the Σ phases."""
    b, kinds = cfg["b"], cfg["grid"]
    out = {}
    for m in "uv":
        for part, keys in (("theta", [f"{m}_theta"]), ("phi", [f"{m}_phi", f"{m}_screen"])):
            data = torch.cat([getattr(layer, k).detach().flatten() for k in keys])
            lv = (grid("compand", b, "theta", alpha=alpha_index(layer.kind, layer.n)) if kinds[part] == "compand_pai"
                  else grid(kinds[part], b, part, data=data))
            out.update({k: lv for k in keys})
    out["sigma"] = grid("compand" if kinds["theta"] == "compand_pai" else kinds["theta"], b, "theta", data=layer.sigma.detach())
    return out


@torch.no_grad()
def snap(net, cfg):
    """Replace every quantized phase by its trained program q(p) (in place; returns net). DECISIONS #29: a QAT-trained
    net only ever ran on q(p), so precompensation must target q(p); its latent p can sit anywhere in a DAC bin, and
    precompensating toward p moved up to 28 % of heaters a full step off q(p) (E4 A3/A6 as run)."""
    for layer in (net.l1, net.l2):
        for k, levels in grid_levels(layer, cfg).items():
            par = getattr(layer, k)
            par.copy_(quantize(par.double(), levels, True).to(par.dtype))
    return net


def _heaters(p, f):
    """Apply f(h, m) to each mesh m's heater vector h = [θ…, φ…] (the crosstalk order of sim.noise)."""
    for m in "uv":
        k = p[f"{m}_theta"].numel()
        h = f(torch.cat([p[f"{m}_theta"], p[f"{m}_phi"]]), m)
        p[f"{m}_theta"], p[f"{m}_phi"] = h[:k], h[k:]
    return p


def _circ(d):
    return torch.remainder(d + math.pi, 2 * math.pi) - math.pi


def soft_quantize(x, levels, tau):
    """Softmax-weighted circular mean of the levels, weights ∝ exp(−(d/step)²/τ); → nearest level as τ → 0."""
    lv = levels.to(x.dtype)
    step = (lv[..., 1:] - lv[..., :-1]).abs().min()
    d = _circ(x[..., None] - lv)
    w = torch.softmax(-(d / step) ** 2 / tau, -1)
    return x - (w * d).sum(-1)


def make_transform(levels=None, sigma=None, omega=None, precomp=None, gen=None, tau=None):
    """Phase hook for one layer, steps in physical order: precompensate (Ω_est) → quantize
    (STE) → crosstalk (Ω, or a callable drawing one per mesh) → additive Gaussian noise (float or per part)."""
    sig = sigma if sigma is None or isinstance(sigma, dict) else {"theta": sigma, "phi": sigma}

    def t(p):
        p = dict(p)
        if precomp is not None:  # with levels, the DAC grid is applied inside the Jacobi loop (owner Q1)
            q = (lambda m: lambda h: torch.cat([quantize(h[:len(h) // 2], levels[f"{m}_theta"], True),
                                                quantize(h[len(h) // 2:], levels[f"{m}_phi"], True)]))
            p = _heaters(p, lambda h, m: precompensate(h, precomp, quant=q(m) if levels is not None else None))
        if levels is not None:
            # circular for θ too: T is 2π-periodic in θ, and a precompensated θ program can wrap to ≈ 2π
            t_ = tau() if tau is not None else None  # E7 soft arm: soft rounding while τ is set, STE after
            p = {k: ste(v, levels[k], True) if t_ is None else soft_quantize(v, levels[k], t_) for k, v in p.items()}
        if omega is not None:  # a callable is drawn once per mesh: independent device draws
            p = _heaters(p, lambda h, m: crosstalk(h, omega() if callable(omega) else omega))
        if sig is not None:
            p = {k: iid(v, sig[part_of(k)], gen) if sig[part_of(k)] else v for k, v in p.items()}
        return p

    return t


def matched_xt_sigma(net, cfg):
    """σ of i.i.d. noise with the mean per-heater variance of the mismatch residual (Ω_est∘r·z)·φ
    of arm A5, computed from the starting phases (arm A6, §6 E4)."""
    o2 = make_omega(cfg["mesh"], cfg["n"], cfg["eps"]).to_dense() ** 2
    var = [cfg["r"] ** 2 * (o2 @ torch.cat([getattr(l, f"{m}_theta"), getattr(l, f"{m}_phi")]).detach().double() ** 2)
           for l in (net.l1, net.l2) for m in "uv"]
    return float(torch.cat(var).mean().sqrt())


def _project(net):
    with torch.no_grad():
        for layer in (net.l1, net.l2):
            for k in PHASE_KEYS:
                v = getattr(layer, k)
                v.copy_(v.clamp(0, math.pi) if part_of(k) == "theta" else wrap(v))


def _acc(fwd, x, y):
    with torch.no_grad():
        return (fwd(x).argmax(1) == y).float().mean().item()


def _fit(model, fwd, data, cfg, after_step=None, after_epoch=None, reg=None):
    """Adam, batch cfg['batch'], cosine schedule over all steps; returns mean train loss per epoch."""
    x, y = data["xtr"], data["ytr"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * math.ceil(len(y) / cfg["batch"]))
    losses = []
    for _ in range(cfg["epochs"]):
        tot = 0.0
        for idx in torch.randperm(len(y), generator=gen).split(cfg["batch"]):
            loss = F.cross_entropy(fwd(x[idx]), y[idx]) + (reg() if reg else 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if after_step:
                after_step()
            tot += loss.item() * len(idx)
        losses.append(tot / len(y))
        if after_epoch:
            after_epoch()
    return losses


def train_fp32(cfg, data):
    """W-space FP32 training of one seed (§5.3); the result is decomposed later per mesh."""
    t0 = time.time()
    cfg = dict(cfg, regime="fp32")
    torch.manual_seed(cfg["seed"])
    w = WNet(cfg["n"])
    with torch.no_grad():
        loss0 = F.cross_entropy(w(data["xtr"]), data["ytr"]).item()
    losses = _fit(w, w, data, cfg)
    return {"kind": "wnet", "cfg": cfg, "state": {k: v.detach().clone() for k, v in w.state_dict().items()},
            "metrics": {"loss0": loss0, "train_loss": losses, "val_acc": _acc(w, data["xval"], data["yval"])},
            "provenance": provenance(t0)}


def finetune(ckpt, regime, cfg, data):
    """Fine-tune the FP32 checkpoint of the same seed, decomposed into cfg['mesh'] (§5.6)."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
    t0 = time.time()
    cfg = dict(cfg, regime=regime)
    torch.manual_seed(cfg["seed"])
    net = net_from_ckpt(ckpt, cfg["mesh"])
    layers = (net.l1, net.l2)
    gen = torch.Generator().manual_seed(NOISE_SEED_OFFSET + cfg["seed"])
    quant = regime in QUANT_REGIMES
    levels = [grid_levels(l, cfg) if quant else None for l in layers]
    sigma = cfg["nat_sigma"] if regime in ("nat", "qat_nat") else None
    if sigma == "match_xt":
        sigma = matched_xt_sigma(net, cfg)
    est = make_omega(cfg["mesh"], cfg["n"], cfg["eps"]) if regime.startswith("xt") else None
    om = (lambda: mismatch(est, cfg["r"], gen)) if regime == "xt_rand_qat" else est
    total = cfg["epochs"] * math.ceil(len(data["ytr"]) / cfg["batch"])
    step = [0]
    frac = lambda: step[0] / total
    tau = (lambda: TAU0 * (TAU1 / TAU0) ** (frac() / OSC_FRAC) if frac() < OSC_FRAC else None) if regime == "qat_soft" else None
    train_t = tuple(make_transform(levels=lv, sigma=sigma, omega=om, gen=gen, tau=tau) for lv in levels)
    reg = None
    if regime == "qat_damp":
        reg = lambda: DAMP_MAX * frac() * torch.cat([_circ(getattr(l, k) - quantize(getattr(l, k).detach(), lv[k], True)).flatten() ** 2
                                                     for l, lv in zip(layers, levels) for k in PHASE_KEYS]).mean()
    val_t = tuple(make_transform(levels=lv, omega=est) for lv in levels)

    def qstate():
        return torch.cat([quantize(getattr(l, k).detach(), lv[k], True).flatten()
                          for l, lv in zip(layers, levels) for k in PHASE_KEYS])

    flips, step_flips, prev = [], [], [qstate() if quant else None]

    def after_step():
        step[0] += 1
        _project(net)
        if quant:
            q = qstate()
            step_flips.append((q != prev[0]).float().mean().item())
            prev[0] = q

    def after_epoch():
        if quant:
            flips.append(sum(step_flips) / len(step_flips) if step_flips else 0.0)
            step_flips.clear()
        if regime == "qat_freeze" and len(flips) == math.ceil(OSC_FRAC * cfg["epochs"]):
            with torch.no_grad():  # snap to the grid and stop training the phases (E7 freeze arm)
                for l, lv in zip(layers, levels):
                    for k in PHASE_KEYS:
                        getattr(l, k).copy_(quantize(getattr(l, k), lv[k], True))
                        getattr(l, k).requires_grad_(False)

    losses = _fit(net, lambda x: net(x, train_t), data, cfg, after_step, after_epoch, reg)
    return {"kind": "net", "cfg": cfg, "state": {k: v.detach().clone() for k, v in net.state_dict().items()},
            "metrics": {"train_loss": losses, "flip_rate": flips if quant else None, "nat_sigma_used": sigma,
                        "val_acc": _acc(lambda x: net(x, val_t), data["xval"], data["yval"])},
            "provenance": provenance(t0)}
