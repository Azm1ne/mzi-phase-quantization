"""Experiment grids (MASTER_PLAN §6) and the shard runner used inside Kaggle kernels.

    python sweep.py E2 --shard 0/8 --out /kaggle/working/results --data /kaggle/working/data

Each run writes results/<run_id>.json (cfg, metrics incl. test acc(σ), provenance) and .pt.
A fine-tune loads its FP32 checkpoint (`fp32_from`, an E1 run) from --out or a --fp32 input folder
(the E1 outputs, attached as a Kaggle dataset). Only P1 may train a missing one.
"""
import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import torch

from sim.evaluate import matched_iid_accuracy, mc_accuracy, precomp_residual, SIGMAS
from sim.noise import omega as make_omega
from sim.train import (REGIMES, QUANT_REGIMES, train_fp32, finetune, net_from_ckpt, grid_levels, save_run, provenance, snap,
                       matched_xt_sigma)

DRAWS = 30
BITS = tuple(range(2, 9))
PTQ_BITS_X = tuple(range(6, 11))  # E3x eval-only; b > 8 is outside the QAT/NAT range BITS
SEEDS = tuple(range(10))
MESHES = ("clements", "reck")
DATASETS = ("mnist", "fmnist")
EPS = (0.01, 0.03, 0.05, 0.1)
# §5.7: one lr per family, picked in P1 and recorded in DECISIONS.md. None blocks launch.
LR = {"fp32": 3e-3, "qat": 3e-3, "nat": 3e-3}  # P1: fp32 #19, qat #21, nat #22 (val at σ = 0.02)
FAMILY = {"fp32": "fp32", "ft": "nat", "nat": "nat", "qat": "qat", "qat_nat": "qat", "xt_qat": "qat", "xt_rand_qat": "qat",
          "qat_freeze": "qat", "qat_damp": "qat", "qat_soft": "qat"}
GRID_KINDS = {"theta": {"eps", "eps_lit", "evs", "evs_anti", "roq", "kmeans", "compand", "compand_pai"},
              "phi": {"eps", "eps_lit", "evs", "roq", "kmeans", "compand"}}
EPS_GRID = {"theta": "eps", "phi": "eps"}
R_EVAL = (0.0, 0.1, 0.3)  # E4: Ω mismatch at evaluation, σ_n = 0 (§5.5, DECISIONS #23)
E4_ARM = {"xt_qat": ("a4", False), "xt_rand_qat": ("a5", False), "qat_nat": ("a6", True)}  # (arm, precompensated)


def sigma_q(b):
    """Per-phase-type rounding noise of the EPS grids: step/√12 (θ step π/(2^b−1), φ step 2π/2^b)."""
    return {"theta": math.pi / (2 ** b - 1) / math.sqrt(12), "phi": 2 * math.pi / 2 ** b / math.sqrt(12)}


def _fp32(exp, ds, n, seed, lr=None):
    return {"run_id": f"{exp}-{ds}-n{n}-s{seed}" + (f"-lr{lr:g}" if lr else ""), "exp": exp, "dataset": ds, "n": n,
            "seed": seed, "mesh": None, "regime": "fp32", "b": None, "grid": EPS_GRID, "nat_sigma": None,
            "eps": None, "r": None, "lr": lr, "epochs": 30, "batch": 256, "fp32_from": None}


def _ft(exp, ds, n, mesh, seed, regime, tag, **kw):
    r = {"run_id": f"{exp}-{ds}-n{n}-{mesh}-s{seed}-{tag}", "exp": exp, "dataset": ds, "n": n, "seed": seed,
         "mesh": mesh, "regime": regime, "b": None, "grid": EPS_GRID, "nat_sigma": None, "eps": None, "r": None,
         "lr": None, "epochs": 10, "batch": 256, "fp32_from": f"E1-{ds}-n{n}-s{seed}"}
    r.update(kw)
    return r


def _core(exp, ds, n, mesh, s):
    """FT control + QAT at every b (shared by E2 and E5)."""
    return [_ft(exp, ds, n, mesh, s, "ft", "ft")] + [_ft(exp, ds, n, mesh, s, "qat", f"qat-b{b}", b=b) for b in BITS]


def runs(exp):
    if exp == "P1":
        return runs("P1a") + runs("P1b")
    if exp == "P1a":  # FP32 lr pick
        return [_fp32("P1", "fmnist", 32, s, lr) for lr in (1e-3, 3e-3) for s in range(3)]
    if exp == "P1b":  # fine-tune lr picks: QAT at b = 4, NAT at σ = 0.02 (§5.7)
        lrs = (3e-4, 1e-3, 3e-3)
        return ([_ft("P1", "fmnist", 32, "clements", s, "qat", f"qat-b4-lr{lr:g}", b=4, lr=lr) for lr in lrs for s in range(3)]
                + [_ft("P1", "fmnist", 32, "clements", s, "nat", f"nat-0.02-lr{lr:g}", nat_sigma=0.02, lr=lr)
                   for lr in lrs for s in range(3)])
    if exp == "E1":
        return [_fp32("E1", ds, n, s) for ds in DATASETS for n in (16, 32, 64) for s in SEEDS]
    if exp == "E2":
        out = []
        for ds in DATASETS:
            for mesh in MESHES:
                for s in SEEDS:
                    out += _core("E2", ds, 32, mesh, s)
                    out += [_ft("E2", ds, 32, mesh, s, "nat", f"nat-{sg:g}", nat_sigma=sg) for sg in (0.02, 0.05)]
                    out += [_ft("E2", ds, 32, mesh, s, "nat", f"natq-b{b}", nat_sigma=sigma_q(b)) for b in range(3, 9)]
                    out += [_ft("E2", ds, 32, mesh, s, "qat_nat", f"qatnat-b{b}", b=b, nat_sigma=0.02) for b in BITS]
        return out
    if exp == "E3":  # QAT on a full EVS DAC, θ heater aligned or anti-aligned (PTQ grids are eval-only)
        grids = {"evs": {"theta": "evs", "phi": "evs"}, "evsanti": {"theta": "evs_anti", "phi": "evs"}}
        return [_ft("E3", "fmnist", 32, "clements", s, "qat", f"{g}-b{b}", b=b, grid=grids[g])
                for g in grids for b in range(3, 7) for s in SEEDS]
    if exp == "E3p":  # E3's PTQ part: eval-only, the E1 nets under each grid setting (eps/eps is E1 itself)
        grids = {"litth": ("eps_lit", "eps"), "evsphi": ("eps", "evs"), "evs": ("evs", "evs"),
                 "evsanti": ("evs_anti", "evs"), "kmeans": ("kmeans", "kmeans"), "compand": ("compand", "compand"),
                 "roq": ("roq", "roq")}
        return [dict(_fp32("E3p", "fmnist", 32, s), run_id=f"E3p-fmnist-n32-s{s}-{g}", regime="ptq",
                     grid={"theta": t, "phi": f}, epochs=None, batch=None, fp32_from=f"E1-fmnist-n32-s{s}")
                for g, (t, f) in grids.items() for s in SEEDS]
    if exp == "E3x":  # H5 size follow-up (owner: option a): same-machine PTQ at b = 6..10 (EPS b* is 7.82, so b <= 8 censors)
        grids = {"eps": ("eps", "eps"), "litth": ("eps_lit", "eps"), "evsphi": ("eps", "evs"), "evs": ("evs", "evs"),
                 "evsanti": ("evs_anti", "evs"), "evseps": ("evs", "eps"),  # evseps: H5c(ii) aligned-EVS θ with EPS φ
                 "kmeans": ("kmeans", "kmeans"), "compand": ("compand", "compand"), "roq": ("roq", "roq"),
                 "haar": ("compand_pai", "eps")}  # haar: per-MZI Pai-law compander on θ (DECISIONS #27c), EPS φ
        out = [dict(_fp32("E3x", "fmnist", 32, s), run_id=f"E3x-fmnist-n32-s{s}-{g}", regime="ptq",
                    grid={"theta": t, "phi": f}, epochs=None, batch=None, fp32_from=f"E1-fmnist-n32-s{s}", bits=PTQ_BITS_X)
               for g, (t, f) in grids.items() for s in SEEDS]
        # QAT falsifier: anti-aligned reached no b* <= 6 in E3, so one more bit
        return out + [_ft("E3x", "fmnist", 32, "clements", s, "qat", "evsanti-b7", b=7,
                          grid={"theta": "evs_anti", "phi": "evs"}) for s in SEEDS]
    if exp == "E4":  # arms A4–A6 are fine-tunes; A1–A3 are eval-only on E2 checkpoints
        def arms(mesh, b, e, s):
            return [_ft("E4", "fmnist", 32, mesh, s, "xt_qat", f"a4-b{b}-e{e:g}", b=b, eps=e),
                    _ft("E4", "fmnist", 32, mesh, s, "xt_rand_qat", f"a5-b{b}-e{e:g}", b=b, eps=e, r=0.3),
                    _ft("E4", "fmnist", 32, mesh, s, "qat_nat", f"a6-b{b}-e{e:g}", b=b, eps=e, r=0.3, nat_sigma="match_xt")]
        out = [x for b in (3, 4, 6) for e in EPS for s in SEEDS for x in arms("clements", b, e, s)]
        return out + [x for b in (3, 4, 6) for s in SEEDS for x in arms("reck", b, 0.03, s)]
    if exp == "E6":  # H6: per-MZI mixed-precision PTQ (eval-only on E1 nets), DECISIONS #27b; sim/mixed.py
        return [dict(_fp32("E6", ds, 32, s), run_id=f"E6-{ds}-n32-clements-s{s}-{a}-B{B}", regime="mixed", mesh="clements",
                     epochs=None, batch=None, fp32_from=f"E1-{ds}-n32-s{s}", alloc=a, budget=B)
                for ds in DATASETS for B in (4, 5) for a in ("uniform", "random", "sens", "alpha") for s in SEEDS]
    if exp == "E8f":  # E8 FP32: CNN + photonic head trained jointly on GPU (DECISIONS #12), then PTQ-evaluated like E1
        return [_fp32("E8f", "cifar10", 64, s) for s in SEEDS]
    if exp == "E8":  # E8 head runs (CPU): N = 64 × {C, R} × [FT, QAT × 7, QAT+NAT × 3] × 10 seeds (DECISIONS #11)
        return [x for mesh in MESHES for s in SEEDS
                for x in [_ft("E8", "cifar10", 64, mesh, s, "ft", "ft", fp32_from=f"E8f-cifar10-n64-s{s}")]
                + [_ft("E8", "cifar10", 64, mesh, s, "qat", f"qat-b{b}", b=b, fp32_from=f"E8f-cifar10-n64-s{s}") for b in BITS]
                # build ruling: QAT+NAT at b ∈ {3, 4, 6} (the E4 bit widths), σ = 0.02 as in E2
                + [_ft("E8", "cifar10", 64, mesh, s, "qat_nat", f"qatnat-b{b}", b=b, nat_sigma=0.02,
                       fp32_from=f"E8f-cifar10-n64-s{s}") for b in (3, 4, 6)]]
    if exp == "E7":  # H8 oscillation interventions; the control is E2's plain QAT at the same b and seed
        return [_ft("E7", "fmnist", 32, "clements", s, reg, f"{reg[4:]}-b{b}", b=b)
                for reg in ("qat_freeze", "qat_damp", "qat_soft") for b in (2, 3, 4) for s in SEEDS]
    if exp == "E4x":  # H4(i), DECISIONS #27a: eval-only, E4's cells; arms A2/A3/A6 under matched i.i.d. heater noise
        return [_ft("E4x", "fmnist", 32, mesh, s, "xt_iid", f"b{b}-e{e:g}", b=b, eps=e)
                for mesh, es in (("clements", EPS), ("reck", (0.03,))) for b in (3, 4, 6) for e in es for s in SEEDS]
    if exp == "E5":
        return [x for n in (16, 64) for mesh in MESHES for s in SEEDS for x in _core("E5", "fmnist", n, mesh, s)]
    raise ValueError(f"unknown experiment {exp!r}")


def validate(run):
    def need(ok, what):
        if not ok:
            raise ValueError(f"{run.get('run_id')}: {what}")
    need(run["regime"] in REGIMES + ("fp32", "ptq", "mixed", "xt_iid"), f"regime {run['regime']!r}")
    need(run["dataset"] in DATASETS + ("cifar10",), f"dataset {run['dataset']!r}")
    need(run["n"] in (16, 32, 64), f"n {run['n']}")
    need(run["seed"] in SEEDS, f"seed {run['seed']}")
    need(run["mesh"] in MESHES or (run["regime"] in ("fp32", "ptq") and run["mesh"] is None), f"mesh {run['mesh']!r}")
    need(run["regime"] != "mixed" or (run["mesh"] == "clements" and run["budget"] in (4, 5)), "E6 is Clements, budget 4 or 5")
    need(run["b"] is None or run["b"] in BITS, f"b {run['b']}")
    need(run["regime"] not in QUANT_REGIMES or run["b"] is not None, "quantized regime without b")
    need(all(run["grid"][p] in GRID_KINDS[p] for p in GRID_KINDS), f"grid {run['grid']}")
    need(run["eps"] is None or run["eps"] in EPS, f"eps {run['eps']}")
    need(run["r"] is None or run["r"] in (0.0, 0.1, 0.3), f"r {run['r']}")
    ns = run["nat_sigma"]
    need(ns is None or ns == "match_xt" or isinstance(ns, dict) or ns in (0.02, 0.05), f"nat_sigma {ns!r}")


def _lr(run):
    return run["lr"] if run["lr"] is not None else LR[FAMILY[run["regime"]]]


def ready(exp):
    """True when every run of exp has its learning rates (and its FP32 checkpoint's)."""
    return all((r["regime"] in ("ptq", "mixed", "xt_iid") or _lr(r) is not None) and (r["fp32_from"] is None or LR["fp32"] is not None)
               for r in runs(exp))


def _load(out, run_id):
    meta = json.loads((Path(out) / f"{run_id}.json").read_text())
    return dict(meta, state=torch.load(Path(out) / f"{run_id}.pt"))


def _find(key, out, dirs):
    """Folder holding <key>.json: --out first, else searched recursively under the input dirs (glob follows
    symlinks; Kaggle's dataset mount layout under /kaggle/input varies). Raises if absent."""
    if (Path(out) / f"{key}.json").exists():
        return Path(out)
    f = next((f for d in dirs for f in glob.glob(f"{glob.escape(str(d))}/**/{key}.json", recursive=True)), None)
    if f is None:
        top = {str(d): sorted(os.listdir(d))[:5] for d in dirs if os.path.isdir(d)}
        raise FileNotFoundError(f"{key}: checkpoint not in --out or under --fp32 {top}")
    return Path(f).parent


def _fp32_ckpt(run, out, data, cache, fp32_lr, fp32_dirs):
    key = run["fp32_from"]
    if key not in cache:
        try:
            src = _find(key, out, fp32_dirs)
        except FileNotFoundError:
            if run["exp"] != "P1":  # every other shard would silently retrain all of E1
                raise
            e1 = next(r for r in runs("E1") if r["run_id"] == key)
            execute(dict(e1, lr=fp32_lr if fp32_lr is not None else LR["fp32"]), out, data, cache, fp32_lr)
            src = Path(out)
        cache[key] = _load(src, key)
    return cache[key]


def _test(ck, cfg, data):
    """acc(σ) on the test set, DRAWS common-random-number draws per σ (§5.5, §5.8). A W-space checkpoint
    is evaluated in both meshes; quantized regimes at their own b and grid, the rest at FP and every b."""
    res = {}
    for mesh in (MESHES if ck["kind"] == "wnet" else (cfg["mesh"],)):
        net = net_from_ckpt(ck, mesh)
        bits = [cfg["b"]] if cfg["regime"] in QUANT_REGIMES else ["fp", *cfg.get("bits", BITS)]
        res[mesh] = {}
        for b in bits:
            lv = None if b == "fp" else tuple(grid_levels(l, dict(cfg, b=b)) for l in (net.l1, net.l2))
            acc = mc_accuracy(net, data["xte"], data["yte"], SIGMAS, DRAWS, levels=lv)
            res[mesh][str(b)] = {str(s): a for s, a in acc.items()}
    return res


def _xt_test(net, cfg, data, precomp):
    """E4 acc under Ω_true = Ω_est∘(1 + r·z) for each r in R_EVAL (DRAWS device draws, σ_n = 0) at the run's
    b and grid; a precompensated arm also logs its program's residual (owner Q1)."""
    lv = tuple(grid_levels(l, cfg) for l in (net.l1, net.l2))
    est = make_omega(cfg["mesh"], cfg["n"], cfg["eps"])
    res = {str(r): mc_accuracy(net, data["xte"], data["yte"], (0.0,), DRAWS, levels=lv, omega_est=est, r=r,
                               precomp=precomp)[0.0] for r in R_EVAL}
    return dict(res, residual=precomp_residual(net, lv, est)) if precomp else res


def _e4_test(ck, fp, cfg, out, fp32_dirs, data):
    """The run's own arm; an A4 run also evaluates the eval-only arms on the same mesh, seed, b and ε (§6 E4):
    A1 PTQ of the FP32 net, A2 the same precompensated, A3 the E2 QAT net precompensated."""
    arm, precomp = E4_ARM[cfg["regime"]]
    mesh = cfg["mesh"]
    res = {arm: _xt_test(net_from_ckpt(ck, mesh), cfg, data, precomp)}
    if arm == "a4":
        ptq = net_from_ckpt(fp, mesh)
        key = f"E2-{cfg['dataset']}-n{cfg['n']}-{mesh}-s{cfg['seed']}-qat-b{cfg['b']}"
        e2 = net_from_ckpt(_load(_find(key, out, fp32_dirs), key), mesh)
        res.update(a1=_xt_test(ptq, cfg, data, False), a2=_xt_test(ptq, cfg, data, True),
                   a3=_xt_test(e2, cfg, data, True))
    return res


def execute(run, out, data, cache, fp32_lr=None, fp32_dirs=()):
    """Run one config unless its result exists. Returns "done" or "skipped"."""
    out = Path(out)
    if (out / f"{run['run_id']}.json").exists():
        return "skipped"
    if run["regime"] == "ptq":  # eval-only (E3p): the FP32 W-net under the run's grid, both meshes, every b
        t0, fp = time.time(), _fp32_ckpt(run, out, data, cache, fp32_lr, fp32_dirs)
        ck = dict(fp, cfg=run, metrics={"test": _test(fp, run, data)}, provenance=provenance(t0))
        save_run(ck, out, run["run_id"])
        return "done"
    if run["regime"] == "xt_iid":  # E4x: A2 (FP32 net), A3 (E2 QAT net), A6 (E4 net) under i.i.d. noise at the residual's σ
        t0, fp = time.time(), _fp32_ckpt(run, out, data, cache, fp32_lr, fp32_dirs)
        mesh, s, b, e = run["mesh"], run["seed"], run["b"], run["eps"]
        n = run["n"]
        e2k, a6k = f"E2-fmnist-n{n}-{mesh}-s{s}-qat-b{b}", f"E4-fmnist-n{n}-{mesh}-s{s}-a6-b{b}-e{e:g}"
        # DECISIONS #29: QAT-trained arms are precompensated toward their trained program q(p); A2 (PTQ) targets p
        nets = {"a2": net_from_ckpt(fp, mesh), "a3": snap(net_from_ckpt(_load(_find(e2k, out, fp32_dirs), e2k), mesh), run),
                "a6": snap(net_from_ckpt(_load(_find(a6k, out, fp32_dirs), a6k), mesh), run)}
        est = make_omega(mesh, run["n"], e)
        res = {}
        for a, net in nets.items():
            lv = tuple(grid_levels(l, run) for l in (net.l1, net.l2))
            res[a] = {}
            for i, r in enumerate((0.1, 0.3)):
                sg = matched_xt_sigma(net, dict(run, r=r))
                res[a][str(r)] = {"sigma": sg, "acc": matched_iid_accuracy(net, data["xte"], data["yte"], sg, lv, est, DRAWS, i)}
        xt = {a: _xt_test(nets[a], run, data, True) for a in ("a3", "a6")}  # E4's residual-crosstalk eval, q(p) target
        ck = dict(fp, cfg=run, metrics={"test": res, "xt": xt}, provenance=provenance(t0))
        save_run(ck, out, run["run_id"])
        return "done"
    if run["regime"] == "mixed":  # E6 eval-only: allocate bits per MZI, PTQ the FP32 net, σ = 0 test accuracy
        from scipy.stats import spearmanr
        from sim.mixed import bits_for, mixed_levels, sensitivity
        t0, fp = time.time(), _fp32_ckpt(run, out, data, cache, fp32_lr, fp32_dirs)
        net = net_from_ckpt(fp, "clements")
        sk = ("sens", run["fp32_from"])
        if sk not in cache and run["alloc"] in ("sens", "random"):
            cache[sk] = sensitivity(net, data["xval"][:2000], data["yval"][:2000])
        bits = bits_for(run["alloc"], run["budget"], run["n"], cache.get(sk), run["seed"])
        acc = mc_accuracy(net, data["xte"], data["yte"], (0.0,), 1, levels=mixed_levels(net, bits, run["budget"]))
        alloc = {"mean_bits": float(bits.double().mean()), "hist": torch.bincount(bits, minlength=9).tolist()}
        if sk in cache:
            from sim.mesh import alpha_index
            a = alpha_index("clements", run["n"]).repeat(4)
            alloc["spearman_sens_alpha"] = float(spearmanr(cache[sk].clamp(min=0).sum(1), a)[0])
        ck = dict(fp, cfg=run, metrics={"test": {"clements": {str(run["budget"]): {"0.0": acc[0.0]}}}, "alloc": alloc},
                  provenance=provenance(t0))
        save_run(ck, out, run["run_id"])
        return "done"
    cfg = dict(run, lr=_lr(run))
    if cfg["dataset"] == "cifar10":  # E8: `data` holds images; the head sees the frozen CNN's features
        from sim.cifar import cnn_from_ckpt, features, train_joint
        if cfg["regime"] == "fp32":
            ck, feats = train_joint(cfg, data)
            ck["metrics"]["test"] = _test(ck, cfg, feats)
            save_run(ck, out, run["run_id"])
            return "done"
        fk = ("feat", run["fp32_from"])
        if fk not in cache:
            cache[fk] = features(cnn_from_ckpt(_fp32_ckpt(run, out, data, cache, fp32_lr, fp32_dirs)), data)
        data = cache[fk]
    if cfg["regime"] == "fp32":
        ck = train_fp32(cfg, data)
    else:
        fp = _fp32_ckpt(run, out, data, cache, fp32_lr, fp32_dirs)
        ck = finetune(fp, cfg["regime"], cfg, data)
    ck["metrics"]["test"] = (_e4_test(ck, fp, cfg, out, fp32_dirs, data) if run["exp"] == "E4"
                             else _test(ck, cfg, data))
    save_run(ck, out, run["run_id"])
    return "done"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--fp32", action="append", default=[], help="folder with E1 .json/.pt (repeatable)")
    ap.add_argument("--wall", type=float, default=10.5, help="hours; no new run starts after this (12 h kill)")
    ap.add_argument("--ids", default="", help="comma-separated run_ids: run only these (top-up of runs a wall cut)")
    a = ap.parse_args(argv)
    t0 = time.time()
    if not ready(a.exp):
        raise SystemExit(f"{a.exp}: learning rates not set (P1 → DECISIONS.md → sweep.LR)")
    i, k = map(int, a.shard.split("/"))
    todo = runs(a.exp)
    if a.ids:
        ids = set(a.ids.split(","))
        if ids - {r["run_id"] for r in todo}:
            raise SystemExit(f"{a.exp}: unknown run_ids {sorted(ids - {r['run_id'] for r in todo})}")
        todo = [r for r in todo if r["run_id"] in ids]
    from sim.data import load
    cache, data = {}, {}
    for run in todo[i::k]:
        if time.time() - t0 >= a.wall * 3600:
            print(f"wall budget {a.wall} h reached; not starting {run['run_id']} or later", flush=True)
            break
        validate(run)
        key = (run["dataset"], run["n"])
        if key not in data:
            if run["dataset"] == "cifar10":
                from sim.cifar import load_images
                data[key] = load_images(a.data)
            else:
                data[key] = load(run["dataset"], run["n"], a.data)
        print(run["run_id"], execute(run, a.out, data[key], cache, fp32_dirs=a.fp32), flush=True)


if __name__ == "__main__":
    main()
