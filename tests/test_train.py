import json
import math
import torch
import pytest
from sim.model import WNet, Net, PHASE_KEYS, part_of
from sim.quant import grid
from sim.train import train_fp32, finetune, net_from_ckpt, make_transform, grid_levels, save_run
from sim.data import split_indices

N = 16


@pytest.fixture(scope="module")
def data():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(640, N, generator=g) + 1j * torch.randn(640, N, generator=g)
    x = (x / x.abs().pow(2).sum(1, keepdim=True).sqrt()).to(torch.complex64)
    torch.manual_seed(123)
    with torch.no_grad():
        y = WNet(N)(x).argmax(1)  # teacher labels: learnable by construction
    return {"xtr": x[:512], "ytr": y[:512], "xval": x[512:], "yval": y[512:]}


def cfg(**kw):
    base = {"n": N, "seed": 0, "lr": 3e-3, "epochs": 1, "batch": 32, "mesh": "clements",
            "b": 3, "grid": {"theta": "eps", "phi": "eps"}}
    base.update(kw)
    return base


@pytest.fixture(scope="module")
def fp32(data):
    return train_fp32(cfg(epochs=2), data)


def test_fp32_smoke_lowers_loss(fp32):
    m = fp32["metrics"]
    assert m["train_loss"][-1] < m["loss0"]
    assert 0 <= m["val_acc"] <= 1


def test_fp32_is_deterministic(data, fp32):
    again = train_fp32(cfg(epochs=2), data)
    assert torch.equal(again["state"]["W1"], fp32["state"]["W1"])


@pytest.mark.parametrize("kind", ["clements", "reck"])
def test_net_from_ckpt_matches_wnet(data, fp32, kind):
    w = WNet(N)
    w.load_state_dict(fp32["state"])
    net = net_from_ckpt(fp32, kind)
    ref = w(data["xval"])
    assert (net(data["xval"]) - ref).abs().max() < 1e-5 * ref.abs().max()


def test_qat_forward_phases_on_grid_and_ranges(data, fp32):
    ck = finetune(fp32, "qat", cfg(), data)
    net = net_from_ckpt(ck, "clements")
    for layer in (net.l1, net.l2):
        lv = grid_levels(layer, ck["cfg"])
        p = make_transform(levels=lv)({k: getattr(layer, k) for k in PHASE_KEYS})
        for k in PHASE_KEYS:
            assert torch.isin(p[k].detach(), lv[k].to(p[k].dtype)).all(), k
        for k in PHASE_KEYS:
            v = getattr(layer, k)
            if part_of(k) == "theta":
                assert v.min() >= 0 and v.max() <= math.pi
            else:
                assert v.min() >= 0 and v.max() < 2 * math.pi
    fr = ck["metrics"]["flip_rate"]
    assert len(fr) == 1 and 0 <= fr[0] <= 1


@pytest.mark.parametrize("regime,extra", [("ft", {}), ("nat", {"nat_sigma": 0.02}), ("qat_nat", {"nat_sigma": 0.02}),
                                          ("xt_qat", {"eps": 0.03}), ("xt_rand_qat", {"eps": 0.03, "r": 0.3})])
def test_other_regimes_run_and_keep_ranges(data, fp32, regime, extra):
    ck = finetune(fp32, regime, cfg(**extra), data)
    assert ck["cfg"]["regime"] == regime and math.isfinite(ck["metrics"]["train_loss"][-1])
    net = net_from_ckpt(ck, "clements")
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert (ck["metrics"]["flip_rate"] is None) == (regime in ("ft", "nat"))


def test_nat_sigma_per_part():
    t = make_transform(sigma={"theta": 0.0, "phi": 1.0}, gen=torch.Generator().manual_seed(0))
    p = {k: torch.zeros(1000) for k in PHASE_KEYS}
    q = t(p)
    assert torch.equal(q["u_theta"], p["u_theta"]) and q["u_phi"].std() > 0.5


def test_unknown_regime_rejected(data, fp32):
    with pytest.raises(ValueError):
        finetune(fp32, "qatt", cfg(), data)


def test_save_run_writes_json_and_pt(tmp_path, fp32):
    save_run(fp32, tmp_path, "unit_run")
    meta = json.loads((tmp_path / "unit_run.json").read_text())
    assert meta["cfg"]["n"] == N and len(meta["provenance"]["sim_sha256"]) == 64
    assert "wall_s" in meta["provenance"] and "git_commit" in meta["provenance"]
    assert set(torch.load(tmp_path / "unit_run.pt")) == set(fp32["state"])


def test_split_indices_55k_5k_disjoint_deterministic():
    tr, va = split_indices(60000, 5000, seed=0)
    assert len(tr) == 55000 and len(va) == 5000
    assert len(set(tr.tolist()) | set(va.tolist())) == 60000
    assert torch.equal(va, split_indices(60000, 5000, seed=0)[1])


def test_callable_omega_drawn_once_per_mesh():
    from sim.noise import omega
    calls = []
    est = omega("clements", 4, 0.03)
    t = make_transform(omega=lambda: calls.append(1) or est)
    t({k: torch.zeros(6 if k.endswith(("theta", "phi")) else 4) for k in PHASE_KEYS})
    assert len(calls) == 2  # independent device draw for the U and the V mesh


def test_matched_xt_sigma_scales_with_r(fp32):
    from sim.train import matched_xt_sigma
    net = net_from_ckpt(fp32, "clements")
    c = cfg(eps=0.03, r=0.3)
    s = matched_xt_sigma(net, c)
    assert s > 0 and matched_xt_sigma(net, dict(c, r=0.0)) == 0
    assert matched_xt_sigma(net, dict(c, r=0.6)) == pytest.approx(2 * s)


def test_a6_regime_resolves_matched_sigma(data, fp32):
    ck = finetune(fp32, "qat_nat", cfg(nat_sigma="match_xt", eps=0.03, r=0.3), data)
    assert isinstance(ck["metrics"]["nat_sigma_used"], float) and ck["metrics"]["nat_sigma_used"] > 0


def test_provenance_prefers_commit_baked_into_kernel(monkeypatch):
    from sim.train import provenance
    monkeypatch.setenv("ONN_COMMIT", "abc1234-dirty")
    assert provenance(0.0)["git_commit"] == "abc1234-dirty"


def _circ(d):
    return (torch.remainder(d + math.pi, 2 * math.pi) - math.pi).abs()


def test_precomp_then_quantize_rounds_theta_on_the_circle():
    from sim.noise import omega
    O = omega("clements", 4, 0.05)
    lv = {k: grid("eps", 8, part_of(k)) for k in PHASE_KEYS}
    p = {k: torch.full((6,) if k.endswith(("theta", "phi")) else (4,), 1e-3, dtype=torch.float64) for k in PHASE_KEYS}
    p["u_theta"][0] = 3.0  # its column neighbour's program is pushed below 0 and wraps to ≈ 2π
    q = make_transform(levels=lv, omega=O, precomp=O)(p)
    assert _circ(q["u_theta"] - p["u_theta"]).max() < math.pi / 2  # never a cross→bar flip


def test_precomp_with_levels_quantizes_inside_the_loop():
    from sim.mesh import wrap
    from sim.noise import omega
    from sim.quant import quantize
    n = 8
    O = omega("clements", n, 0.05)
    lv = {k: grid("eps", 4, part_of(k)) for k in PHASE_KEYS}
    g = torch.Generator().manual_seed(4)
    k = n * (n - 1) // 2
    p = {key: torch.rand(k if key.endswith(("theta", "phi")) else n, generator=g, dtype=torch.float64)
         * (math.pi if part_of(key) == "theta" else 2 * math.pi) for key in PHASE_KEYS}
    q = make_transform(levels=lv, precomp=O)(p)
    for m in "uv":
        h, t = torch.cat([q[f"{m}_theta"], q[f"{m}_phi"]]), torch.cat([p[f"{m}_theta"], p[f"{m}_phi"]])
        x = wrap(t - torch.sparse.mm(O, h[:, None]).squeeze(1))
        assert torch.equal(torch.cat([quantize(x[:k], lv[f"{m}_theta"], True), quantize(x[k:], lv[f"{m}_phi"], True)]), h)


def test_save_run_writes_checkpoint_before_marking_done(tmp_path, fp32, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError):
        save_run(fp32, tmp_path, "x")
    assert not (tmp_path / "x.json").exists()


def test_provenance_hash_covers_all_code():
    from sim.train import code_files
    names = {p.name for p in code_files()}
    assert {"mesh.py", "train.py", "sweep.py", "e0.py"} <= names


def test_e7_freeze_snaps_to_grid_and_stops_flipping(data, fp32):
    ck = finetune(fp32, "qat_freeze", cfg(epochs=5), data)
    fr = ck["metrics"]["flip_rate"]
    assert len(fr) == 5 and fr[-1] == 0.0  # frozen after epoch ceil(0.8 · 5) = 4
    net = net_from_ckpt(ck, "clements")
    for layer in (net.l1, net.l2):
        lv = grid_levels(layer, ck["cfg"])
        for k in PHASE_KEYS:
            v = getattr(layer, k).detach()
            assert torch.isin(v, lv[k].to(v.dtype)).all(), k


@pytest.mark.parametrize("regime", ["qat_damp", "qat_soft"])
def test_e7_damp_and_soft_train_and_log_flips(data, fp32, regime):
    ck = finetune(fp32, regime, cfg(epochs=2), data)
    assert all(math.isfinite(l) for l in ck["metrics"]["train_loss"]) and len(ck["metrics"]["flip_rate"]) == 2


def test_soft_quantize_tends_to_nearest_level():
    from sim.train import soft_quantize
    lv = grid("eps", 3, "phi")
    x = torch.tensor([0.1, 3.0, 6.2], dtype=torch.float64)
    from sim.quant import quantize
    on_circle = lambda a, b, tol: bool((_circ(a - b).abs() < tol).all())  # 2π and 0 are the same phase
    assert on_circle(soft_quantize(x, lv, 1e-4), quantize(x, lv, True), 1e-6)
    assert not on_circle(soft_quantize(x, lv, 1.0), quantize(x, lv, True), 1e-3)


def test_snap_puts_phases_on_the_trained_program_and_keeps_the_quantized_function(data):
    # DECISIONS #29: a QAT-trained net is precompensated toward q(p), the program it was trained on, not its latent p
    from sim.train import snap
    from sim.quant import quantize
    torch.manual_seed(0)
    net = Net("clements", N).from_wnet(WNet(N))
    c = cfg()
    lv = tuple(grid_levels(l, c) for l in (net.l1, net.l2))
    with torch.no_grad():
        before = net(data["xval"], tuple(make_transform(levels=l) for l in lv))
    snap(net, c)
    for layer, l in zip((net.l1, net.l2), lv):
        for k, levels in l.items():
            p = getattr(layer, k).detach().double()
            assert torch.allclose(quantize(p, levels, True), p, atol=1e-6), k  # float32 params vs float64 grid
    with torch.no_grad():
        assert torch.allclose(net(data["xval"], tuple(make_transform(levels=l) for l in lv)), before, atol=1e-5)
