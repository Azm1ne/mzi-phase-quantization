import json
import math
import pytest
import torch
import sweep
from sweep import runs, validate, execute, ready

PLAN_COUNTS = {"P1": 24, "E1": 60, "E2": 920, "E3": 80, "E4": 450, "E5": 320, "E6": 160, "E7": 90, "E4x": 150}


@pytest.mark.parametrize("exp,count", PLAN_COUNTS.items())
def test_run_counts_match_plan(exp, count):
    assert len(runs(exp)) == count


def test_run_ids_unique_across_experiments_and_all_valid():
    ids = [r["run_id"] for e in PLAN_COUNTS for r in runs(e)]
    assert len(ids) == len(set(ids))
    for e in PLAN_COUNTS:
        for r in runs(e):
            validate(r)


@pytest.mark.parametrize("bad", [{"b": 9}, {"mesh": "diamond"}, {"seed": 10}, {"regime": "qatt"},
                                 {"eps": 0.2}, {"n": 48}, {"grid": {"theta": "evs_anti", "phi": "evs_anti"}}])
def test_validate_rejects_out_of_spec(bad):
    r = dict(runs("E2")[1], **bad)
    with pytest.raises(ValueError):
        validate(r)


def test_nat_at_sigma_q_is_per_phase_type():
    r = next(r for r in runs("E2") if r["run_id"].endswith("natq-b4") and r["seed"] == 0)
    assert r["nat_sigma"]["theta"] == pytest.approx(math.pi / 15 / math.sqrt(12))
    assert r["nat_sigma"]["phi"] == pytest.approx(2 * math.pi / 16 / math.sqrt(12))


def test_finetunes_point_to_an_e1_checkpoint():
    e1 = {r["run_id"] for r in runs("E1")}
    for e in ("E2", "E3", "E4", "E5"):
        assert all(r["fp32_from"] in e1 for r in runs(e))


def test_launch_blocked_until_p1_sets_learning_rates(monkeypatch):
    assert sweep.LR == {"fp32": 3e-3, "qat": 3e-3, "nat": 3e-3}  # DECISIONS #19, #21, #22
    assert all(ready(e) for e in ("P1a", "P1b", "E1", "E2", "E3", "E5"))
    monkeypatch.setitem(sweep.LR, "nat", None)
    assert not ready("E2") and not ready("E5") and ready("E3")  # ft/nat runs need LR["nat"]; E3 is QAT only
    assert len(runs("P1a")) == 6 and len(runs("P1b")) == 18


def test_execute_writes_metrics_and_skips_done_runs(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, 16, generator=g) + 1j * torch.randn(300, 16, generator=g)
    x = (x / x.abs().pow(2).sum(1, keepdim=True).sqrt()).to(torch.complex64)
    y = torch.randint(0, 10, (300,), generator=g)
    data = {"xtr": x[:200], "ytr": y[:200], "xval": x[200:250], "yval": y[200:250], "xte": x[250:], "yte": y[250:]}
    monkeypatch.setattr(sweep, "SIGMAS", (0.0, 0.05))
    monkeypatch.setattr(sweep, "DRAWS", 2)
    fp = dict(runs("E1")[0], n=16, epochs=1, batch=50, lr=1e-3)
    ft = dict(next(r for r in runs("E5") if r["n"] == 16 and r["regime"] == "qat"), epochs=1, batch=50, lr=1e-3,
              fp32_from=fp["run_id"])
    cache = {}
    for r in (fp, ft):
        assert execute(r, tmp_path, data, cache, fp32_lr=1e-3) == "done"
        meta = json.loads((tmp_path / f"{r['run_id']}.json").read_text())
        assert "test" in meta["metrics"]
    q = json.loads((tmp_path / f"{ft['run_id']}.json").read_text())["metrics"]["test"]
    assert set(q) == {ft["mesh"]} and set(q[ft["mesh"]]) == {str(ft["b"])}
    assert len(q[ft["mesh"]][str(ft["b"])]["0.05"]) == 2
    p = json.loads((tmp_path / f"{fp['run_id']}.json").read_text())["metrics"]["test"]
    assert set(p) == {"clements", "reck"}  # PTQ of the W-space net in both meshes (§5.3)
    assert set(p["reck"]) == {"fp", "2", "3", "4", "5", "6", "7", "8"}
    assert execute(ft, tmp_path, data, cache, fp32_lr=1e-3) == "skipped"


def _syn(n, m=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, n, generator=g) + 1j * torch.randn(m, n, generator=g)
    x = (x / x.abs().pow(2).sum(1, keepdim=True).sqrt()).to(torch.complex64)
    y = torch.randint(0, 10, (m,), generator=g)
    return {"xtr": x[:200], "ytr": y[:200], "xval": x[200:250], "yval": y[200:250], "xte": x[250:], "yte": y[250:]}


def test_finetune_without_fp32_checkpoint_raises_outside_p1(tmp_path):
    r = dict(runs("E2")[1], lr=1e-3, epochs=1)
    with pytest.raises(FileNotFoundError):
        execute(r, tmp_path, _syn(32), {}, fp32_lr=1e-3)


def test_finetune_reads_fp32_from_input_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 1)
    inp, out = tmp_path / "in", tmp_path / "out"
    data = _syn(16)
    fp = dict(runs("E1")[0], epochs=1, batch=50, lr=1e-3)  # E1-mnist-n16-s0
    assert execute(fp, inp / "datasets" / "o" / "onn-e1-fp32", data, {}) == "done"  # Kaggle nests mounts
    ft = dict(next(r for r in runs("E5") if r["n"] == 16 and r["regime"] == "ft" and r["seed"] == 0),
              fp32_from=fp["run_id"], epochs=1, batch=50, lr=1e-3)
    assert execute(ft, out, data, {}, fp32_dirs=[inp]) == "done"
    assert not (out / f"{fp['run_id']}.json").exists()  # read, not retrained


def test_main_stops_at_wall_budget(tmp_path):
    sweep.main(["P1a", "--out", str(tmp_path / "o"), "--data", str(tmp_path / "d"), "--wall", "0"])
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").iterdir())


def test_p1_trains_a_missing_fp32_checkpoint_as_its_e1_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 1)
    monkeypatch.setattr(sweep, "BITS", (4,))
    r = dict(runs("P1b")[0], epochs=1, batch=50)
    assert execute(r, tmp_path, _syn(32), {}, fp32_lr=1e-3) == "done"
    meta = json.loads((tmp_path / f"{r['fp32_from']}.json").read_text())
    assert meta["cfg"]["lr"] == 1e-3 and meta["cfg"]["exp"] == "E1"


def _e4(regime, b=3, eps=0.03):
    r = next(x for x in runs("E4") if x["regime"] == regime and x["b"] == b and x["eps"] == eps
             and x["mesh"] == "clements" and x["seed"] == 0)
    return dict(r, n=16, fp32_from="E1-fmnist-n16-s0", epochs=1, batch=50, lr=1e-3)


def _e4_inputs(inp, data, with_e2=True):
    fp = dict(next(r for r in runs("E1") if r["run_id"] == "E1-fmnist-n16-s0"), epochs=1, batch=50, lr=1e-3)
    execute(fp, inp, data, {})
    if with_e2:  # the E2 QAT net that arm A3 precompensates
        e2 = dict(next(r for r in runs("E2") if r["run_id"] == "E2-fmnist-n32-clements-s0-qat-b3"),
                  run_id="E2-fmnist-n16-clements-s0-qat-b3", n=16, fp32_from=fp["run_id"], epochs=1, batch=50, lr=1e-3)
        execute(e2, inp, data, {})


def test_e4_runs_evaluate_arms_under_mismatched_crosstalk(tmp_path, monkeypatch):
    # DECISIONS #23 (Q2): σ_n = 0, r ∈ {0, 0.1, 0.3}, DRAWS device draws; precompensation for A2, A3, A6 only.
    # An A4 run also evaluates the eval-only arms on the same mesh, seed, b and ε: A1 PTQ, A2 PTQ + precomp,
    # A3 E2-QAT + precomp.
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 2)
    inp, out, data = tmp_path / "in", tmp_path / "out", _syn(16)
    _e4_inputs(inp, data)
    want = {"xt_qat": {"a4", "a1", "a2", "a3"}, "xt_rand_qat": {"a5"}, "qat_nat": {"a6"}}
    for regime, arms in want.items():
        r = _e4(regime)
        assert execute(r, out, data, {}, fp32_dirs=[inp]) == "done"
        t = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]["test"]
        assert set(t) == arms
        for arm, v in t.items():
            assert [len(v[k]) for k in ("0.0", "0.1", "0.3")] == [1, 2, 2]
            assert ("residual" in v) == (arm in ("a2", "a3", "a6"))


def test_e4_a4_run_needs_the_e2_qat_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 2)
    inp, data = tmp_path / "in", _syn(16)
    _e4_inputs(inp, data, with_e2=False)
    with pytest.raises(FileNotFoundError):
        execute(_e4("xt_qat"), tmp_path / "out", data, {}, fp32_dirs=[inp])


def test_e3p_is_eval_only_ptq_of_the_fp32_nets_under_every_grid(tmp_path, monkeypatch):
    # E3 PTQ part (§6): the E1 F-MNIST N = 32 nets under each §5.4 grid setting (+ ROQ, DECISIONS #23); no training
    rs = runs("E3p")
    assert len(rs) == 70 and ready("E3p") and all(r["regime"] == "ptq" for r in rs)
    for r in rs:
        validate(r)
    assert {r["grid"]["theta"] for r in rs} >= {"eps_lit", "evs", "evs_anti", "kmeans", "compand", "roq"}
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 1)
    inp, out, data = tmp_path / "in", tmp_path / "out", _syn(16)
    fp = dict(next(r for r in runs("E1") if r["run_id"] == "E1-fmnist-n16-s0"), epochs=1, batch=50, lr=1e-3)
    execute(fp, inp, data, {})
    r = dict(next(x for x in rs if x["seed"] == 0 and x["grid"]["theta"] == "roq"), n=16, fp32_from=fp["run_id"])
    assert execute(r, out, data, {}, fp32_dirs=[inp]) == "done"
    m = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]
    assert set(m["test"]) == {"clements", "reck"} and set(m["test"]["reck"]) == {"fp", *map(str, range(2, 9))}
    assert "train_loss" not in m


def test_main_ids_runs_only_those_and_rejects_unknown(tmp_path, monkeypatch):
    import sim.data
    seen = []
    monkeypatch.setattr(sim.data, "load", lambda *a: None)
    monkeypatch.setattr(sweep, "execute", lambda run, *a, **k: seen.append(run["run_id"]) or "done")
    ids = [r["run_id"] for r in runs("E2")[5:8]]
    sweep.main(["E2", "--shard", "1/2", "--ids", ",".join(ids), "--out", str(tmp_path), "--data", str(tmp_path)])
    assert seen == ids[1::2]  # the shard split applies to the named runs
    with pytest.raises(SystemExit):
        sweep.main(["E2", "--ids", "E2-typo", "--out", str(tmp_path), "--data", str(tmp_path)])


def test_e3x_ptq_extends_b_to_10_and_adds_evs_eps_and_anti_b7(tmp_path, monkeypatch):
    rs = runs("E3x")
    assert len(rs) == 110 and ready("E3x")
    for r in rs:
        validate(r)
    assert {r["grid"]["theta"] + "/" + r["grid"]["phi"] for r in rs if r["regime"] == "ptq"} >= {"evs/eps", "eps/eps"}
    assert {r["b"] for r in rs if r["regime"] == "qat"} == {7}
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 1)
    inp, out, data = tmp_path / "in", tmp_path / "out", _syn(16)
    fp = dict(next(r for r in runs("E1") if r["run_id"] == "E1-fmnist-n16-s0"), epochs=1, batch=50, lr=1e-3)
    execute(fp, inp, data, {})
    for g in ("kmeans", "roq", "compand", "compand_pai"):  # data-dependent and per-MZI grids must also build at 2^10 levels
        r = dict(next(x for x in rs if x["seed"] == 0 and x["grid"]["theta"] == g), n=16, fp32_from=fp["run_id"])
        assert execute(r, out, data, {}, fp32_dirs=[inp]) == "done"
        m = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]
        assert set(m["test"]["reck"]) == {"fp", "6", "7", "8", "9", "10"}



def test_e6_mixed_precision_eval_only_on_the_fp32_net(tmp_path, monkeypatch):
    rs = runs("E6")
    assert len(rs) == 160 and ready("E6")
    for r in rs:
        validate(r)
    inp, out, data = tmp_path / "in", tmp_path / "out", _syn(16)
    fp = dict(next(r for r in runs("E1") if r["run_id"] == "E1-fmnist-n16-s0"), epochs=1, batch=50, lr=1e-3)
    execute(fp, inp, data, {})
    cache = {}
    for a in ("uniform", "sens", "random", "alpha"):
        r = dict(next(x for x in rs if x["seed"] == 0 and x["alloc"] == a and x["budget"] == 4), n=16, fp32_from=fp["run_id"])
        assert execute(r, out, data, cache, fp32_dirs=[inp]) == "done"
        m = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]
        assert set(m["test"]["clements"]) == {"4"} and m["alloc"]["mean_bits"] == 4
    assert "spearman_sens_alpha" in m["alloc"]


def test_e4x_matched_iid_noise_on_a2_a3_a6(tmp_path, monkeypatch):
    rs = runs("E4x")
    assert len(rs) == 150 and ready("E4x")
    for r in rs:
        validate(r)
    monkeypatch.setattr(sweep, "DRAWS", 2)
    inp, out, data = tmp_path / "in", tmp_path / "out", _syn(16)
    _e4_inputs(inp, data)
    a6 = dict(_e4("qat_nat"), run_id="E4-fmnist-n16-clements-s0-a6-b3-e0.03")
    assert execute(a6, inp, data, {}, fp32_dirs=[inp]) == "done"
    r = dict(next(x for x in rs if x["mesh"] == "clements" and x["b"] == 3 and x["eps"] == 0.03 and x["seed"] == 0),
             n=16, fp32_from="E1-fmnist-n16-s0")
    assert execute(r, out, data, {}, fp32_dirs=[inp]) == "done"
    t = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]["test"]
    assert set(t) == {"a2", "a3", "a6"} and set(t["a3"]) == {"0.1", "0.3"}
    assert t["a3"]["0.3"]["sigma"] > t["a3"]["0.1"]["sigma"] > 0 and len(t["a3"]["0.3"]["acc"]) == 2
    # DECISIONS #29: the QAT-trained arms' residual-crosstalk accuracy, precompensated toward q(p), in the same run
    xt = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]["xt"]
    assert set(xt) == {"a3", "a6"}
    for v in xt.values():
        assert [len(v[k]) for k in ("0.0", "0.1", "0.3")] == [1, 2, 2] and "residual" in v
