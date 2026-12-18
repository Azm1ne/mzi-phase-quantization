import json

import torch

import sweep
from sim.cifar import CNN, features
from sweep import execute, runs, validate, ready


def _imgs(n=96):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return {"xtr": x[:64], "ytr": y[:64], "xval": x[64:80], "yval": y[64:80], "xte": x[80:], "yte": y[80:]}


def test_cnn_features_are_unit_norm_complex64():
    f = features(CNN(), _imgs())
    assert f["xtr"].dtype == torch.complex64 and f["xtr"].shape == (64, 64)
    assert torch.allclose(f["xtr"].abs().pow(2).sum(1), torch.ones(64), atol=1e-5)


def test_e8_counts_and_fp32_then_head_on_frozen_features(tmp_path, monkeypatch):
    assert len(runs("E8f")) == 10 and len(runs("E8")) == 220 and ready("E8") and ready("E8f")
    for r in runs("E8f") + runs("E8"):
        validate(r)
    monkeypatch.setattr(sweep, "SIGMAS", (0.0,))
    monkeypatch.setattr(sweep, "DRAWS", 1)
    monkeypatch.setattr(sweep, "BITS", (3,))
    imgs, inp, out = _imgs(), tmp_path / "in", tmp_path / "out"
    fp = dict(runs("E8f")[0], epochs=1, batch=32)
    assert execute(fp, inp, imgs, {}) == "done"
    m = json.loads((inp / f"{fp['run_id']}.json").read_text())["metrics"]
    assert set(m["test"]) == {"clements", "reck"} and "device" in m
    r = dict(next(x for x in runs("E8") if x["regime"] == "qat" and x["b"] == 3 and x["seed"] == 0), epochs=1, batch=32)
    assert execute(r, out, imgs, {}, fp32_dirs=[inp]) == "done"
    t = json.loads((out / f"{r['run_id']}.json").read_text())["metrics"]["test"]
    assert set(t) == {r["mesh"]} and set(t[r["mesh"]]) == {"3"}
