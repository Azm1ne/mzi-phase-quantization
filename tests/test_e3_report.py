import pytest
from analysis.e3_report import report
from sweep import BITS, SEEDS, runs

FP = 98.0
EPS = [50, 70, 90, 96, 98, 98, 98]  # b* = 5.5 (T = 97)
SHIFT = [30, 50, 70, 90, 96, 98, 98]  # one bit worse: b* = 6.5
NEVER = [50] * 7  # b* = "> 8"
PTQ = {"litth": SHIFT, "evs": SHIFT, "evsanti": NEVER, "roq": NEVER}


def tab(o, curve):
    return {"fp": FP + o, **{str(b): a + o for b, a in zip(BITS, curve)}}


def fake():
    e1 = {f"E1-fmnist-n32-s{s}": [{m: tab(0.01 * s, EPS) for m in ("clements", "reck")}] for s in SEEDS}
    e3p = {r["run_id"]: [{m: tab(0.01 * r["seed"], PTQ.get(r["run_id"].split("-")[-1], EPS)) for m in ("clements", "reck")}]
           for r in runs("E3p")}
    qat = {"evs": dict(zip((3, 4, 5, 6), (90, 96, 98, 98))), "evsanti": dict(zip((3, 4, 5, 6), (70, 90, 96, 98)))}
    e3 = {r["run_id"]: [{"clements": {str(r["b"]): qat[r["run_id"].split("-")[-2]][r["b"]] + 0.01 * r["seed"]}}]
          for r in runs("E3")}
    e2 = {f"E2-fmnist-n32-clements-s{s}-qat-b{b}": [{"clements": {str(b): a + 0.01 * s}}]
          for s in SEEDS for b, a in zip((3, 4, 5, 6), (96, 98, 98, 98))}
    return e1, e3p, e3, e2


def test_e3_report_ptq_qat_and_recovery():
    e1, e3p, e3, e2 = fake()
    del e3p["E3p-fmnist-n32-s9-kmeans"]
    s = report(e1, e3p, e3, e2)
    assert s["missing"] == ["E3p-fmnist-n32-s9-kmeans"] and s["fp_max_diff_pp"] == 0
    p = s["ptq"]
    assert "clements kmeans - eps" not in p and "reck kmeans - eps" not in p
    assert p["clements litth - eps"]["b_star_base"] == pytest.approx(5.5)
    assert p["clements litth - eps"]["delta_b_star"] == pytest.approx(1.0) and not p["clements litth - eps"]["censored"]
    assert p["reck compand - eps"]["delta_b_star"] == pytest.approx(0.0)
    assert p["clements roq - eps"]["b_star"] == "> 8" and p["clements roq - eps"]["censored"]
    assert p["clements roq - eps"]["delta_b_star"] == pytest.approx(2.5)  # clamped: a lower bound
    assert p["clements evsanti - evs"]["delta_b_star"] == pytest.approx(1.5)
    assert p["clements litth - eps"]["minus_base"]["3"]["mean"] == pytest.approx(-20)
    q = s["qat"]
    assert q["b_star_base"] == pytest.approx(4.5) and q["delta_b_star"] == pytest.approx(1.0)
    assert q["evs_minus_eps"]["3"]["mean"] == pytest.approx(-6)
    assert q["recovered"]["3"] == pytest.approx(0.7) and q["recovered"]["6"] == pytest.approx(1.0)


def test_e3_report_without_e3_or_e2():
    e1, e3p, e3, _ = fake()
    s = report(e1, e3p, {})
    assert s["qat"] is None and len(s["missing"]) == len(runs("E3"))
    assert "evs_minus_eps" not in report(e1, e3p, e3)["qat"]
