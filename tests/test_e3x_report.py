import pytest
from analysis.e3x_report import report
from sweep import PTQ_BITS_X, SEEDS, runs

FP = 98.0
EPS = [90, 96, 98, 98, 98]  # b = 6..10: b* = 7.5 (T = 97)
SHIFT = [50, 90, 96, 98, 98]  # one bit worse: b* = 8.5


def tab(o, curve):
    return {"fp": FP + o, **{str(b): a + o for b, a in zip(PTQ_BITS_X, curve)}}


def fake():
    e1 = {f"E1-fmnist-n32-s{s}": [{m: {"fp": FP + 0.01 * s} for m in ("clements", "reck")}] for s in SEEDS}
    e3x = {}
    for r in runs("E3x"):
        if r["regime"] == "ptq":
            c = SHIFT if r["run_id"].split("-")[-1] in ("evsanti", "evseps") else EPS
            e3x[r["run_id"]] = [{m: tab(0.01 * r["seed"], c) for m in ("clements", "reck")}]
        else:
            e3x[r["run_id"]] = [{"clements": {"7": 98.0}}]
    qat = {"evs": dict(zip((3, 4, 5, 6), (90, 96, 98, 98))), "evsanti": dict(zip((3, 4, 5, 6), (70, 90, 96, 97)))}
    e3 = {r["run_id"]: [{"clements": {str(r["b"]): qat[r["run_id"].split("-")[-2]][r["b"]]}}] for r in runs("E3")}
    return e1, e3x, e3


def test_e3x_ptq_is_uncensored_and_qat_anti_gets_its_b7():
    s = report(*fake())
    assert s["missing"] == [] and s["fp_max_diff_pp"] == 0
    c = s["ptq"]["clements evseps - eps"]
    assert c["b_star_base"] == pytest.approx(7.5) and c["delta_b_star"] == pytest.approx(1.0) and not c["censored"]
    assert s["ptq"]["reck evsanti - evs"]["delta_b_star"] == pytest.approx(1.0)
    q = s["qat"]  # aligned reaches T = 97 between b = 4 (96) and 5 (98): 4.5; anti between 5 (96) and 6 (97): 6.0
    assert q["b_star_aligned"] == pytest.approx(4.5, abs=0.1) and q["b_star_anti"] == pytest.approx(6.0, abs=0.1)
    assert q["delta_b_star"] == pytest.approx(1.5, abs=0.1) and not q["censored"]


def test_e3x_missing_run_is_listed_not_analysed():
    e1, e3x, e3 = fake()
    del e3x["E3x-fmnist-n32-s9-roq"]
    s = report(e1, e3x, e3)
    assert s["missing"] == ["E3x-fmnist-n32-s9-roq"] and "clements roq - eps" not in s["ptq"]
