import pytest
from analysis.e1_report import report
from sweep import runs

PTQ = [50, 70, 90, 96, 98, 98, 98]  # b = 2..8; with FP 98 → T = 97 → b* = 5.5


def acc(fp=98.0, reck_fp=None):
    tab = lambda f: {"fp": f, **{str(b): a for b, a in zip(range(2, 9), PTQ)}}
    return {"clements": tab(fp), "reck": tab(fp if reck_fp is None else reck_fp)}


def test_report_checks_completeness_g1_gate_and_b_star():
    res = {r["run_id"]: [acc()] for r in runs("E1")}
    del res["E1-mnist-n64-s9"]
    res["E1-mnist-n16-s0"] = [acc(), acc(fp=97.9)]  # a second copy of one run
    s = report(res)
    assert s["missing"] == ["E1-mnist-n64-s9"] and s["unexpected"] == []
    assert s["copy_max_diff_pp"] == pytest.approx(0.1)
    assert s["g1_pass"] and s["e2_gate"]["pass"]
    assert s["cells"]["fmnist N=32"]["b_star_clements"] == pytest.approx(5.5)
    res["E1-fmnist-n16-s3"] = [acc(reck_fp=97.9)]
    assert not report(res)["g1_pass"]
