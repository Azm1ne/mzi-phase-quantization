import pytest
from analysis.e7_report import ARMS, BS, report
from sweep import SEEDS


def test_e7_report_arm_minus_qat_and_flips():
    k = lambda exp, tag, s: f"{exp}-fmnist-n32-clements-s{s}-{tag}"
    e2 = {k("E2", f"qat-b{b}", s): [{"clements": {str(b): 70.0 + s}}] for b in BS for s in SEEDS}
    e7 = {k("E7", f"{a}-b{b}", s): [{"clements": {str(b): 71.0 + s + 0.01 * s * s}}] for a in ARMS for b in BS for s in SEEDS}
    f2 = {x: [0.01, 0.002] for x in e2}
    f7 = {x: [0.01, 0.0] for x in e7}
    out = report(e2, e7, f2, f7)
    v = out["arms"]["soft"]["3"]
    assert out["missing"] == [] and v["mean"] == pytest.approx(1.285) and v["flip_last"] == 0 and v["flip_last_qat"] == pytest.approx(0.002)
    del e7[k("E7", "damp-b2", 4)]
    assert report(e2, e7, f2, f7)["missing"] == [k("E7", "damp-b2", 4)]
