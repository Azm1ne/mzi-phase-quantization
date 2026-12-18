import pytest
from analysis.e4_report import ARMS, report
from sweep import R_EVAL, SEEDS


def fake(a5=90.0, a6=88.0):
    acc = {}
    for m, b, e in [("clements", b, e) for b in (3, 4, 6) for e in (0.01, 0.03, 0.05, 0.1)] + [("reck", b, 0.03) for b in (3, 4, 6)]:
        for s in SEEDS:
            base = {"a1": 50, "a2": 80, "a3": 85, "a4": 87, "a5": a5, "a6": a6}
            acc[(m, b, e, s)] = {a: {str(r): base[a] + 0.01 * s - 5 * r for r in R_EVAL} for a in ARMS}
    res = {k: {a: 0.01 for a in ("a2", "a3", "a6")} for k in acc}
    e1 = {f"E1-fmnist-n32-s{s}": [{m: {str(b): 80.2 + 0.01 * s for b in (3, 4, 6)} for m in ("clements", "reck")}] for s in SEEDS}
    return acc, res, e1


def test_e4_report_h4_tests_and_residual_cost():
    s = report(*fake())
    assert s["missing_cells"] == [] and len(s["cells"]) == 15
    c = s["cells"]["clements b3 e0.01"]
    assert c["residual_cost"]["a5"] == pytest.approx(-1.5) and c["precomp_rms"]["a2"] == pytest.approx(0.01)
    assert s["h4ii"]["clements b4 e0.05"]["mean"] == pytest.approx(2.0)
    assert s["h4iii"]["clements b6 e0.1"]["mean"] == pytest.approx(-0.2)
    assert s["h4ii"]["clements b4 e0.05"]["p_holm"] <= 1 and "p_holm" not in s["h4ii"]["reck b3 e0.03"]


def test_e4_report_lists_incomplete_cells_without_analysing_them():
    acc, res, e1 = fake()
    del acc[("clements", 3, 0.01, 9)]
    s = report(acc, res, e1)
    assert "clements b3 e0.01" not in s["cells"] and s["missing_cells"] == ["clements b3 e0.01: seeds [9]"]


def test_e4_report_h4i_needs_e4x():
    # DECISIONS #29: A3/A6 i.i.d. (E4x, q(p) target) are compared with E4x's own q(p)-target crosstalk eval (xtq);
    # A2 (PTQ, target p unchanged) with E4's A2
    acc, res, e1 = fake()
    e4x = {k: {a: {"0.1": acc[k][a]["0.1"] + 2.0, "0.3": acc[k][a]["0.3"] + 3.0} for a in ("a2", "a3", "a6")} for k in acc}
    xtq = {k: {a: {r: v + 10.0 for r, v in acc[k][a].items()} for a in ("a3", "a6")} for k in acc}
    s = report(acc, res, e1, e4x, xtq)
    assert s["h4i"]["a3 r0.3"]["clements b3 e0.05"]["mean"] == pytest.approx(-7.0)
    assert s["h4i"]["a2 r0.3"]["clements b3 e0.05"]["mean"] == pytest.approx(3.0)
    assert "p_holm" in s["h4i"]["a6 r0.1"]["clements b4 e0.01"] and report(acc, res, e1)["h4i"] == {}
    assert report(acc, res, e1, e4x)["h4i"] == {}  # without the q(p) crosstalk eval there is no valid A3/A6 baseline


def test_e4_report_h4ii_with_the_q_target_a6():
    acc, res, e1 = fake()
    xtq = {k: {a: {r: v + 10.0 for r, v in acc[k][a].items()} for a in ("a3", "a6")} for k in acc}
    s = report(acc, res, e1, None, xtq)
    assert s["h4ii_q"]["clements b4 e0.05"]["mean"] == pytest.approx(-8.0) and "p_holm" in s["h4ii_q"]["clements b4 e0.05"]
    assert s["cells"]["clements b3 e0.01"]["acc_q"]["a6"]["0.0"] == pytest.approx(98.045)
