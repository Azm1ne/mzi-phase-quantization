import pytest
from analysis.e2_report import report
from sweep import BITS, runs

FP = 98.0
PTQ = [50, 70, 90, 96, 98, 98, 98]  # b* = 5.5 (T = 97)
QAT = [90, 96, 98, 98, 98, 98, 98]  # b* = 3.5


def tab(fp, curve, bits=BITS):
    return {"fp": fp, **{str(b): a for b, a in zip(bits, curve)}}


def fake(reck_ptq_shift=0.0, exp="E2"):
    """σ = 0 acc tables shaped like analysis.e1_report.load output; per-source seed offsets that do not cancel
    in paired differences keep the variances (and scipy) finite."""
    e1, e2 = {}, {}
    for r in runs("E1"):
        s = r["seed"] * 0.01
        e1[r["run_id"]] = [{"clements": tab(FP + s, [a + s for a in PTQ]),
                            "reck": tab(FP + s, [a + s - reck_ptq_shift for a in PTQ])}]
    for r in runs(exp):
        m, tag = r["mesh"], r["run_id"].split(f"-s{r['seed']}-")[1]
        s = 0.02 * ((7 * r["seed"]) % 5)
        if tag.startswith(("qat-b", "qatnat-b")):
            t = {str(r["b"]): QAT[r["b"] - 2] + s}
        elif tag.startswith("natq-b"):  # NAT at σ_q(b), quantized at every b: 0.5 pp below QAT
            t = tab(FP + s, [a + s - 0.5 + 0.01 * (r["seed"] % 3) for a in QAT])
        else:  # ft, nat-0.02, nat-0.05
            t = tab(FP + s + 0.1, [a + s for a in PTQ])
        e2[r["run_id"]] = [{m: t}]
    return e1, e2


def test_e2_report_b_star_h1_h2d_h3():
    e1, e2 = fake(reck_ptq_shift=2.0)
    del e2["E2-mnist-n32-reck-s9-nat-0.05"]
    s = report(e1, e2)
    assert s["missing"] == ["E2-mnist-n32-reck-s9-nat-0.05"]
    c = s["cells"]["fmnist N=32 clements"]
    assert c["b_star_ptq"] == pytest.approx(5.5, abs=0.01) and c["b_star_qat"] == pytest.approx(3.5, abs=0.01)
    assert c["delta_b_star"] == pytest.approx(2.0, abs=0.01)
    assert c["ft_minus_fp32"]["mean"] == pytest.approx(0.1, abs=0.02)
    assert c["qat_minus_ptq"]["5"]["mean"] == pytest.approx(2.0, abs=0.02) and c["qat_minus_ptq"]["5"]["p_holm"] < 0.05
    assert c["h2d"]["6"]["mean"] == pytest.approx(-0.5, abs=0.02) and c["h2d"]["6"]["p_tost"] < 0.05  # within ±1 pp
    h3 = s["h3"]["fmnist N=32"]
    assert h3["ptq_reck_minus_clements"] > 0.5  # Reck's PTQ curve is 2 pp lower
    assert h3["saving_reck_minus_clements"] > 0  # same QAT curve, so Reck saves more bits here


def test_e5_cells_without_h2d():
    e1, e5 = fake(reck_ptq_shift=2.0, exp="E5")
    s = report(e1, e5, "E5")
    assert s["missing"] == [] and set(s["cells"]) == {f"fmnist N={n} {m}" for n in (16, 64) for m in ("clements", "reck")}
    c = s["cells"]["fmnist N=64 clements"]
    assert c["delta_b_star"] == pytest.approx(2.0, abs=0.01) and "h2d" not in c
    assert set(s["h3"]) == {"fmnist N=16", "fmnist N=64"} and s["h3"]["fmnist N=16"]["ptq_reck_minus_clements"] > 0.5
