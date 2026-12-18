import pytest
from analysis.e0_report import fit_power, gate


def test_fit_power_recovers_exponent_and_prefactor():
    ns = [8, 16, 32, 64, 128]
    slope, pref = fit_power(ns, [0.3 * n ** 0.5 for n in ns])
    assert slope == pytest.approx(0.5) and pref == pytest.approx(0.3)


def test_gate_passes_only_with_both_conditions():
    assert gate(0.52, [1.03, 0.97, 1.05])
    assert not gate(0.58, [1.0, 1.0])       # exponent outside 0.5 ± 0.05
    assert not gate(0.50, [1.0, 1.12])      # a prefactor ratio outside ±10 %


def test_small_alpha_bins_are_left_out_of_maxima():
    from analysis.e0_report import report
    th = {"mean_theta": 1.0, "evs": 0.0, "evs_anti": 0.0, "compand": 0.0}
    q = {str(b): {"E_mean": 0.1 * n, "pred": 0.1 * n} for b in range(2, 9) for n in [1]}
    def node(n):
        return {"quant": {str(b): {"E_mean": n ** 0.5, "pred": n ** 0.5} for b in range(2, 9)},
                "noise": {"0.01": {"E_mean": 1.0, "pred": 1.0}},
                "pai": {"1": {"n": 5000, "ks": 0.01, "theory": th}, "2": {"n": 20, "ks": 0.3, "theory": th}},
                "h5c": {"5": {"1": {"evs": 0.02, "evs_anti": 0.0, "compand": 0.0}, "2": {"evs": 0.9, "evs_anti": 0.0, "compand": 0.0}}}}
    s = report({"clements": {8: node(8), 16: node(16)}})
    assert s["pai_ks_max"]["clements"][8] == 0.01
    assert abs(s["h5c_max_abs_dev_b5plus"]["clements"] - 0.02) < 1e-12
