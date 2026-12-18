import math

from analysis import h2_report as h
from sim.evaluate import SIGMAS
from sweep import BITS, SEEDS


def _grid(shift_b5=0.0):
    """Synthetic E1 grid whose accuracy is an exact function of σ_eff, plus an optional b = 5 offset."""
    c = h.phase_counts(32, "clements")
    acc = lambda b, sn, s: 10 + 80 * math.exp(-h.sigma_eff(b, sn, c) / 0.05) + 0.01 * s + (shift_b5 if b == 5 else 0)
    return {f"E1-mnist-n32-s{s}": (None, {"clements": {str(b): {sn: acc(b, sn, s) for sn in SIGMAS} for b in BITS}})
            for s in SEEDS}


def test_exact_collapse_has_no_b_term():
    c = h.cell(_grid(), "mnist", 32, "clements", with_h2c=False)
    assert c["r2_heldout"] > 0.99 and abs(c["b_term"]["5"]["mean"]) < 1 and abs(c["b_term"]["7"]["mean"]) < 1


def test_b_offset_shows_up_in_b_term():
    c = h.cell(_grid(5.0), "mnist", 32, "clements", with_h2c=False)
    assert 4 < c["b_term"]["5"]["mean"] < 6 and abs(c["b_term"]["7"]["mean"]) < 1


def test_phase_counts_exclude_gain():
    n, k = 32, 32 * 31 // 2
    assert h.phase_counts(n, "reck") == {"theta": 2 * (2 * k + n), "phi": 2 * (2 * k + 2 * n)}
