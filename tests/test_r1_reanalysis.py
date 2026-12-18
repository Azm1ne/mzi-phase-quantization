import pytest

from analysis.r1_reanalysis import bstar_pchip
from sim.stats import b_star


def test_pchip_matches_linear_on_a_linear_curve():
    curve = {b: 10.0 * b for b in range(2, 9)}  # T = 80 − 1 = 79 → b* = 7.9 either way
    assert bstar_pchip(curve, 80.0) == pytest.approx(b_star(curve, 80.0), abs=1e-3)


def test_pchip_passes_censoring_through():
    curve = {b: 50.0 for b in range(2, 9)}
    assert bstar_pchip(curve, 80.0) == "> 8"
