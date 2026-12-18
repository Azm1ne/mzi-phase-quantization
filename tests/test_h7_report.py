import numpy as np
from analysis import h7_report


def test_slope_is_per_doubling():
    assert abs(h7_report.slope([5.0, 5.5, 6.0]) - 0.5) < 1e-9 and abs(h7_report.slope([6, 5.5, 5]) + 0.5) < 1e-9
