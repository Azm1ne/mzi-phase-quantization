import math
import numpy as np
import pytest
from sim.stats import b_star, bootstrap_ci, paired, holm, tost

FP = 98.0  # accuracies in percent


def curve(vals):
    return dict(zip(range(2, 9), vals))


def test_b_star_interpolates_halfway():
    assert b_star(curve([50, 70, 90, 96, 98, 98, 98]), FP) == pytest.approx(5.5)


def test_b_star_censored_high():
    assert b_star(curve([50, 60, 70, 80, 90, 95, 96.5]), FP) == "> 8"


def test_b_star_censored_low():
    assert b_star(curve([97.5] * 7), FP) == "<= 2"


def test_b_star_takes_last_stable_crossing_when_curve_dips():
    # ≥ T at 4, dips below at 5, stable from 6 (PISim-type non-monotonicity, Q1)
    assert b_star(curve([50, 90, 97.5, 96.0, 98, 98, 98]), FP) == pytest.approx(5.5)


def test_b_star_threshold_sensitivity():
    c = curve([50, 70, 90, 96, 97.5, 98, 98])
    assert b_star(c, FP, thr=0.5) == pytest.approx(6.0)
    assert b_star(c, FP, thr=2.0) == pytest.approx(5.0)


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    x = np.random.default_rng(0).normal(1.0, 0.5, size=10)
    lo, hi = bootstrap_ci(lambda s: s.mean(), x)
    assert lo < x.mean() < hi
    assert (lo, hi) == bootstrap_ci(lambda s: s.mean(), x)


def test_bootstrap_ci_censored_upper():
    seeds = np.array([[90, 99]] * 5 + [[90, 90]] * 5, dtype=float)  # per-seed accuracy at two b
    lo, hi = bootstrap_ci(lambda s: b_star({7: s[:, 0].mean(), 8: s[:, 1].mean()}, 98.0), seeds)
    assert hi == "> 8"


def test_wilcoxon_exact_minimum_at_n5_is_0_0625():
    r = paired(np.array([2.0, 3, 4, 5, 6]), np.zeros(5))
    assert r["p_wilcoxon"] == pytest.approx(0.0625)
    assert r["mean"] == pytest.approx(4.0) and r["ci"][0] < 4.0 < r["ci"][1]


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_tost_equivalence():
    rng = np.random.default_rng(1)
    a = rng.normal(90, 0.2, 10)
    assert tost(a, a + rng.normal(0, 0.1, 10), margin=1.0) < 0.05
    assert tost(a, a + 3.0 + rng.normal(0, 0.1, 10), margin=1.0) > 0.5


def test_wilcoxon_exact_handles_ties():
    import itertools
    from scipy.stats import rankdata
    d = np.array([1.0, 1.0, 2.0, 2.0, 3.0, -1.0, 2.0, 4.0, 1.0, -2.0])
    r = rankdata(np.abs(d))
    t_obs, e = r[d > 0].sum(), r.sum() / 2
    ts = [sum(ri for ri, s in zip(r, sg) if s > 0) for sg in itertools.product((1, -1), repeat=len(d))]
    p = np.mean([abs(t - e) >= abs(t_obs - e) - 1e-12 for t in ts])
    assert paired(d, np.zeros_like(d))["p_wilcoxon"] == pytest.approx(p)
