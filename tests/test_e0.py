import math
from collections import Counter
import pytest
import torch
from scipy.stats import unitary_group
from e0 import alpha_index, first_order_E, ks_pai, theory_gains, run_quant
from sim.quant import grid
from sim.mesh import decompose


@pytest.mark.parametrize("kind", ["clements", "reck"])
@pytest.mark.parametrize("n", [4, 5, 8, 16])
def test_alpha_counts_match_pai(kind, n):
    a = alpha_index(kind, n)
    assert len(a) == n * (n - 1) // 2 and min(a) >= 1 and max(a) == n - 1
    assert Counter(a.tolist()) == {k: n - k for k in range(1, n)}  # Pai l.433: N − α MZIs have index α


def test_clements_centre_is_most_sensitive():
    a = alpha_index("clements", 8)
    assert a.max() == 7  # Pai Fig. 1: α44 = 7 for N = 8


def test_haar_theta_follows_pai_law():
    th, al = [], []
    for s in range(300):
        t, _, _ = decompose("clements", torch.from_numpy(unitary_group.rvs(8, random_state=s)))
        th.append(t)
        al.append(alpha_index("clements", 8))
    th, al = torch.cat(th), torch.cat(al)
    for a in (1, 4, 7):
        assert ks_pai(th[al == a], a) < 0.06


def test_quantized_matrix_error_matches_first_order_prediction():
    r = run_quant("clements", 8, bits=(6,), count=50)
    assert r[6]["E_mean"] == pytest.approx(first_order_E(8, 6), rel=0.1)


def test_theory_gains_reproduce_h5c_table():
    g = theory_gains(8)
    assert g["evs"] == pytest.approx(0.17, abs=0.01)
    assert g["evs_anti"] == pytest.approx(-0.84, abs=0.01)
    assert g["compand"] == pytest.approx(1.00, abs=0.01)
    assert theory_gains(1)["evs"] == pytest.approx(-0.50, abs=0.01)
