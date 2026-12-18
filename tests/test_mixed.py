import torch
from sim.mixed import BMAX, BMIN, allocate, bits_for


def test_allocate_hits_exact_budget_and_favours_sensitive_mzis():
    s = torch.tensor([[1.0, 1.0]] * 10 + [[100.0, 100.0]] * 10)
    b = allocate(s, 5)
    assert b.double().mean() == 5 and b.min() >= BMIN and b.max() <= BMAX
    assert b[10:].double().mean() > b[:10].double().mean()


def test_random_arm_permutes_the_sensitivity_bits():
    n = 8
    s = torch.rand(4 * n * (n - 1) // 2, 2, generator=torch.Generator().manual_seed(0))
    a, r = bits_for("sens", 4, n, s), bits_for("random", 4, n, s, seed=3)
    assert torch.equal(torch.bincount(a), torch.bincount(r)) and not torch.equal(a, r)
    assert bits_for("uniform", 4, n).unique().tolist() == [4] and bits_for("alpha", 5, n).double().mean() == 5
