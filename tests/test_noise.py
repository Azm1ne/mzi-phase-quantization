import math
import pytest
import torch
from sim.mesh import layout
from sim.mesh import wrap
from sim.noise import iid, gamma, omega, mismatch, crosstalk, precompensate, residual
from sim.quant import grid, quantize

TWO_PI = 2 * math.pi
G = lambda s: torch.Generator().manual_seed(s)


def circ(d):
    return (torch.remainder(d + math.pi, TWO_PI) - math.pi).abs()


def slots(kind, n):
    return [(c, m) for c, col in enumerate(layout(kind, n)) for m in col]


@pytest.mark.parametrize("kind", ["clements", "reck"])
@pytest.mark.parametrize("n", [5, 8])
def test_nn_omega_couples_only_adjacent_same_type_same_column(kind, n):
    eps = 0.03
    O = omega(kind, n, eps).to_dense()
    s, k = slots(kind, n), len(slots(kind, n))
    assert O.shape == (2 * k, 2 * k)
    assert torch.equal(O, O.T) and torch.all(torch.diagonal(O) == 0)
    for i, j in torch.nonzero(O).tolist():
        assert (i < k) == (j < k)  # same type: θ-θ or φ-φ
        (c1, m1), (c2, m2) = s[i % k], s[j % k]
        assert c1 == c2 and abs(m1 - m2) == 2
        assert math.isclose(O[i, j].item(), eps)
    # every adjacent pair in a column is coupled, in both blocks
    expect = sum(2 * (len(col) - 1) for col in layout(kind, n)) * 2
    assert torch.count_nonzero(O) == expect


def test_decay_omega_matches_form_and_contains_nn():
    O_nn = omega("clements", 8, 0.03).to_dense()
    O_d = omega("clements", 8, 0.03, model="decay").to_dense()
    nz = O_nn != 0
    assert torch.allclose(O_d[nz], O_nn[nz])
    s, k = slots("clements", 8), len(slots("clements", 8))
    for i, j in torch.nonzero(O_d).tolist():
        d = abs(s[i % k][1] - s[j % k][1]) // 2
        assert math.isclose(O_d[i, j].item(), 0.03 * math.exp(-(d - 1)))


def test_precompensation_inverts_crosstalk_up_to_wrap_residual():
    n, eps = 16, 0.05
    O = omega("clements", n, eps)
    k = n * (n - 1) // 2
    g = G(3)
    target = torch.cat([torch.rand(k, generator=g, dtype=torch.float64) * math.pi,
                        torch.rand(k, generator=g, dtype=torch.float64) * TWO_PI])
    prog = precompensate(target, O)
    assert prog.min() >= 0 and prog.max() < TWO_PI
    err = circ(crosstalk(prog, O) - target)
    assert (err < 1e-6).float().mean() >= 0.95


def test_precompensation_does_not_depend_on_iteration_parity():
    n, eps = 32, 0.1  # Jacobi falls into a period-2 cycle near the wrap point at this ε
    O = omega("clements", n, eps)
    k = n * (n - 1) // 2
    g = G(5)
    target = torch.cat([torch.rand(k, generator=g, dtype=torch.float64) * math.pi,
                        torch.rand(k, generator=g, dtype=torch.float64) * TWO_PI])
    assert torch.equal(precompensate(target, O, 20), precompensate(target, O, 21))


def test_precompensation_wraps_negative_programmed_phases():
    O = omega("clements", 4, 0.1)
    target = torch.zeros(12, dtype=torch.float64) + 1e-4  # neighbours' heat pushes programs below 0
    target[0] = 3.0
    prog = precompensate(target, O)
    assert prog.min() >= 0 and prog.max() < TWO_PI


def test_iid_std():
    x = torch.zeros(100_000, dtype=torch.float64)
    for s in (0.01, 0.1):
        assert abs(iid(x, s, G(1)).std() / s - 1) < 0.02


def test_gamma_is_multiplicative():
    x = torch.full((100_000,), 2.0, dtype=torch.float64)
    y = gamma(x, 0.005, G(2))
    assert abs((y / x - 1).std() / 0.005 - 1) < 0.02
    assert torch.equal(gamma(torch.zeros(5, dtype=torch.float64), 0.005, G(2)), torch.zeros(5, dtype=torch.float64))


def test_mismatch_perturbs_entries_relatively():
    O = omega("clements", 16, 0.03)
    assert torch.equal(mismatch(O, 0.0, G(4)).to_dense(), O.to_dense())
    M = mismatch(O, 0.3, G(4)).coalesce()
    assert torch.equal(M.indices(), O.coalesce().indices())
    rel = M.values() / O.coalesce().values() - 1
    assert abs(rel.std() / 0.3 - 1) < 0.1


def test_noise_reproducible_with_same_generator():
    x = torch.zeros(10, dtype=torch.float64)
    assert torch.equal(iid(x, 0.1, G(7)), iid(x, 0.1, G(7)))


def test_precompensation_quantizes_inside_the_loop():
    # owner Q1 (DECISIONS #23): every Jacobi iterate is put on the DAC grid, so the program solves
    # prog = Q(wrap(target − Ω·prog)); quantizing after the loop misses that for ≈ 6 % of heaters here
    n, eps, b = 16, 0.05, 4
    O = omega("clements", n, eps)
    k = n * (n - 1) // 2
    g = G(7)
    target = torch.cat([torch.rand(k, generator=g, dtype=torch.float64) * math.pi,
                        torch.rand(k, generator=g, dtype=torch.float64) * TWO_PI])
    lt, lp = grid("eps", b, "theta"), grid("eps", b, "phi")
    q = lambda h: torch.cat([quantize(h[:k], lt, True), quantize(h[k:], lp, True)])
    prog = precompensate(target, O, quant=q)
    assert torch.equal(q(prog), prog)
    assert torch.equal(q(wrap(target - torch.sparse.mm(O, prog[:, None]).squeeze(1))), prog)
    after = q(precompensate(target, O))
    assert residual(prog, target, O).pow(2).mean() < residual(after, target, O).pow(2).mean()


def test_residual_is_the_circular_error_of_the_realized_phases():
    O = omega("clements", 4, 0.1)
    t = torch.full((12,), 0.5, dtype=torch.float64)
    r = residual(t, t, O)
    assert torch.allclose(r, crosstalk(t, O) - t) and r.abs().max() > 0
    assert residual(t + TWO_PI, t, O * 0).abs().max() < 1e-12  # a full turn is no error
