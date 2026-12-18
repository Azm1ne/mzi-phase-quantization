import math
import pytest
import torch
from scipy.stats import unitary_group
from sim.mesh import mzi, layout, build_unitary, decompose, wrap

TWO_PI = 2 * math.pi
KINDS = ["clements", "reck"]


def haar(n, seed):
    return torch.from_numpy(unitary_group.rvs(n, random_state=seed)).to(torch.complex128)


def test_mzi_matches_definition_B_diag_B_diag():
    th = torch.tensor([0.0, 0.3, 1.7, math.pi], dtype=torch.float64)
    ph = torch.tensor([0.0, 2.1, 5.9, 1.0], dtype=torch.float64)
    B = torch.tensor([[1, 1j], [1j, 1]], dtype=torch.complex128) / math.sqrt(2)
    for t, p in zip(th, ph):
        Dt = torch.diag(torch.stack([torch.exp(1j * t), torch.tensor(1.0 + 0j, dtype=torch.complex128)]))
        Dp = torch.diag(torch.stack([torch.exp(1j * p), torch.tensor(1.0 + 0j, dtype=torch.complex128)]))
        assert torch.allclose(mzi(t, p), B @ Dt @ B @ Dp, atol=1e-12)


def test_mzi_theta0_is_cross_theta_pi_is_bar():
    T0 = mzi(torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64))
    assert torch.allclose(T0.abs(), torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64), atol=1e-12)
    Tpi = mzi(torch.tensor(math.pi, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64))
    assert torch.allclose(Tpi.abs(), torch.eye(2, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 16])
def test_layout_has_n_choose_2_mzis_on_valid_pairs(kind, n):
    cols = layout(kind, n)
    pairs = [(c, m) for c, col in enumerate(cols) for m in col]
    assert len(pairs) == n * (n - 1) // 2
    for c, col in enumerate(cols):
        assert len(col) > 0
        assert all(m % 2 == c % 2 and 0 <= m < n - 1 for m in col)
        assert col == sorted(col)


@pytest.mark.parametrize("n", [3, 4, 5, 8, 16])
def test_depths(n):
    assert len(layout("clements", n)) == n
    assert len(layout("reck", n)) == 2 * n - 3


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [3, 4, 8, 16])
def test_build_unitary_is_unitary_complex64(kind, n):
    g = torch.Generator().manual_seed(n)
    k = n * (n - 1) // 2
    th = torch.rand(k, generator=g) * math.pi
    ph = torch.rand(k, generator=g) * TWO_PI
    sc = torch.rand(n, generator=g) * TWO_PI
    U = build_unitary(kind, n, th, ph, sc)
    assert U.dtype == torch.complex64
    assert (U.conj().T @ U - torch.eye(n, dtype=torch.complex64)).abs().max() < 1e-6


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 8, 16])
def test_decompose_round_trip_and_ranges(kind, n):
    for seed in range(3):
        U = haar(n, 1000 * n + seed)
        th, ph, sc = decompose(kind, U)
        assert th.numel() + ph.numel() + sc.numel() == n * n
        assert th.min() >= 0 and th.max() <= math.pi
        for x in (ph, sc):
            assert x.min() >= 0 and x.max() < TWO_PI
        U2 = build_unitary(kind, n, th, ph, sc)
        assert U2.dtype == torch.complex128
        assert (U2 - U).abs().max() < 1e-10


def test_wrap_maps_into_half_open_interval():
    x = torch.tensor([-1e-17, -TWO_PI, TWO_PI, 3 * TWO_PI + 0.5, -0.25], dtype=torch.float64)
    w = wrap(x)
    assert w.min() >= 0 and w.max() < TWO_PI
    assert torch.allclose(torch.exp(1j * w), torch.exp(1j * x), atol=1e-12)


def test_build_unitary_is_differentiable():
    n = 4
    th = torch.full((6,), 0.4, requires_grad=True)
    ph = torch.full((6,), 1.1, requires_grad=True)
    sc = torch.zeros(4, requires_grad=True)
    U = build_unitary("clements", n, th, ph, sc)
    U.real.sum().backward()
    assert th.grad is not None and torch.isfinite(th.grad).all()
