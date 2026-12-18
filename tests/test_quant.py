import math
import pytest
import torch
from sim.quant import grid, quantize, ste, pai_pdf

PI, TWO_PI = math.pi, 2 * math.pi
G = lambda s: torch.Generator().manual_seed(s)


def circ_err(x, q):
    d = torch.remainder(x - q + PI, TWO_PI) - PI
    return d


def pai_sample(alpha, size, gen):
    # inverse CDF of p(θ) = α sin(θ/2) cos^{2α−1}(θ/2): F = 1 − cos^{2α}(θ/2)
    u = torch.rand(size, generator=gen, dtype=torch.float64)
    return 2 * torch.arccos(u ** (1 / (2 * alpha)))


def gain_bits(x, la, lb):
    """½·log₂(MSE under grid la / MSE under grid lb) on θ samples x."""
    ea = (quantize(x, la, circular=False) - x).pow(2).mean()
    eb = (quantize(x, lb, circular=False) - x).pow(2).mean()
    return 0.5 * math.log2(ea / eb)


@pytest.mark.parametrize("b", range(2, 9))
def test_eps_phi_rounding_noise_matches_hamerly(b):
    x = torch.rand(200_000, generator=G(b), dtype=torch.float64) * TWO_PI
    s = circ_err(x, quantize(x, grid("eps", b, "phi"), circular=True)).std()
    assert abs(s / (PI / (math.sqrt(3) * 2 ** b)) - 1) < 0.02


@pytest.mark.parametrize("b", range(2, 9))
def test_level_formulas(b):
    L, k = 2 ** b, torch.arange(2 ** b, dtype=torch.float64)
    th = grid("eps", b, "theta")
    assert th[0] == 0 and th[-1] == PI and th.numel() == L
    assert torch.allclose(grid("eps", b, "phi"), TWO_PI * k / L)
    assert torch.allclose(grid("eps_lit", b, "theta"), TWO_PI * k / (L - 1))
    assert torch.allclose(grid("evs", b, "phi"), TWO_PI * (k / L) ** 2)
    assert torch.allclose(grid("evs", b, "theta"), PI * (k / (L - 1)) ** 2)
    assert torch.allclose(grid("evs_anti", b, "theta"), PI - PI * (k / (L - 1)) ** 2)


def test_circular_rounding_near_two_pi_goes_to_level_zero():
    lv = grid("eps", 3, "phi")
    q = quantize(torch.tensor([TWO_PI - 1e-6, 1e-6], dtype=torch.float64), lv, circular=True)
    assert torch.equal(q, torch.zeros(2, dtype=torch.float64))


def test_quantize_returns_grid_values_only():
    lv = grid("evs", 4, "phi")
    x = torch.rand(1000, generator=G(1), dtype=torch.float64) * TWO_PI
    q = quantize(x, lv, circular=True)
    assert torch.isin(q, lv).all()


def test_per_mzi_levels_broadcast():
    lv = torch.stack([grid("eps", 2, "theta"), grid("evs", 2, "theta")])  # (2, 4)
    q = quantize(torch.tensor([0.3, 0.3], dtype=torch.float64), lv, circular=False)
    assert q[0] == lv[0, 0] and q[1] == lv[1, 1]


@pytest.mark.parametrize("v", [0.0, PI, 1.234])
def test_ste_gradient_is_identity_at_boundaries(v):
    x = torch.tensor([v, v], dtype=torch.float64, requires_grad=True)
    y = ste(x, grid("eps", 3, "theta"), circular=False)
    (y * torch.tensor([2.0, 3.0], dtype=torch.float64)).sum().backward()
    assert torch.equal(x.grad, torch.tensor([2.0, 3.0], dtype=torch.float64))
    assert torch.isin(y.detach(), grid("eps", 3, "theta")).all()


def test_pai_pdf_normalized():
    t = torch.linspace(0, PI, 20001, dtype=torch.float64)
    for a in (1, 2, 8, 64):
        assert abs(torch.trapezoid(pai_pdf(t, a), t) - 1) < 1e-6


def test_evs_gain_alpha8_b5_matches_h5c():
    x = pai_sample(8, 400_000, G(8))
    g = gain_bits(x, grid("eps", 5, "theta"), grid("evs", 5, "theta"))
    assert abs(g - 0.17) < 0.02


def test_haar_compander_gain_alpha8_b7_matches_panter_dite():
    x = pai_sample(8, 400_000, G(9))
    g = gain_bits(x, grid("eps", 7, "theta"), grid("compand", 7, "theta", alpha=8))
    assert abs(g - 1.00) < 0.08


def test_kde_compander_close_to_haar_compander():
    x = pai_sample(8, 400_000, G(10))
    data = pai_sample(8, 20_000, G(11))
    g_kde = gain_bits(x, grid("eps", 6, "theta"), grid("compand", 6, "theta", data=data))
    g_haar = gain_bits(x, grid("eps", 6, "theta"), grid("compand", 6, "theta", alpha=8))
    assert abs(g_kde - g_haar) < 0.15


def test_kmeans_beats_eps_on_concentrated_data():
    x = pai_sample(32, 50_000, G(12))
    lv = grid("kmeans", 3, "theta", data=x)
    assert lv.numel() == 8
    assert gain_bits(x, grid("eps", 3, "theta"), lv) > 0.5
    assert torch.equal(lv, grid("kmeans", 3, "theta", data=x))  # deterministic


def test_evs_anti_rejects_phi():
    with pytest.raises(ValueError):
        grid("evs_anti", 3, "phi")


def test_roq_grid_keeps_only_voltage_codes_below_v2pi():
    # ROQ (DATE 2020, l.124–141, 167, 218): φ = π(v/v_π)², v = 10.8·k/(2^b−1) V, v_π = 4.36 V; codes with
    # φ ≥ 2π are wrap-clipped to 0, so only the codes below v_2π = √2·v_π give distinct levels.
    assert [len(grid("roq", b, "phi")) for b in (3, 4, 6, 8)] == [4, 9, 36, 146]
    for part in ("theta", "phi"):  # one DAC drives every heater
        lv = grid("roq", 4, part)
        assert lv[0] == 0 and lv.max() < TWO_PI and torch.all(lv.diff() > 0)
        assert lv[-1] == pytest.approx(PI * (8 * 10.8 / 15 / 4.36) ** 2)
