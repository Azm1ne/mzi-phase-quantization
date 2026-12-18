import math
import torch
from scipy.stats import unitary_group
from sim.model import Net, WNet, PHASE_KEYS
from sim.evaluate import mc_accuracy, matrix_error, eval_transform, crn_generator, precomp_residual
from sim.noise import omega

N = 16


def nets():
    torch.manual_seed(0)
    w = WNet(N)
    return Net("clements", N).from_wnet(w), Net("reck", N).from_wnet(w)


def data():
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(200, N, generator=g) + 1j * torch.randn(200, N, generator=g)).to(torch.complex64)
    return x, torch.randint(0, 10, (200,), generator=g)


def test_matrix_error():
    U = torch.from_numpy(unitary_group.rvs(8, random_state=0))
    E, F = matrix_error(U, U)
    assert E < 1e-12 and abs(F - 1) < 1e-12
    E2, F2 = matrix_error(U * complex(math.cos(0.3), math.sin(0.3)), U)
    assert E2 > 0.1 and abs(F2 - 1) < 1e-12  # fidelity ignores a global phase
    assert abs(matrix_error(U, -U)[0] - 2.0) < 1e-12


def test_common_random_numbers_identical_across_models():
    pa = {k: torch.rand(10) for k in PHASE_KEYS}
    pb = {k: torch.rand(10) + 1 for k in PHASE_KEYS}
    da = {k: v - pa[k] for k, v in eval_transform(None, 0.05, crn_generator(2, 7))(pa).items()}
    db = {k: v - pb[k] for k, v in eval_transform(None, 0.05, crn_generator(2, 7))(pb).items()}
    assert all(torch.allclose(da[k], db[k], atol=1e-6) for k in PHASE_KEYS)


def test_mc_accuracy_shape_determinism_and_zero_sigma():
    c, r = nets()
    x, y = data()
    out = mc_accuracy(c, x, y, [0.0, 0.05], draws=4)
    assert len(out[0.0]) == 1 and len(out[0.05]) == 4
    assert out == mc_accuracy(c, x, y, [0.0, 0.05], draws=4)
    # identical function at σ = 0: Reck and Clements agree (§5.3)
    assert out[0.0] == mc_accuracy(r, x, y, [0.0], draws=4)[0.0]


def test_mc_accuracy_with_crosstalk_mismatch_draws():
    c, _ = nets()
    x, y = data()
    est = omega("clements", N, 0.03)
    out = mc_accuracy(c, x, y, [0.0], draws=3, omega_est=est, r=0.3, precomp=True)
    assert len(out[0.0]) == 3 and all(0 <= a <= 1 for a in out[0.0])


def test_device_draws_do_not_shift_phase_noise():
    from sim.evaluate import device_generator
    z = {k: torch.zeros(120 if k.endswith(("theta", "phi")) else 16) for k in PHASE_KEYS}
    outs = [eval_transform(None, 0.05, crn_generator(2, 7), omega_est=om, r=0.3, dgen=device_generator(7))(z)
            for om in (None, omega("clements", N, 0.03), omega("reck", N, 0.03))]
    assert all(torch.equal(outs[0][k], o[k]) for o in outs[1:] for k in PHASE_KEYS)


def test_sigma_index_comes_from_the_fixed_grid():
    import pytest
    c, _ = nets()
    x, y = data()
    assert mc_accuracy(c, x, y, [0.05], draws=3)[0.05] == mc_accuracy(c, x, y, [0.0, 0.05], draws=3)[0.05]
    with pytest.raises(ValueError):
        mc_accuracy(c, x, y, [0.04], draws=1)


def test_precomp_residual_logs_rms_and_max_over_all_heaters():
    from sim.train import grid_levels
    c, _ = nets()
    cfg = {"b": 8, "grid": {"theta": "eps", "phi": "eps"}}
    lv = tuple(grid_levels(l, cfg) for l in (c.l1, c.l2))
    small = precomp_residual(c, lv, omega("clements", N, 1e-6))
    step = 2 * math.pi / 2 ** 8  # φ step; θ step π/255 is about half of it
    assert 0 < small["rms"] < step / math.sqrt(12) and small["max"] <= step / 2 + 1e-9  # rounding only
    big = precomp_residual(c, lv, omega("clements", N, 0.1))
    assert set(big) == {"rms", "max"} and big["rms"] >= small["rms"] and big["max"] >= big["rms"]
