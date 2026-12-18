import math
import pytest
import torch
from sim.model import fft_features, freq_order, PhotonicLinear, Net, WNet, PHASE_KEYS, part_of

G = lambda s: torch.Generator().manual_seed(s)


def rand_W(n, seed):
    g = G(seed)
    return (torch.randn(n, n, generator=g) + 1j * torch.randn(n, n, generator=g)).to(torch.complex64) / math.sqrt(2 * n)


def test_freq_order_lowest_k_first_ties_by_ky_kx():
    o = freq_order(28, 28, 16)
    assert o[:5] == [(0, 0), (-1, 0), (0, -1), (0, 1), (1, 0)]
    r = [math.hypot(*k) for k in o]
    assert r == sorted(r) and len(o) == 16 and len(set(o)) == 16


def test_fft_features_values_and_unit_norm():
    img = torch.rand(3, 28, 28, generator=G(0))
    f = fft_features(img, 16)
    assert f.shape == (3, 16) and f.dtype == torch.complex64
    assert torch.allclose(f.abs().pow(2).sum(1), torch.ones(3), atol=1e-6)
    F = torch.fft.fftshift(torch.fft.fft2(img), dim=(-2, -1))
    raw = torch.stack([F[:, ky + 14, kx + 14] for ky, kx in freq_order(28, 28, 16)], 1)
    assert torch.allclose(f, raw / raw.abs().pow(2).sum(1, keepdim=True).sqrt(), atol=1e-6)


@pytest.mark.parametrize("kind", ["clements", "reck"])
def test_from_W_reproduces_W(kind):
    n = 8
    W = rand_W(n, 1)
    layer = PhotonicLinear(kind, n).from_W(W)
    x = torch.randn(5, n, generator=G(2)) + 1j * torch.randn(5, n, generator=G(3))
    assert (layer(x.to(torch.complex64)) - x.to(torch.complex64) @ W.T).abs().max() < 1e-5
    assert layer.sigma.min() >= 0 and layer.sigma.max() <= math.pi


def test_phase_keys_and_parts():
    layer = PhotonicLinear("clements", 4)
    assert set(dict(layer.named_parameters())) == set(PHASE_KEYS) | {"s"}
    assert [part_of(k) for k in PHASE_KEYS] == ["theta", "phi", "phi", "theta", "phi", "phi", "theta"]
    n_phase = sum(getattr(layer, k).numel() for k in PHASE_KEYS if k != "sigma")
    assert n_phase == 2 * 4 * 4


def test_transform_hook_sees_all_groups_and_changes_output():
    n = 8
    layer = PhotonicLinear("clements", n).from_W(rand_W(n, 4))
    x = torch.randn(2, n, generator=G(5)).to(torch.complex64)
    seen = []

    def ident(p):
        seen.append(sorted(p))
        return p

    assert torch.equal(layer(x, ident), layer(x))
    assert seen == [sorted(PHASE_KEYS)]
    shift = lambda p: {k: v + 0.1 for k, v in p.items()}
    assert (layer(x, shift) - layer(x)).abs().max() > 1e-3


def test_reck_and_clements_nets_from_same_W_agree():
    n = 16
    wnet = WNet(n)
    with torch.no_grad():
        wnet.W1.copy_(rand_W(n, 6))
        wnet.W2.copy_(rand_W(n, 7))
    x = fft_features(torch.rand(4, 28, 28, generator=G(8)), n)
    ref = wnet(x)
    for kind in ("clements", "reck"):
        net = Net(kind, n).from_wnet(wnet)
        assert net(x).shape == (4, 10)
        assert (net(x) - ref).abs().max() < 1e-5 * ref.abs().max()


def test_wnet_init_and_small_n_rejected():
    w = WNet(32)
    assert w.W1.dtype == torch.complex64
    assert abs(w.W1.abs().pow(2).mean().item() * 32 - 1) < 0.1  # CN(0, 1/N)
    with pytest.raises(ValueError):
        WNet(8)


def test_net_accepts_one_transform_per_layer():
    n = 16
    net = Net("clements", n).from_wnet(WNet(n))
    x = fft_features(torch.rand(2, 28, 28, generator=G(9)), n)
    calls = []
    tag = lambda name: (lambda p: calls.append(name) or p)
    net(x, (tag("l1"), tag("l2")))
    assert calls == ["l1", "l2"]
