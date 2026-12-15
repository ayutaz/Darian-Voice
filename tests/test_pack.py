import pytest
import torch

from darian.pack import decode, encode, unpack


@pytest.mark.parametrize("bits", [3, 4, 5, 6, 7, 8])
def test_blocks(bits):
    torch.manual_seed(90)
    source = [torch.zeros(16, 16), torch.randn(96, 87), torch.rand(57), torch.randn(6, 1, 5)]
    dest = [torch.empty_like(p) for p in source]
    data = encode(source, bits)
    decode(dest, data, bits)
    assert not dest[0].any()
    assert (source[1] - dest[1]).square().mean().sqrt() < 2.0 / (1 << bits)
    assert torch.allclose(source[2], dest[2], atol=0.001)
    assert torch.allclose(source[3], dest[3], atol=0.002)
    with pytest.raises(ValueError):
        decode(dest, data[:-1], bits)


def test_bad_payload():
    with pytest.raises(ValueError):
        unpack(bytes(256))


@pytest.mark.parametrize("bits", [3, 4, 6])
def test_training_grid(bits):
    from darian.trainer import rounded

    net = torch.nn.Sequential(torch.nn.Linear(77, 18), torch.nn.Linear(18, 3))
    trained = [p.detach().clone() for p in net.parameters()]
    packed = [torch.empty_like(t) for t in trained]
    decode(packed, encode(trained, bits), bits)
    with rounded(net, bits):
        for x, y in zip(net.parameters(), packed, strict=True):
            assert torch.equal(x, y)
        net(torch.randn(2, 77)).sum().backward()
    for x, y in zip(net.parameters(), trained, strict=True):
        assert torch.equal(x, y) and x.grad.isfinite().all()


def test_asymmetric_codes():
    x = torch.tensor([[0.25, 0.5, 0.75, 1.0] * 16, [-0.25, -0.5, -0.75, -1.0] * 16])
    y = torch.empty_like(x)
    data = encode([x], 3)
    decode([y], data, 3)
    assert torch.equal(x, y)
    with pytest.raises(ValueError):
        encode([torch.tensor([70000.0])], 4)


def test_calibration_recovers_correlated_inputs():
    torch.manual_seed(18)
    x = torch.randn(47, 73)
    z = torch.randn(96, 8) @ torch.randn(8, 73)
    stats = {0: (z.T @ z).numpy()}
    baseline = encode([x], 3)
    data = encode([x], 3, stats)
    assert len(data) == len(baseline) and data == encode([x], 3, stats)

    def error(buf):
        y = torch.empty_like(x)
        decode([y], buf, 3)
        return ((x - y) @ z.T).norm()

    assert error(data) < 0.6 * error(baseline)
