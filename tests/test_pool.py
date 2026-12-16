import pytest
import torch
import torch.nn.functional as F

from darian.pool import avg_pool1d, windowed


@pytest.mark.parametrize("shape,k", [((2, 1, 20), 7), ((9, 1, 152), 7), ((2, 3, 20), 5), ((1, 4, 9), 11)])
def test_windowed_matches_avg_pool(shape, k):
    x = torch.randn(*shape, dtype=torch.float64)
    ref = F.avg_pool1d(x, k, 1, k // 2, count_include_pad=False)
    assert torch.allclose(windowed(x, k, k // 2), ref, atol=1e-12)
    x.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: windowed(t, k, k // 2), (x,))


def test_cpu_path_is_unchanged():
    x = torch.randn(3, 2, 40)
    assert torch.equal(avg_pool1d(x, 7, 1, 3, count_include_pad=False), F.avg_pool1d(x, 7, 1, 3, count_include_pad=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gradient_is_correct():
    for shape in ((2, 1, 20), (2, 3, 20), (9, 1, 152)):
        x = torch.randn(*shape, dtype=torch.float64, device="cuda", requires_grad=True)
        assert torch.autograd.gradcheck(lambda t: avg_pool1d(t, 7, 1, 3, count_include_pad=False), (x,))
