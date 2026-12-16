"""Average pooling whose CUDA gradient is correct.

On CUDA (seen with torch 2.7.1+cu128 on an RTX 3090) the backward pass of
``F.avg_pool1d(..., count_include_pad=False)`` returns wrong gradients for some
shapes (``torch.autograd.gradcheck`` fails in float64), which made the reader's
pitch loss diverge on GPU while CPU training was stable. On CUDA, stride-1
pooling without padded counts is computed here from windowed sums instead.
On CPU this calls ``F.avg_pool1d`` unchanged, so CPU results are bit-identical.
"""

import torch
import torch.nn.functional as F


def avg_pool1d(x, kernel, stride=1, padding=0, ceil_mode=False, count_include_pad=True):
    if not x.is_cuda or count_include_pad or ceil_mode or stride != 1:
        return F.avg_pool1d(x, kernel, stride, padding, ceil_mode=ceil_mode, count_include_pad=count_include_pad)
    return windowed(x, kernel, padding)


def windowed(x, kernel, padding):
    """Stride-1 average over valid (unpadded) samples, from windowed sums."""
    total = F.pad(x, (padding, padding)).unfold(-1, kernel, 1).sum(-1)
    ones = F.pad(torch.ones_like(x[..., :1, :]), (padding, padding))
    count = ones.unfold(-1, kernel, 1).sum(-1)
    return total / count
