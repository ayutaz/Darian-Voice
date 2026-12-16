"""Float32 islands for mixed precision training.

Under torch.autocast the networks run in bfloat16 or float16, but FFTs, phases,
spectral logs and loss reductions must stay in float32. Without autocast every
helper here calls straight through, so CPU results are unchanged.
"""

from contextlib import nullcontext
from functools import lru_cache, wraps

import torch
from torch.nn import functional as F

from .features import HOP, hann, melmap


def active(kind):
    try:
        return torch.is_autocast_enabled(kind)
    except RuntimeError:  # a device type without autocast support
        return False


def full(device):
    """Disable autocast on device, or do nothing when it is off."""
    kind = torch.device(device).type
    return torch.autocast(kind, enabled=False) if active(kind) else nullcontext()


def exact(fn):
    """Run fn with autocast disabled and its floating point tensor arguments in float32."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        tensor = next((a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)), None)
        if tensor is None or not active(tensor.device.type):
            return fn(*args, **kwargs)

        def up(a):
            return a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a

        with torch.autocast(tensor.device.type, enabled=False):
            return fn(*map(up, args), **{k: up(v) for k, v in kwargs.items()})

    return wrapper


@lru_cache(None)
def cached(name, n, device):
    """features.hann or features.melmap built on the CPU (so the shared caches stay
    on the CPU) and copied once to device."""
    with torch.device("cpu"):
        value = hann(n) if name == "hann" else melmap(n)
    return value.to(device)


def spec(y, n=1024, hop=HOP):
    """features.spec in float32 with the window on the device of y."""
    pad = (n - hop) // 2
    return torch.fft.rfft(
        F.pad(y.float(), (pad, pad)).unfold(-1, n, hop) * cached("hann", n, str(y.device))
    )
