import torch

from darian.reader import make_reader
from darian.rhythm import descriptors
from darian.train_bank import Bank


def test_fold_speakers_into_plain_checkpoints():
    torch.manual_seed(490)
    cfg = {"c": 32, "method": "fold"}
    bank = Bank(3, **cfg).eval()
    reader = make_reader(**cfg).eval()
    t, s = [1, 32, 57, 33, 6, 2], [0, 0, 1, 0, 0, 0]
    lens = torch.tensor([[16, 6, 12, 7, 0, 20]])
    ix = torch.arange(len(t)).repeat_interleave(lens[0])[None]
    b = {
        "tok": torch.tensor([t]),
        "s": torch.tensor([s]),
        "feat": descriptors(t, s)[None],
        "style": torch.tensor([0]),
        "turns": torch.zeros(1, 5),
        "lens": lens,
        "ix": ix,
        "loc": torch.rand_like(ix, dtype=torch.float32),
        "weight": torch.ones_like(ix),
    }
    out = bank(b, 1)
    sum(x.square().mean() for x in out).backward()
    assert bank.shift.grad[1].norm() > 0 and not bank.shift.grad[[0, 2]].any()
    assert bank.base.phone.weight.grad.norm() > 0
    reader.load_state_dict(bank.weights(1))
    assert all(torch.equal(x, y) for x, y in zip(out, reader(b), strict=True))
    assert not torch.equal(out[0], bank(b, 2)[0])
