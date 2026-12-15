import torch

from darian.reader import Reader
from darian.rhythm import descriptors


def test_positive_durations():
    torch.manual_seed(211)
    model = Reader().eval()
    ids, stress = [1, 31, 60, 3, 32, 14, 6, 2], [0, 0, 1, 0, 0, 0, 0, 0]
    tok, acc = torch.tensor([ids]), torch.tensor([stress])
    x, d, owner = model.inference(
        tok, acc, descriptors(ids, stress)[None], torch.tensor([0]), torch.zeros(1, 5)
    )
    assert x.shape == (1, d.sum(), 85)
    assert owner.shape[1] == x.shape[1]
    assert (d[tok >= 17] > 0).all()
    assert torch.isfinite(x).all()


def test_question_turns_before_the_final_consonant():
    torch.manual_seed(316)
    model = Reader(c=32).eval()
    ids, stress = [1, 31, 60, 27, 7, 2], [0, 0, 1, 0, 0, 0]

    def rise(aim):
        x, lens, owner = model.inference(
            torch.tensor([ids]),
            torch.tensor([stress]),
            descriptors(ids, stress)[None],
            torch.tensor([0]),
            torch.zeros(1, 5),
            ending=aim,
        )
        assert lens[0, -2] == 0 and lens[0, -1] == 20
        assert lens[0, 2] >= 8 and lens[0, 3] >= 8
        return x[0, owner[0] == 2, 80][-2]

    assert rise(0.69) > rise(-0.46)


def test_phrase_rise_does_not_change_following_clause():
    from darian.rhythm import inflect

    t = torch.tensor([1, 48, 7, 53, 6, 2])
    lengths = torch.tensor([2, 23, 9, 17, 5, 8])
    p = torch.zeros(int(lengths.sum()), 5)
    inflect(t, lengths, p, [0.7, -0.54])
    assert p[23, 0] > 0.45 and p[49, 0] < -0.4
    assert p[25:34].count_nonzero() == 0


def test_phone_loss_ignores_padding():
    from darian.train_aligner import Recognizer

    m = Recognizer(32).eval().requires_grad_(False)
    x = torch.randn(2, 31, 85)
    w = torch.ones(2, 31)
    w[0, -5:] = 0
    y = x.clone()
    y[0, -5:] += 3
    assert m.contrast(x, y, w).abs() < 1e-6
    y[1, :10] -= 1
    y.requires_grad_()
    loss = m.contrast(x, y, w)
    loss.backward()
    assert loss > 0 and y.grad[1].norm() > 0 and y.grad[0, -5:].norm() == 0


def test_pitch_invariant_to_right_padding():
    model = Reader(c=32).eval()
    h = torch.randn(1, 1, 32)

    def expand(n):
        pos = torch.arange(n)[None]
        return model.expand(h, pos * 0, torch.tensor([[8]]), (pos + 0.5) / 8, pos < 8)[1][:, :8, 0]

    torch.testing.assert_close(expand(8), expand(13))


def test_emphasis_tracks_stress_without_spilling_into_silence():
    from darian.rhythm import emphasize, timing

    t = torch.tensor([1, 43, 3, 52, 3, 46, 17, 6, 2])
    s = torch.tensor([0, 1, 0, 0, 0, 1, 0, 0, 0])
    lens = torch.tensor([22, 20, 7, 20, 16, 20, 5, 0, 26])
    timing(t, s, lens)
    assert lens.tolist() == [22, 22, 0, 18, 16, 23, 5, 0, 26]
    p = torch.zeros(int(lens.sum()), 5)
    emphasize(t, s, lens, p, (1.15, 0.49, 0.13, 0.025))
    assert p[29, 0] > 0.09 and p[47, 0] < 0 and p[86, 4] > 0
    assert p[0, 0] == p[-1, 0] == 0


def test_connected_words_keep_stress_and_consonants():
    from darian.rhythm import timing

    tok = torch.tensor([1, 19, 43, 3, 25, 50, 5, 35, 44, 3, 19, 49, 6, 2])
    stress = torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0])
    lengths = torch.tensor([16, 9, 13, 0, 6, 12, 15, 2, 2, 0, 7, 17, 0, 20])
    timing(tok, stress, lengths, connected=True)
    assert lengths.tolist() == [16, 8, 11, 0, 6, 14, 12, 2, 2, 0, 7, 19, 0, 20]


def test_final_nasal_controls_only_voiced_high_frequency_rebounds():
    from darian.rhythm import nasal

    lengths = torch.tensor([3, 7, 14, 0, 4])
    x = torch.ones(28, 85)
    x[11:15, 40:80] -= 1
    x[19, 81] = -1
    ref = x.clone()
    for phone in (21, 27, 28, 43):
        nasal(torch.tensor([1, 49, phone, 6, 2]), lengths, x)
        assert torch.equal(x, ref)
    nasal(torch.tensor([1, 49, 34, 6, 2]), lengths, x)
    assert x[17, 55] < 0.24
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[15:24, 8:80] = True
    mask[19] = False
    assert torch.equal(x[~mask], ref[~mask])


def test_questions_keep_the_speakers_register():
    from types import SimpleNamespace

    from darian.say import Voice

    voice = Voice.__new__(Voice)
    voice.profiles = {"neutral": [-0.8, -0.31, -0.18, 0.12, 0.05]}
    voice.phones = lambda _: ([1, 52, 27, 7, 2], [0, 1, 0, 0, 0])
    voice.reader = SimpleNamespace(inference=lambda *a, **kw: (a[4][0], kw["ending"]))
    q, up = voice.plan("Is it?", cadence=True, expression=True)
    w, down = voice.plan("What is it?", cadence=True, expression=True)
    assert up > 0 > down
    torch.testing.assert_close(q - w, torch.tensor([0.2, 0, 0, 0, 0]))
    assert q[0] < -0.5


@torch.inference_mode()
def test_initial_b_survives_a_following_liquid():
    model = Reader(c=32).eval()
    model.duration[-1].weight.zero_()
    model.duration[-1].bias.fill_(-3)

    def first(phone, following):
        ids = [1, phone, following, 60, 19, 6, 2]
        stress = [0, 0, 0, 1, 0, 0, 0]
        _, lengths, _ = model.inference(
            torch.tensor([ids]),
            torch.tensor([stress]),
            descriptors(ids, stress)[None],
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, 5),
            ending=-0.42,
            expression=[1.19, 0.55, 0.15, 0.043],
        )
        return lengths[0, 1]

    assert first(18, 35) == first(18, 36) == 8
    assert first(18, 60) == first(20, 36) == 2


def test_fold_reuses_projections_and_keeps_context_filters():
    from darian.reader import make_reader

    base = make_reader(c=48)
    small = make_reader(method="fold", c=48)
    assert sum(p.numel() for p in small.parameters()) < 0.6 * sum(p.numel() for p in base.parameters())
    tok = torch.tensor([[1, 21, 50, 20, 6, 2]])
    x, _ = small.tokens(
        tok,
        torch.zeros_like(tok),
        torch.zeros(1, 6, small.info.in_features),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, 5),
    )
    x[:, :, 0].sum().backward()
    assert all(block.local.weight.grad.norm() > 0 for block in small.encode if hasattr(block, "local"))


def test_distill_skips_padding_and_pause_lengths():
    from darian.train_reader import imitate

    b = {
        "tok": torch.tensor([[1, 19, 2, 0]]),
        "trust": torch.ones(1, 4),
        "weight": torch.tensor([[1.0, 0.0]]),
    }
    x = torch.randn(1, 2, 85, requires_grad=True)
    d = torch.randn(1, 4, 2, requires_grad=True)
    cost = imitate(b, x, d, torch.zeros(1, 2, 105), torch.zeros_like(d))
    cost.backward()
    assert x.grad[0, 0].abs().sum() and not x.grad[0, 1].any()
    assert d.grad[0, 1, 0] and d.grad.count_nonzero() == 1


def test_weak_syllables_at_different_speeds():
    from darian.rhythm import onset

    t = torch.tensor([1, 31, 45, 3, 44, 3, 44, 33, 6, 2])
    for speed, first, vowel in [(1.0, 5, 6), (1.25, 4, 5)]:
        lens = torch.tensor([16, 2, 3, 0, 2, 0, 3, 6, 0, 20])
        onset(t, lens, speed, False)
        assert lens.tolist() == [16, first, vowel, 0, first, 0, 3, 6, 0, 20]
    lengths = torch.tensor([16, 2, 3, 0, 20])
    onset(torch.tensor([1, 38, 48, 6, 2]), lengths, 1.0, True)
    assert lengths.tolist() == [16, 7, 6, 0, 20]
