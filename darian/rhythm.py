import numpy as np
import torch

from .pool import avg_pool1d

STYLES = [
    "neutral",
    "worried",
    "curious",
    "disappointed",
    "amused",
    "relieved",
    "sad",
    "angry",
    "excited",
    "surprised",
    "annoyed",
]


def descriptors(ids, stress):
    n = len(ids)
    phone = np.array(ids) >= 17
    vowel = np.array(ids) >= 43
    strong = (np.array(stress) > 0) & vowel
    word = np.flatnonzero(~phone)
    bound = np.flatnonzero(np.isin(ids, [1, 2, 5, 6, 7, 8, 9, 10, 15, 16]))
    j = np.arange(n)

    def side(marks):
        left = marks[(np.searchsorted(marks, j, side="right") - 1).clip(min=0)]
        right = marks[np.searchsorted(marks, j, side="left").clip(max=len(marks) - 1)]
        return left, right

    a, b = side(word)
    c, d = side(bound)
    l, r = side(np.unique(np.r_[0, np.flatnonzero(strong), n - 1]))
    ta = np.asarray(ids)
    num = np.cumsum(phone)
    stack = [
        phone,
        vowel,
        strong,
        ta == 3,
        ta == 5,
        ta == 7,
        ta == 8,
        ta[d] == 7,
        ta[d] == 8,
        ta[d] == 5,
        ta[c] == 5,
        np.isin(ta, [17, 19, 21, 23, 25, 27, 29, 31, 39]),
        (ta >= 32) & (ta <= 38),
        (j - a) / (b - a + 1),
        (b - j) / (b - a + 1),
        (j - c) / (d - c + 1),
        (d - j) / (d - c + 1),
        (num[j] + 0.5) / (num[-1] + 1),
        np.log1p(b - a) / 3,
        np.log1p(d - c) / 4,
    ]
    for dist in [j - a, b - j, j - c, d - j, j - l, r - j, j, n - 1 - j]:
        stack.extend([np.exp(-dist * 0.45), np.exp(-dist * 0.08)])
    return torch.from_numpy(np.array(stack, dtype="float32").T.copy())


NFEAT = 36


def inflect(tokens, lengths, p, targets):
    start = pos = last = 0
    aims = iter(targets)
    for i, (t, n) in enumerate(zip(tokens.tolist(), lengths.tolist(), strict=True)):
        if t >= 43:
            last = pos + n - 2
        if 5 <= t <= 10:
            target = next(aims, 0.23)
            if last > start and pos - start > 6:
                h = p[start : last + 2]
                w = (h[:, 2] + 0.3).clamp(0, 1)
                center = (h[:, 0] * w).sum() / w.sum().clamp_min(1)
                diff = (center + target - p[last, 0]).clamp(-0.75, 1.25)
                d = torch.arange(start, pos) - last
                tail = (-0.5 * (d / 9).square()).exp()
                p[start:pos, 0] = center + 1.25 * torch.tanh(
                    (p[start:pos, 0] - center + 0.91 * diff * tail) / 1.2
                )
                p[start:pos, 4] += 0.08 * (d > -14) * tail
            start = pos + n
        pos += n
        if i == 0:
            start = pos


def timing(t, s, lengths, connected=False):
    final = False
    for i in range(len(t) - 2, 0, -1):
        if t[i] < 17:
            final = 5 <= t[i] <= 10
        if t[i] == 3 and lengths[i] < 14:
            lengths[i] = 0
        if t[i] >= 43:
            rate = (1.14 if final else 1.09) if s[i] == 1 else 1 if s[i] else 0.92
            lengths[i] = max(2, int(lengths[i].item() * rate + 0.5))
    if not connected:
        return
    start = 1
    for i in range(1, len(t) - 1):
        if t[i] >= 17:
            continue
        if t[i] == 3 and not s[start:i].any():
            rest = 0
            for j in range(start, i):
                n = lengths[j].item() * (0.86 if t[j] >= 43 else 0.9132) + rest
                length = max(2, int(n + 0.5))
                lengths[j] = length
                rest = n - length
        if 5 <= t[i] <= 10 and i < len(t) - 2 and lengths[i] > 4:
            lengths[i] = max(4, int(lengths[i].item() * 0.78 + 0.5))
        start = i + 1


def onset(t, lengths, speed, connected):
    def hold(i, n):
        lengths[i].clamp_min_(int(n / speed + 0.5))

    if len(t) > 3:
        if connected and t[1] == 18 and t[2] in (35, 36):
            lengths[1].clamp_min_(8)
        if t[1] in (26, 31):
            hold(1, 5)
        if 35 <= t[1] <= 38:
            hold(1, 7)
        if 17 <= t[1] < 43 and t[2] >= 43 and t[3] < 17:
            hold(2, 6)
    for i in (t == 44).nonzero().flatten().tolist():
        if 0 < i < len(t) - 1 and t[i - 1] < 17 and t[i + 1] < 17:
            hold(i, 5)


def emphasize(t, s, lengths, p, expression):
    spread, contrast, accent, rise = expression
    w = (p[:, 2] + 0.3).clamp(0, 1)
    pitch = p[:, 0].clone()
    center = (pitch * w).sum() / w.sum().clamp_min(1)
    marks = torch.zeros_like(pitch)
    pos = 0
    for token, stress, n in zip(t.tolist(), s.tolist(), lengths.tolist(), strict=True):
        if token >= 43 and stress:
            a = accent if stress == 1 else accent * 0.38
            lo, hi = max(0, pos - 20), min(len(p), pos + n + 24)
            u = (torch.arange(lo, hi) - pos - 0.35 * n) / min(10, max(5, 0.85 * n))
            marks[lo:hi] += a * ((-0.5 * u.square()).exp() - 0.72 * (-0.5 * (u - 1.6).square()).exp())
        pos += n
    j = torch.arange(len(p))
    lead = p[(j + 2).clamp_max(len(p) - 1), 4] - p[(j - 2).clamp_min(0), 4]
    slow = avg_pool1d(pitch[None], 13, 1, 6, count_include_pad=False)[0]
    motion = marks + rise * lead + contrast * (pitch - slow)
    p[:, 0] = center + (spread * (pitch - center) + motion).clamp(-1.58, 1.78)
    p[:, 4] += 0.16 * marks


def nasal(t, lengths, x):
    phones = (t >= 17).nonzero().flatten()
    if not len(phones) or not 32 <= t[phones[-1]] <= 34:
        return
    j = phones[-1].item()
    end = lengths[: j + 1].sum().item()
    y = x[end - min(18, lengths[j].item()) : end]
    hi = y[:, 40:80].mean(1)
    voiced = (1.4 * (y[:, 81] + 0.09)).clamp(0, 1)
    gain = (hi - hi.cummin(0).values - 0.17).clamp(0, 0.89) * voiced
    y[:, :80] -= gain[:, None] * ((torch.arange(80) - 7) / 27).clamp(0, 1)
