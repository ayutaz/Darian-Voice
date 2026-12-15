import numpy as np

from .dataset import read


def measures(x):
    x = x.astype(np.float32)
    bands = x[:, :80].reshape(-1, 20, 4).mean(-1).clip(-10, -0.5)
    bands -= bands.mean(1, keepdims=True) * 0.38
    rest = x[:, [81, 82, 83, 84]].clip([-1, -1, -1, -8], [1, 1, 1, 0]).astype(np.float32)
    return np.concatenate((bands, rest), 1)


def landmarks(tokens, lens):
    idx = np.repeat(np.arange(len(tokens)), lens)
    y = tokens[idx]
    p = (np.arange(len(idx)) + 0.5 - (lens.cumsum() - lens)[idx]) / lens[idx]
    return y, p


def estimate(data):
    total = np.zeros((76, 24))
    squares = np.zeros_like(total)
    counts = np.zeros((76, 1))
    for d, x in data:
        t = np.array(d["tokens"])
        l = np.array(d["dur"])
        y, p = landmarks(t, l)
        use = (p >= 0.27) & (p <= 0.73)
        hot = np.eye(76, dtype=np.float32)[y] * use[:, None]
        total += hot.T @ x
        squares += hot.T @ (x * x)
        counts += hot.sum(0)[:, None]
    mean = total / counts.clip(1)
    var = (squares / counts.clip(1) - mean**2).clip(
        np.r_[np.full(20, 0.5), 0.11, 0.09, 0.09, 0.6], None
    )
    scale = var.mean(0) * 0.6 + var * 0.4
    return mean.astype("f"), scale.astype("f"), counts[:, 0]


def adjust(t, l, x, model, penalty=0.95, span=6, flux=0.58):
    mean, var, cnt = model
    active = np.flatnonzero(l > 0)
    ids = t[active]
    old = l[active]
    ends = old.cumsum()
    c = ends[:-1]
    left = ids[:-1]
    right = ids[1:]
    k = np.arange(-span, span + 1)
    valid = (left >= 17) & (right >= 17) & (left != right) & (cnt[left] > 24) & (cnt[right] > 24)
    shift = c[:, None] + k
    z = x[shift.clip(0, len(x) - 1)]

    def cost(i):
        val = ((z - mean[i, None, :]) ** 2 / var[i, None, :]).clip(max=6.0)
        return val[:, :, :20].mean(-1) + 0.42 * val[:, :, 20:].mean(-1)

    delta = (cost(left) - cost(right)).clip(-2, 2)
    a = np.pad(np.cumsum(delta[:, :-1], axis=1), ((0, 0), (1, 0)))
    movement = np.pad(np.mean(abs(np.diff(z[:, :, :20], axis=1)), axis=-1), ((0, 0), (1, 0)))
    a += penalty * k[None] ** 2 / 6 - flux * movement
    reach = np.maximum(0, (old - 3) // 2)
    allowed = (k >= -reach[:-1, None]) & (k <= reach[1:, None])
    adjust = k[np.where(allowed, a, 1.0e3).argmin(1)] * valid
    ends[:-1] += adjust
    out = l.copy()
    out[active] = np.diff(ends, prepend=0)
    assert min(out[active]) > 0 and out.sum() == len(x)
    return out


def refine(root, items):
    def features(d):
        return measures(read(root, d)[0].numpy())

    subset = [d for d in items if d["split"] == "train"]
    np.random.default_rng(6051).shuffle(subset)
    model = estimate((d, features(d)) for d in subset[:2048])
    for d in items:
        if d["split"] in ("train", "dev"):
            lens = adjust(np.array(d["tokens"]), np.array(d["dur"]), features(d), model)
            yield {**d, "dur": lens.tolist()}
        else:
            yield d


def register(tokens, lens, real, predicted, duration, span=6):
    def shape(x):
        bands = x[:, :80].reshape(-1, 20, 4).mean(2)
        return np.column_stack(
            (
                bands - 0.35 * bands.mean(1, keepdims=True),
                bands[:, 8:] * 0.38,
                x[:, 81:85] * [0.9, 1, 0.9, 1.2],
            )
        ).astype("f")

    shifts = np.arange(-span, span + 1)
    pos = (np.arange(len(real))[:, None] + shifts).clip(0, len(real) - 1)
    delta = shape(real)[pos] - shape(predicted)[:, None]
    cost = (np.sqrt(0.016 + delta * delta) - 0.126).mean(-1)
    ids = np.flatnonzero(lens)
    phone = tokens[ids] >= 17
    movable = np.r_[False, phone[1:] & phone[:-1], False]
    lengths = lens[ids]
    ends = lengths.cumsum()
    a, b = shifts[None, :, None], shifts[None, None, :]
    n = lengths[:, None, None]
    new = n + b - a
    valid = (new >= np.maximum(1, n * 0.44)) & (new <= np.maximum(n * 1.75, n + 3))
    valid &= movable[:-1, None, None] | (a == 0)
    valid &= movable[1:, None, None] | (b == 0)
    error = np.log1p(new.clip(1)) - duration[ids, None, None]
    score = 0.012 * (b - a) ** 2 + 0.54 * error**2 + 0.0023 * b * b
    for u in (0.08, 0.29, 0.5, 0.71, 0.92):
        x = (ends - lengths + lengths * u).astype(int)[:, None, None]
        phase = a * (1 - u) + b * u + span
        j = phase.astype(int)
        piece = cost[x, j] + (phase - j) * (cost[x, (j + 1).clip(max=span * 2)] - cost[x, j])
        score += piece * n.clip(max=14) / 5

    back = np.empty((len(ids), len(shifts)), np.int16)
    best = np.zeros(len(shifts))
    for i, segment in enumerate(np.where(valid, score, np.inf)):
        path = segment + best[:, None]
        back[i] = path.argmin(0)
        best = path.min(0)
    j = span
    for i in reversed(range(len(ids))):
        ends[i] += j - span
        j = back[i, j]
    result = lens.copy()
    result[ids] = np.diff(ends, prepend=0)
    return result
