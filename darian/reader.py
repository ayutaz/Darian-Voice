import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import restored
from .pool import avg_pool1d
from .rhythm import NFEAT, STYLES, emphasize, inflect, nasal, onset, timing
from .vocoder import Mixer


def smooth(x, win=5):
    return avg_pool1d(x.transpose(1, 2), win, 1, win // 2, count_include_pad=False).transpose(1, 2)


def gather(x, idx):
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class Attn(nn.Module):
    def __init__(self, c, h=4, drop=0.10):
        super().__init__()
        self.heads = h
        self.norm = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, c * 3)
        self.out = nn.Linear(c, c)
        self.drop = nn.Dropout(drop)
        self.register_buffer("slope", torch.tensor([0.015, 0.06, 0.18, 0.45]), persistent=False)

    def forward(self, x, m, proj=None):
        proj = self if proj is None else proj
        b, n, c = x.shape
        q, k, v = proj.qkv(self.norm(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        j = torch.arange(n)
        bias = -self.slope[:, None, None] * (j[:, None] - j).abs()
        bias = bias[None].masked_fill(~m.transpose(1, 2)[:, None], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, bias)
        return (x + self.drop(proj.out(a.transpose(1, 2).reshape(b, n, c)))) * m


class Stack(nn.ModuleList):
    def fold(self):
        for kind, stride, fields in ((Mixer, 2, ("up", "down")), (Attn, 1, ("qkv", "out"))):
            ids = [i for i, block in enumerate(self) if isinstance(block, kind)]
            for i, idx in enumerate(ids[stride:]):
                block = self[idx]
                block.source = ids[i % stride]
                for name in fields:
                    delattr(block, name)

    def forward(self, x, mask):
        for i, block in enumerate(self):
            x = block(x, mask, self[getattr(block, "source", i)])
        return x


class Reader(nn.Module):
    def __init__(self, c=96, layers=5, before=3, after=5, drop=0.115, **kw):
        super().__init__()
        self.c = c
        self.phone = nn.Embedding(76, c, padding_idx=0)
        self.stress = nn.Embedding(3, c)
        self.info = nn.Linear(NFEAT, c)
        self.style = nn.Embedding(len(STYLES), c)
        self.profile = nn.Linear(5, c)
        self.encode = Stack()
        for i in range(layers):
            self.encode.append(Mixer(c, 2, 5, 1, drop))
            if i in (1, 3):
                self.encode.append(Attn(c, 4, drop))
        self.post = nn.LayerNorm(c)
        self.duration = nn.Sequential(nn.Linear(c, c // 2), nn.SiLU(), nn.Linear(c // 2, 2))
        self.time = nn.Sequential(nn.Linear(8, c), nn.SiLU(), nn.Linear(c, c))
        self.before = Stack([Mixer(c, 2, 5, d, drop * 0.7) for d in [1, 2, 4, 8, 1][:before]])
        self.prosody = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 5))
        self.pcond = nn.Linear(5, c)
        self.f0code = nn.Sequential(nn.Linear(26, c), nn.SiLU(), nn.Linear(c, c))
        self.after = Stack([Mixer(c, 2, 5, d, drop * 0.65) for d in [1, 2, 4, 2, 1, 4, 1, 1][:after]])
        self.out = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 80))
        self.register_buffer(
            "partial", torch.logspace(math.log10(1.0), math.log10(26), 13), persistent=False
        )

    def tokens(self, tok, s, feat, style, turns, **_):
        mask = (tok != 0).unsqueeze(-1)
        context = self.style(style) * 0.21 + self.profile(turns) * 0.47
        h = (self.phone(tok) + self.stress(s) * 0.31 + self.info(feat) + context[:, None]) * mask
        h = self.post(self.encode(h, mask)) * mask
        dur = self.duration(h)
        result = torch.stack((dur[:, :, 0] * 0.65 + 2.1, dur[:, :, 1] * 2), -1)
        return h, result

    def expand(self, h, ix, lens, loc, weight, **_):
        mask = (weight > 0).unsqueeze(-1)
        n = lens.gather(1, ix).float()
        a = loc * n
        b = n - a
        x = torch.stack(
            (
                loc,
                loc.square(),
                n.log1p() * 0.4,
                (-a * 0.5).exp(),
                (-b * 0.5).exp(),
                (loc - 0.5).abs(),
                (loc * math.pi).sin(),
                (loc * math.pi).cos(),
            ),
            -1,
        )
        z = (gather(h, ix) + self.time(x)) * mask
        z = self.before(z, mask)
        p = self.prosody(z)
        pitch = smooth(p[:, :, :1] * mask, 7) / smooth(mask.float(), 7).clamp_min(1 / 7)
        return z, torch.cat((pitch, p[:, :, 1:]), -1), mask

    def spectrum(self, z, pros, mask):
        u = self.partial * pros[:, :, :1]
        h = z + self.pcond(pros) + self.f0code(torch.cat((u.cos(), u.sin()), -1))
        return self.out(self.after(h, mask)) + 0.54 * pros[:, :, 4:5]

    def predict(self, b, teach):
        return self.acoustic(b, *self.tokens(**b), teach)

    def acoustic(self, b, h, d, teach):
        z, p, mask = self.expand(h, **b)
        q = p
        if teach:
            truth = torch.rand(len(p), 1, 1) < teach
            prog = b["y"][:, :, 80:] + 0.028 * torch.randn_like(p)
            q = torch.where(truth, prog, p)
        spec = self.spectrum(z, q, mask)
        return z, torch.cat([spec, p], 2), d, mask

    def packet(self, z, x):
        return torch.cat((x, self.bridge(z)), 2) if hasattr(self, "bridge") else x

    def forward(self, b, teach=0.0):
        z, p, d, _ = self.predict(b, teach)
        return self.packet(z, p), d

    def fit(self, b, teach):
        p, d = self(b, teach)
        return p, objective(b, p, d)

    def loss(self, b, teach):
        return self.fit(b, teach)[1]

    def refine(self, z, p, **sampling):
        return p

    @staticmethod
    def lengths(d, tok, speed=1.0, pause=1.0):
        n = d[:, :, 0].clamp(0, 5).expm1() / speed
        l = torch.where(
            tok >= 17,
            n.round().long().clamp(2, 60),
            torch.where(d[:, :, 1] > 0, (n * pause).round().long().clamp(1, 90), 0),
        )
        l[0, 0] = 16
        l[0, -1] = 20
        return l

    def inference(
        self,
        tok,
        s,
        feat,
        style,
        turns,
        speed=1.0,
        pause=1.0,
        params=None,
        ending=None,
        phrases=None,
        expression=None,
        variation=0.62,
        **sampling,
    ):
        gesture = None
        if variation and hasattr(self, "takes"):
            from .takes import apply, sample

            shift, gesture = sample(self.takes.weight, sampling.get("seed", 73), variation)
            turns = turns + shift
        h, d = self.tokens(tok, s, feat, style, turns, **sampling)
        lens = self.lengths(d, tok, speed, pause)
        if ending is not None:
            lens[0, -2] = 0
            for i in range(tok.size(1) - 3, 0, -1):
                if tok[0, i] >= 43:
                    lens[0, i] = max(8, round(lens[0, i].item() * 1.09))
                    break
                if tok[0, i] >= 17:
                    lens[0, i].clamp_min_(8 if i == tok.size(1) - 3 else 4)
        if phrases is not None:
            x = lens[:, 1:-2]
            short = (x.float() * 0.68 + 0.5).long().clamp_min(5)
            lens[:, 1:-2] = torch.where((tok[:, 1:-2] < 17) & (x > 6), short, x)
        if expression:
            timing(tok[0], s[0], lens[0], connected=ending is not None)
        if gesture is not None:
            apply(gesture, tok[0], lens[0])
        if expression:
            onset(tok[0], lens[0], speed, ending is not None)
        ix = torch.arange(tok.size(1)).repeat_interleave(lens[0])[None]
        loc = (torch.arange(ix.size(1)) + 0.5 - (lens.cumsum(1) - lens)[0, ix]) / lens[0, ix]
        z, p, mask = self.expand(h, ix, lens, loc, torch.ones_like(loc))
        if ending is not None:
            vowels = (tok.gather(1, ix)[0] >= 43).nonzero().flatten()
            if vowels.numel():
                start = vowels[0]
                end = vowels[-1] - 1
                center = p[0, vowels, 0].mean()
                delta = (center + ending - p[0, end, 0]).clamp(-0.6, 0.88)
                j = torch.arange(start, ix.size(1)) - end
                curve = (-0.5 * (j / 11).square()).exp()
                width = 1.55 if expression else 1
                p[0, start:, 0] = center + width * torch.tanh(
                    (p[0, start:, 0] - center + 0.82 * delta * curve) / width
                )
                p[0, start:, 4] += 0.15 * (j > -10) * (-0.5 * (j / 10).square()).exp()
        if phrases is not None:
            inflect(tok[0], lens[0], p[0], phrases)
        if expression:
            emphasize(tok[0], s[0], lens[0], p[0], expression)
        if gesture is not None:
            apply(gesture, tok[0], lens[0], ix[0], loc[0], p[0])
        if params is not None:
            p = params(p, ix)
        spec = self.spectrum(z, p, mask)
        x = self.refine(z, torch.cat((spec, p), -1), **sampling)
        if hasattr(self, "detail"):
            x = self.detail(x, amount=0.82, **sampling)
        if expression and ending is not None:
            nasal(tok[0], lens[0], x[0])
        return self.packet(z, restored(x)), lens, ix


def weighted(x, w):
    return (x * w).sum() / w.sum().clamp(min=0.001)


def objective(b, p, d):
    p = p[:, :, :85]
    t = b["y"]
    lens = b["lens"]
    phone = b["tok"] >= 17
    speech = lens > 0
    trust = b["trust"]
    length = weighted((d[:, :, 0] - lens.float().log1p()).abs(), speech.float() * trust)
    pause = weighted(
        F.binary_cross_entropy_with_logits(d[:, :, 1], speech.float(), reduction="none"),
        (~phone).float() * trust,
    )
    error = (p - t).abs()
    valid = b["weight"]
    pw = (t[:, :, 82] + 1).clamp(0, 2) * 0.5
    pitch = weighted(error[:, :, 80], valid * (0.14 + pw.square()))
    quality = weighted(error[:, :, 81:84].mean(-1), valid)
    energy = weighted(error[:, :, 84], valid)
    shape = weighted(error[:, :, :80].mean(-1), valid)
    bands = p[:, :, :80] - t[:, :, :80]
    texture = weighted(bands.diff(dim=-1).abs().mean(-1), valid)

    def change(n):
        diff = (p[:, n:] - p[:, :-n]) - (t[:, n:] - t[:, :-n])
        w = valid[:, n:] * valid[:, :-n]
        return weighted(
            diff[:, :, :80].abs().mean(-1) + 0.22 * diff[:, :, 80].abs() + 0.18 * diff[:, :, 84].abs(),
            w,
        )

    delta = change(1) + 0.38 * change(6)
    loss = (
        0.46 * length
        + 0.13 * pause
        + 0.44 * pitch
        + 0.39 * quality
        + 0.56 * energy
        + 2.5 * shape
        + 0.22 * texture
        + 0.55 * delta
    )
    return loss, torch.stack([length, pause, pitch, quality, energy, shape, texture, delta]).detach()


def make_reader(method="plain", detail=0, width=0, bridge=0, takes=0, breath=0, **kwargs):
    if takes or breath:
        reader = make_reader(method, detail=detail, width=width, bridge=bridge, **kwargs)
        if takes:
            reader.takes = nn.Embedding(26, 16)
        if breath:
            reader.breath = nn.Embedding(7, 70)
        return reader
    if detail:
        from .detail import Detail

        reader = make_reader(method, bridge=bridge, **kwargs)
        reader.detail = Detail(c=width, depth=detail)
        return reader
    if bridge:
        reader = make_reader(method, **kwargs)
        reader.bridge = nn.Sequential(nn.LayerNorm(reader.c), nn.Linear(reader.c, bridge))
        nn.init.normal_(reader.bridge[1].weight, std=0.004)
        nn.init.zeros_(reader.bridge[1].bias)
        return reader
    if method in {"plain", "fold"}:
        reader = Reader(**kwargs)
        if method == "fold":
            for stack in (reader.encode, reader.before, reader.after):
                stack.fold()
        return reader
    if method == "flow":
        from .flow import Flow

        return Flow(**kwargs)
    if method in {"arc", "score"}:
        from .arc import Arc

        return Arc(color=method == "score", **kwargs)
    if method == "pulse":
        from .pulse import Pulse

        return Pulse(**kwargs)
    raise ValueError(method)
