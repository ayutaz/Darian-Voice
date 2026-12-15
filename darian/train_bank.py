import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import TextClips, bookends, clip_key, collate, mask_cuts, prepare, read, rows
from .dynamics import articulation, dynamics
from .reader import make_reader, objective
from .rhythm import STYLES
from .say import load
from .train_reader import imitate
from .trainer import parser, run, save


class Index:
    def __init__(self, root, rng, limit, guard):
        self.data = []
        self.root = root
        meta = rows(root, "train")
        rng.shuffle(meta)
        if limit:
            meta = meta[:limit]
        turns = {}
        self.size = len(meta)
        for row in meta:
            item = bookends(prepare(row, read(root, row)[0]))
            if guard:
                mask_cuts(item)
            style = item["style"]
            turns.setdefault(STYLES[style], []).append(item["turns"])
            side = (
                torch.column_stack([item[k] for k in ("tok", "s", "lens", "trust", "feat")])
                .half()
                .numpy()
            )
            stream = not (root / (clip_key(row) + ".pt")).is_file()
            frame = (
                torch.column_stack(
                    [item[k] for k in ("ix", "loc", "weight")] + [item["y"][:, 80 if stream else 0 :]]
                )
                .half()
                .numpy()
            )
            self.data.append((row["i"], item["offset"], style, item["turns"], side, frame))
        self.data.sort(key=lambda a: len(a[4]))
        self.profiles = {k: torch.stack(v).median(dim=0).values.tolist() for k, v in turns.items()}

    def clip(self, i):
        key, offset, style, turns, side, frame = self.data[i]
        a, b = torch.from_numpy(side), torch.from_numpy(frame)
        item = {
            "i": key,
            "offset": offset,
            "style": style,
            "turns": turns,
            "tok": a[:, 0].long(),
            "s": a[:, 1].long(),
            "lens": a[:, 2].long(),
            "trust": a[:, 3],
            "feat": a[:, 4:],
            "curve": a[:, 0:1],
            "ix": b[:, 0].long(),
            "loc": b[:, 1],
            "weight": b[:, 2],
            "y": b[:, 3:],
        }
        if b.size(1) == 8:
            item["mel"] = self.root / "cond" / f"{key}.npy"
        return item

    def sample(self, rng, batch, crop):
        i = int(rng.integers(self.size))
        d = max(2 * batch, self.size // 9)
        ids = rng.integers(max(i - d, 0), min(i + d, self.size), batch)
        return collate([self.clip(k) for k in ids], rng, crop)


class Bank(nn.Module):
    def __init__(self, count, **opts):
        super().__init__()
        self.base = make_reader(**opts)
        keys = {
            k + "." + v
            for k, m in self.base.named_modules()
            if isinstance(m, nn.LayerNorm)
            for v in ("weight", "bias")
        }
        keys.update(["profile.bias", "out.1.bias", "prosody.1.bias", "duration.2.bias"])
        self.keys = {k: w.numel() for k, w in self.base.named_parameters() if k in keys}
        self.shift = nn.Parameter(torch.randn(count, sum(self.keys.values())) * 0.023)

    def patch(self, voice):
        base = dict(self.base.named_parameters())
        delta = self.shift[voice].split(list(self.keys.values()))
        return {k: base[k] + v for k, v in zip(self.keys, delta, strict=True)}

    def forward(self, b, voice, teach=0.0):
        return torch.func.functional_call(self.base, self.patch(voice), (b, teach))

    def weights(self, voice):
        return {**self.base.state_dict(), **{k: v.detach() for k, v in self.patch(voice).items()}}


def setup(args, folder):
    domains = voices(args)
    rng = np.random.default_rng(args.seed)
    if args.method not in ("plain", "fold"):
        raise ValueError("Select a plain or folded reader")
    net = Bank(len(domains), **vars(args))
    train, dev, tutors = [], [], []
    for path, teacher, name in domains:
        root = Path(path)
        clips = Index(root, rng, args.limit, name in args.guard)
        train.append(clips)
        dev.append(TextClips(root, "dev", args.dev, True))
        tutors.append(load(teacher, make_reader).requires_grad_(False))
        (folder / (name + "-profiles.json")).write_text(json.dumps(clips.profiles))

    def step(net, rng, k):
        i = int(rng.integers(len(train)))
        b = train[i].sample(rng, args.batch, args.crop)
        b["turns"] += torch.randn_like(b["turns"]) * 0.06
        phase = k / args.steps
        chance = 0.28 * max(0.23, 1 - phase / 0.7)
        x, d = net(b, i, chance)
        base, stats = objective(b, x, d)
        cost = imitate(b, x, d, *tutors[i](b))
        detail = articulation(b, x)
        flow = dynamics(b["y"], x, b["weight"])
        loss = base + (0.92 - 0.61 * phase) * cost + args.articulation * detail + args.dynamics * flow
        return loss, torch.cat([stats, torch.stack((cost, detail, flow)).detach()])

    def valid(net):
        r = []
        for i, corpus in enumerate(dev):
            cells = []
            for j in range(0, corpus.size, 5):
                b = collate(corpus.data[j : j + 5])
                x, d = net(b, i)
                value, stats = objective(b, x, d)
                cells.append(
                    [value.item(), stats[0].item(), stats[5].item(), articulation(b, x).item()]
                )
            r.extend(np.mean(cells, 0))
        return r

    return net, step, valid


def voices(args):
    domains = [[args.data, args.teacher, args.label], *args.domain]
    labels = [v[2] for v in domains]
    if len(labels) != len(set(labels)) or not all(k.isidentifier() for k in labels):
        raise ValueError("Choose a unique identifier for each voice")
    if not set(args.guard).issubset(labels):
        raise ValueError("Unknown voice for cut detection")
    return domains


def export(path, folder):
    opts = json.loads((path.parent / "args.json").read_text())
    names = [opts["label"], *[d[2] for d in opts["domain"]]]
    model = Bank(len(names), **opts)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    folder.mkdir(exist_ok=True, parents=True)
    for i, label in enumerate(names):
        if not label.isidentifier():
            raise ValueError(label)
        target = folder / label
        target.mkdir(exist_ok=True)
        (target / "args.json").write_text(json.dumps({**opts, "speaker": label}))
        (target / "profiles.json").write_bytes((path.parent / (label + "-profiles.json")).read_bytes())
        save(model.weights(i), target / "reader.pt")


if __name__ == "__main__":
    p = parser(
        "train_bank",
        method="fold",
        label="primary",
        teacher="",
        c=64,
        layers=5,
        before=3,
        after=5,
        steps=118000,
        batch=9,
        crop=149,
        lr=0.00187,
        drop=0.058,
        articulation=0.34,
        dynamics=0.2,
        dev=8,
        seed=825617,
        every=4000,
        warm=425,
    )
    p.add_argument("--domain", nargs=3, action="append", default=[])
    p.add_argument("--guard", nargs="+", default=[])
    args = p.parse_args()
    if args.start:
        p.error("Use --resume with a speaker bank checkpoint")
    if not args.teacher:
        p.error("Pass a teacher for each voice")
    step = run(args, setup)
    export(Path(args.out) / f"ema-{step}.pt", Path(args.out) / "voices")
