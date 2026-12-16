import json
from pathlib import Path

import numpy as np
import torch

from .critic import Game, Phase, Trajectory, Wave
from .dataset import TextClips, collate
from .dynamics import articulation, dynamics
from .reader import make_reader, objective, weighted
from .say import load
from .trainer import fetch, parser, run


def imitate(b, x, d, target, durations):
    diff = (x[:, :, :85] - target[:, :, :85]).abs()
    pitch = diff[:, :, 80] * (0.5 + 0.5 * target[:, :, 82]).clamp(0.16, 1)
    error = (
        2.2 * diff[:, :, :80].mean(-1)
        + 0.45 * pitch
        + 0.44 * diff[:, :, 81:84].mean(-1)
        + 0.54 * diff[:, :, 84]
    )
    phone = (b["tok"] >= 17) * b["trust"]
    return weighted(error, b["weight"]) + 0.56 * weighted(
        (durations[:, :, 0] - d[:, :, 0]).abs(), phone
    )


def setup(args, folder):
    root = Path(args.data)
    device = getattr(args, "device", "cpu")
    train = TextClips(
        root, limit=args.limit or None, edges=args.edges, stream=args.stream, guard=args.guard
    )
    dev = TextClips(root, "dev", args.dev, args.edges, guard=args.guard)
    (folder / "profiles.json").write_text(json.dumps(train.profiles()))

    net = make_reader(**vars(args))
    if args.teacher:
        if args.method not in {"plain", "fold"}:
            raise ValueError("Distillation requires a plain or folded reader")
        with torch.random.fork_rng(devices=[]):
            reference = load(args.teacher, make_reader).requires_grad_(False).to(device)
    if args.ear:
        from .train_aligner import Recognizer

        with torch.random.fork_rng(devices=[]):
            ear = Recognizer().eval().requires_grad_(False)
        ear.load_state_dict(torch.load(args.ear, map_location="cpu", weights_only=True))
        ear.to(device)

    parts = {"reader": net}
    if args.posterior:
        from .arc import Posterior

        if args.method != "score":
            raise ValueError("Learned contours require --method score")
        parts["posterior"] = Posterior(net.c)
    if args.decoder:
        from .joint import paired
        from .vocoder import make_vocoder

        audio = load(args.decoder, lambda model, **_: make_vocoder(model)).train()
        if args.bridge and args.bridge != audio.pre.out_features:
            raise ValueError("The bridge must match the waveform generator width")
        parts["audio"] = audio
    if len(parts) > 1:
        net = torch.nn.ModuleDict(parts)
    critic = (Phase if args.phase else Wave) if args.decoder else Trajectory
    game = Game(critic(), args.critic) if args.critic else None

    def articulated(b, x, value):
        if not args.articulation:
            return value
        loss, stats = value
        cost = articulation(b, x)
        return loss + args.articulation * cost, torch.cat((stats, cost.detach()[None]))

    def loss(net, rng, k):
        b = fetch(args, train.sample, rng, args.batch, args.crop)
        b["turns"] += torch.randn_like(b["turns"]) * 0.06
        teach = 0.73 * max(0.23, 1 - k / (args.steps * 0.72))
        reader = net.reader if isinstance(net, torch.nn.ModuleDict) else net
        if args.posterior:
            b["posterior"] = net.posterior
        chance = (
            0.0 if args.ear or ((game or args.decoder) and args.method in {"plain", "fold"}) else teach
        )
        if args.teacher:
            x, d = reader(b, chance * 0.44)
            base, stats = objective(b, x, d)
            cost = imitate(b, x, d, *reference(b))
            value = base + 0.78 * cost, torch.cat((stats, cost.detach()[None]))
        else:
            x, value = reader.fit(b, chance)
        value = articulated(b, x, value)
        if args.ear:
            loss, stats = value
            frames = b["tok"].gather(1, b["ix"])
            consonant = (frames >= 17) & (frames < 43)
            cost = ear.contrast(b["y"], x[:, :, :85], b["weight"] * (1 + consonant.float()))
            value = loss + 0.085 * cost, torch.cat((stats, cost.detach()[None]))
        if args.dynamics:
            loss, stats = value
            cost = dynamics(b["y"], x[:, :, :85], b["weight"])
            value = loss + args.dynamics * cost, torch.cat((stats, cost.detach()[None]))
        if args.decoder:
            real, fake, term, scores = paired(root, net.audio, b, x, args.frames, rng, teach)
            value = value[0] + args.joint * term, torch.cat((value[1], scores))
        elif game:
            mask = (b["weight"] > 0)[:, :, None]
            real, fake = b["y"] * mask, x * mask
        return game(k, real, fake, value) if game else value

    def validate(net):
        out = []
        for i in range(0, dev.size, 6):
            b = fetch(args, collate, dev.data[i : i + 6])
            reader = net.reader if isinstance(net, torch.nn.ModuleDict) else net
            x, d = reader(b)
            value, scores = articulated(b, x, objective(b, x, d))
            if args.decoder:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(719)
                    _, _, term, extra = paired(
                        root, net.audio, b, x, args.frames, np.random.default_rng(719), 0
                    )
                scores = torch.cat((scores, term[None], extra))
            out.append([value.item(), *scores.tolist()])
        return np.mean(out, 0)

    setup = (net, loss, validate)
    return (*setup, game) if game else setup


if __name__ == "__main__":
    p = parser(
        "train_reader",
        method="plain",
        ear="",
        teacher="",
        depth=6,
        critic=0.0,
        dynamics=0.0,
        articulation=0.0,
        decoder="",
        bridge=0,
        frames=36,
        joint=0.55,
        batch=9,
        crop=148,
        c=96,
        layers=5,
        before=3,
        after=5,
        drop=0.125,
        steps=16000,
    )
    p.add_argument("--posterior", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--guard", action="store_true")
    p.add_argument("--edges", action="store_true")
    p.add_argument("--phase", action="store_true")
    args = p.parse_args()
    if args.phase and not args.decoder:
        p.error("A phase discriminator requires --decoder")
    if args.bridge and not args.decoder:
        p.error("A waveform bridge requires --decoder")
    if args.decoder:
        args.model = json.loads((Path(args.decoder).parent / "args.json").read_text())["model"]
    run(args, setup)
