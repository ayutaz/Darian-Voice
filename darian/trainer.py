import copy
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


@contextmanager
def rounded(net, bits, strength=1.0):
    if not bits:
        yield
        return
    from .pack import grid

    if bits not in range(3, 9):
        raise ValueError("Use 3 to 8 bits")
    params = list(net.parameters())
    originals = [v.detach().clone() for v in params]
    try:
        with torch.no_grad():
            for x in params:
                if x.ndim == 2:
                    step, points = grid(x.detach().numpy(), bits)
                    y = torch.from_numpy((step * points).ravel()[: x.numel()]).view_as(x)
                else:
                    y = x.half().float()
                if strength == 1:
                    x.copy_(y)
                else:
                    x.lerp_(y, strength)
        yield
    finally:
        with torch.no_grad():
            torch._foreach_copy_(params, originals)


def run(args, setup):
    stop = args.steps if args.until is None else args.until
    if not 1 <= stop <= args.steps:
        raise ValueError("Select a stop step from 1 to --steps")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    folder = Path(args.out)
    folder.mkdir(exist_ok=args.resume, parents=True)
    cfg = folder / "args.json"
    options = {k: v for k, v in vars(args).items() if k not in ("resume", "out", "until")}
    legacy = {"bits": 0}
    if "bridge" in options:
        legacy.update(
            bridge=0,
            guard=False,
            posterior=False,
            ear="",
            teacher="",
            dynamics=0.0,
            articulation=0.0,
            decoder="",
            frames=36,
            joint=0.55,
        )
    if "phase" in options:
        legacy["phase"] = False
    if "mix" in options:
        legacy["mix"] = []
    if "stream" in options:
        legacy["stream"] = False
    if args.resume and {**legacy, **json.loads(cfg.read_text())} != options:
        raise ValueError("Resume with the original settings")
    if not args.resume:
        cfg.write_text(json.dumps(options))
    net, loss_fn, evaluate, *extras = setup(args, folder)
    if args.start and not args.resume:
        start = net.reader if isinstance(net, torch.nn.ModuleDict) else net
        values = torch.load(args.start, weights_only=True, map_location="cpu")
        if hasattr(start, "bridge") and not any(k.startswith("bridge.") for k in values):
            values.update({"bridge." + k: v for k, v in start.bridge.state_dict().items()})
        start.load_state_dict(values)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, betas=(args.beta, 0.98), weight_decay=args.decay, foreach=True
    )
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    step = 0
    elapsed = 0
    if args.resume:
        state = torch.load(folder / "state.pt", weights_only=True, map_location="cpu")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        for obj, values in zip(extras, state.get("extras", []), strict=True):
            obj.load_state_dict(values)
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch"])
        step, elapsed = state["k"], state["elapsed"]
        del state
    if step > stop:
        raise ValueError("The checkpoint is past the stop step")
    saved = elapsed
    begin = time.monotonic()
    stats = []
    for k in range(step + 1, stop + 1):
        cosine = (math.cos(k * math.pi / args.steps) + 1) * 0.5
        opt.param_groups[0]["lr"] = args.lr * min(1, k / args.warm) * (0.08 + 0.92 * cosine)
        opt.zero_grad(set_to_none=True)
        with rounded(net, args.bits, min(1.0, k / args.warm)):
            loss, scores = loss_fn(net, rng, k)
            loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), max(args.ema, 2 / (k + 2))
            )
        stats.append([loss.item(), *scores.detach().tolist(), float(grad)])
        wall = elapsed + time.monotonic() - begin
        if k in (1, 25) or k % 100 == 0:
            print("train", k, round(wall, 2), np.mean(stats, 0).round(5).tolist(), flush=True)
            stats.clear()
        report = k in (250, 500, 1000, stop) or k % args.every == 0
        if report:
            with torch.inference_mode(), rounded(ema, args.bits):
                val = np.asarray(evaluate(ema)).round(5)
            print("development", k, round(wall, 2), val.tolist(), flush=True)
            if isinstance(ema, torch.nn.ModuleDict):
                save(ema.reader.state_dict(), folder / f"ema-{k}.pt")
                if "audio" in ema:
                    save(ema.audio.state_dict(), folder / f"audio-{k}.pt")
            else:
                save(ema.state_dict(), folder / f"ema-{k}.pt")
        if report or wall - saved >= 120:
            saved = wall
            save(
                {
                    "k": k,
                    "elapsed": wall,
                    "model": net.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "extras": [obj.state_dict() for obj in extras],
                    "rng": rng.bit_generator.state,
                    "torch": torch.get_rng_state(),
                },
                folder / "state.pt",
            )
    return stop


def parser(name, **defaults):
    from argparse import ArgumentParser

    p = ArgumentParser(prog=f"python -m darian.{name}")
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--start")
    p.add_argument("--until", type=int, help="Stop at this step. Keep the full learning rate schedule.")
    p.add_argument("--resume", action="store_true")
    for k, v in {
        "threads": 1,
        "bits": 0,
        "limit": 0,
        "dev": 24,
        "every": 1000,
        "seed": 763901,
        "warm": 360,
        "lr": 0.0017,
        "beta": 0.9,
        "decay": 0.015,
        "clip": 2.0,
        "ema": 0.007,
        **defaults,
    }.items():
        p.add_argument("--" + k, default=v, type=type(v))
    return p
