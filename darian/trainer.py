import copy
import json
import math
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .monitor import Monitor, clean, git, write

MACHINE = ("device", "amp", "tensorboard", "keep", "milestones")


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def place(x, device):
    """Move a tensor, or the tensors of a dict, list or tuple, to device."""
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        out = type(x)((k, place(v, device)) for k, v in x.items())
        if hasattr(x, "_metadata"):
            out._metadata = x._metadata
        return out
    if isinstance(x, (list, tuple)):
        return type(x)(place(v, device) for v in x)
    return x


def fetch(args, sample, *values, **options):
    """Draw a batch on the CPU and move it to the training device."""
    device = getattr(args, "device", "cpu")
    if device == "cpu":
        return sample(*values, **options)
    with torch.device("cpu"):
        batch = sample(*values, **options)
    return place(batch, device)


def copy_file(source, path):
    temp = path.with_suffix(".tmp")
    shutil.copyfile(source, temp)
    temp.replace(path)


def prune(folder, keep, protect):
    """Delete all but the newest keep ema-{k}.pt and audio-{k}.pt, never a protected step."""
    if keep <= 0:
        return
    found = {}
    for f in folder.iterdir():
        m = re.fullmatch(r"(?:ema|audio)-(\d+)\.pt", f.name)
        if m:
            found.setdefault(int(m[1]), []).append(f)
    for k in sorted(found)[:-keep]:
        if k not in protect:
            for f in found[k]:
                f.unlink()


def milestones(args):
    text = str(getattr(args, "milestones", "") or "")
    return {int(x) for x in text.replace(" ", "").split(",") if x}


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
                    step, points = grid(x.detach().cpu().numpy(), bits)
                    y = torch.from_numpy((step * points).ravel()[: x.numel()]).view_as(x).to(x.device)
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


@contextmanager
def scope(device, amp="none"):
    """Factory calls on device and, for the training forward pass, autocast."""
    if device == "cpu":
        yield
        return
    kind = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    with torch.device(device), torch.autocast("cuda", dtype=kind, enabled=kind is not None):
        yield


def run(args, setup):
    stop = args.steps if args.until is None else args.until
    if not 1 <= stop <= args.steps:
        raise ValueError("Select a stop step from 1 to --steps")
    device = getattr(args, "device", "cpu")
    amp = getattr(args, "amp", "none")
    cuda = device != "cpu"
    if cuda and (torch.device(device).type != "cuda" or not torch.cuda.is_available()):
        raise ValueError("Select --device cpu, or cuda on a machine with CUDA")
    if amp not in ("none", "bf16", "fp16"):
        raise ValueError("Select --amp none, bf16 or fp16")
    if amp != "none" and not cuda:
        raise ValueError("Mixed precision requires --device cuda")
    if cuda and torch.device(device).index is not None:
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    folder = Path(args.out)
    folder.mkdir(exist_ok=args.resume, parents=True)
    cfg = folder / "args.json"
    options = {k: v for k, v in vars(args).items() if k not in ("resume", "out", "until", *MACHINE)}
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
    if args.resume:
        saved = {k: v for k, v in json.loads(cfg.read_text()).items() if k not in MACHINE}
        if {**legacy, **saved} != options:
            raise ValueError("Resume with the original settings")
    if not args.resume:
        cfg.write_text(json.dumps(options))
    (folder / "done.json").unlink(missing_ok=True)
    info = git()
    net, loss_fn, evaluate, *extras = setup(args, folder)

    def host(x):
        return place(x, "cpu") if cuda else x

    if args.start and not args.resume:
        start = net.reader if isinstance(net, torch.nn.ModuleDict) else net
        values = torch.load(args.start, weights_only=True, map_location="cpu")
        if hasattr(start, "bridge") and not any(k.startswith("bridge.") for k in values):
            values.update({"bridge." + k: v for k, v in start.bridge.state_dict().items()})
        start.load_state_dict(values)
    if cuda:
        net.to(device)
        for obj in extras:
            if hasattr(obj, "to"):
                obj.to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, betas=(args.beta, 0.98), weight_decay=args.decay, foreach=True
    )
    scaler = torch.amp.GradScaler("cuda") if amp == "fp16" else None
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
        if cuda and state.get("cuda"):
            for j, values in enumerate(state["cuda"][: torch.cuda.device_count()]):
                torch.cuda.set_rng_state(values, j)
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        step, elapsed = state["k"], state["elapsed"]
        del state
    if step > stop:
        raise ValueError("The checkpoint is past the stop step")
    best_file = folder / "best.json"
    best = json.loads(best_file.read_text()) if args.resume and best_file.is_file() else None
    protect = {stop, args.steps, *milestones(args)}
    monitor = Monitor(folder, args, stop, device, info, loss_fn, evaluate, step)
    config = clean({k: v for k, v in vars(args).items()})
    saved = elapsed
    wall = elapsed
    begin = time.monotonic()
    stats = []
    for k in range(step + 1, stop + 1):
        cosine = (math.cos(k * math.pi / args.steps) + 1) * 0.5
        opt.param_groups[0]["lr"] = args.lr * min(1, k / args.warm) * (0.08 + 0.92 * cosine)
        opt.zero_grad(set_to_none=True)
        with rounded(net, args.bits, min(1.0, k / args.warm)):
            with scope(device, amp):
                loss, scores = loss_fn(net, rng, k)
            (loss if scaler is None else scaler.scale(loss)).backward()
        if scaler is not None:
            scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), args.clip, error_if_nonfinite=scaler is None
        )
        if scaler is None:
            opt.step()
        else:
            scaler.step(opt)
            scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), max(args.ema, 2 / (k + 2))
            )
        stats.append([loss.item(), *scores.detach().tolist(), float(grad)])
        wall = elapsed + time.monotonic() - begin
        monitor.tick(k, wall)
        if k in (1, 25) or k % 100 == 0:
            means = np.mean(stats, 0)
            print("train", k, round(wall, 2), means.round(5).tolist(), flush=True)
            monitor.on_train(k, wall, means.tolist(), opt.param_groups[0]["lr"])
            stats.clear()
        report = k in (250, 500, 1000, stop) or k % args.every == 0
        if report:
            generator = torch.cuda.get_rng_state() if cuda else None
            with torch.inference_mode(), rounded(ema, args.bits), scope(device):
                val = np.asarray(evaluate(ema)).round(5)
            if cuda:
                torch.cuda.set_rng_state(generator)
            print("development", k, round(wall, 2), val.tolist(), flush=True)
            names = ["ema"]
            if isinstance(ema, torch.nn.ModuleDict):
                save(host(ema.reader.state_dict()), folder / f"ema-{k}.pt")
                if "audio" in ema:
                    save(host(ema.audio.state_dict()), folder / f"audio-{k}.pt")
                    names.append("audio")
            else:
                save(host(ema.state_dict()), folder / f"ema-{k}.pt")
            if val.size and math.isfinite(val[0]) and (best is None or val[0] < best["loss"]):
                best = {"step": k, "loss": float(val[0]), "values": val.tolist(), "wall": wall}
                for name in names:
                    target = "best.pt" if name == "ema" else f"best-{name}.pt"
                    copy_file(folder / f"{name}-{k}.pt", folder / target)
                write(best_file, best)
            prune(folder, getattr(args, "keep", 0), protect | ({best["step"]} if best else set()))
            monitor.on_development(k, wall, val.tolist(), best)
        if report or wall - saved >= 120:
            saved = wall
            save(
                {
                    "k": k,
                    "step": k,
                    "elapsed": wall,
                    "model": host(net.state_dict()),
                    "ema": host(ema.state_dict()),
                    "opt": host(opt.state_dict()),
                    "extras": [host(obj.state_dict()) for obj in extras],
                    "rng": rng.bit_generator.state,
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if cuda else None,
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "seed": args.seed,
                    "config": config,
                    "git": info,
                },
                folder / "state.pt",
            )
    monitor.done(stop, wall)
    monitor.close()
    return stop


def parser(name, **defaults):
    from argparse import ArgumentParser

    p = ArgumentParser(prog=f"python -m darian.{name}")
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--start")
    p.add_argument("--until", type=int, help="Stop at this step. Keep the full learning rate schedule.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    p.add_argument("--amp", default="none", choices=("none", "bf16", "fp16"))
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--keep", type=int, default=0, help="Keep only the newest N ema checkpoints")
    p.add_argument("--milestones", default="", help="Comma separated steps never pruned by --keep")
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
