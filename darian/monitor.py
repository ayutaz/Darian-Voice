"""Run records for the trainer: metrics.jsonl, progress.json, done.json and system statistics."""

import hashlib
import json
import math
import os
import subprocess
import sys
import warnings
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, str, int)) or x is None:
        return x
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return x if math.isfinite(x) else None


def write(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(clean(value), indent=1))
    temp.replace(path)


def git():
    """Commit, dirty flag and sha256 of `git diff HEAD` of the source tree, best effort."""
    root = Path(__file__).resolve().parent.parent
    info = {"commit": None, "dirty": None, "diff_sha256": None}
    if not (root / ".git").exists():
        return info

    def call(*cmd):
        return subprocess.run(
            ["git", *cmd], cwd=root, capture_output=True, timeout=30, check=True
        ).stdout

    try:
        info["commit"] = call("rev-parse", "HEAD").decode().strip()
        info["dirty"] = bool(call("status", "--porcelain", "--untracked-files=no").strip())
        info["diff_sha256"] = hashlib.sha256(call("diff", "HEAD")).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def smi(device):
    """Utilization and memory of one GPU from nvidia-smi, or {} on any failure."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    index = visible[device].strip() if visible[0].strip() and device < len(visible) else str(device)
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
        "-i",
        index,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout
        util, used = out.strip().splitlines()[0].split(",")
        return {"gpu_util": float(util), "gpu_mem_mb": float(used)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


class System:
    def __init__(self, cuda, period=30.0):
        self.cuda = cuda
        self.period = period
        self.checked = None
        self.gpu = {}
        try:
            import psutil

            self.proc = psutil.Process()
            self.proc.cpu_percent(None)
        except ImportError:
            self.proc = None
        self.times = os.times()

    def memory(self):
        if self.proc is not None:
            return {"rss_mb": self.proc.memory_info().rss / 2**20}
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return {"rss_mb": pages * os.sysconf("SC_PAGE_SIZE") / 2**20}
        except (OSError, ValueError, IndexError, AttributeError):
            pass
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return {"rss_peak_mb": peak / (2**20 if sys.platform == "darwin" else 2**10)}
        except (ImportError, OSError):
            return {}

    def cpu(self):
        if self.proc is not None:
            return self.proc.cpu_percent(None)
        now = os.times()
        busy = now.user + now.system - self.times.user - self.times.system
        span = now.elapsed - self.times.elapsed
        self.times = now
        return 100 * busy / span if span > 0 else None

    def stats(self, wall):
        out = {"cpu_percent": self.cpu(), **self.memory()}
        if self.cuda:
            import torch

            if self.checked is None or wall - self.checked >= self.period:
                self.checked = wall
                self.gpu = smi(torch.cuda.current_device())
            out.update(self.gpu)
            out["gpu_mem_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
        return out


def board(folder):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        warnings.warn("TensorBoard is not installed; --tensorboard is ignored", stacklevel=3)
        return None
    return SummaryWriter(str(folder / "tensorboard"))


def scalars(row):
    for key, value in row.items():
        if key in ("kind", "step"):
            continue
        if isinstance(value, dict):
            items = value.items()
        elif isinstance(value, list):
            items = enumerate(value)
        else:
            items = [(None, value)]
        for j, v in items:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                yield f"{row['kind']}/{key}" + ("" if j is None else f"/{j}"), v


def names(fn, values):
    labels = getattr(fn, "names", None)
    if labels and len(labels) == len(values):
        return dict(zip(labels, values, strict=True))
    return list(values)


class Monitor:
    """Writes one metrics.jsonl line per train print and development evaluation,
    and keeps progress.json current."""

    def __init__(self, folder, args, stop, device, info, loss_fn=None, evaluate=None, start=0):
        self.folder = folder
        self.stop = stop
        self.steps = args.steps
        self.loss_fn = loss_fn
        self.evaluate = evaluate
        self.static = {
            "device": device,
            "amp": getattr(args, "amp", "none"),
            "git_commit": info.get("commit"),
            "git_dirty": info.get("dirty"),
        }
        try:
            self.hourly = float(os.environ["VAST_HOURLY_COST_USD"])
        except (KeyError, ValueError):
            self.hourly = None
        self.system = System(device.startswith("cuda"))
        self.window = deque(maxlen=200)
        self.written = None
        self.train = None
        self.dev = None
        self.best = None
        path = folder / "metrics.jsonl"
        if path.is_file():
            # Drop rows past the checkpoint a resumed run restarts from: they are written again.
            rows = [r for r in path.read_text().splitlines() if r.strip()]
            kept = [r for r in rows if json.loads(r).get("step", 0) <= start]
            if len(kept) < len(rows):
                temp = path.with_name(path.name + ".tmp")
                temp.write_text("".join(r + "\n" for r in kept))
                temp.replace(path)
        self.metrics = open(path, "a")  # noqa: SIM115 - closed in close()
        self.board = board(folder) if getattr(args, "tensorboard", False) else None

    def speed(self):
        if len(self.window) < 2:
            return None
        (k0, w0), (k1, w1) = self.window[0], self.window[-1]
        return (k1 - k0) / (w1 - w0) if w1 > w0 else None

    def tick(self, k, wall):
        self.window.append((k, wall))
        if self.written is None or wall - self.written >= 30:
            self.progress(k, wall)

    def record(self, row):
        row = clean(row)
        self.metrics.write(json.dumps(row) + "\n")
        self.metrics.flush()
        if self.board is not None:
            for tag, value in scalars(row):
                self.board.add_scalar(tag, value, row["step"])
            self.board.flush()

    def on_train(self, k, wall, means, lr):
        self.train = {
            "kind": "train",
            "step": k,
            "wall": wall,
            "loss": means[0],
            "scores": names(self.loss_fn, means[1:-1]),
            "grad_norm": means[-1],
            "lr": lr,
            "steps_per_sec": self.speed(),
            **self.system.stats(wall),
        }
        self.record(self.train)
        self.progress(k, wall)

    def on_development(self, k, wall, values, best):
        self.best = best
        self.dev = {
            "kind": "development",
            "step": k,
            "wall": wall,
            "loss": values[0],
            "scores": names(self.evaluate, values[1:]),
            "best_step": best and best["step"],
            "steps_per_sec": self.speed(),
            **self.system.stats(wall),
        }
        self.record(self.dev)
        self.progress(k, wall)

    def summary(self, k, wall):
        sps = self.speed()
        eta = (self.stop - k) / sps if sps else None
        if k >= self.stop:
            eta = 0.0
        out = {
            "step": k,
            "stop": self.stop,
            "steps": self.steps,
            "wall": wall,
            "steps_per_sec": sps,
            "eta_seconds": eta,
            "hourly_cost_usd": self.hourly,
            "cost_so_far_usd": None if self.hourly is None else self.hourly * wall / 3600,
            "cost_to_finish_usd": None
            if self.hourly is None or eta is None
            else self.hourly * eta / 3600,
            "last_train_loss": self.train and self.train["loss"],
            "last_train": self.train,
            "last_dev": self.dev,
            "best": self.best,
            **self.static,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return out

    def progress(self, k, wall):
        self.written = wall
        write(self.folder / "progress.json", self.summary(k, wall))

    def done(self, k, wall):
        out = self.summary(k, wall)
        write(self.folder / "progress.json", out)
        write(self.folder / "done.json", out)

    def close(self):
        self.metrics.close()
        if self.board is not None:
            self.board.close()
