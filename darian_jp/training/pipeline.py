"""Run the training stages of a configuration in dependency order.

A configuration lists stages. Each stage is one of:

``train``
    ``python -m <module> <data> <out> <args...>`` with a Darian trainer. The
    stage is finished when ``<out>/done.json`` exists or the EMA checkpoint
    of the stop step exists. An interrupted stage restarts with ``--resume``.
``command``
    ``python -m <module> <args...>``. The pipeline writes ``<out>/done.json``
    after the command succeeds; ``outputs`` lists files the command creates,
    removed before a retry so that commands which refuse to overwrite work.
``builtin``
    A function in :mod:`darian_jp.training.stages`.

Arguments may use ``{data}``, ``{run}`` (this configuration's run folder),
``{runs}`` (the parent folder), ``{out}`` (this stage's folder),
``{stage:NAME}`` (another stage's folder), ``{teacher}`` (the run folder of the
configuration named by ``teacher``, default ``clear``) and ``{python}``.
The pipeline state is recorded in ``<run>/pipeline.json``.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

_REF = re.compile(r"\{(data|run|runs|out|python|teacher|stage:[\w.-]+)\}")


class Pipeline:
    def __init__(self, cfg, device=None, threads=None, python=None, log=print):
        self.cfg = cfg
        self.data = Path(cfg["data"])
        self.runs = Path(cfg.get("runs", "runs"))
        self.run = self.runs / cfg["name"]
        self.device = device or cfg.get("device", "cpu")
        self.threads = threads or cfg.get("threads", 1)
        self.python = python or sys.executable
        self.log = log
        self.stages = {}
        for s in cfg.get("stages", []):
            if s["name"] in self.stages:
                raise ValueError(f"Duplicate stage {s['name']}")
            self.stages[s["name"]] = dict(s, kind=s.get("kind", "train"), depends=s.get("depends", []))
        for s in self.stages.values():
            for d in s["depends"]:
                if d not in self.stages:
                    raise ValueError(f"Stage {s['name']} depends on unknown stage {d}")

    # ----- paths and arguments
    def out(self, name):
        return self.run / name

    def fill(self, value, name):
        def sub(m):
            key = m.group(1)
            if key == "data":
                return str(self.data)
            if key == "run":
                return str(self.run)
            if key == "runs":
                return str(self.runs)
            if key == "out":
                return str(self.out(name))
            if key == "python":
                return self.python
            if key == "teacher":
                return str(self.runs / self.cfg.get("teacher", "clear"))
            return str(self.out(key.split(":", 1)[1]))

        return _REF.sub(sub, str(value))

    def args(self, name):
        s = self.stages[name]
        raw = s.get("args", [])
        if isinstance(raw, dict):
            items = []
            for k, v in raw.items():
                if v is True:
                    items.append(f"--{k}")
                elif v is False or v is None:
                    continue
                elif isinstance(v, list):
                    items += [f"--{k}", *map(str, v)]
                else:
                    items += [f"--{k}", str(v)]
            raw = items
        return [self.fill(x, name) for x in raw]

    def stop(self, name):
        args = self.args(name)

        def value(flag):
            return int(args[args.index(flag) + 1]) if flag in args else None

        return value("--until") or value("--steps")

    # ----- state
    def done(self, name):
        s = self.stages[name]
        out = self.out(name)
        if (out / "done.json").is_file():
            return True
        if s["kind"] == "train":
            stop = self.stop(name)
            if stop is None or not (out / f"ema-{stop}.pt").is_file():
                return False
            return _state_step(out) == stop
        return False

    def ready(self, name):
        return all(self.done(d) for d in self.stages[name]["depends"])

    def order(self, targets=None):
        names = list(self.stages) if not targets or targets == ["all"] else []
        if not names:
            seen = set()

            def visit(n):
                if n in seen:
                    return
                if n not in self.stages:
                    raise ValueError(f"Unknown stage {n}")
                for d in self.stages[n]["depends"]:
                    visit(d)
                seen.add(n)
                names.append(n)

            for t in targets:
                visit(t)
        return names

    def listing(self):
        out = []
        for name, s in self.stages.items():
            args = self.args(name)
            steps = None
            if "--steps" in args:
                steps = int(args[args.index("--steps") + 1])
            out.append(
                {
                    "name": name,
                    "kind": s["kind"],
                    "module": s.get("module") or s.get("function"),
                    "steps": self.stop(name) if s["kind"] == "train" else None,
                    "schedule": steps,
                    "depends": s["depends"],
                    "out": str(self.out(name)),
                    "done": self.done(name),
                    "gate": bool(s.get("gate")),
                }
            )
        return out

    def record(self, name, status, **extra):
        path = self.run / "pipeline.json"
        state = json.loads(path.read_text()) if path.is_file() else {"stages": {}}
        state["config"] = self.cfg.get("_path")
        state["device"] = self.device
        entry = state["stages"].setdefault(name, {})
        entry.update(status=status, time=time.strftime("%Y-%m-%dT%H:%M:%S"), **extra)
        self.run.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(path)

    # ----- execution
    def command(self, name):
        s = self.stages[name]
        out = self.out(name)
        if s["kind"] == "train":
            cmd = [self.python, "-m", s["module"], str(self.data), str(out), *self.args(name)]
            if "--threads" not in cmd:
                cmd += ["--threads", str(self.threads)]
            if s.get("device", True) and self.device != "cpu" and "--device" not in cmd:
                cmd += ["--device", self.device]
            if (out / "state.pt").is_file():
                cmd.append("--resume")
            return cmd
        if s["kind"] == "command":
            return [self.python, "-m", s["module"], *self.args(name)]
        return None

    def start(self, name, dry=False):
        s = self.stages[name]
        out = self.out(name)
        cmd = self.command(name)
        self.log(f"[{name}] " + (" ".join(cmd) if cmd else f"builtin {s['function']}"))
        if dry:
            return None
        if s["kind"] == "train":
            if out.is_dir() and not (out / "state.pt").is_file():
                leftovers = [p for p in out.iterdir() if p.suffix == ".pt"]
                if leftovers:
                    raise RuntimeError(f"{out} has checkpoints but no state.pt; move it away to restart")
                shutil.rmtree(out)
            out.parent.mkdir(parents=True, exist_ok=True)
        else:
            out.mkdir(parents=True, exist_ok=True)
        for f in s.get("outputs", []):
            target = Path(self.fill(f, name))
            if target.exists():
                target.unlink()
        self.record(name, "running", command=cmd)
        if cmd is None:
            return _Builtin(self, name)
        logs = self.run / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        logfile = open(logs / f"{name}.log", "a")  # noqa: SIM115 - closed when the process ends
        logfile.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        logfile.flush()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT, env=env)
        proc.logfile = logfile
        return proc

    def finish(self, name, code, started):
        s = self.stages[name]
        wall = round(time.monotonic() - started, 1)
        if code != 0:
            self.record(name, "failed", code=code, seconds=wall)
            raise RuntimeError(f"Stage {name} failed with exit code {code}; see {self.run}/logs/{name}.log")
        if s["kind"] != "train" or not (self.out(name) / "done.json").is_file():
            marker = self.out(name) / "done.json"
            marker.write_text(json.dumps({"stage": name, "seconds": wall}))
        self.record(name, "done", seconds=wall)
        self.log(f"[{name}] done in {wall:.1f} s")

    def execute(self, targets=None, jobs=1, dry=False, through_gates=False):
        names = self.order(targets)
        pending = [n for n in names if not self.done(n)]
        if not dry:
            from .stages import frontend_info

            self.run.mkdir(parents=True, exist_ok=True)
            sidecar = self.run / "frontend.json"
            # Without stats.json (data not prepared yet, or moved) keep what the run was trained with.
            if (self.data / "stats.json").is_file() or not sidecar.is_file():
                sidecar.write_text(json.dumps(frontend_info(self), indent=1))
        if dry:
            for n in pending:
                self.start(n, dry=True)
            return pending
        running = {}
        while pending or running:
            for n in list(pending):
                if len(running) >= jobs:
                    break
                s = self.stages[n]
                if s.get("gate") and not through_gates and n not in (targets or []):
                    self.log(f"[{n}] stopped at a review gate; run it explicitly or pass --through-gates")
                    pending = [p for p in pending if p != n and n not in self._ancestors(p)]
                    continue
                if self.ready(n):
                    began = time.monotonic()
                    running[n] = (self.start(n), began)
                    pending.remove(n)
            if not running:
                if pending:
                    blocked = ", ".join(pending)
                    raise RuntimeError(f"Stages cannot start: {blocked}")
                break
            time.sleep(0.2)
            for n, (proc, started) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                if getattr(proc, "logfile", None):
                    proc.logfile.close()
                del running[n]
                try:
                    self.finish(n, code, started)
                except RuntimeError:
                    for other, (p, _) in running.items():
                        self.log(f"[{other}] still running (pid {p.pid}); it keeps its checkpoints")
                    raise
        return names

    def _ancestors(self, name):
        seen = set()
        stack = list(self.stages[name]["depends"])
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack.extend(self.stages[n]["depends"])
        return seen


class _Builtin:
    """Run a builtin stage synchronously and expose a Popen-like poll()."""

    def __init__(self, pipe, name):
        from . import stages

        s = pipe.stages[name]
        fn = getattr(stages, s["function"])
        def fill(v):
            if isinstance(v, str):
                return pipe.fill(v, name)
            return [fill(x) for x in v] if isinstance(v, list) else v

        params = {k: fill(v) for k, v in s.get("params", {}).items()}
        self.pid = os.getpid()
        try:
            fn(pipe, name, **params)
            self.code = 0
        except Exception as error:  # noqa: BLE001 - reported as a failed stage
            pipe.log(f"[{name}] error: {error!r}")
            self.code = 1

    def poll(self):
        return self.code


def _state_step(out):
    """Return the last saved step of a trainer folder, or None."""
    path = out / "progress.json"
    if path.is_file():
        try:
            return json.loads(path.read_text()).get("step")
        except ValueError:
            pass
    state = out / "state.pt"
    if state.is_file():
        import torch

        return torch.load(state, map_location="cpu", weights_only=False).get("k")
    return None
