import json
import re
import shutil
import subprocess
import sys
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from darian import trainer
from darian.trainer import MACHINE, fetch, place

ROOT = Path(__file__).resolve().parent.parent
BASELINE = "eee57b4"
OWNED = [
    "trainer.py",
    "train_aligner.py",
    "train_vocoder.py",
    "train_reader.py",
    "train_echo.py",
    "critic.py",
    "joint.py",
    "dynamics.py",
    "vocoder.py",
]


def make_data(root):
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(5)
    items, texts = [], []
    for i in range(6):
        n = 48 + 4 * i
        z = torch.randn(n, 85, generator=g) * 0.3
        z[:, :80] -= 4
        z[:, 80] = 5.0 + 0.1 * torch.sin(torch.arange(n) / 5)
        z[:, 81] = 0.8
        z[:, 82] = 0.7
        z[:, 83] = 0.5
        z[:, 84] = -3 + 0.2 * torch.randn(n, generator=g)
        y = torch.randn(n * 256, generator=g) * 0.05
        torch.save({"z": z, "y": y}, root / f"c{i}.pt")
        split = "dev" if i >= 4 else "train"
        items.append({"i": f"c{i}", "split": split, "frames": n})
        texts.append({"i": f"c{i}", "split": split, "tokens": [1, 20, 45, 30, 50, 25, 2]})
    (root / "items.json").write_text(json.dumps(items))
    (root / "texts.json").write_text(json.dumps(texts))
    return root


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("data"))


SMALL = ["--steps", "3", "--warm", "2", "--every", "2", "--batch", "2", "--dev", "2"]
JOBS = {
    "aligner": ("darian.train_aligner", SMALL),
    "vocoder": ("darian.train_vocoder", [*SMALL, "--frames", "8", "--model", "nano"]),
    "critic": ("darian.train_vocoder", [*SMALL, "--frames", "8", "--model", "nano", "--critic", "0.5"]),
}


def launch(cwd, module, argv):
    code = (
        "import sys, runpy, darian\n"
        "print('package', darian.__file__, file=sys.stderr)\n"
        f"sys.argv = [{module!r}, *{argv!r}]\n"
        f"runpy.run_module({module!r}, run_name='__main__')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], check=False, cwd=cwd, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr
    package = re.search(r"^package (.*)$", out.stderr, re.MULTILINE)[1]
    assert Path(package).resolve().parent == (Path(cwd) / "darian").resolve()
    return out.stdout


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    """The current darian package with the trainer infrastructure files taken from the baseline."""
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")
    root = tmp_path_factory.mktemp("baseline")
    shutil.copytree(ROOT / "darian", root / "darian", ignore=shutil.ignore_patterns("__pycache__"))
    if (ROOT / "darian_jp").is_dir():
        (root / "darian_jp").symlink_to(ROOT / "darian_jp")
    for name in OWNED:
        old = subprocess.run(
            ["git", "show", f"{BASELINE}:darian/{name}"], check=False, cwd=ROOT, capture_output=True
        )
        if old.returncode:
            pytest.skip(f"baseline commit {BASELINE} is unavailable")
        (root / "darian" / name).write_bytes(old.stdout)
    for name in ("monitor.py", "precision.py"):
        (root / "darian" / name).unlink(missing_ok=True)
    return root


def without_wall(text):
    rows = []
    for line in text.splitlines():
        kind, *rest = line.split(" ", 3)
        if kind in ("train", "development"):
            rows.append((kind, rest[0], rest[2]))
        else:
            rows.append(line)
    return rows


@pytest.mark.parametrize("job", list(JOBS))
def test_cpu_default_matches_baseline(baseline, data, tmp_path, job):
    module, argv = JOBS[job]
    old = launch(baseline, module, [str(data), str(tmp_path / "old"), *argv])
    new = launch(ROOT, module, [str(data), str(tmp_path / "new"), *argv])
    assert any(line.startswith("development 3 ") for line in new.splitlines())
    assert without_wall(old) == without_wall(new)
    assert not (tmp_path / "old" / "metrics.jsonl").exists()
    assert (tmp_path / "new" / "metrics.jsonl").exists()
    a, b = [torch.load(tmp_path / d / "ema-3.pt", weights_only=True) for d in ("old", "new")]
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert json.loads((tmp_path / "old" / "args.json").read_text()) == json.loads(
        (tmp_path / "new" / "args.json").read_text()
    )


def vocoder_parser(**kw):
    p = trainer.parser(
        "train_vocoder",
        **{
            "model": "nano",
            "critic": 0.5,
            "reader": "",
            "batch": 2,
            "frames": 8,
            "aug": 0.8,
            "steps": 4,
            "warm": 2,
            "every": 2,
            "dev": 2,
            **kw,
        },
    )
    p.add_argument("--mix", nargs="+", default=[])
    p.add_argument("--stream", action="store_true")
    p.add_argument("--phase", action="store_true")
    return p


def interrupting(at):
    from darian import train_vocoder

    def setup(args, folder):
        net, loss, evaluate, *extras = train_vocoder.setup(args, folder)

        def wrapped(net, rng, k):
            if k == at:
                raise InterruptedError
            return loss(net, rng, k)

        return (net, wrapped, evaluate, *extras)

    return setup


def same_weights(a, b):
    x, y = torch.load(a, weights_only=True), torch.load(b, weights_only=True)
    return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


@pytest.mark.parametrize("how", ["until", "exception"])
def test_resume_reproduces_uninterrupted_run(data, tmp_path, how):
    from darian import train_vocoder

    p = vocoder_parser()
    full, paused = tmp_path / "full", tmp_path / "paused"
    trainer.run(p.parse_args([str(data), str(full)]), train_vocoder.setup)
    options = [str(data), str(paused)]
    if how == "until":
        trainer.run(p.parse_args([*options, "--until", "2"]), train_vocoder.setup)
        assert json.loads((paused / "done.json").read_text())["step"] == 2
    else:
        with pytest.raises(InterruptedError):
            trainer.run(p.parse_args(options), interrupting(3))
        assert not (paused / "done.json").exists()
    state = torch.load(paused / "state.pt", weights_only=True)
    assert state["k"] == state["step"] == 2 and state["seed"] == p.get_default("seed")
    assert state["config"]["critic"] == 0.5 and state["config"]["device"] == "cpu"
    assert set(state["git"]) == {"commit", "dirty", "diff_sha256"}
    assert len(state["extras"]) == 1 and state["cuda"] is None and state["scaler"] is None
    trainer.run(p.parse_args([*options, "--resume"]), train_vocoder.setup)
    assert same_weights(full / "ema-4.pt", paused / "ema-4.pt")
    a, b = [torch.load(d / "state.pt", weights_only=True) for d in (full, paused)]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k])
    for d in (full, paused):
        best = json.loads((d / "best.json").read_text())
        assert best["step"] in (2, 4)
        assert same_weights(d / "best.pt", d / f"ema-{best['step']}.pt")
        assert json.loads((d / "done.json").read_text())["step"] == 4


def test_records(data, tmp_path, monkeypatch, capsys):
    from darian import train_vocoder

    monkeypatch.setenv("VAST_HOURLY_COST_USD", "0.5")
    p = vocoder_parser(critic=0.0, steps=6)
    out = tmp_path / "run"
    trainer.run(p.parse_args([str(data), str(out), "--until", "2"]), train_vocoder.setup)
    assert (out / "done.json").exists()
    with pytest.raises(InterruptedError):
        trainer.run(p.parse_args([str(data), str(out), "--until", "4", "--resume"]), interrupting(3))
    assert not (out / "done.json").exists()
    trainer.run(p.parse_args([str(data), str(out), "--until", "4", "--resume"]), train_vocoder.setup)
    printed = capsys.readouterr().out.splitlines()
    pattern = re.compile(r"^(train|development) \d+ \d+(\.\d+)? \[.*\]$")
    assert all(pattern.match(line) for line in printed if not line.startswith("parameters"))

    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["kind"] == "train"]
    dev = [r for r in rows if r["kind"] == "development"]
    assert [r["step"] for r in train] == [1]
    assert [r["step"] for r in dev] == [2, 4]
    row = train[0]
    for key in ("step", "wall", "loss", "scores", "lr", "grad_norm", "steps_per_sec", "cpu_percent"):
        assert key in row, key
    assert "rss_mb" in row or "rss_peak_mb" in row
    assert len(row["scores"]) == 6 and row["lr"] > 0
    for key in ("step", "wall", "loss", "scores"):
        assert key in dev[-1]

    progress = json.loads((out / "progress.json").read_text())
    for key in (
        "step",
        "stop",
        "steps",
        "wall",
        "steps_per_sec",
        "eta_seconds",
        "device",
        "git_commit",
    ):
        assert key in progress, key
    assert (progress["step"], progress["stop"], progress["steps"]) == (4, 4, 6)
    assert progress["device"] == "cpu" and progress["eta_seconds"] == 0
    assert progress["hourly_cost_usd"] == 0.5 and progress["cost_so_far_usd"] is not None
    assert progress["last_dev"]["step"] == 4
    done = json.loads((out / "done.json").read_text())
    assert done["step"] == done["stop"] == 4


def cheap(losses, audio=False):
    def setup(args, folder):
        layer = torch.nn.Linear(3, 2)
        net = torch.nn.ModuleDict({"reader": layer, "audio": torch.nn.Linear(2, 1)}) if audio else layer
        sequence = iter(losses)

        def loss(net, rng, step):
            x = torch.randn(3) - rng.random()
            y = net["audio"](net["reader"](x)) if audio else net(x)
            return y.square().sum(), y.detach()

        return net, loss, lambda net: [next(sequence)]

    return setup


@pytest.mark.parametrize("audio", [False, True])
def test_keep_prunes_old_checkpoints(tmp_path, audio):
    tmp_path = tmp_path / "run"
    losses = [5, 4, 3, 1, 6, 7, 8, 9]
    p = trainer.parser("reader", steps=10)
    argv = ["data", str(tmp_path), "--every", "1", "--until", "8", "--keep", "2", "--milestones", "2"]
    trainer.run(p.parse_args(argv), cheap(losses, audio))
    names = {f.name for f in tmp_path.iterdir() if re.fullmatch(r"(ema|audio)-\d+\.pt", f.name)}
    expected = {f"ema-{k}.pt" for k in (2, 4, 7, 8)}
    if audio:
        expected |= {f"audio-{k}.pt" for k in (2, 4, 7, 8)}
        assert same_weights(tmp_path / "best-audio.pt", tmp_path / "audio-4.pt")
    assert names == expected
    assert json.loads((tmp_path / "best.json").read_text())["step"] == 4
    assert same_weights(tmp_path / "best.pt", tmp_path / "ema-4.pt")


def test_keep_zero_keeps_everything(tmp_path):
    tmp_path = tmp_path / "run"
    p = trainer.parser("reader", steps=5)
    trainer.run(p.parse_args(["data", str(tmp_path), "--every", "1"]), cheap([3, 2, 4, 5, 6]))
    assert {f.name for f in tmp_path.glob("ema-*.pt")} == {f"ema-{k}.pt" for k in range(1, 6)}
    assert json.loads((tmp_path / "best.json").read_text())["step"] == 2


@pytest.mark.parametrize("amp", ["bf16", "fp16"])
def test_amp_rejected_on_cpu(tmp_path, amp):
    p = trainer.parser("reader", steps=3)
    with pytest.raises(ValueError, match="cuda"):
        trainer.run(p.parse_args(["data", str(tmp_path / "x"), "--amp", amp]), cheap([1, 1, 1]))
    assert not (tmp_path / "x").exists()


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_cuda_rejected_without_cuda(tmp_path):
    p = trainer.parser("reader", steps=3)
    with pytest.raises(ValueError):
        trainer.run(p.parse_args(["data", str(tmp_path / "x"), "--device", "cuda"]), cheap([1, 1, 1]))


def test_resume_ignores_machine_options(tmp_path):
    tmp_path = tmp_path / "run"
    p = trainer.parser("reader", steps=4)
    options = ["data", str(tmp_path)]
    trainer.run(p.parse_args([*options, "--until", "2", "--keep", "3"]), cheap([1] * 4))
    saved = json.loads((tmp_path / "args.json").read_text())
    assert not set(MACHINE) & set(saved)
    with pytest.raises(ValueError, match="original settings"):
        trainer.run(p.parse_args([*options, "--resume", "--lr", "0.001"]), cheap([1] * 4))
    machine = ["--device", "cpu", "--keep", "1", "--milestones", "1,2", "--until", "3"]
    with pytest.warns(UserWarning) if not tensorboard() else nullcontext():
        trainer.run(p.parse_args([*options, "--resume", "--tensorboard", *machine]), cheap([1] * 4))
    assert torch.load(tmp_path / "state.pt", weights_only=True)["k"] == 3
    trainer.run(p.parse_args([*options, "--resume"]), cheap([1] * 4))
    assert json.loads((tmp_path / "done.json").read_text())["step"] == 4


def tensorboard():
    try:
        import torch.utils.tensorboard  # noqa: F401
    except ImportError:
        return False
    return True


def test_place_preserves_structure():
    sd = torch.nn.Linear(2, 2).state_dict()
    out = place(sd, "cpu")
    assert type(out) is OrderedDict and out._metadata == sd._metadata
    batch = {"a": torch.ones(2), "b": (torch.zeros(1), "x", 3), "c": [torch.arange(2)], "d": None}
    moved = place(batch, "meta")
    assert moved["a"].is_meta and type(moved["b"]) is tuple and moved["b"][1:] == ("x", 3)
    assert isinstance(moved["c"], list) and moved["c"][0].is_meta and moved["d"] is None


def test_fetch():
    result = {"x": torch.ones(2)}
    assert fetch(SimpleNamespace(device="cpu"), lambda: result) is result
    assert fetch(SimpleNamespace(), lambda: result) is result
    seen = []

    def sample(n):
        x = torch.zeros(n)
        seen.append(x.device.type)
        return {"x": x, "parts": [("a", 1)]}

    with torch.device("meta"):
        b = fetch(SimpleNamespace(device="meta"), sample, 3)
    assert seen == ["cpu"] and b["x"].is_meta and b["parts"] == [("a", 1)]


def test_precision_helpers():
    from darian.features import spec
    from darian.precision import exact, full
    from darian.precision import spec as safe

    y = torch.randn(2, 4096, generator=torch.Generator().manual_seed(3))
    for n, hop in [(256, 64), (512, 96), (2048, 512)]:
        assert torch.equal(spec(y, n, hop), safe(y, n, hop))

    def probe(x, scale=1.0):
        return x, torch.is_autocast_enabled("cpu")

    x = torch.ones(3, dtype=torch.bfloat16)
    out, enabled = exact(probe)(x)
    assert out is x and not enabled
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, enabled = exact(probe)(x)
        assert out.dtype == torch.float32 and not enabled
        with full("cpu"):
            assert not torch.is_autocast_enabled("cpu")
    with full("cpu"):
        pass


def test_float32_islands_under_cpu_autocast():
    from darian.train_vocoder import log_loss
    from darian.vocoder import make_vocoder

    torch.manual_seed(19)
    m = make_vocoder("nano")
    x = torch.zeros(2, 12, 85)
    x[:, :, :80] = -4
    x[:, :, 80] = 5
    n = torch.randn(2, 3072)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = m(x, n, torch.tensor([0.2, 0.6]))
        loss, scores = log_loss(y, n * 0.1, x)
    assert y.dtype == loss.dtype == torch.float32
    assert torch.isfinite(y).all() and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert np.isfinite(scores.numpy()).all()
