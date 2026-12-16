"""Reproduce the original English Darian voices (Pico, Nano, Clear) and measure them.

Runs Python inference (darian.say.Voice.packed, the same path as ``python -m darian``) and the
official native build (``python -m darian.native``) on a fixed sentence set, then writes:

    <out>/python/<model>/<id>.wav       Python synthesis (PCM 16-bit, 24 kHz)
    <out>/native/bin/<model>            native programs built with darian.native
    <out>/native/<model>/<id>.wav       native synthesis (``-o file.wav``)
    <out>/metrics.json                  every measured number
    <out>/report.md                     human-readable report (Japanese)
    <out>/comparison.html               listening page (darian_jp.evaluation.compare)

Usage:
    .venv/bin/python benchmarks/english/run_baseline.py --out artifacts/baseline/english
"""

import os

# Single thread everywhere; must be set before torch is imported.
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import argparse
import json
import math
import platform
import re
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from darian import VOICES
from darian.features import RATE, mel
from darian.pack import unpack
from darian.say import Voice
from darian.spelling import network

HERE = Path(__file__).resolve().parent
MODELS = ("pico", "nano", "clear")
PY_SEED = 73  # darian.say.Voice.__call__ default
CLIP = 0.999
BASE_FLAGS = ["-std=c++17", "-O3", "-ffast-math", "-fno-exceptions", "-fno-rtti"]  # darian/native.py


def load_sentences(path=HERE / "sentences.jsonl"):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def count(module):
    return sum(t.numel() for t in module.state_dict().values())


def model_facts(name):
    model, lex, frames, window = VOICES[name]
    reader, vocoder, profiles = unpack(model.read_bytes())
    g2p, _ = network(lex.read_bytes())
    head = model.read_bytes()
    start = 36 + int.from_bytes(head[32:36], "little")
    _, bits, args, vocoder_name, _ = json.loads(head[36:start])
    p = {
        "reader": count(reader),
        "vocoder": count(vocoder),
        "pronunciation": count(g2p),
        "style_profiles": sum(len(v) for v in profiles.values()),
    }
    p["total"] = p["reader"] + p["vocoder"] + p["pronunciation"]
    return {
        "bin": str(model.relative_to(ROOT)),
        "lex": str(lex.relative_to(ROOT)),
        "bin_bytes": model.stat().st_size,
        "lex_bytes": lex.stat().st_size,
        "weight_bits": bits,
        "reader_args": args,
        "vocoder_config": vocoder_name,
        "device_frames": frames,
        "device_window": window,
        "params": p,
    }


def wave_stats(x):
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    y = x[finite]
    return {
        "samples": int(x.size),
        "audio_s": x.size / RATE,
        "nan": int(np.isnan(x).sum()),
        "inf": int(np.isinf(x).sum()),
        "clipped": int((np.abs(y) >= CLIP).sum()),
        "peak": float(np.abs(y).max()) if y.size else 0.0,
        "rms": float(np.sqrt(np.mean(y**2))) if y.size else 0.0,
    }


def write_wav(path, wave):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, RATE, format="WAV", subtype="PCM_16")


# --------------------------------------------------------------------------- Python


def run_python(name, sentences, out, repeats):
    model, lex, _, _ = VOICES[name]
    t = time.perf_counter()
    voice = Voice.packed(model, lex)
    load_s = time.perf_counter() - t
    rows = []
    for k, s in enumerate(sentences):
        torch.manual_seed(PY_SEED)
        t = time.perf_counter()
        wave = voice(s["text"], seed=PY_SEED)
        cold = time.perf_counter() - t
        warm = []
        for _ in range(repeats):
            t = time.perf_counter()
            again = voice(s["text"], seed=PY_SEED)
            warm.append(time.perf_counter() - t)
        x = wave.numpy()
        stats = wave_stats(x)
        deterministic = bool(torch.equal(wave, again))
        write_wav(out / "python" / name / f"{s['id']}.wav", x)
        w = statistics.median(warm)
        rows.append(
            {
                "id": s["id"],
                "first_call": k == 0,
                "cold_s": cold,
                "warm_s": w,
                "warm_all_s": warm,
                "rtf": w / stats["audio_s"],
                "realtime_x": stats["audio_s"] / w,
                "deterministic": deterministic,
                **stats,
            }
        )
        print(
            f"  python {name} {s['id']}: {stats['audio_s']:.2f}s audio, cold {cold * 1000:.0f} ms, "
            f"warm {w * 1000:.0f} ms, x{stats['audio_s'] / w:.1f}",
            flush=True,
        )
    audio = sum(r["audio_s"] for r in rows)
    warm_total = sum(r["warm_s"] for r in rows)
    return {
        "load_s": load_s,
        "first_call_s": rows[0]["cold_s"],
        "sentences": rows,
        "summary": {
            "audio_s": audio,
            "warm_s": warm_total,
            "cold_s": sum(r["cold_s"] for r in rows),
            "rtf": warm_total / audio,
            "realtime_x": audio / warm_total,
            "nan": sum(r["nan"] for r in rows),
            "inf": sum(r["inf"] for r in rows),
            "clipped": sum(r["clipped"] for r in rows),
            "process_maxrss_bytes_so_far": maxrss_self(),
        },
    }


def maxrss_self():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


# --------------------------------------------------------------------------- native


def time_cmd():
    if not Path("/usr/bin/time").exists():
        return []
    return ["/usr/bin/time", "-l"] if sys.platform == "darwin" else ["/usr/bin/time", "-v"]


def parse_rss(stderr):
    """Peak RSS in bytes from /usr/bin/time -l (macOS, bytes) or -v (GNU, KiB)."""
    m = re.search(r"(\d+)\s+maximum resident set size", stderr)
    if m:
        return int(m.group(1))
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    if m:
        return int(m.group(1)) * 1024
    return None


def parse_footprint(stderr):
    m = re.search(r"(\d+)\s+peak memory footprint", stderr)
    return int(m.group(1)) if m else None


def run_timed(cmd, stdin=None):
    t = time.perf_counter()
    p = subprocess.run(time_cmd() + cmd, input=stdin, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(f"{shlex.join(cmd)} failed: {p.stderr[-2000:]}")
    return p, wall, parse_rss(p.stderr), parse_footprint(p.stderr)


def compiler_version():
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    try:
        return subprocess.run(
            [*cxx, "--version"], capture_output=True, text=True, check=False
        ).stdout.splitlines()[0]
    except (OSError, IndexError):
        return None


def build_native(name, bin_dir):
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / name
    if exe.exists():
        exe.unlink()  # darian.native refuses to overwrite
    cmd = [sys.executable, "-m", "darian.native", name, str(exe)]
    t = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=ROOT)
    seconds = time.perf_counter() - t
    return exe, {
        "command": shlex.join(
            [
                "python",
                "-m",
                "darian.native",
                name,
                str(exe.relative_to(ROOT)) if exe.is_relative_to(ROOT) else str(exe),
            ]
        ),
        "compiler": os.environ.get("CXX", "c++"),
        "flags": BASE_FLAGS + shlex.split(os.environ.get("CXXFLAGS", "")),
        "cxxflags_env": os.environ.get("CXXFLAGS", ""),
        "device_build": True,
        "frames": VOICES[name][2],
        "window": VOICES[name][3],
        "seconds": seconds,
        "binary_bytes": exe.stat().st_size,
    }


def parse_bench(stdout):
    lines = stdout.strip().splitlines()
    startup = float(lines[0].split("\t")[1])
    header = lines[1].split("\t")
    rows = [dict(zip(header, map(float, line.split("\t")), strict=True)) for line in lines[2:]]
    return startup, rows


def run_native(name, sentences, out, repeats, bench_runs):
    exe, build = build_native(name, out / "native" / "bin")
    print(f"  built {exe} in {build['seconds']:.1f}s ({build['binary_bytes']:,} bytes)", flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, s in enumerate(sentences):
            path = out / "native" / name / f"{s['id']}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.unlink()
            _, cold, rss, foot = run_timed([str(exe), "-o", str(path), "--", s["text"]])
            warm, rss_all = [], [rss]
            for j in range(repeats):
                scratch = Path(tmp) / f"{name}-{s['id']}-{j}.wav"
                _, w, r, _ = run_timed([str(exe), "-o", str(scratch), "--", s["text"]])
                scratch.unlink()
                warm.append(w)
                rss_all.append(r)
            x, rate = sf.read(path, dtype="float64")
            assert rate == RATE
            stats = wave_stats(x)
            w = statistics.median(warm)
            rows.append(
                {
                    "id": s["id"],
                    "first_run": k == 0,
                    "process_cold_s": cold,
                    "process_warm_s": w,
                    "process_warm_all_s": warm,
                    "peak_rss_bytes": max(v for v in rss_all if v is not None) if rss else None,
                    "peak_footprint_bytes": foot,
                    **stats,
                }
            )
            print(
                f"  native {name} {s['id']}: {stats['audio_s']:.2f}s audio, process cold "
                f"{cold * 1000:.1f} ms, warm {w * 1000:.1f} ms",
                flush=True,
            )
    # --bench: one warm-up line, then all sentences (README procedure).
    text = sentences[0]["text"] + "\n" + "".join(s["text"] + "\n" for s in sentences)
    runs = []
    for _ in range(bench_runs):
        p, wall, rss, foot = run_timed([str(exe), "--bench"], stdin=text)
        startup, table = parse_bench(p.stdout)
        runs.append(
            {
                "startup_ms": startup,
                "warmup": table[0],
                "rows": table[1:],
                "process_wall_s": wall,
                "peak_rss_bytes": rss,
                "peak_footprint_bytes": foot,
            }
        )
    for i, r in enumerate(rows):
        ms = [run["rows"][i]["render_ms"] for run in runs]
        r["bench_render_ms"] = statistics.median(ms)
        r["bench_render_ms_all"] = ms
        r["bench_first_audio_ms"] = statistics.median(
            run["rows"][i].get("first_audio_ms", math.nan) for run in runs
        )
        r["bench_audio_s"] = runs[0]["rows"][i]["audio_s"]
        r["rtf"] = r["bench_render_ms"] / 1000 / r["bench_audio_s"]
        r["realtime_x"] = r["bench_audio_s"] / (r["bench_render_ms"] / 1000)
    audio = sum(r["bench_audio_s"] for r in rows)
    render = sum(r["bench_render_ms"] for r in rows) / 1000
    return {
        "build": build,
        "sentences": rows,
        "bench": {
            "runs": len(runs),
            "input": "1 warm-up line + all sentences, one per line, on stdin",
            "startup_ms_median": statistics.median(r["startup_ms"] for r in runs),
            "warmup_render_ms": [r["warmup"]["render_ms"] for r in runs],
            "peak_rss_bytes": max(r["peak_rss_bytes"] or 0 for r in runs) or None,
            "peak_footprint_bytes": max(r["peak_footprint_bytes"] or 0 for r in runs) or None,
            "internal_peak_KiB": max(row["peak_KiB"] for r in runs for row in r["rows"]),
            "raw": runs,
        },
        "summary": {
            "audio_s": audio,
            "render_s": render,
            "rtf": render / audio,
            "realtime_x": audio / render,
            "process_cold_s_first": rows[0]["process_cold_s"],
            "process_warm_s_median": statistics.median(r["process_warm_s"] for r in rows),
            "peak_rss_bytes": max(r["peak_rss_bytes"] or 0 for r in rows) or None,
            "nan": sum(r["nan"] for r in rows),
            "inf": sum(r["inf"] for r in rows),
            "clipped": sum(r["clipped"] for r in rows),
        },
    }


# --------------------------------------------------------------------------- comparison


def dtw_path(a, b):
    """Plain DTW on Euclidean frame distance. Returns aligned index pairs."""
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        row, prev, c = acc[i], acc[i - 1], cost[i - 1]
        diag = np.minimum(prev[:-1], prev[1:])  # min(acc[i-1, j-1], acc[i-1, j])
        for j in range(1, m + 1):
            row[j] = c[j - 1] + min(diag[j - 1], row[j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]))
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return np.array(path[::-1])


def compare_pair(py_wav, cpp_wav):
    a, _ = sf.read(py_wav, dtype="float32")
    b, _ = sf.read(cpp_wav, dtype="float32")
    ma = mel(torch.from_numpy(a)).numpy()
    mb = mel(torch.from_numpy(b)).numpy()
    floor = math.log(1e-5)
    # Ignore frames that are silent in both mel maps when averaging.
    path = dtw_path(ma, mb)
    xa, xb = ma[path[:, 0]], mb[path[:, 1]]
    active = (xa.max(1) > floor + 2) | (xb.max(1) > floor + 2)
    to_db = 20 / math.log(10)
    diff = np.abs(xa - xb)[active]
    env_a, env_b = ma.mean(0), mb.mean(0)
    # Same comparison after matching overall level (the C++ program does not peak-normalize).
    ga = mel(
        torch.from_numpy(a / max(np.sqrt(np.mean(a.astype(np.float64) ** 2)), 1e-9)).float()
    ).numpy()
    gb = mel(
        torch.from_numpy(b / max(np.sqrt(np.mean(b.astype(np.float64) ** 2)), 1e-9)).float()
    ).numpy()
    gain_diff = np.abs(ga[path[:, 0]] - gb[path[:, 1]])[active]
    return {
        "python_samples": int(a.size),
        "native_samples": int(b.size),
        "duration_diff_s": (b.size - a.size) / RATE,
        "duration_ratio": b.size / a.size,
        "dtw_logmel_l1_db": float(diff.mean() * to_db),
        "dtw_logmel_l1_db_level_matched": float(gain_diff.mean() * to_db),
        "dtw_logmel_corr": float(np.corrcoef(xa[active].ravel(), xb[active].ravel())[0, 1]),
        "mean_logmel_envelope_l1_db": float(np.abs(env_a - env_b).mean() * to_db),
        "mean_logmel_envelope_corr": float(np.corrcoef(env_a, env_b)[0, 1]),
        "rms_ratio": float(
            np.sqrt(np.mean(b.astype(np.float64) ** 2)) / np.sqrt(np.mean(a.astype(np.float64) ** 2))
        ),
    }


def seed_variation(name, sentences, out):
    """Python vs Python with another seed: the spread expected from sampling alone."""
    model, lex, _, _ = VOICES[name]
    voice = Voice.packed(model, lex)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in sentences:
            path = Path(tmp) / f"{s['id']}.wav"
            write_wav(path, voice(s["text"], seed=PY_SEED + 1).numpy())
            rows.append({"id": s["id"], **compare_pair(out / "python" / name / f"{s['id']}.wav", path)})
    return rows


def mean_of(rows, key):
    return float(np.mean([r[key] for r in rows]))


# --------------------------------------------------------------------------- environment


def environment(threads):
    def sysctl(key):
        try:
            return subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, check=False
            ).stdout.strip()
        except OSError:
            return None

    env = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "soundfile": sf.__version__,
        "compiler": compiler_version(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "requested_threads": threads,
    }
    if sys.platform == "darwin":
        env["cpu"] = sysctl("machdep.cpu.brand_string")
        env["memory_bytes"] = int(sysctl("hw.memsize") or 0)
        try:
            env["macos"] = subprocess.run(
                ["sw_vers", "-productVersion"], capture_output=True, text=True, check=False
            ).stdout.strip()
        except OSError:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    env["cpu"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    try:
        env["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        pass
    return env


# --------------------------------------------------------------------------- report


def fmt_bytes(n):
    return f"{n / 1024:,.1f} KiB" if n < 1024**2 else f"{n / 1024**2:,.2f} MiB"


def report(metrics, sentences):
    e = metrics["environment"]
    L = []
    L.append("# 英語版 Darian (Pico / Nano / Clear) 再現ベースライン\n")
    L.append(
        f"生成日時: {metrics['generated_at']}  \n生成スクリプト: `benchmarks/english/run_baseline.py`\n"
    )
    L.append("## 計測環境\n")
    L.append("| 項目 | 値 |\n| --- | --- |")
    for k, label in [
        ("cpu", "CPU"),
        ("macos", "macOS"),
        ("platform", "プラットフォーム"),
        ("compiler", "C++ コンパイラ"),
        ("python", "Python"),
        ("torch", "PyTorch"),
        ("numpy", "NumPy"),
        ("torch_threads", "torch スレッド数"),
        ("git_commit", "commit"),
    ]:
        if e.get(k) is not None:
            L.append(f"| {label} | {e[k]} |")
    s = metrics["settings"]
    L.append(
        f"\nPython は `torch.set_num_threads(1)`（OMP/MKL/vecLib も 1）、seed={s['python_seed']}、"
        f"warm は {s['python_repeats']} 回の中央値。ネイティブは 1 スレッド（実装がシングルスレッド）、"
        f"seed={s['native_seed']}（ビルド既定値）、`--bench` を {s['bench_runs']} 回走らせた中央値。\n"
    )
    L.append("## モデルの大きさ\n")
    L.append(
        "| モデル | .bin | .lex | reader | vocoder | 発音モデル | 合計（README 定義） | ネイティブ実行ファイル |"
    )
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, m in metrics["models"].items():
        f, p = m["facts"], m["facts"]["params"]
        nb = m.get("native", {}).get("build", {}).get("binary_bytes")
        L.append(
            f"| {name} | {f['bin_bytes']:,} B | {f['lex_bytes']:,} B | {p['reader']:,} | {p['vocoder']:,} | "
            f"{p['pronunciation']:,} | {p['total']:,} | {fmt_bytes(nb) if nb else '—'} |"
        )
    L.append(
        "\n合計は README と同じく reader + vocoder + 発音モデル（.lex 内の 31,580 パラメータ）。"
        "これとは別に、スタイル profile（11 スタイル×5 次元=55 値）が .bin に入っている。"
        "重みは 5 bit のブロック量子化。Pico は `compact.lex`、Nano/Clear は `english.lex` を使う。\n"
    )
    L.append("## 速度とメモリ（全 5 文の合計）\n")
    L.append(
        "| モデル | 音声長 | Python 初回 1 文目 | Python warm 合計 | Python RTF | Python 実時間倍率 | "
        "ネイティブ render 合計 | ネイティブ RTF | ネイティブ実時間倍率 | ネイティブ起動 | ネイティブ peak RSS |"
    )
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, m in metrics["models"].items():
        py = m["python"]["summary"]
        nat = m.get("native")
        row = (
            f"| {name} | {py['audio_s']:.2f} s | {m['python']['first_call_s'] * 1000:.0f} ms | "
            f"{py['warm_s'] * 1000:.0f} ms | {py['rtf']:.4f} | {py['realtime_x']:.1f}× |"
        )
        if nat:
            ns = nat["summary"]
            row += (
                f" {ns['render_s'] * 1000:.1f} ms | {ns['rtf']:.5f} | {ns['realtime_x']:.0f}× | "
                f"{nat['bench']['startup_ms_median']:.3f} ms | {fmt_bytes(ns['peak_rss_bytes'])} |"
            )
        else:
            row += " — | — | — | — | — |"
        L.append(row)
    L.append(
        "\n- RTF = 処理時間 / 音声長（小さいほど速い）。実時間倍率 = 音声長 / 処理時間（README の `realtime_x`）。"
    )
    L.append(
        "- Python の warm はモデル読み込み後、同じ文を繰り返した中央値。初回 1 文目はモデル読み込み直後の最初の呼び出し"
        "（読み込み時間は含まない。読み込みは別欄）。"
    )
    L.append(
        "- ネイティブの render は `--bench` の `render_ms`（起動・ファイル出力を除く）。peak RSS は `/usr/bin/time -l` の"
        "最大常駐メモリ（`-o` 実行と `--bench` 実行の最大）。\n"
    )
    L.append("### モデル読み込みとプロセス時間\n")
    L.append(
        "| モデル | Python 読み込み | ネイティブ build 時間 | ネイティブ初回プロセス（`-o`, 1 文目） | "
        "ネイティブ warm プロセス（中央値） | `--bench` peak RSS | 内部 ru_maxrss |"
    )
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, m in metrics["models"].items():
        nat = m.get("native")
        if not nat:
            continue
        L.append(
            f"| {name} | {m['python']['load_s'] * 1000:.0f} ms | {nat['build']['seconds']:.1f} s | "
            f"{nat['summary']['process_cold_s_first'] * 1000:.1f} ms | "
            f"{nat['summary']['process_warm_s_median'] * 1000:.1f} ms | "
            f"{fmt_bytes(nat['bench']['peak_rss_bytes'])} | {nat['bench']['internal_peak_KiB']:,.0f} KiB |"
        )
    L.append("\nプロセス時間は `/usr/bin/time` を含む外側の壁時計（起動・WAV 書き出し込み）。\n")
    L.append("## 文ごとの結果\n")
    for name, m in metrics["models"].items():
        L.append(f"### {name}\n")
        L.append(
            "| 文 | Py 音声長 | Py cold | Py warm | Py 実時間倍率 | Py peak | Py RMS | C++ 音声長 | C++ render | "
            "C++ 実時間倍率 | C++ peak | C++ RMS | 長さの差 | DTW log-mel L1 | 同（音量合わせ） | 相関 |"
        )
        L.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        nat = {r["id"]: r for r in m.get("native", {}).get("sentences", [])}
        cmp = {r["id"]: r for r in m.get("python_vs_native", [])}
        for r in m["python"]["sentences"]:
            n, c = nat.get(r["id"]), cmp.get(r["id"])
            row = (
                f"| {r['id']} | {r['audio_s']:.2f} s | {r['cold_s'] * 1000:.0f} ms | {r['warm_s'] * 1000:.0f} ms | "
                f"{r['realtime_x']:.1f}× | {r['peak']:.3f} | {r['rms']:.3f} |"
            )
            if n and c:
                row += (
                    f" {n['audio_s']:.2f} s | {n['bench_render_ms']:.2f} ms | {n['realtime_x']:.0f}× | "
                    f"{n['peak']:.3f} | {n['rms']:.3f} | {c['duration_diff_s']:+.2f} s | "
                    f"{c['dtw_logmel_l1_db']:.2f} dB | {c['dtw_logmel_l1_db_level_matched']:.2f} dB | "
                    f"{c['dtw_logmel_corr']:.3f} |"
                )
            else:
                row += " — |" * 9
            L.append(row)
        L.append("")
    L.append("## 異常値の確認\n")
    L.append(
        "| モデル | Python NaN/Inf | Python クリップ数 | ネイティブ NaN/Inf | ネイティブ クリップ数 | Python 決定性 |"
    )
    L.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for name, m in metrics["models"].items():
        py = m["python"]["summary"]
        ns = m.get("native", {}).get("summary", {})
        det = all(r["deterministic"] for r in m["python"]["sentences"])
        L.append(
            f"| {name} | {py['nan']}/{py['inf']} | {py['clipped']} | {ns.get('nan', '—')}/{ns.get('inf', '—')} | "
            f"{ns.get('clipped', '—')} | {'同じ seed で同一波形' if det else '不一致あり'} |"
        )
    L.append(
        f"\nクリップは |x| ≥ {CLIP}。Python は `Voice.__call__` が最後に peak 0.85 へ正規化するのでクリップしない。\n"
    )
    L.append("## Python と C++ の違いについて\n")
    L.append(
        "波形の一致（ビット一致）は求めていない。理由は次のとおり（詳細は `docs/_research_native.md` §8）。\n"
    )
    L.append(
        "- 乱数: Python はボコーダ雑音を `torch.randn`（seed 73）、調波初期位相を `torch.rand` で作る。"
        "C++ は xorshift32 + Box-Muller（ビルド時 seed 376）、初期位相は固定 0.31。"
    )
    L.append(
        "- 既定の制御: C++ は常に強調（expression）、文末の抑揚、スタイル自動選択、takes、鼻音処理、吸気を適用し、"
        "長い文は句で分割する。`python -m darian` の既定（`Voice.__call__`）はこれらを使わない。"
        "このため長さと抑揚が異なる。"
    )
    L.append(
        "- 名前付きでビルドするとデバイス向けビルド（`--frames/--window`、ストリーミング出力）になる。"
    )
    L.append(
        "- 比較指標: `darian.features.mel`（80 帯域、自然対数振幅）を DTW で揃え、有音フレームでの平均絶対差を dB に換算"
        "（`dtw_logmel_l1_db`）、両者を RMS で正規化してから同じ計算をしたもの（音量合わせ, "
        "`dtw_logmel_l1_db_level_matched`。C++ は出力を 0.85 に正規化しないため音量差が距離の大半を占める）、揃えた log-mel の相関（`dtw_logmel_corr`）。時間平均スペクトル包絡の差と相関、"
        "RMS 比は metrics.json にある。\n"
    )
    L.append("### 差の大きさの目安（5 文の平均）\n")
    L.append("| モデル | 比較 | 長さの差の絶対値 | DTW log-mel L1 | 同（音量合わせ） | 相関 | RMS 比 |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for name, m in metrics["models"].items():
        for key, label in (
            ("python_vs_native", "Python seed 73 vs C++ seed 376"),
            ("python_seed_variation", "Python seed 73 vs Python seed 74"),
        ):
            rows = m.get(key)
            if not rows:
                continue
            dur = float(np.mean([abs(r["duration_diff_s"]) for r in rows]))
            L.append(
                f"| {name} | {label} | {dur:.2f} s | {mean_of(rows, 'dtw_logmel_l1_db'):.2f} dB | "
                f"{mean_of(rows, 'dtw_logmel_l1_db_level_matched'):.2f} dB | "
                f"{mean_of(rows, 'dtw_logmel_corr'):.3f} | {mean_of(rows, 'rms_ratio'):.2f} |"
            )
    L.append(
        "\nPython 同士で seed だけ変えた差が、サンプリング由来の揺らぎの目安になる。"
        "C++ との差がこれより大きい分は、既定の制御（強調・抑揚・takes・句分割）と出力レベルの違いによる。\n"
    )
    L.append("## ビルド設定\n")
    for name, m in metrics["models"].items():
        b = m.get("native", {}).get("build")
        if b:
            L.append(
                f"- {name}: `{b['command']}` → `{b['compiler']} {' '.join(b['flags'])}`"
                f"（frames={b['frames']}, window={b['window']}, `CXXFLAGS`={b['cxxflags_env'] or '未設定'}）"
            )
    L.append(
        "\n名前付きビルドはデバイス向け（`DARIAN_DEVICE`、ストリーミング出力）なので、起動時の重み展開が無く"
        "`startup_ms` はほぼ 0。ネイティブの初回プロセスが数百 ms かかるのは、新しくリンクした実行ファイルを macOS が"
        "初回起動時に検査するためと考えられる（2 回目以降は 20〜40 ms）。"
    )
    L.append("\n## 文\n")
    for s_ in sentences:
        L.append(f"{s_['id']}. {s_['text']}")
    L.append("")
    return "\n".join(L)


def comparison_spec(metrics, sentences, out):
    systems, items = [], []
    for impl, group in (("python", "Python (torch)"), ("native", "C++ native")):
        for name, m in metrics["models"].items():
            if impl not in m:
                continue
            f = m["facts"]
            s = m[impl]["summary"]
            extra = {
                "realtime_x": round(s["realtime_x"], 1),
                "nan+inf": s["nan"] + s["inf"],
                "clipped": s["clipped"],
            }
            if impl == "native":
                extra["peak_rss_MiB"] = round(s["peak_rss_bytes"] / 1024**2, 2)
                extra["binary_bytes"] = m["native"]["build"]["binary_bytes"]
            systems.append(
                {
                    "id": f"{impl}-{name}",
                    "label": f"{name.capitalize()} ({'Python' if impl == 'python' else 'C++'})",
                    "group": group,
                    "size_bytes": f["bin_bytes"],
                    "params": f["params"]["total"],
                    "rtf": round(s["rtf"], 5),
                    "metrics": extra,
                }
            )
    for s_ in sentences:
        entries, per = {}, {}
        for sys_ in systems:
            impl, name = sys_["id"].split("-", 1)
            path = out / impl / name / f"{s_['id']}.wav"
            if path.exists():
                entries[sys_["id"]] = str(path.resolve())
                row = next(r for r in metrics["models"][name][impl]["sentences"] if r["id"] == s_["id"])
                per[sys_["id"]] = {
                    "audio_s": round(row["audio_s"], 2),
                    "peak": round(row["peak"], 3),
                    "rms": round(row["rms"], 3),
                }
        items.append({"id": s_["id"], "text": s_["text"], "entries": entries, "metrics": per})
    e = metrics["environment"]
    return {
        "title": "Darian English baseline: Python vs C++",
        "notes": (
            f"Measured on {e.get('cpu')} / macOS {e.get('macos', '?')} / {e.get('compiler')} / "
            f"Python {e['python']} / torch {e['torch']} / 1 thread. RTF = processing time / audio time. "
            "Python uses torch RNG (seed 73) and no expression/cadence; C++ uses xorshift (seed 376), "
            "expression, phrase splitting and takes, so waveforms are not expected to match."
        ),
        "systems": systems,
        "items": items,
    }


# --------------------------------------------------------------------------- main


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "baseline" / "english")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--sentences", type=Path, default=HERE / "sentences.jsonl")
    p.add_argument("--repeats", type=int, default=5, help="warm repeats per sentence")
    p.add_argument("--bench-runs", type=int, default=5)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--skip-native", action="store_true")
    p.add_argument("--no-html", action="store_true")
    p.add_argument(
        "--docs",
        type=str,
        default=str(ROOT / "docs" / "baseline" / "english"),
        help="also copy report.md and metrics.json here ('' to skip)",
    )
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(a.threads)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sentences = load_sentences(a.sentences)
    native_ok = not a.skip_native and shutil.which(shlex.split(os.environ.get("CXX", "c++"))[0])
    metrics = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": environment(a.threads),
        "settings": {
            "python_seed": PY_SEED,
            "native_seed": 376,
            "python_repeats": a.repeats,
            "native_process_repeats": a.repeats,
            "bench_runs": a.bench_runs,
            "clip_threshold": CLIP,
            "sample_rate": RATE,
            "sentences": str(a.sentences.resolve().relative_to(ROOT))
            if a.sentences.resolve().is_relative_to(ROOT)
            else str(a.sentences),
        },
        "sentences": sentences,
        "models": {},
    }
    for name in a.models:
        print(f"[{name}]", flush=True)
        m = {"facts": model_facts(name)}
        m["python"] = run_python(name, sentences, out, a.repeats)
        if native_ok:
            m["native"] = run_native(name, sentences, out, a.repeats, a.bench_runs)
            m["python_vs_native"] = [
                {
                    "id": s["id"],
                    **compare_pair(
                        out / "python" / name / f"{s['id']}.wav",
                        out / "native" / name / f"{s['id']}.wav",
                    ),
                }
                for s in sentences
            ]
        m["python_seed_variation"] = seed_variation(name, sentences, out)
        metrics["models"][name] = m
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(report(metrics, sentences))
    if not a.no_html:
        try:
            from darian_jp.evaluation.compare import build_page
        except ImportError as error:
            print(f"comparison page skipped: {error}", file=sys.stderr)
        else:
            spec = comparison_spec(metrics, sentences, out)
            (out / "comparison_spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False))
            build_page(spec, out / "comparison.html", embed=True)
    if a.docs:
        docs = Path(a.docs) if Path(a.docs).is_absolute() else ROOT / a.docs
        docs.mkdir(parents=True, exist_ok=True)
        for f in ("report.md", "metrics.json"):
            shutil.copy(out / f, docs / f)
    print(f"wrote {out / 'metrics.json'} and {out / 'report.md'}")


if __name__ == "__main__":
    main()
