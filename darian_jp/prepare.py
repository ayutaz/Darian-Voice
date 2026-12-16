"""Command line: prepare a Japanese corpus.

    python -m darian_jp.prepare --config configs/ja/jsut.yaml
"""

from argparse import ArgumentParser

from .config import load
from .data.prepare import prepare


def main():
    p = ArgumentParser(prog="python -m darian_jp.prepare")
    p.add_argument("--config", required=True)
    p.add_argument("--limit", type=int, help="Use only the first N sentences (tests)")
    p.add_argument("--jobs", type=int)
    a = p.parse_args()
    cfg = load(a.config)
    if "dataset" not in cfg:
        raise SystemExit("The configuration has no dataset section")
    prepare(cfg, a.limit, a.jobs)


if __name__ == "__main__":
    main()
