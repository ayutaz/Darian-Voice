import json
import struct
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import torch

from .letters import Letters, buffer, pronounce, spell, vocabulary
from .lexicon import compress, expand
from .pack import decode, encode


def network(block):
    c, depth, bits, n = struct.unpack_from("<BBBI", block, 4)
    net = Letters(c, depth).eval()
    decode(net.state_dict().values(), block[11 : 11 + n], bits)
    return net, block[11 + n :]


def open_table(data):
    if not data.startswith(b"LEX1"):
        return (*expand(data), None)
    model, rest = network(data)
    return (*expand(rest), lru_cache(maxsize=4096)(model.predict))


@torch.inference_mode()
def compile_table(path, checkpoint, bits=6, vocab=None):
    words, notice = expand(path.read_bytes())
    args = json.loads((checkpoint.parent / "args.json").read_text())
    params = torch.load(checkpoint, map_location="cpu", weights_only=True)
    body = encode(params.values(), bits)
    header = struct.pack("<4sBBBI", b"LEX1", args["c"], args["depth"], bits, len(body))
    net, _ = network(header + body)
    counts = vocabulary(vocab)
    ordered = sorted((w for w in words if not counts or len(w) == 1 or w in counts), key=len)
    keep = {}
    for j in range(0, len(ordered), 256):
        rows = ordered[j : j + 256]
        x = buffer([spell(w) for w in rows])
        logits = net(x)
        vals, idx = logits.topk(2)
        for w, p, scores in zip(rows, idx, vals, strict=True):
            n = 2 * (len(w) + 2)
            guess = pronounce(p[:n, 0])
            if guess != words[w] or len(w) == 1 or (scores[:n, 0] - scores[:n, 1]).min() < 0.002:
                keep[w] = words[w]
    data = header + body + compress(keep, notice)
    print(len(words), len(keep), len(body), len(data))
    return data


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out")
    p.add_argument("--bits", type=int, default=6)
    p.add_argument("--vocab")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = compile_table(args.input, args.checkpoint, args.bits, args.vocab)
    with open(args.out, "xb") as f:
        f.write(data)
