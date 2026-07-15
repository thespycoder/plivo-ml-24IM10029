"""Guardrail: assert the hard caps and tokenizer losslessness for a checkpoint.
Usage: python verify.py --checkpoint ckpt.pt [--tok tokenizer.json]
Exits non-zero (and prints FAIL) if any invariant is violated.
"""
import argparse
import os
import sys

import torch

from model import GPT, Config
import tokenizer as tokenizer_mod

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="ckpt.pt")
    ap.add_argument("--tok", default=None, help="tokenizer.json to check against")
    ap.add_argument("--text", default="../data/dev_eval.txt")
    args = ap.parse_args()
    if args.tok:
        os.environ["TOKENIZER_JSON"] = os.path.abspath(args.tok)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config()
    for k, v in ckpt["config"].items():
        setattr(cfg, k, v)
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    n = model.n_params()
    steps = ckpt.get("steps")

    tok = tokenizer_mod.load()
    text = open(args.text, encoding="utf-8").read()
    rt = tok.decode(tok.encode(text)) == text

    # also confirm config vocab matches the tokenizer that will score it
    vocab_ok = (cfg.vocab_size == tok.vocab_size)

    ok = True
    def check(name, cond, detail):
        nonlocal ok
        ok = ok and cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    print(f"verify {args.checkpoint}")
    check("param cap", n <= MAX_PARAMS, f"{n:,} <= {MAX_PARAMS:,}")
    check("step cap", steps is not None and steps <= MAX_STEPS, f"steps={steps}")
    check("tokenizer round-trip lossless", rt, f"decode(encode(dev))==dev : {rt}")
    check("vocab matches tokenizer", vocab_ok,
          f"cfg.vocab_size={cfg.vocab_size} tok.vocab_size={tok.vocab_size}")
    print("RESULT:", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
