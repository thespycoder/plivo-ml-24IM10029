"""Config-driven trainer. Everything is a CLI flag so one file runs every
experiment; the resulting checkpoint records the full config and step count.

HARD CAPS (asserted here, every run):
  * <= 2000 optimizer steps
  * <= 2,000,000 parameters
  * trains only on the provided corpus; tokenizer trained only on it too
  * pure PyTorch / numpy / stdlib, CPU

    python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt
"""
import argparse
import math
import time

import torch

from model import GPT, Config
import tokenizer as tokenizer_mod

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def get_batch(ids, block, batch, device, gen):
    ix = torch.randint(len(ids) - block - 1, (batch,), generator=gen)
    x = torch.stack([ids[i:i + block] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x.to(device), y.to(device)


def lr_at(step, args):
    if args.schedule == "constant":
        return args.lr
    if step < args.warmup:
        return args.lr * (step + 1) / max(1, args.warmup)
    if step >= args.steps:
        return args.min_lr
    prog = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))


def make_optimizer(model, args):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr)
    # AdamW with decay only on 2D matmul weights (not norms/embeddings/biases)
    decay, no_decay = [], []
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        if p.dim() >= 2 and not n.startswith("tok_emb") and "emb" not in n:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": args.wd},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min_lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--schedule", default="constant", choices=["constant", "cosine"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--log_every", type=int, default=200)
    # model config
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=160)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--tie_weights", type=int, default=0)
    ap.add_argument("--pos_type", default="learned", choices=["learned", "rope"])
    ap.add_argument("--norm_type", default="layernorm", choices=["layernorm", "rmsnorm"])
    ap.add_argument("--mlp", default="gelu", choices=["gelu", "swiglu"])
    ap.add_argument("--mlp_ratio", type=float, default=4.0)
    ap.add_argument("--init_std", type=float, default=0.05)
    ap.add_argument("--scale_residual", type=int, default=0)
    args = ap.parse_args()
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = "cpu"

    text = open(args.data, encoding="utf-8").read()
    tok = tokenizer_mod.load()
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size})")

    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    for k in ["block_size", "n_layer", "n_head", "n_embd", "dropout",
              "pos_type", "norm_type", "mlp", "mlp_ratio", "init_std"]:
        setattr(cfg, k, getattr(args, k))
    cfg.tie_weights = bool(args.tie_weights)
    cfg.scale_residual = bool(args.scale_residual)

    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"model: {n:,} params  (vocab {cfg.vocab_size}, d {cfg.n_embd}, "
          f"L {cfg.n_layer}, block {cfg.block_size}, tie {cfg.tie_weights})")
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params (got {n:,})"

    opt = make_optimizer(model, args)

    model.train()
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1, args)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(ids, cfg.block_size, args.batch, device, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        losses.append(loss.item())
        if step % args.log_every == 0 or step == 1:
            avg = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}  loss {avg:.4f}  lr {lr:.2e}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)")

    torch.save({"model": model.state_dict(),
                "config": {k: getattr(cfg, k) for k in dir(cfg)
                           if not k.startswith("_")
                           and not callable(getattr(cfg, k))},
                "steps": args.steps,
                "train_loss_curve": losses}, args.out)
    print(f"saved {args.out}  final_loss {sum(losses[-50:])/50:.4f}  "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
