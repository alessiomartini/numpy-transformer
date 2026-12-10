"""Train the transformer on TinyShakespeare.

Usage:
    python -m src.train --tiny          # 1-layer toy model, under a minute: checks that it all runs
    python -m src.train             # main model (~0.85M parameters), about an hour on a laptop CPU
Writes checkpoints/<name>.npz (the model) and checkpoints/<name>_log.csv (the loss curve).
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from .transformer import TINY, Adam, Config, Tokenizer, Transformer, load_text

OUT_DIR = Path(__file__).parent.parent / "checkpoints"


def get_batch(data: np.ndarray, batch_size: int, T: int, rng):
    """Pick batch_size random windows of T+1 bytes. Input = first T, target = last T,
    i.e. the target of position j is the token at position j+1."""
    starts = rng.integers(0, len(data) - T - 1, batch_size)
    windows = np.stack([data[s:s + T + 1] for s in starts])
    return windows[:, :-1], windows[:, 1:]


def learning_rate(step, max_steps, lr_max, warmup):
    """Linear warm-up (Adam's statistics are noisy at the start), then cosine decay to 10%."""
    if step < warmup:
        return lr_max * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return lr_max * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def evaluate(model, data, batch_size, n_batches=8):
    """Average loss on a FIXED set of windows (same seed every time), so values are comparable."""
    rng = np.random.default_rng(1234)
    losses = [model.loss(*get_batch(data, batch_size, model.cfg.context, rng))[0]
              for _ in range(n_batches)]
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true", help="tiny model, quick smoke test")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    cfg = TINY if args.tiny else Config()
    name = "tiny" if args.tiny else "main"
    steps = args.steps or (300 if args.tiny else 2000)
    eval_every = 50 if args.tiny else 100

    train_bytes, val_bytes = load_text()
    train, val = Tokenizer.encode(train_bytes), Tokenizer.encode(val_bytes)
    model = Transformer(cfg, seed=0)
    opt = Adam(model)
    rng = np.random.default_rng(0)
    print(f"{name}: {model.n_params():,} parameters, {steps} steps of {args.batch}x{cfg.context} tokens")

    OUT_DIR.mkdir(exist_ok=True)
    log = open(OUT_DIR / f"{name}_log.csv", "w")
    log.write("step,train_bits_per_byte,val_bits_per_byte,seconds\n")
    t0 = time.perf_counter()
    for step in range(steps + 1):
        if step % eval_every == 0:
            # Losses are in nats; / ln 2 converts them to bits per byte.
            tr = evaluate(model, train, args.batch) / math.log(2)
            va = evaluate(model, val, args.batch) / math.log(2)
            elapsed = time.perf_counter() - t0
            log.write(f"{step},{tr:.4f},{va:.4f},{elapsed:.0f}\n")
            log.flush()
            print(f"step {step:5d} | train {tr:.3f} | val {va:.3f} bits/byte | {elapsed:6.0f} s")
            model.save(OUT_DIR / f"{name}.npz")
        if step == steps:
            break
        x, y = get_batch(train, args.batch, cfg.context, rng)
        _, dlogits = model.loss(x, y)
        model.backward(dlogits)
        opt.step(learning_rate(step, steps, args.lr, warmup=100))
    log.close()

    sample = model.generate(b"ROMEO:\n", 300, temperature=0.8)
    print("\n--- sample ---\n" + sample.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
