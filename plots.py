"""Make the figures for the README (saved in figures/). Needs a trained checkpoints/main.npz.

Usage:  python plots.py
"""
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from compress import MODEL_FILE, classic_bpb, compress, surprisal_bits, unigram_entropy_bpb
from transformer import Tokenizer, Transformer, load_text

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 10,
})


def show_char(c: str) -> str:
    return {"\n": "↵", " ": "␣"}.get(c, c)


def loss_curve(val_bytes):
    rows = list(csv.DictReader(open(ROOT / "checkpoints" / "main_log.csv")))
    step = [int(r["step"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(step, [float(r["train_bits_per_byte"]) for r in rows], color=BLUE, lw=2, label="train")
    ax.plot(step, [float(r["val_bits_per_byte"]) for r in rows], color=ORANGE, lw=2, label="validation")
    for name, bpb in classic_bpb(val_bytes).items():          # reference lines, direct labels
        ax.axhline(bpb, color=GREY, lw=1, ls="--")
        ax.text(step[-1], bpb, f" {name}", va="center", color=INK2, fontsize=9)
    ax.set_ylim(1.5, 5)
    ax.set_xlabel("training step (32 sequences x 128 bytes)")
    ax.set_ylabel("cross-entropy (bits/byte)")
    ax.set_title("Training: the model becomes a better compressor than gzip", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.9, 1))
    fig.tight_layout()
    fig.savefig(FIG / "loss_curve.png", dpi=150)


def compression_bars(model, val_bytes):
    model_bpb = surprisal_bits(model, val_bytes).mean()
    model_size = MODEL_FILE.stat().st_size
    items = [("unigram entropy\n(no context)", unigram_entropy_bpb(val_bytes))]
    items += list(classic_bpb(val_bytes).items())
    arith = 8 * len(compress(model, val_bytes)) / len(val_bytes)
    rank = 8 * len(compress(model, val_bytes, "rank")) / len(val_bytes)
    items += [("transformer\n+ arithmetic", arith), ("transformer\n+ rank code", rank),
              ("arithmetic\n+ model file", arith + 8 * model_size / len(val_bytes))]
    names, values = zip(*items)
    colors = [GREY] * 4 + [BLUE, ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    bars = ax.bar(names, values, color=colors, width=0.6)
    bars[-1].set_alpha(0.45)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", color=INK, fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("bits per byte (lower is better)")
    ax.set_title(f"Compressing {len(val_bytes):,} bytes of unseen Shakespeare", color=INK, loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "compression.png", dpi=150)
    return model_bpb


def attention_patterns(model, text: bytes):
    """Attention pattern A[key, query] of every head: column q = where token q looks."""
    model.forward(Tokenizer.encode(text)[None, :])
    chars = [show_char(chr(b)) for b in text]
    L, H = model.cfg.n_layers, model.cfg.n_heads
    fig, axes = plt.subplots(L, H, figsize=(3 * H, 3 * L))
    for l, block in enumerate(model.blocks):
        for h, head in enumerate(block.attn.heads):
            ax = axes[l, h]
            ax.imshow(head.A[0], cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            ax.set_xticks(range(len(chars)), chars if l == L - 1 else [], fontsize=5)
            ax.set_yticks(range(len(chars)), chars if h == 0 else [], fontsize=5)
            ax.set_title(f"layer {l}, head {h}", fontsize=9, color=INK)
    fig.supxlabel("query (the token that is looking)", color=INK2)
    fig.supylabel("key (the token looked at)", color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "attention.png", dpi=150)


def surprise_text(model, text: bytes):
    """Each character coloured by how surprised the model was: -log2 p (bits)."""
    bits = surprisal_bits(model, text)
    cmap, vmax = plt.get_cmap("Oranges"), 8.0
    lines, col, row, cells = 0, 0, 0, []
    for b, s in zip(text, bits):
        cells.append((col, row, chr(b), s))
        col += 1
        if b == 10 or col == 72:
            col, row = 0, row + 1
    lines = row + 1
    fig, ax = plt.subplots(figsize=(10, 0.28 * lines + 0.8))
    for col, row, c, s in cells:
        ax.add_patch(Rectangle((col, -row - 1), 1, 1, color=cmap(min(s, vmax) / vmax), lw=0))
        ax.text(col + 0.5, -row - 0.5, show_char(c) if c == "\n" else c, ha="center", va="center",
                fontsize=8, family="monospace", color=INK)
    ax.set_xlim(0, 72)
    ax.set_ylim(-lines, 0)
    ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.01, label="surprise -log2 p (bits)")
    ax.set_title(f"Unseen text coloured by surprise (mean {bits.mean():.2f} bits/byte): "
                 "word endings are cheap, word beginnings and names expensive",
                 color=INK, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "surprise.png", dpi=150)


def samples(model):
    out = []
    for temp in (0.5, 0.8, 1.0):
        text = model.generate(b"ROMEO:\n", 400, temperature=temp, seed=1)
        out.append(f"### temperature {temp}\n\n```\n{text.decode('utf-8', errors='replace')}\n```\n")
    (FIG / "samples.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    _, val = load_text()
    model = Transformer.load(MODEL_FILE)
    loss_curve(val)
    bpb = compression_bars(model, val)
    start = val.find(b"\n\n") + 2                              # start at a speech, for readability
    attention_patterns(model, val[start:start + 40])
    surprise_text(model, val[start:start + 600])
    samples(model)
    print(f"figures written to {FIG} (model: {bpb:.3f} bits/byte on validation)")
