# numpy-transformer

Can a small transformer, written from scratch with nothing but numpy, compress Shakespeare better
than gzip, bz2 and xz?

> **Short answer: yes.** A 0.87M-parameter byte-level GPT, with every forward and backward pass
> written by hand (no autograd), reaches **2.34 bits per byte** on text it never saw, against 2.64 for
> bz2, the best classic compressor. Turned into a real file by an arithmetic coder, it is lossless
> (exact round trip). The catch: the decompressor needs the 3.5 MB model.

**How this was written.** The code was written mainly by Claude (Anthropic's AI coding assistant) under my supervision: I directed and reviewed every part; the explain-back questions in `ROADMAP.md` track what I can explain without looking.

## Intuition

**Predicting is compressing.** If a model gives probability p to the byte that really comes next,
an arithmetic coder can store that byte in about -log2(p) bits. A sure, correct guess costs almost
nothing; a surprise costs a lot. So the model's average surprise on new text (its cross-entropy)
*is* its compression rate. gzip and xz find repeated strings; a transformer learns spelling,
words and who speaks next, so it is less surprised and writes fewer bits.

Inside the model, each byte is a vector. **Attention** lets every position gather information from
earlier ones ("which previous letters matter for me?"); the **MLP** then processes each position on
its own. Both only *add* a change to the vector, and the last vector of each position becomes a
probability for each of the 256 possible next bytes.

## Method

- **Model**: decoder-only transformer on bytes: 4 layers, 4 heads, d_model 128, context 128,
  pre-LayerNorm, learned positions. 3Blue1Brown notation ([notation and design choices](docs/design.md)).
- **Backprop by hand**: every layer has `forward` and `backward`, checked against numerical derivatives.
- **Training**: TinyShakespeare (1.1 MB), first 90% for training, Adam, 2000 steps (100 min on a laptop CPU).
- **Compression**: arithmetic coding of the model's probabilities, plus a simpler rank coder for
  comparison; both checked by an exact round trip. All numbers are on the last 10% of the text
  (111,540 bytes), never seen during training.

## Results

| method | bits per byte |
|---|---|
| byte frequencies only (unigram entropy) | 4.82 |
| gzip -9 | 3.20 |
| xz -9e | 2.95 |
| bz2 -9 | 2.64 |
| **transformer + arithmetic coding** | **2.34** |
| transformer + rank coding | 3.72 |

![compression](figures/compression.png)

- **The transformer beats all classic compressors.** The arithmetic coder turns the 2.34 bits of
  cross-entropy into a real file of the same size, to within a few bytes.
- **Rank coding works, but less well.** Sort the bytes from most to least probable and write the
  rank of the true one as `0`, `10`, `110`, ... (close to Shannon's 1951 guessing experiment). The first
  guess is right 54% of the time, the top 3 contain the true byte 75% of the time, but every byte
  costs at least 1 bit, so it ends up worse than gzip.
- **The honest caveat.** Adding the 3.5 MB model to a 0.1 MB text makes the total far larger than
  gzip's. Model-based compression pays off only when one model is reused for a lot of text (the
  idea behind the [Hutter Prize](http://prize.hutter1.net/)).
- **Cross-entropy is not entropy.** 2.34 bits/byte is an **upper bound** on the true entropy rate of
  Shakespeare, not the entropy itself.

**What the model is surprised by.** Each character coloured by its cost, -log2 p: the middle and end of
a word are cheap; the start of a new word, proper names and speakers' names are expensive.

![surprise](figures/surprise.png)

**What two heads do** (measured over 64 x 128 bytes). Column `q` shows where token `q` looks.
The empty lower-left triangle is the causal mask. Layer 0, head 1 looks **two characters back**
(on average 58% of its weight on `q-2`, 13% on `q-1`, 4% on `q`). Layer 1, head 3 looks at the
**first letter of the current word**: every letter of "neighbour" looks at its `n`, every letter of
"Baptista" at its `B`, which gives the long horizontal rows; the most-attended keys are capital
letters. Most other heads are less clean.

![attention](figures/attention.png)

Generated samples at different temperatures: [figures/samples.md](figures/samples.md). Loss curve and
training details: [docs/design.md](docs/design.md).

## Files

| file | what it does |
|---|---|
| `src/transformer.py` | The library: `Tokenizer`, `Config`, `LayerNorm`, `AttentionHead`, `MultiHeadAttention`, `MLP`, `Block`, `Transformer` (loss, `generate`, save/load), `Adam`. Every layer has `forward` and `backward`. |
| `src/train.py` | Training loop: random windows, Adam with warm-up, cosine decay, gradient clipping; writes `checkpoints/`. |
| `src/compress.py` | Baselines (byte entropy, gzip, bz2, xz), arithmetic coder, rank coder, `compress` / `decompress`. |
| `src/plots.py` | The figures in `figures/` and the samples. |
| `src/download.py` | Downloads TinyShakespeare (public domain) to `data/`. |
| `tests/test_transformer.py` | Gradient check, overfitting one batch, causal mask, compression round trip. |
| `checkpoints/` | The trained model (`main.npz`) and its training log. |

## How to run

```bash
pip install -r requirements.txt     # numpy, matplotlib
python -m src.download              # get the text
python -m pytest tests              # gradient check and other self-checks (~10 s)
python -m src.train --tiny          # toy model, a few seconds
python -m src.train                 # main model, ~1.5 h on a laptop CPU (a trained one is included)
python -m src.compress              # results table + exact round trips (~7 min)
python -m src.plots                 # figures
```
