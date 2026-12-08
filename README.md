# numpy-transformer

A GPT-style (decoder-only) transformer written from scratch in **numpy only**: no PyTorch,
no autograd. Every layer has a hand-written forward **and backward** pass, checked against
numerical derivatives. The trained model is then used as a **lossless text compressor**
and compared with gzip, bz2 and xz.

**How this was written.** The code was written mainly by Claude (Anthropic's AI coding assistant) under my supervision: I directed and reviewed every part; the explain-back questions in `ROADMAP.md` track what I can explain without looking.

The goal is understanding, not performance. The code favours clarity over speed: heads and
layers are separate objects with named matrices, and the notation follows the
[3Blue1Brown series on transformers](https://www.3blue1brown.com/topics/neural-networks):
token vectors are columns `E_i`, `Q_i = W_Q E_i`, `K_i = W_K E_i`, `V_i = W_V_down E_i`,
the attention pattern is `A[key, query]` with the future masked out, and each column `q` gives
`DeltaE_q = W_V_up sum_k A[k, q] V_k`. In the MLP, the rows `R_i` of `W_up` and the columns
`C_i` of `W_down` are the neurons' "questions" and "answers".

## Results

The model has 0.87M parameters (3.5 MB) and works on bytes. It was trained for 2000 steps of
32 x 128 bytes on TinyShakespeare, which took 100 minutes on a laptop CPU (Intel i7-8550U).
All numbers below are on the last 10% of the text (111,540 bytes), which the model never saw
during training.

| method | bits per byte |
|---|---|
| byte frequencies only (unigram entropy) | 4.82 |
| gzip -9 | 3.20 |
| xz -9e | 2.95 |
| bz2 -9 | 2.64 |
| **transformer + arithmetic coding** | **2.34** |
| transformer + rank coding | 3.72 |

![compression](figures/compression.png)

- **The transformer beats all classic compressors.** It predicts the next byte with an average
  cross-entropy of 2.34 bits. The arithmetic coder turns those predictions into a real file
  of the same size, to within a few bytes.
- **Rank coding works, but less well.** This is a second, simpler coder: sort the bytes from
  most to least probable, then write the rank of the true byte as `0`, `10`, `110`, ...
  The idea is close to Shannon's 1951 guessing experiment. The model's first guess is right
  54% of the time, and the true byte is in the top 3 for 75% of bytes. Still, the code always
  spends at least 1 bit per byte, so it ends up worse than gzip.
- **The honest caveat.** Whoever decompresses needs the model. Adding its 3.5 MB to a 0.1 MB
  text makes the total far larger than gzip's. Compressing with a model pays off only when one
  model is reused for a lot of text (the idea behind the [Hutter Prize](http://prize.hutter1.net/)).
- **Cross-entropy is not entropy.** The 2.34 bits/byte is the model's *cross-entropy* on real
  text: an **upper bound** on the true entropy rate of Shakespeare, not the entropy itself.

### Training

![loss curve](figures/loss_curve.png)

The validation curve flattens at about 2.27 bits/byte. The growing gap with the training curve
is the start of overfitting: 1 MB of text is small for 0.87M parameters. (The 2.27 is measured
on random windows; the table above uses fixed blocks, which explains the small difference.)

### What the model is surprised by

![surprise](figures/surprise.png)

Each character is coloured by its cost, -log2 p. The middle and end of a word are cheap.
The model pays for the start of a new word, for proper names, and for the first letters of
a speaker's name.

### Attention patterns

![attention](figures/attention.png)

Column `q` shows where token `q` looks. The empty lower-left triangle is the causal mask.
Two heads have a clear job (measured over 64 x 128 bytes, not only in this picture):

- **Layer 0, head 1 looks two characters back.** On average 58% of its weight goes to
  token `q-2`, 13% to `q-1` and 4% to `q` itself.
- **Layer 1, head 3 looks at the first letter of the current word.** Every letter of
  "neighbour" looks at its `n`, and every letter of "Baptista" looks at its `B`. That gives the
  long horizontal rows. The keys that receive the most attention are capital letters.

Most other heads are less clean.

Generated samples at different temperatures are in [figures/samples.md](figures/samples.md).

## Files

| file | what it does |
|---|---|
| `transformer.py` | The library. Defines `Tokenizer` (bytes to integers), `Config` (model sizes), `LayerNorm`, `AttentionHead`, `MultiHeadAttention`, `MLP`, `Block` (attention + MLP with residual connections), `Transformer` (embedding, blocks, unembedding, loss, `generate`, save/load) and `Adam`. Every class has `forward` and `backward`. |
| `train.py` | Training loop. Picks random windows of text, computes the loss, backpropagates and updates with Adam (warm-up, cosine decay, gradient clipping). Logs train and validation bits/byte and saves `checkpoints/main.npz`. |
| `compress.py` | Text compressor. Contains the baselines (byte entropy, gzip, bz2, xz), the arithmetic coder, the rank coder, and `compress` / `decompress`. Run it to print the results table and check that decompression is exact. |
| `plots.py` | Draws the figures in `figures/` and writes the samples. |
| `test_transformer.py` | Self-checks: gradient check against numerical derivatives, overfitting one batch, causal mask, compression round trip. |
| `data/download.py` | Downloads TinyShakespeare (1.1 MB, public domain) to `data/`. |
| `checkpoints/` | The trained model (`main.npz`) and its training log (`main_log.csv`). |
| `ROADMAP.md` | What is done, ideas for later, decisions and their reasons. |
| `CLAUDE.md` | Notes for the AI assistant used while building the project. |

## How to run

```bash
pip install -r requirements.txt     # numpy, matplotlib
python data/download.py             # get the text
python test_transformer.py          # gradient check and other self-checks (~10 s)
python train.py --tiny              # toy model, a few seconds
python train.py                     # main model, ~1.5 h on a laptop CPU (a trained one is included)
python compress.py                  # results table + exact round trips (~7 min)
python plots.py                     # figures
```

## Design choices

- **Bytes as tokens** (256 of them) instead of word pieces. The embedding stays tiny
  (256 x 128 instead of 50,000 x 128), any file can be compressed, and bits per token are
  directly bits per byte. The price is a short context: 128 bytes are about 25 words.
- **Learned position vectors** `W_P` are added to the token embeddings. Without them,
  attention could not tell the order of the tokens.
- **Scores divided by sqrt(d_head)** before the softmax, so it does not saturate.
- **LayerNorm** before each attention and MLP, plus a final one. It is not in the 3Blue1Brown
  videos, but it keeps training stable.
- **Compression in independent 128-byte blocks.** Encoding a block is a single forward pass.
  Decoding needs one forward pass per byte position. Limit: the encoder and the decoder must
  compute exactly the same probabilities, so decompress on the same machine and numpy version.
