# Roadmap

## MVP
- [x] Byte tokenizer, TinyShakespeare download, baselines (unigram, gzip, bz2, xz)
- [x] Forward pass: embedding + position, attention heads, MLP, LayerNorm, unembedding
- [x] Hand-written backward pass + gradient check + overfit + causality tests
- [x] Adam, training loop with warm-up and cosine decay
- [x] Main model trained (~0.87M parameters)
- [x] Arithmetic-coding compressor with exact round trip
- [x] Figures (loss, compression, attention, surprise) and samples
- [x] Rank (unary) coder, Alessio's idea, compared with arithmetic coding
- [x] README with results and file descriptions
- [ ] Alessio answers the explain-back questions (positions, 1/sqrt(d_head), mask, dL/dV_i, cross-entropy vs entropy)

## Ideas
- [ ] Port the model to PyTorch and check that autograd gives the same gradients as the hand-written backward
- [ ] Huffman code on the ranks (instead of unary), to see how close rank coding gets to arithmetic
- [ ] KV cache, so that decoding and generation do not recompute the whole context
- [ ] Sliding-window compression (every byte sees a full context) instead of independent blocks
- [ ] Larger model / longer training and a scaling plot (bits/byte vs parameters)
- [ ] Train on Italian text (e.g. Divina Commedia) and compare
- [ ] enwik8 slice, to compare with the Hutter Prize numbers

## Decisions and things tried
- Byte-level tokens (vocab 256): lossless on any file, bits/token = bits/byte, comparable with gzip.
- LayerNorm (pre-LN + final) added even though 3Blue1Brown skips it: manual backprop over 4
  layers is fragile without it.
- Weight gradients use one `np.tensordot` over batch and tokens: same math as summing per-sequence
  products. Did not speed up training noticeably; the time goes into the attention operations
  (~2.2 s per step of 32x128 tokens on an i7-8550U).
- Compressor: blocks of 128 bytes predicted independently (start symbol "\n"), so a whole block
  is one forward pass when encoding; padding bytes are not encoded. Known limit: decoding
  must run on the same model, numpy build and CPU (bit-identical floats needed).

## Log
- 2026-12-08: main model trained (2000 steps, 100 min): 2.34 bits/byte vs bz2 2.64; rank coder 3.72
