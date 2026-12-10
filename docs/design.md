# Notation and design choices

Back to the [README](../README.md).

## Notation

The notation follows the [3Blue1Brown series on transformers](https://www.3blue1brown.com/topics/neural-networks):
token vectors are columns `E_i`, `Q_i = W_Q E_i`, `K_i = W_K E_i`, `V_i = W_V_down E_i`,
the attention pattern is `A[key, query]` with the future masked out, and each column `q` gives
`DeltaE_q = W_V_up sum_k A[k, q] V_k`. In the MLP, the rows `R_i` of `W_up` and the columns
`C_i` of `W_down` are the neurons' "questions" and "answers". The code favours clarity over speed:
heads and layers are separate objects with named matrices, not stacked tensors.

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

## Training details

The validation curve flattens at about 2.27 bits/byte. The growing gap with the training curve
is the start of overfitting: 1 MB of text is small for 0.87M parameters. (The 2.27 is measured
on random windows; the results table uses fixed blocks, which explains the small difference.)
Training: 2000 steps of 32 x 128 bytes, Adam with warm-up, cosine decay and gradient clipping,
100 minutes on an Intel i7-8550U.

![loss curve](../figures/loss_curve.png)
