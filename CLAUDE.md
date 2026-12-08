# numpy-transformer: notes for Claude

- Purpose: Alessio's proof that he understands transformers. Clarity beats speed: no stacking of
  heads/layers into big tensors, explicit loops, 3Blue1Brown notation (see the docstring at the
  top of `transformer.py`: columns = tokens, A[key, query], W_Q, W_K, W_V_down, W_V_up, R_i, C_i).
- Every hand-written backward() must keep passing `python test_transformer.py` (gradient check).
- Compression: encoder and decoder must call `model.forward` on arrays of identical shape
  (blocks of `context` bytes, groups of `GROUP`), otherwise float results may differ and decoding breaks.
- `checkpoints/main.npz` + `main_log.csv` are committed (so compress/plots run without retraining);
  the dataset is downloaded, never committed.
