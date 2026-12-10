# numpy-transformer: notes for Claude

- Purpose: Alessio's proof that he understands transformers. Clarity beats speed: no stacking of
  heads/layers into big tensors, explicit loops, 3Blue1Brown notation (see the docstring at the
  top of `src/transformer.py`: columns = tokens, A[key, query], W_Q, W_K, W_V_down, W_V_up, R_i, C_i).
- Layout `src/ tests/ docs/ figures/`, everything run from the repo root as `python -m src.<module>`.
- Every hand-written backward() must keep passing `python -m pytest tests` (gradient check).
- Compression: encoder and decoder must call `model.forward` on arrays of identical shape
  (blocks of `context` bytes, groups of `GROUP`), otherwise float results may differ and decoding breaks.
- `checkpoints/main.npz` + `main_log.csv` are committed (so compress/plots run without retraining);
  never rename parameters or change the save format. The dataset is downloaded, never committed.
