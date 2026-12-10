"""A GPT-style (decoder-only) transformer written from scratch in numpy.

Intuition
---------
The model reads bytes and outputs, at every position, a probability for each possible next byte.
Each byte starts as a vector (its embedding, plus a vector for its position). Then each block
refines all the vectors in two steps:
* attention moves information *between* positions ("which earlier bytes matter for me?");
* the MLP works on each position alone ("given what I now know, what features follow?").
Neither step overwrites a vector: each one only *adds* a change DeltaE (the residual stream).
At the end, every vector is turned into 256 scores (logits), one per byte.
Training lowers the cross-entropy -log p(true next byte), which (measured in bits) is also the cost of compressing that byte.

No autograd: every layer has a forward() that remembers what it needs (its "cache")
and a backward() that receives dL/d(output), fills self.grads with dL/d(parameters)
and returns dL/d(input). Chaining the backward() calls in reverse order IS backpropagation.

Notation (3Blue1Brown style, used everywhere in this file)
-----------------------------------------------------------
* Vectors are COLUMNS. A sequence of T embedded tokens is a matrix with T columns,
  E = [E_1 ... E_T], shape (d_model, T). With a batch of B sequences the shape is
  (B, d_model, T): the first axis only says "which sequence"; read every formula
  as if B were not there (numpy's `@` repeats the operation for each sequence).
* Per attention head:  Q_i = W_Q E_i,  K_i = W_K E_i,  V_i = W_V_down E_i   (d_head numbers each)
* Attention pattern A[k, q]: ROW k = key position, COLUMN q = query position.
  A[k, q] says how much token q "looks at" token k. Before the softmax, entries with
  k > q (lower-left triangle) are set to -inf: a token may not look at the future.
  Softmax is applied to each COLUMN, so every column sums to 1.
* DeltaE_q = W_V_up sum_k A[k, q] V_k   (sum "down the column"), and E_q <- E_q + DeltaE_q.
* MLP: W_up has rows R_i (one "question" per neuron), W_down has columns C_i
  (the direction neuron i writes into the embedding space).

Shapes: d = d_model, T = context length, h = d_head, f = d_ff (MLP hidden size), V = vocab.
"""
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).parent.parent / "data" / "tinyshakespeare.txt"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class Tokenizer:
    """Byte-level tokenizer: token = one byte (0..255).

    The simplest possible tokenizer, and lossless on ANY file, so bits per token is
    exactly bits per byte, directly comparable with gzip & co.
    """
    vocab_size = 256

    @staticmethod
    def encode(text: str | bytes) -> np.ndarray:
        if isinstance(text, str):
            text = text.encode("utf-8")
        return np.frombuffer(text, dtype=np.uint8).astype(np.int64)

    @staticmethod
    def decode(tokens) -> str:
        return bytes(int(t) for t in tokens).decode("utf-8", errors="replace")


def load_text(val_fraction: float = 0.1) -> tuple[bytes, bytes]:
    """Return (train, validation) bytes: the first 90% / the last 10% of the file."""
    if not DATA_FILE.exists():
        raise SystemExit("dataset missing: run  python -m src.download")
    data = DATA_FILE.read_bytes()
    split = int(len(data) * (1 - val_fraction))
    return data[:split], data[split:]


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    vocab_size: int = 256
    d_model: int = 128     # size of each embedding vector E_i
    context: int = 128     # T: maximum number of tokens the model sees at once
    n_heads: int = 4
    d_head: int = 32       # size of Q_i, K_i, V_i
    d_ff: int = 512        # number of MLP neurons (rows R_i of W_up)
    n_layers: int = 4      # number of (attention + MLP) blocks


TINY = Config(d_model=16, context=8, n_heads=2, d_head=8, d_ff=32, n_layers=1)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class Module:
    """Base class: a layer with named parameters and gradients of the same shapes."""

    def __init__(self):
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def children(self) -> dict[str, "Module"]:
        return {}

    def named_parameters(self, prefix: str = ""):
        """Yield (full_name, module, key) for every parameter, e.g. 'block0.head1.W_Q'."""
        for key in self.params:
            yield prefix + key, self, key
        for name, child in self.children().items():
            yield from child.named_parameters(prefix + name + ".")


def init_matrix(rng, shape, dtype, std=0.02):
    """Small random weights: big ones would saturate the softmax from step one."""
    return (rng.standard_normal(shape) * std).astype(dtype)


class LayerNorm(Module):
    """Normalise every embedding vector (column) to mean 0 and variance 1, then rescale.

    Not in the 3Blue1Brown videos, but every real transformer has it: it keeps the size of
    the vectors under control as the blocks keep adding DeltaE to them, which makes training
    stable. gamma (scale) and beta (shift) are learned, one number per embedding dimension.
    """
    eps = 1e-5

    def __init__(self, d, dtype):
        super().__init__()
        self.params = {"gamma": np.ones(d, dtype), "beta": np.zeros(d, dtype)}

    def forward(self, x):                                   # x: (B, d, T)
        mean = x.mean(axis=1, keepdims=True)                # one mean per column (token)
        std = np.sqrt(x.var(axis=1, keepdims=True) + self.eps)
        x_hat = (x - mean) / std
        self.cache = (x_hat, std)
        return self.params["gamma"][:, None] * x_hat + self.params["beta"][:, None]

    def backward(self, dy):
        x_hat, std = self.cache
        self.grads["gamma"] = (dy * x_hat).sum(axis=(0, 2))
        self.grads["beta"] = dy.sum(axis=(0, 2))
        dx_hat = dy * self.params["gamma"][:, None]
        # x_hat depends on x directly AND through the mean and the std of its column;
        # these are the three terms of the standard LayerNorm derivative.
        return (dx_hat
                - dx_hat.mean(axis=1, keepdims=True)
                - x_hat * (dx_hat * x_hat).mean(axis=1, keepdims=True)) / std


class AttentionHead(Module):
    """One head of masked (causal) self-attention, in 3Blue1Brown notation."""

    def __init__(self, cfg: Config, rng, dtype):
        super().__init__()
        d, h = cfg.d_model, cfg.d_head
        self.params = {
            "W_Q": init_matrix(rng, (h, d), dtype),        # E_i -> Q_i: "what am I looking for?"
            "W_K": init_matrix(rng, (h, d), dtype),        # E_i -> K_i: "what do I contain?"
            "W_V_down": init_matrix(rng, (h, d), dtype),   # E_i -> V_i: low-rank value, step 1
            "W_V_up": init_matrix(rng, (d, h), dtype),     # V   -> DeltaE: back to embedding space
        }

    def forward(self, E):                                  # E: (B, d, T)
        p = self.params
        T = E.shape[2]
        Q = p["W_Q"] @ E                                   # (B, h, T), column i is Q_i
        K = p["W_K"] @ E                                   # (B, h, T), column i is K_i
        V = p["W_V_down"] @ E                              # (B, h, T), column i is V_i

        # scores[k, q] = K_k . Q_q  -> matrix K^T Q, rows = keys, columns = queries.
        # Divided by sqrt(h): a dot product of h random numbers grows like sqrt(h); without
        # the division the softmax would be almost one-hot and its gradient almost zero.
        scores = K.transpose(0, 2, 1) @ Q / np.sqrt(Q.shape[1])        # (B, T, T)

        # Masking: key k is in the future of query q when k > q (strictly lower-left triangle).
        future = np.tril(np.ones((T, T), dtype=bool), k=-1)
        scores = np.where(future, -np.inf, scores)

        # Softmax over each column (over keys, axis=1). Subtracting the column max does not
        # change the result but avoids overflow in exp(). exp(-inf) = 0 exactly.
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        A = e / e.sum(axis=1, keepdims=True)              # attention pattern, columns sum to 1

        # Weighted sum down each column: column q of (V @ A) is sum_k A[k, q] V_k.
        V_sum = V @ A                                      # (B, h, T)
        DeltaE = p["W_V_up"] @ V_sum                       # (B, d, T)

        self.A = A                                         # kept for the attention plots
        self.cache = (E, Q, K, V, A, V_sum)
        return DeltaE

    def backward(self, dDeltaE):
        """Given dL/dDeltaE, compute dL/dW for the 4 matrices and return dL/dE."""
        p = self.params
        E, Q, K, V, A, V_sum = self.cache

        # DeltaE = W_V_up V_sum  ->  dW_V_up = dDeltaE V_sum^T,  dV_sum = W_V_up^T dDeltaE
        # (the gradient of a weight matrix is summed over the sequences of the batch: .sum(0))
        self.grads["W_V_up"] = weight_grad(dDeltaE, V_sum)
        dV_sum = p["W_V_up"].T @ dDeltaE

        # V_sum = V A  ->  dV = dV_sum A^T,  dA = V^T dV_sum
        dV = dV_sum @ A.transpose(0, 2, 1)
        dA = V.transpose(0, 2, 1) @ dV_sum

        # Softmax backward, column by column: for a = softmax(s),
        # ds_k = a_k (da_k - sum_j a_j da_j). Masked entries have a = 0, so they get ds = 0.
        dscores = A * (dA - (A * dA).sum(axis=1, keepdims=True))
        dscores /= np.sqrt(Q.shape[1])                     # the 1/sqrt(h) of the forward pass

        # scores = K^T Q  ->  dQ = K dscores,  dK = Q dscores^T
        dQ = K @ dscores
        dK = Q @ dscores.transpose(0, 2, 1)

        # Q = W_Q E (same for K, V): dW = dQ E^T, and E receives a contribution from all three.
        self.grads["W_Q"] = weight_grad(dQ, E)
        self.grads["W_K"] = weight_grad(dK, E)
        self.grads["W_V_down"] = weight_grad(dV, E)
        return p["W_Q"].T @ dQ + p["W_K"].T @ dK + p["W_V_down"].T @ dV


class MultiHeadAttention(Module):
    """Several heads in parallel, each reading the same E; their DeltaE's are added."""

    def __init__(self, cfg: Config, rng, dtype):
        super().__init__()
        # A plain list, one AttentionHead object per head: no stacking into 4-D tensors.
        self.heads = [AttentionHead(cfg, rng, dtype) for _ in range(cfg.n_heads)]

    def children(self):
        return {f"head{i}": head for i, head in enumerate(self.heads)}

    def forward(self, E):
        return sum(head.forward(E) for head in self.heads)

    def backward(self, dDeltaE):
        # DeltaE = sum of the heads' outputs, so every head receives the same gradient,
        # and E (read by every head) collects the sum of their dE.
        return sum(head.backward(dDeltaE) for head in self.heads)


class MLP(Module):
    """Linear -> ReLU -> Linear, applied to every column (token) independently, same weights.

    Neuron i computes R_i . E_j + B_up_i ("does this token answer my question?");
    if positive, it adds (that amount) x C_i to the output.
    """

    def __init__(self, cfg: Config, rng, dtype):
        super().__init__()
        d, f = cfg.d_model, cfg.d_ff
        self.params = {
            "W_up": init_matrix(rng, (f, d), dtype),       # rows R_i
            "B_up": np.zeros(f, dtype),
            "W_down": init_matrix(rng, (d, f), dtype),     # columns C_i
            "B_down": np.zeros(d, dtype),
        }

    def forward(self, E):                                  # E: (B, d, T)
        p = self.params
        H = p["W_up"] @ E + p["B_up"][:, None]             # (B, f, T): R_i . E_j + B_up_i
        H_relu = np.maximum(H, 0)
        self.cache = (E, H, H_relu)
        return p["W_down"] @ H_relu + p["B_down"][:, None]  # (B, d, T): sum_i H_relu_i C_i

    def backward(self, dout):
        p = self.params
        E, H, H_relu = self.cache
        self.grads["W_down"] = weight_grad(dout, H_relu)
        self.grads["B_down"] = dout.sum(axis=(0, 2))
        dH = (p["W_down"].T @ dout) * (H > 0)              # ReLU passes gradient only if active
        self.grads["W_up"] = weight_grad(dH, E)
        self.grads["B_up"] = dH.sum(axis=(0, 2))
        return p["W_up"].T @ dH


class Block(Module):
    """One layer: E <- E + Attention(LN(E)), then E <- E + MLP(LN(E)).

    The '+' (residual connection) is the 3Blue1Brown picture: each sub-layer only
    proposes a change DeltaE to the embedding. LayerNorm is applied to the copy that
    goes INTO the sub-layer ("pre-LN"), the residual stream itself is never normalised.
    """

    def __init__(self, cfg: Config, rng, dtype):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model, dtype)
        self.attn = MultiHeadAttention(cfg, rng, dtype)
        self.ln2 = LayerNorm(cfg.d_model, dtype)
        self.mlp = MLP(cfg, rng, dtype)

    def children(self):
        return {"ln1": self.ln1, "attn": self.attn, "ln2": self.ln2, "mlp": self.mlp}

    def forward(self, E):
        E = E + self.attn.forward(self.ln1.forward(E))
        E = E + self.mlp.forward(self.ln2.forward(E))
        return E

    def backward(self, dE):
        # A residual connection y = x + f(x) gives dx = dy + (backward of f)(dy):
        # the gradient flows both "around" and "through" each sub-layer.
        dE = dE + self.ln2.backward(self.mlp.backward(dE))
        dE = dE + self.ln1.backward(self.attn.backward(dE))
        return dE


# ---------------------------------------------------------------------------
# The full model
# ---------------------------------------------------------------------------

class Transformer(Module):
    """Tokens -> embedding (+ position) -> n_layers blocks -> LayerNorm -> unembedding -> logits."""

    def __init__(self, cfg: Config, seed: int = 0, dtype=np.float32):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        rng = np.random.default_rng(seed)
        d, V, T = cfg.d_model, cfg.vocab_size, cfg.context
        self.params = {
            "W_E": init_matrix(rng, (d, V), dtype),        # column t = embedding of token t
            # Attention alone does not know WHERE a token is (permuting the columns only
            # permutes the result), so each position j gets its own learned vector, column j.
            "W_P": init_matrix(rng, (d, T), dtype),
            "W_U": init_matrix(rng, (V, d), dtype),        # unembedding: vector -> 256 logits
        }
        self.blocks = [Block(cfg, rng, dtype) for _ in range(cfg.n_layers)]
        self.ln_final = LayerNorm(d, dtype)

    def children(self):
        kids = {f"block{i}": b for i, b in enumerate(self.blocks)}
        kids["ln_final"] = self.ln_final
        return kids

    def n_params(self) -> int:
        return sum(m.params[k].size for _, m, k in self.named_parameters())

    def forward(self, tokens):
        """tokens: int array (B, T) -> logits (B, V, T); column j predicts token j+1."""
        p = self.params
        T = tokens.shape[1]
        assert T <= self.cfg.context, "sequence longer than the context window"
        # W_E[:, tokens] picks a column per token: shape (d, B, T) -> reorder to (B, d, T).
        E = p["W_E"][:, tokens].transpose(1, 0, 2) + p["W_P"][:, :T]
        for block in self.blocks:
            E = block.forward(E)
        X = self.ln_final.forward(E)
        self.cache = (tokens, X)
        return p["W_U"] @ X

    def backward(self, dlogits):
        """Backpropagate dL/dlogits through the whole network, filling every .grads."""
        p = self.params
        tokens, X = self.cache
        self.grads["W_U"] = weight_grad(dlogits, X)
        dE = self.ln_final.backward(p["W_U"].T @ dlogits)
        for block in reversed(self.blocks):
            dE = block.backward(dE)
        T = tokens.shape[1]
        self.grads["W_P"] = np.zeros_like(p["W_P"])
        self.grads["W_P"][:, :T] = dE.sum(0)
        # Each embedding column W_E[:, t] receives the gradients of every place token t
        # appeared; np.add.at adds correctly also when the same token repeats.
        dW_E_T = np.zeros(p["W_E"].T.shape, dtype=p["W_E"].dtype)     # (V, d)
        np.add.at(dW_E_T, tokens, dE.transpose(0, 2, 1))
        self.grads["W_E"] = dW_E_T.T

    def loss(self, tokens, targets):
        """Forward pass + cross-entropy. Returns (loss in nats, dL/dlogits).

        For each position the "true" distribution P puts probability 1 on the next token,
        so the cross-entropy H(P, Q) = -sum P log Q reduces to -log Q(next token).
        Averaged over all positions; divide by ln 2 to get bits per byte.
        """
        logits = self.forward(tokens)
        probs = softmax(logits, axis=1)
        B, V, T = probs.shape
        b, t = np.meshgrid(np.arange(B), np.arange(T), indexing="ij")
        p_true = probs[b, targets, t]                      # (B, T): Q(true next token)
        loss = -np.log(p_true).mean()
        # Classic result: d(-log softmax(z)_y)/dz = softmax(z) - onehot(y).
        dlogits = probs.copy()
        dlogits[b, targets, t] -= 1
        return float(loss), dlogits / (B * T)

    def generate(self, prompt: bytes, n_new: int, temperature: float = 1.0, seed: int = 0) -> bytes:
        """Sample n_new bytes, one at a time, each conditioned on (at most) the last T ones."""
        # ponytail: recomputes the whole context each step (no KV cache); fine for short samples.
        rng = np.random.default_rng(seed)
        tokens = list(prompt)
        for _ in range(n_new):
            window = np.array(tokens[-self.cfg.context:])[None, :]
            logits = self.forward(window)[0, :, -1]        # prediction after the last token
            probs = softmax(logits.astype(np.float64) / temperature, axis=0)
            tokens.append(int(rng.choice(256, p=probs)))
        return bytes(tokens)

    # --- saving ---------------------------------------------------------------
    def save(self, path):
        arrays = {name: m.params[k] for name, m, k in self.named_parameters()}
        np.savez(path, **arrays, **{f"cfg.{k}": v for k, v in asdict(self.cfg).items()})

    @classmethod
    def load(cls, path):
        f = np.load(path)
        cfg = Config(**{k[4:]: int(f[k]) for k in f.files if k.startswith("cfg.")})
        model = cls(cfg)
        for name, m, k in model.named_parameters():
            m.params[k] = f[name]
        return model


def weight_grad(d_out, x_in):
    """Gradient of W in  out = W @ x_in, summed over the batch: sum_b d_out[b] @ x_in[b]^T.

    Contracting the batch axis and the token axis together is ONE big matrix product
    (much faster on a CPU than B small ones followed by a sum), same math."""
    return np.tensordot(d_out, x_in, axes=([0, 2], [0, 2]))


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------

class Adam:
    """Adam: gradient descent with per-parameter step sizes.

    m = running mean of the gradient (momentum), v = running mean of its square.
    Step = lr * m / sqrt(v): parameters with consistently small gradients still move.
    """

    def __init__(self, model: Module, beta1=0.9, beta2=0.99, eps=1e-8):
        self.model, self.beta1, self.beta2, self.eps = model, beta1, beta2, eps
        self.m = {name: np.zeros_like(m.params[k]) for name, m, k in model.named_parameters()}
        self.v = {name: np.zeros_like(m.params[k]) for name, m, k in model.named_parameters()}
        self.t = 0

    def step(self, lr: float, clip_norm: float = 1.0):
        self.t += 1
        params = list(self.model.named_parameters())
        # Gradient clipping: if the whole gradient vector is longer than clip_norm, shrink it.
        # Protects against the rare huge gradient that would throw the weights far away.
        norm = np.sqrt(sum((m.grads[k] ** 2).sum() for _, m, k in params))
        scale = min(1.0, clip_norm / (norm + 1e-12))
        for name, m, k in params:
            g = m.grads[k] * scale
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * g * g
            m_hat = self.m[name] / (1 - self.beta1 ** self.t)   # bias correction: m, v start at 0
            v_hat = self.v[name] / (1 - self.beta2 ** self.t)
            m.params[k] -= (lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(m.params[k].dtype)
        return float(norm)
