"""Self-checks. Run:  python -m pytest tests  (or python -m tests.test_transformer)

1. Gradient check: every gradient computed by backward() is compared with a numerical
   derivative (L(w + eps) - L(w - eps)) / (2 eps). If the hand-written backprop has a bug,
   this fails. Done in float64 on a tiny model, so rounding errors are negligible.
2. Overfit: a tiny model must be able to memorise one batch (loss close to 0).
3. Causality: changing a future token must not change the predictions for earlier positions.
4. Compression round trip: decompress(compress(text)) == text.
"""
import numpy as np

from src.transformer import TINY, Adam, Transformer


def random_batch(cfg, B=3, seed=1):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, 256, (B, cfg.context + 1))
    return tokens[:, :-1], tokens[:, 1:]


def test_gradients():
    model = Transformer(TINY, seed=0, dtype=np.float64)
    # Larger random weights than at init, so attention patterns are not all uniform
    # and every code path (softmax, ReLU on/off) is really exercised.
    rng = np.random.default_rng(2)
    for _, m, k in model.named_parameters():
        m.params[k] = m.params[k] + rng.standard_normal(m.params[k].shape) * 0.3
    x, y = random_batch(TINY)
    _, dlogits = model.loss(x, y)
    model.backward(dlogits)

    eps, worst = 1e-5, 0.0
    for name, m, k in model.named_parameters():
        w, g = m.params[k], m.grads[k]
        for idx in list(np.ndindex(w.shape))[::max(1, w.size // 20)]:   # ~20 entries each
            old = w[idx]
            w[idx] = old + eps
            plus, _ = model.loss(x, y)
            w[idx] = old - eps
            minus, _ = model.loss(x, y)
            w[idx] = old
            numeric = (plus - minus) / (2 * eps)
            # Relative error, but tiny gradients (< 1e-4) are compared in absolute terms:
            # there the finite difference itself is dominated by rounding (~1e-10 / eps).
            err = abs(numeric - g[idx]) / max(1e-4, abs(numeric) + abs(g[idx]))
            worst = max(worst, err)
            assert err < 1e-5, f"{name}{idx}: backprop {g[idx]:.3e} vs numeric {numeric:.3e}"
    print(f"gradient check ok (worst relative error {worst:.1e})")


def test_overfit():
    model = Transformer(TINY, seed=0)
    opt = Adam(model)
    x, y = random_batch(TINY, B=4)
    for _ in range(300):
        loss, dlogits = model.loss(x, y)
        model.backward(dlogits)
        opt.step(lr=1e-2)
    assert loss < 0.1, f"could not memorise one batch, loss {loss:.3f}"
    print(f"overfit ok (loss {loss:.4f} nats, from ln 256 = {np.log(256):.2f})")


def test_causal():
    model = Transformer(TINY, seed=0, dtype=np.float64)
    x, _ = random_batch(TINY, B=1)
    a = model.forward(x)
    x2 = x.copy()
    x2[0, -1] = (x2[0, -1] + 1) % 256          # change only the LAST token
    b = model.forward(x2)
    assert np.array_equal(a[..., :-1], b[..., :-1]), "earlier positions saw the future"
    print("causal mask ok")


def test_round_trip():
    from src.compress import compress, decompress
    model = Transformer(TINY, seed=0)
    text = "To be, or not to be, that is the question.\n".encode() * 3
    for method in ("arithmetic", "rank"):
        blob = compress(model, text, method)
        assert decompress(model, blob, method) == text, f"{method}: decompressed text differs"
        print(f"{method} round trip ok ({len(text)} -> {len(blob)} bytes, untrained model)")


if __name__ == "__main__":
    test_causal()
    test_gradients()
    test_overfit()
    test_round_trip()
