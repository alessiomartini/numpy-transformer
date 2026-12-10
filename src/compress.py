"""Use the trained transformer as a lossless text compressor, and compare it with classic ones.

Bits per byte (bpb) = compressed size in bits / original size in bytes.
If the model gives probability p to the byte that really comes next, an arithmetic coder
spends about -log2(p) bits on it. So the model's average cross-entropy in bits per byte IS
its compression rate (plus a tiny overhead): a better predictor is a better compressor.

How the file is cut up
----------------------
The data is split into blocks of T = context bytes. Inside a block, byte t is predicted from
a start symbol (newline) and the t previous bytes of the SAME block, so one forward pass
gives the probabilities of a whole block. Blocks are processed in groups of GROUP blocks.

The decoder must compute EXACTLY the same probabilities as the encoder (to the last bit),
otherwise decoding derails. It does: it runs the same forward pass, with the same array
shapes, on blocks where the not-yet-decoded bytes are zeros. Thanks to the causal mask those
zeros cannot influence the bytes already decoded. Known limit: the compressed file must be
decoded with the same model, numpy build and CPU (floating-point results can differ across them).

Usage:  python -m src.compress      (bits/byte table on the validation text + a round-trip check)
"""
import bz2
import gzip
import lzma
import math
import struct
import time
from pathlib import Path

import numpy as np

from .transformer import Transformer, load_text, softmax

MODEL_FILE = Path(__file__).parent.parent / "checkpoints" / "main.npz"
START = 10            # the start symbol ("\n") fed before the first byte of every block
GROUP = 64            # blocks per forward pass (same for encoder and decoder)
FREQ_BITS = 16        # probabilities are rounded to integers summing to <= 2**16


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def unigram_entropy_bpb(data: bytes) -> float:
    """Entropy of the byte frequencies, H = -sum p(b) log2 p(b).

    What an ideal coder achieves knowing only how often each byte occurs, no context.
    Any model that uses context should beat it. (Optimistic: the table itself is free.)
    """
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def classic_bpb(data: bytes) -> dict[str, float]:
    """Bits per byte of the standard-library compressors at their strongest settings."""
    sizes = {
        "gzip": len(gzip.compress(data, compresslevel=9)),
        "bz2": len(bz2.compress(data, compresslevel=9)),
        "lzma (xz)": len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)),
    }
    return {name: 8 * size / len(data) for name, size in sizes.items()}


# ---------------------------------------------------------------------------
# From the model to integer frequencies
# ---------------------------------------------------------------------------

def to_blocks(data: bytes, T: int) -> np.ndarray:
    """bytes -> (n_blocks, T) array, zero-padded so that n_blocks is a multiple of GROUP."""
    n_blocks = math.ceil(len(data) / T)
    n_blocks = math.ceil(n_blocks / GROUP) * GROUP
    blocks = np.zeros(n_blocks * T, dtype=np.int64)
    blocks[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    return blocks.reshape(n_blocks, T)


def model_inputs(blocks: np.ndarray) -> np.ndarray:
    """Input column t must see bytes 0..t-1 to predict byte t: shift right, START in front."""
    x = np.empty_like(blocks)
    x[:, 0] = START
    x[:, 1:] = blocks[:, :-1]
    return x


def cumulative_freqs(model: Transformer, inputs: np.ndarray) -> np.ndarray:
    """(GROUP, T) inputs -> (GROUP, T, 257) cumulative integer frequencies.

    Symbol s owns the interval [cum[s], cum[s+1]) of [0, cum[256]). Every byte gets at least
    frequency 1: a byte the model thinks impossible must still be encodable.
    """
    probs = softmax(model.forward(inputs).astype(np.float64), axis=1)   # (G, 256, T)
    probs = probs.transpose(0, 2, 1)                                     # (G, T, 256)
    freqs = np.floor(probs * (2 ** FREQ_BITS - 256)).astype(np.int64) + 1
    cum = np.zeros(freqs.shape[:2] + (257,), dtype=np.int64)
    np.cumsum(freqs, axis=2, out=cum[:, :, 1:])
    return cum


def surprisal_bits(model: Transformer, data: bytes) -> np.ndarray:
    """-log2 p(byte) for every byte of data, with the same blocks as the compressor."""
    T = model.cfg.context
    blocks = to_blocks(data, T)
    out = []
    for g in range(0, len(blocks), GROUP):
        b = blocks[g:g + GROUP]
        logits = model.forward(model_inputs(b)).astype(np.float64)
        logp = logits - logits.max(axis=1, keepdims=True)
        logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
        rows, cols = np.meshgrid(np.arange(len(b)), np.arange(T), indexing="ij")
        out.append(-logp[rows, b, cols] / np.log(2))
    return np.concatenate(out).ravel()[:len(data)]


# ---------------------------------------------------------------------------
# Arithmetic coding (integer version, 32-bit state)
# ---------------------------------------------------------------------------
# The coder keeps an interval [low, high]. Each symbol shrinks it to the sub-interval that
# matches the symbol's probability: a likely symbol shrinks it little (few bits), an
# unlikely one a lot. Whenever the interval lies entirely in one half, the leading bit is
# known: it is written out and the interval is doubled ("renormalisation").

FULL = 1 << 32
HALF, QUARTER = FULL >> 1, FULL >> 2


class ArithmeticEncoder:
    def __init__(self):
        self.low, self.high, self.pending, self.bits = 0, FULL - 1, 0, []

    def _emit(self, bit):
        # "pending" bits: the interval straddled the middle, so we did not know the bit yet;
        # now we do, and the pending ones are its opposite.
        self.bits.append(bit)
        self.bits.extend([1 - bit] * self.pending)
        self.pending = 0

    def encode(self, cum: np.ndarray, symbol: int):
        total = int(cum[-1])
        width = self.high - self.low + 1
        self.high = self.low + width * int(cum[symbol + 1]) // total - 1
        self.low = self.low + width * int(cum[symbol]) // total
        while True:
            if self.high < HALF:                      # interval in the lower half: bit 0
                self._emit(0)
            elif self.low >= HALF:                    # upper half: bit 1
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:   # around the middle
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1

    def finish(self) -> list[int]:
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return self.bits


class ArithmeticDecoder:
    def __init__(self, bits: np.ndarray):
        self.bits, self.pos = bits, 0
        self.low, self.high, self.value = 0, FULL - 1, 0
        for _ in range(32):
            self.value = 2 * self.value + self._next_bit()

    def _next_bit(self):
        bit = int(self.bits[self.pos]) if self.pos < len(self.bits) else 0
        self.pos += 1
        return bit

    def decode(self, cum: np.ndarray) -> int:
        total = int(cum[-1])
        width = self.high - self.low + 1
        # Which symbol's sub-interval contains the value read from the stream?
        scaled = ((self.value - self.low + 1) * total - 1) // width
        symbol = int(np.searchsorted(cum, scaled, side="right")) - 1
        # Then shrink the interval exactly as the encoder did.
        self.high = self.low + width * int(cum[symbol + 1]) // total - 1
        self.low = self.low + width * int(cum[symbol]) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low, self.high, self.value = self.low - HALF, self.high - HALF, self.value - HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.low, self.high, self.value = (self.low - QUARTER, self.high - QUARTER,
                                                   self.value - QUARTER)
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1
            self.value = 2 * self.value + self._next_bit()
        return symbol


# ---------------------------------------------------------------------------
# Rank coding (Alessio's idea; Shannon's 1951 "guessing" experiment)
# ---------------------------------------------------------------------------
# Sort the 256 bytes from most to least probable; the true byte has rank r (0 = the model's
# first guess). Write r ones and a zero: rank 0 -> "0", rank 1 -> "10", rank 2 -> "110", ...
# Prefix-free: the decoder counts ones until it meets a zero.
# Cost: r + 1 bits, at least 1 bit per byte even when the model is sure (arithmetic coding
# can go below 1 bit). Still needs the length header: the last byte of the file is padded
# with zero bits, and every "0" would otherwise decode as one more "most probable" byte.

def ranking(cum: np.ndarray) -> np.ndarray:
    """Bytes ordered from most to least probable. Ties keep byte order (stable sort), so
    the encoder and the decoder always build the very same list."""
    return np.argsort(-np.diff(cum), kind="stable")


class RankEncoder:
    def __init__(self):
        self.bits = []

    def encode(self, cum: np.ndarray, symbol: int):
        rank = int(np.nonzero(ranking(cum) == symbol)[0][0])
        self.bits.extend([1] * rank + [0])

    def finish(self) -> list[int]:
        return self.bits


class RankDecoder:
    def __init__(self, bits: np.ndarray):
        self.bits, self.pos = bits, 0

    def decode(self, cum: np.ndarray) -> int:
        rank = 0
        while self.bits[self.pos] == 1:                 # count the ones...
            rank += 1
            self.pos += 1
        self.pos += 1                                   # ...and skip the closing zero
        return int(ranking(cum)[rank])


# ---------------------------------------------------------------------------
# Compress / decompress
# ---------------------------------------------------------------------------

CODERS = {"arithmetic": (ArithmeticEncoder, ArithmeticDecoder), "rank": (RankEncoder, RankDecoder)}


def compress(model: Transformer, data: bytes, method: str = "arithmetic") -> bytes:
    """Format: 4 bytes original length, then the coded bits (method = "arithmetic" or "rank")."""
    blocks = to_blocks(data, model.cfg.context)
    enc = CODERS[method][0]()
    for g in range(0, len(blocks), GROUP):
        group = blocks[g:g + GROUP]
        cum = cumulative_freqs(model, model_inputs(group))     # all positions at once
        for t in range(group.shape[1]):                         # same order as the decoder
            for b in range(GROUP):
                if (g + b) * group.shape[1] + t < len(data):    # padding is not encoded
                    enc.encode(cum[b, t], group[b, t])
    bits = np.array(enc.finish(), dtype=np.uint8)
    return struct.pack(">I", len(data)) + np.packbits(bits).tobytes()


def decompress(model: Transformer, blob: bytes, method: str = "arithmetic") -> bytes:
    (length,) = struct.unpack(">I", blob[:4])
    dec = CODERS[method][1](np.unpackbits(np.frombuffer(blob[4:], dtype=np.uint8)))
    T = model.cfg.context
    n_groups = len(to_blocks(b"\0" * length, T)) // GROUP if length else 0
    out = []
    for g in range(0, n_groups * GROUP, GROUP):
        group = np.zeros((GROUP, T), dtype=np.int64)            # not yet decoded = 0
        for t in range(T):
            # Full forward pass with the same shape as the encoder's; only column t is used.
            cum = cumulative_freqs(model, model_inputs(group))
            for b in range(GROUP):
                if (g + b) * T + t < length:
                    group[b, t] = dec.decode(cum[b, t])
        out.append(group)
    return np.concatenate(out).astype(np.uint8).tobytes()[:length] if out else b""


if __name__ == "__main__":
    _, val = load_text()
    model = Transformer.load(MODEL_FILE)
    model_bytes = MODEL_FILE.stat().st_size

    t0 = time.perf_counter()
    blob = compress(model, val)
    t_enc = time.perf_counter() - t0
    blob_rank = compress(model, val, "rank")
    entropy = surprisal_bits(model, val).mean()

    print(f"validation text: {len(val):,} bytes (never seen in training)\n")
    print(f"{'method':<30} {'bits/byte':>9}")
    print(f"{'unigram entropy (no context)':<30} {unigram_entropy_bpb(val):9.3f}")
    for name, bpb in classic_bpb(val).items():
        print(f"{name:<30} {bpb:9.3f}")
    print(f"{'model cross-entropy':<30} {entropy:9.3f}")
    print(f"{'model + arithmetic coder':<30} {8 * len(blob) / len(val):9.3f}"
          f"   ({len(blob):,} bytes, {t_enc:.0f} s)")
    print(f"{'model + rank coder':<30} {8 * len(blob_rank) / len(val):9.3f}"
          f"   ({len(blob_rank):,} bytes)")
    print(f"{'arithmetic + model file size':<30} {8 * (len(blob) + model_bytes) / len(val):9.3f}"
          f"   (model {model_bytes:,} bytes)")

    # Round trip on a small piece (decoding needs one forward pass per byte position).
    piece = val[:8192]
    print()
    for method in CODERS:
        t0 = time.perf_counter()
        restored = decompress(model, compress(model, piece, method), method)
        assert restored == piece, f"{method} round trip FAILED"
        print(f"{method} round trip on {len(piece):,} bytes: identical "
              f"({time.perf_counter() - t0:.0f} s)")
