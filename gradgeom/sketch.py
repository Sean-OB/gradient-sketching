"""Count-sketch with a hash of the global coordinate.

Each coordinate i of a vector is sent to bucket h(i) with sign s(i), and the sketch adds up
s(i) x_i per bucket. Inner products are preserved in expectation, with error O(1/sqrt(d)).
Hashing the global coordinate (not a shard-local offset) makes the projection independent of how
the model is sharded, so sketches from different world sizes are comparable.
"""
from __future__ import annotations

import numpy as np

_M = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(z: np.ndarray) -> np.ndarray:
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & _M
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M
    return z ^ (z >> np.uint64(31))


def hash_coords(idx: np.ndarray, d: int, seed: int):
    """Bucket in [0, d) and sign in {-1, +1} for each global coordinate index."""
    with np.errstate(over="ignore"):
        z = _mix(np.asarray(idx, dtype=np.uint64) ^ _mix(np.uint64(seed)))
    return (z % np.uint64(d)).astype(np.int64), np.where(z >> np.uint64(63), -1.0, 1.0)


class CountSketch:
    """A fixed count-sketch of vectors of length n into d buckets."""

    def __init__(self, n: int, d: int, seed: int = 0):
        self.n, self.d = n, d
        self.bucket, self.sign = hash_coords(np.arange(n), d, seed)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        out = np.zeros((len(x), self.d))
        for r, row in enumerate(x):
            out[r] = np.bincount(self.bucket, weights=self.sign * row, minlength=self.d)
        return out


def fold(S: np.ndarray, d: int) -> np.ndarray:
    """Narrow a d0-bucket sketch to d buckets by summing bucket b into b mod d.

    The result is exactly the count-sketch with hash h mod d, but only when d divides d0.
    """
    d0 = S.shape[-1]
    if d >= d0:
        return S
    if d0 % d:
        raise ValueError(f"{d} does not divide {d0}")
    return S.reshape(*S.shape[:-1], d0 // d, d).sum(-2)
