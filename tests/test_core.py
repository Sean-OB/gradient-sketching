import numpy as np
import pytest

from gradgeom import CountSketch, cosine_matrix, fold, j_gram
from gradgeom.data import Manifest, load_cell, save
from gradgeom.sketch import hash_coords

rng = np.random.default_rng(0)


def test_fold_equals_sketch_with_composed_hash():
    n, D, d = 3000, 256, 32
    x = rng.integers(-9, 10, (4, n)).astype(float)
    wide, narrow = CountSketch(n, D, seed=3), CountSketch(n, d, seed=3)
    narrow.bucket = wide.bucket % d
    narrow.sign = wide.sign
    assert np.array_equal(fold(wide(x), d), narrow(x))


def test_fold_rejects_non_divisor():
    with pytest.raises(ValueError):
        fold(np.zeros((2, 256)), 96)


def test_hash_is_deterministic_and_seeded():
    b1, s1 = hash_coords(np.arange(1000), 64, seed=1)
    b2, s2 = hash_coords(np.arange(1000), 64, seed=1)
    b3, _ = hash_coords(np.arange(1000), 64, seed=2)
    assert np.array_equal(b1, b2) and np.array_equal(s1, s2) and not np.array_equal(b1, b3)
    assert set(np.unique(s1)) == {-1.0, 1.0} and b1.min() >= 0 and b1.max() < 64


def test_sketch_preserves_inner_products_on_average():
    n, d, trials = 2000, 512, 40
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    est = []
    for s in range(trials):
        sx, sy = CountSketch(n, d, seed=s)(np.stack([x, y]))
        est.append(sx @ sy)
    bound = 4 * np.sqrt(2 / d) * np.linalg.norm(x) * np.linalg.norm(y) / np.sqrt(trials)
    assert abs(np.mean(est) - x @ y) < bound


def test_j_gram_zero_for_exact_and_one_for_zero():
    X = rng.standard_normal((20, 50))
    C = cosine_matrix(X @ X.T)
    assert j_gram(C, C) == 0
    assert j_gram(C, np.eye(20)) == pytest.approx(1.0)


def test_cell_roundtrip(tmp_path):
    m = Manifest(["embed", "layer_000.mlp", "lm_head"], [4, 4, 4], [10, 20, 30], {"model": "toy"})
    S = rng.standard_normal((6, 12)).astype(np.float32)
    save(tmp_path / "c.npz", m, sketch=S, prompt=np.array([0, 0, 0, 1, 1, 1]),
         correct=np.array([1, 0, 1, 0, 0, 1], bool))
    c = load_cell(tmp_path / "c.npz")
    assert c.n == 6 and c.params("head") == 30 and c.params("all") == 60
    assert np.allclose(c.sketch("head"), S[:, 8:])
    assert c.sketch("all", width=2).shape == (6, 6)
