import numpy as np

from analysis import noise_scale as N
from analysis import prompts as Q
from analysis import reliability as R
from gradgeom.data import Cell, Manifest

rng = np.random.default_rng(0)


def toy_cell(P=6, n=64, D=32, V=0.4):
    X = rng.normal(size=(P * n, D)) + np.repeat(rng.normal(size=(P, D)), n, 0)
    c = rng.random(P * n) < V
    c[:n] = True                                              # one prompt with no estimand
    m = Manifest(["all"], [D], [1000])
    return Cell({"sketch": X.astype(np.float32), "prompt": np.repeat(np.arange(P), n), "correct": c,
                 "manifest": np.array(m.dump())})


def test_grids():
    assert list(R.pow2_grid(2048)) == [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    g = R.budget_grid(2048)
    assert g[0] == 2 and g[-1] == 1024 and len(g) == 16 and np.all(np.diff(g) > 0)


def test_curve_matches_direct_cosines():
    n, D = 40, 16
    Phi = rng.normal(size=(n, D))
    c = (rng.random(n) < 0.5).astype(float)
    grid = np.array([2, 5, 10, 20])
    a_unc, a_cond, p_ok, _ = R.prompt_curve(Phi @ Phi.T, c, grid, 50, np.random.default_rng(3))
    r2 = np.random.default_rng(3)
    cos = np.zeros((50, len(grid)))
    for d in range(50):
        p = r2.permutation(n)
        for j, b in enumerate(grid):
            S, T = p[:b], p[b:]
            ga = (c[S] - c[S].mean()) @ Phi[S]
            gb = (c[T] - c[T].mean()) @ Phi[T]
            na, nb = np.linalg.norm(ga), np.linalg.norm(gb)
            cos[d, j] = ga @ gb / (na * nb) if na > 0 and nb > 0 else 0
    assert np.allclose(a_unc, cos.mean(0))
    assert np.allclose(a_unc, p_ok * np.nan_to_num(a_cond))


def test_curves_skip_prompts_without_estimand():
    res = R.curves(toy_cell(), draws=8)
    assert np.isnan(res["a_cond"][0]).all() and (res["a_uncond"][0] == 0).all()
    d = R.estimand(res)
    assert d["n_no_estimand"] == 1 and len(d["A"]) == 5 and len(d["grid"]) == len(res["grid"]) - 1


def test_crossing_interpolates_log_linearly():
    assert np.isclose(R.crossing([10, 40], [0.4, 0.6]), 20)
    assert np.isnan(R.crossing([10, 40], [0.1, 0.2]))
    b = np.geomspace(2, 600, 12)
    assert np.isclose(R.sigmoid_crossing(b, 1 / (1 + (5000 / b) ** 0.7)), 5000, rtol=0.02)


def test_noise_scale_statistics_are_unbiased_forms():
    n = 30
    Phi = rng.normal(size=(n, 8))
    c = (rng.random(n) < 0.5).astype(float)
    r = N.prompt_noise(Phi @ Phi.T, c)
    x = (c - c.mean())[:, None] * Phi
    g2 = sum(x[i] @ x[j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    assert np.isclose(r["G2"], g2)
    assert np.isclose(r["trS"], np.trace(np.cov(x.T, ddof=1)))
    lim = N.censoring_limit(2048, 676)
    assert np.isclose(N.model_curve(676, lim, 2048), 0.5)


def test_prompt_gradients():
    cell = toy_cell()
    d = Q.prompt_gradients(cell)
    assert len(d["g"]) == 5 and d["n_all"] == 6 and d["depth"] == 64
    C = Q.cosines(d["g"])
    assert np.allclose(np.diag(C), 1) and 0 <= Q.coherence(C)["frac_positive"] <= 1
