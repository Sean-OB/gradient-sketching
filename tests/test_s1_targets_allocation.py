import numpy as np

from analysis import allocation as A
from analysis import baselines as B
from analysis import stale as S
from analysis import targets as T
from gradgeom.data import Cell, Manifest

rng = np.random.default_rng(0)


MEANS = rng.standard_normal((12, 32))


def synthetic(P=12, n=64, D=32, stale=False):
    """A cell of P prompts x n rollouts with random scores and pass rates spread over (0, 1)."""
    V = np.linspace(0.05, 0.95, P)
    c = np.concatenate([rng.random(n) < v for v in V])
    X = rng.standard_normal((P * n, D)) + np.repeat(MEANS[:P, :D], n, 0) * (2 * c[:, None] - 1)
    arrays = {"sketch": X, "prompt": np.repeat(np.arange(P), n), "correct": c,
              "manifest": np.array(Manifest(["flat"], [D], [1]).dump())}
    if stale:
        arrays.update(sketch_raw=X * 1.1, sketch_tis=X * 0.9,
                      logp_policy=rng.normal(-50, 5, P * n), length=rng.integers(50, 500, P * n))
        arrays["logp_prev"] = arrays["logp_policy"] + rng.normal(0, 0.3, P * n)
        arrays["logp_sample"] = arrays["logp_prev"] + rng.normal(0, 0.1, P * n)
    return Cell(arrays)


def test_target_identities_are_exact():
    r = T.build(synthetic())
    for k, v in T.identities(r).items():
        assert abs(v - 1) < 1e-10, k
    G = r["G"]
    assert np.allclose(np.diag(G), 1) and np.allclose(G, G.T)


def test_project_equals_explicit_design_gradients():
    Xp = rng.standard_normal((200, 48)).astype(np.float32)
    tp = Xp.astype(np.float64) @ rng.standard_normal(48)
    for K in (3, 150):                                      # sparse and dense paths
        idx = rng.integers(0, len(Xp), (7, K))
        w = rng.standard_normal((7, K))
        dot, sq = A.project(idx, w, Xp, tp, cols=16)
        G = np.stack([w[m] @ Xp[idx[m]].astype(np.float64) for m in range(7)])
        assert np.allclose(sq, (G ** 2).sum(1), rtol=1e-4)
        assert np.allclose(dot, [w[m] @ tp[idx[m]] for m in range(7)])


def test_allocation_respects_budget_cap_and_live_prompts():
    V = np.array([0.0, 0.1, 0.5, 0.9, 1.0, 0.3])
    for rule in A.RULES:
        for B_ in (8, 64, 512):
            n = A.allocate(rule, B_, V, np.ones(6), pool=64, depth=128)
            assert n.sum() <= B_ and n.max() <= 64
            assert n[0] == n[4] == 0 and np.all((n == 0) | (n >= 2))


def test_surface_and_rules_run():
    c = synthetic()
    s = A.surface(c, nsplit=2, designs=20, prompts=[2, 8], rollouts=[2, 16])
    assert s["Z"].shape == (2, 2) and np.all(s["n"] > 0) and s["Z"][1, 1] > s["Z"][0, 0]
    r = A.rules(c, rules=["uniform_all", "neyman"], budgets=[64, 256], nsplit=2, designs=20)
    assert r["Z"].shape == (2, 2)


def test_stale_from_the_same_population_matches_on_policy():
    on, stale = synthetic(stale=True), synthetic(stale=True)
    res = S.run(on, stale, ndraw=16)
    assert res["n_prompts"] == 12 and np.all(np.isfinite(res["cos"]["token_is"]))
    # a "stale" collection drawn from the same population is just another on-policy sample
    assert np.abs(S.curve(res, "token_is")[0] - S.curve(res, S.ON)[0]).max() < 0.1


def test_rloo_is_a_rescaled_grpo():
    c = (rng.random(20) < 0.4).astype(float)
    q = rng.random(20)
    g, r = B.weights("grpo", c, q), B.weights("rloo", c, q)
    assert np.allclose(r, g * 20 / 19)
