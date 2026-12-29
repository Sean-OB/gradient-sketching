import numpy as np

from analysis import trajectory as tj
from gradgeom import Trace
from gradgeom.data import Manifest

rng = np.random.default_rng(0)


def test_straight_line_ratio_and_growth_limits():
    n, D = 400, 4000
    walk = rng.standard_normal((n, D))
    assert abs(tj.straight_line_ratio(walk) - 1) < 0.1
    assert abs(tj.growth_exponent(tj.path(walk)) - 0.5) < 0.1
    line = np.tile(rng.standard_normal(D), (n, 1))
    assert np.isclose(tj.straight_line_ratio(line), np.sqrt(n))
    assert np.isclose(tj.growth_exponent(tj.path(line)), 1.0)


def test_profile_is_blind_to_constant_drift():
    n, D = 1000, 4000
    drift = rng.standard_normal(D) / np.sqrt(D)
    S = rng.standard_normal((n, D)) / np.sqrt(D) + 0.1 * drift
    assert abs(tj.profile_area(tj.profile(tj.path(S)))) < 0.02
    decaying = S + np.linspace(1.0, 0.0, n)[:, None] * drift
    assert tj.profile_area(tj.profile(tj.path(decaying))) > 0.05


def test_persistence():
    D = 2000
    g = rng.standard_normal(D)
    const = np.tile(g, (400, 1))
    assert all(np.isclose(v, 1.0) for v in tj.persistence(const, (1, 16), skip=0).values())
    white = rng.standard_normal((4000, D))
    assert all(abs(v) < 0.05 for v in tj.persistence(white, (1, 16, 64)).values())


def test_noise_scale_recovers_a_known_value():
    k, b, D, batches, B_simple = 16, 32, 512, 400, 5000.0
    G = rng.standard_normal(D)
    G /= np.linalg.norm(G)
    sigma = np.sqrt(B_simple / D / b)            # tr(Sigma) = B_simple |G|^2 per prompt
    g = G + sigma * rng.standard_normal((k * batches, D))
    man = Manifest(["all"], [D], [D], {"steps_per_batch": k, "prompts_per_step": b})
    t = Trace({"manifest": np.array(man.dump()), "lr": np.ones(len(g)), "g": g,
               "clip": np.ones(len(g))})
    r = tj.noise_scale(t)
    assert abs(r["b_simple"] / B_simple - 1) < 0.15 and abs(r["intercept"] - 1) < 0.15
