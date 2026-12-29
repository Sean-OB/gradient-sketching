"""Merging several probes of one checkpoint and prompt set into one cell."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.allocation import Pool
from collect import gradsketch as gs
from gradgeom.data import Manifest, load_cell, save

ROOT = Path(__file__).resolve().parents[2]
INFO = {"model": "m", "stage": "step 1", "sketch": "flat", "seeds": [2, 3], "hash": "global",
        "stream": "score gradient", "streams": ["raw"], "tis_clip": 2.0, "generations": 1}


def probe_cell(path, tag, per, prompts=(4, 9, 1), dims=(8,), groups=("all",), extra=None, **info):
    """A cell of `per` rollouts of each prompt, rows in probe order (not by prompt), whose
    logp_policy tags each row with (probe, row)."""
    rng = np.random.default_rng(tag)
    prompt = np.repeat(np.array(prompts, dtype=np.int32), per)[::-1].copy()
    n, D = len(prompt), sum(dims)
    info = {**INFO, "sampling_seed": tag, "rollouts_per_prompt": per, **info}
    save(path, Manifest(list(groups), list(dims), [10] * len(groups), info), prompt=prompt,
         sketch=rng.normal(size=(n, D)).astype(np.float32), correct=rng.random(n) > 0.5,
         length=rng.integers(1, 99, n).astype(np.int32), logp_policy=tag * 1000.0 + np.arange(n),
         logp_sample=-rng.random(n), **(extra or {}))
    return load_cell(path)


def test_merge_order_and_manifest(tmp_path):
    cells = [probe_cell(tmp_path / f"g{k}.npz", k, per) for k, per in ((1, 3), (2, 2), (3, 3))]
    m = load_cell(gs.merge([tmp_path / f"g{k}.npz" for k in (1, 2, 3)], tmp_path / "m.npz"))
    assert m.n == sum(c.n for c in cells)
    want = [c["logp_policy"][c["prompt"] == p] for p in (1, 4, 9) for c in cells]
    np.testing.assert_array_equal(m["logp_policy"], np.concatenate(want))
    assert list(m["prompt"]) == sorted(m["prompt"])
    for k in ("sketch", "correct", "length", "logp_sample"):  # rows move together
        src = {tag: c for tag, c in zip((1, 2, 3), cells)}
        for i in range(m.n):
            c = src[int(m["logp_policy"][i] // 1000)]
            np.testing.assert_array_equal(m[k][i], c[k][int(m["logp_policy"][i] % 1000)])
    info = m.manifest.info
    assert info["generations"] == 3 and info["rollouts_per_prompt"] == 8
    assert info["sampling_seed"] == [1, 2, 3] and info["stage"] == "step 1"
    first = Pool(m, first=3)  # the first probe of every prompt
    np.testing.assert_array_equal(first.X, np.concatenate([cells[0]["sketch"][cells[0]["prompt"] == p]
                                                           for p in (1, 4, 9)]))
    probe_cell(tmp_path / "g4.npz", 4, 1)
    again = load_cell(gs.merge([tmp_path / "m.npz", tmp_path / "g4.npz"], tmp_path / "m2.npz"))
    assert again.manifest.info["generations"] == 4 and again.manifest.info["sampling_seed"] == [1, 2, 3, 4]


def test_merge_reads_export_paths_and_runs_from_the_command_line(tmp_path):
    for k in (1, 2):
        (tmp_path / f"out{k}" / "gradsketch").mkdir(parents=True)
        probe_cell(tmp_path / f"out{k}" / "gradsketch" / "cell.npz", k, 2)
    r = subprocess.run([sys.executable, "-m", "collect.gradsketch", "merge", str(tmp_path / "out1"),
                        str(tmp_path / "out2"), "-o", str(tmp_path / "m.npz")], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = load_cell(tmp_path / "m.npz")
    assert m.n == 12 and m.manifest.info["generations"] == 2


@pytest.mark.parametrize("other", [
    dict(seeds=[5, 6]), dict(dims=(16,)), dict(groups=("embed", "lm_head"), dims=(4, 4)),
    dict(sketch="per-group"), dict(model="n"), dict(stage="step 2"), dict(streams=["is"]),
    dict(stream="score gradient, token-level importance-sampling corrected (untruncated)"),
    dict(tag=1), dict(prompts=(4, 9)), dict(extra={"sketch_raw": np.zeros((6, 8), np.float32)})])
def test_merge_refuses_different_probes(tmp_path, other):
    probe_cell(tmp_path / "a.npz", 1, 2)
    kw = {"tag": 2, **other}
    probe_cell(tmp_path / "b.npz", kw.pop("tag"), 2, **kw)
    with pytest.raises(ValueError):
        gs.merge([tmp_path / "a.npz", tmp_path / "b.npz"], tmp_path / "m.npz")


def test_merge_refuses_exact_grams(tmp_path):
    for k in (1, 2):
        probe_cell(tmp_path / f"{k}.npz", k, 2, extra={"gram__all": np.eye(6), "gram__full": np.eye(6)})
    with pytest.raises(ValueError):
        gs.merge([tmp_path / "1.npz", tmp_path / "2.npz"], tmp_path / "m.npz")
