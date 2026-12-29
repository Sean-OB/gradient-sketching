"""Shared by the S1 figure scripts: the paper's checkpoints, where their cells are, and a cache.

Cells live in <data>/cells/ as <model>_<stage>_depth.npz (16 prompts x 2048 rollouts in the paper)
and <model>_<stage>_breadth.npz (256 prompts). Checkpoints without a file are skipped, so the same
scripts run on the full data and on the mini subset.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from gradgeom import load_cell
from gradgeom.plot import GREY

MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Llama-3.1-8B-Instruct"]
STAGES = {"depth": {m: ["base", "step 20", "step 200"] for m in MODELS}, "breadth": {}}
STAGES["depth"]["Llama-3.1-8B-Instruct"] = ["base", "step 20", "step 90"]
STAGES["breadth"] = {m: [s[0], s[-1]] for m, s in STAGES["depth"].items()}
HERO = {"depth": ("Qwen3-4B", "step 20"), "breadth": ("Qwen3-4B", "step 200")}


def cell_name(model, stage, kind):
    return f"{model.lower()}_{stage.replace(' ', '')}_{kind}"


def title(path):
    """'Qwen3-4B, step 20' for a cell file."""
    for kind, stages in STAGES.items():
        for m, ss in stages.items():
            for s in ss:
                if Path(path).stem == cell_name(m, s, kind):
                    return f"{m}, {s}"
    return Path(path).stem


def arguments(**numbers):
    """--data (dataset root holding cells/), --out, and integer options with their defaults."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/mini"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    for k, v in numbers.items():
        ap.add_argument(f"--{k}", type=int, default=v)
    return ap.parse_args()


def hero(data, kind):
    p = data / "cells" / f"{cell_name(*HERO[kind], kind)}.npz"
    return p if p.exists() else None


def grid(data, kind):
    """[(model, [(stage, path or None), ...]), ...] for the models with at least one cell."""
    rows = []
    for m in MODELS:
        paths = [(s, data / "cells" / f"{cell_name(m, s, kind)}.npz") for s in STAGES[kind][m]]
        paths = [(s, p if p.exists() else None) for s, p in paths]
        if any(p for _, p in paths):
            rows.append((m, paths))
    return rows


def label_grid(axes, rows, kind, title_all=False):
    """Stage titles on the top row (and wherever a stage differs from its column's), model names
    on the right."""
    top = STAGES[kind][rows[0][0]]
    for r, (model, cells) in enumerate(rows):
        for j, (stage, path) in enumerate(cells):
            if title_all or r == 0 or stage != top[j]:
                axes[r, j].set_title(stage)
            if path is None:
                axes[r, j].text(0.5, 0.5, "not in this dataset", transform=axes[r, j].transAxes,
                                ha="center", va="center", color=GREY, fontsize=7)
        axes[r, len(cells) - 1].annotate(model, xy=(1, 0.5), xycoords="axes fraction", xytext=(6, 0),
                                         textcoords="offset points", rotation=270, ha="left",
                                         va="center")


def cached(out, key, compute, path):
    """compute(load_cell(path)) -> dict of arrays, kept under <out>/cache/ for this exact file."""
    st = Path(path).resolve().stat()
    tag = hashlib.md5(f"{Path(path).resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:8]
    f = Path(out) / "cache" / f"{key}_{Path(path).stem}_{tag}.npz"
    if f.exists():
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    r = compute(load_cell(path))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **r)
    return r
