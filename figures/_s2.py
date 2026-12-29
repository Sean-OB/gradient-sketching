"""Runs, labels and line styles shared by the S2 (trajectory) figures."""
from __future__ import annotations

import argparse
from pathlib import Path

from gradgeom import load_trace
from gradgeom.plot import AQUA, BLUE, ORANGE, RAMP

GRID = ["qwen3-4b_grpo_online", "qwen3-4b_positives_online", "qwen3-4b_grpo_offline",
        "qwen3-4b_positives_offline"]
RUNS = GRID + ["qwen3-1.7b_grpo_online", "qwen3-0.6b_grpo_online"]
# colour = objective, line style = online (solid) or offline (dashed); lightness = model size
STYLE = {"qwen3-4b_grpo_online": (BLUE, "-"), "qwen3-4b_positives_online": (ORANGE, "-"),
         "qwen3-4b_grpo_offline": (BLUE, "--"), "qwen3-4b_positives_offline": (ORANGE, "--"),
         "qwen3-1.7b_grpo_online": (RAMP[4], "-"), "qwen3-0.6b_grpo_online": (RAMP[0], "-")}


def parse(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", default="data/mini", help="dataset root, traces under traces/")
    p.add_argument("--out", default="results", help="output directory")
    a = p.parse_args()
    return Path(a.data), Path(a.out)


def load(data: Path, names=RUNS) -> dict:
    """Traces of the named runs present under data/traces, in the given order."""
    missing = [n for n in names if not (data / "traces" / f"{n}.npz").exists()]
    if missing:
        print(f"not in {data / 'traces'}, left out: {', '.join(missing)}")
    return {n: load_trace(data / "traces" / f"{n}.npz") for n in names if n not in missing}


def label(trace) -> str:
    return f"{trace.manifest.info['model']}, {trace.manifest.info['run']}"
