"""QA-F1: how much gradient norm each correction rule removes, at the largest budget. Left: the
rule's norm relative to no correction (reweighting and clipping together). Right: the fraction the
clip alone removes, relative to the same rule unclipped -- the only way to separate the two.

    python -m figures.qa_f1_clipped_mass --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import stale as S
from figures.qa_f2_stale_reliability import replay
from gradgeom.plot import BLUE, GREY, save, style


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = replay(a.data, out)
    rows = S.clipped_mass(res)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for axis, kind, ref, title in ((ax, "relative to no correction", 1.0,
                                    "reweighting and clipping"),
                                   (bx, "removed by the clip", 0.0, "clipping alone")):
        sel = [r for r in rows if r[0] == kind]
        y = np.arange(len(sel))[::-1]
        style(axis, "norm relative to no correction" if ref else "fraction of norm removed")
        axis.barh(y, [r[2] for r in sel], 0.6, color=BLUE, zorder=3)
        axis.axvline(ref, color=GREY, lw=0.8, ls=":")
        axis.set_yticks(y, [S.LABEL[r[1]] for r in sel], fontsize=6)
        axis.tick_params(axis="y", length=0)
        axis.grid(False, axis="y")
        axis.set_title(title, loc="left")
    fig.tight_layout()
    save(fig, out / "qa_f1_clipped_mass", [[k, S.LABEL[r], v, e] for k, r, v, e in rows],
         ["comparison", "rule", "value", "SE"])


if __name__ == "__main__":
    main()
