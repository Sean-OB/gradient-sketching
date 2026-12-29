"""S1-Q3-F4: the GRPO family -- GRPO, its success and failure terms (each keeping the GRPO
baseline), pass@2 and all@2. GRPO = positives + negatives = pass@2 + all@2 exactly, and each split
shares a population gradient with one reweighted objective, so the identity is the diagonal of the
positives/negatives x pass@2/all@2 block. Also writes the exact identities and the within-pair gaps.

    python -m figures.s1q3_f4_target_family --data data/mini --out results
"""
import argparse
from pathlib import Path

from analysis import targets as T
from figures.s1q3_f1_target_gram import CELLS, HERO, grid_figure, hero_figure, results
from gradgeom.plot import WIDTH, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = {c: results(a.data, c, out) for c in CELLS}
    r = res[HERO]
    hero_figure(r, T.FAMILY, out / "s1q3_f4_target_family", (WIDTH / 2, WIDTH / 2 * 0.92))
    grid_figure(res, T.FAMILY, out / "s1q3_f4_grid", 8.4)
    table(out / "s1q3_f4_identities", [[k, v] for k, v in T.identities(r).items()],
          ["relation", "value"])
    table(out / "s1q3_f4_gaps", [list(g) for g in T.gaps(r)],
          ["target_a", "target_b", "cosine", "gap_over_norm_b", "cosine_if_gap_orthogonal"])


if __name__ == "__main__":
    main()
