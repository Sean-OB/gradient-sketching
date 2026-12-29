"""S1-Q3 tables: agreement between target objectives (hero cell), how estimable each is (hero
cell), and key target pairs on every breadth cell.

    python -m figures.s1q3_tables --data data/mini --out results
"""
import argparse
from pathlib import Path

from analysis import targets as T
from figures.s1q3_f1_target_gram import CELLS, HERO, results
from gradgeom.plot import table

AGREE = T.PROMPT_WEIGHTING + ["pos_grpo", "neg_grpo"]
PAIRS = [("pos_grpo", "passk:2"), ("neg_grpo", "allk:2"), ("pos_grpo", "neg_grpo"),
         ("grpo", "grpo_std"), ("grpo", "passk:2"), ("grpo", "passk:4"), ("grpo", "passk:8"),
         ("grpo", "maxrl:16"), ("grpo", "maxrl:inf"), ("grpo", "allk:2"),
         ("passk:8", "maxrl:inf"), ("passk:8", "allk:2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = {c: results(a.data, c, out) for c in CELLS}
    r = res[HERO]
    G = T.select(r, AGREE)
    table(out / "tab_target_agreement",
          [[T.label(n)] + ["" if j <= i else G[i, j] for j in range(len(AGREE))]
           for i, n in enumerate(AGREE)], ["target"] + [T.label(n) for n in AGREE])
    names = [n for n in T.NAMES if n not in T.DUPLICATES]
    g = r["norms"][r["names"].index("grpo")]
    table(out / "tab_target_estimability",
          [[T.label(n), r["reliability"][r["names"].index(n)],
            r["norms"][r["names"].index(n)] / g] for n in names],
          ["target", "split_half_cosine", "norm_relative_to_grpo"])
    cells = [c for c in CELLS if res.get(c) is not None]
    rows = []
    for x, y in PAIRS:
        row = [f"{T.label(x)} vs {T.label(y)}"]
        for c in cells:
            nm = res[c]["names"]
            row.append(res[c]["G"][nm.index(x), nm.index(y)])
        rows.append(row)
    table(out / "tab_targets_models", rows, ["target pair"] + cells)


if __name__ == "__main__":
    main()
