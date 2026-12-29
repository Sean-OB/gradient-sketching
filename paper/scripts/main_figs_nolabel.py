"""Main-text figures without the "raw gradient" geometry label (authors, 2026-09-26: every main-text figure is the
raw gradient, so the label is dropped there; appendix figures keep it). Runs the pipeline's own plotting code with
P.geometry_label disabled and the output redirected to out/, then (--install) copies over the canonical files:
  s1q4_f1_alloc_slices_print  (Fig. 3, left)   from s1q4_f1_alloc_slices.plot_print()
  s1q3_objectives_print       (Fig. 4 before marking; figures/extended/fig4_marked.py draws the published one)
                                               from s1q3_objectives_print.plot()
Fig. 2 (s1q2_f1_row_tight) is redrawn by its own script with --nolabel.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "kit_full", "0921-paper", "code")
OUT = os.path.join(HERE, "..", "out")
PAPER = os.path.join(HERE, "..", "..", "figures", "0922_figures")
sys.path.insert(0, KIT)
os.chdir(KIT)
import paths                                   # noqa: E402
import paper_style as P                        # noqa: E402

os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
paths.FIGURES, paths.DATA = OUT, os.path.join(OUT, "data")
P.geometry_label = lambda fig, geom, size=8: None

import s1q4_f1_alloc_slices as AS              # noqa: E402
import s1q3_objectives_print as OP             # noqa: E402
AS.P.geometry_label = P.geometry_label
OP.P.geometry_label = P.geometry_label
AS.plot_print()
OP.plot()
if "--install" in sys.argv:
    for name in ("s1q4_f1_alloc_slices_print", "s1q3_objectives_print"):
        for ext in (".png", ".pdf"):
            src, dst = os.path.join(OUT, name + ext), os.path.join(PAPER, name + ext)
            bak = os.path.join(OUT, name + ".pipeline_backup" + ext)
            if os.path.exists(dst) and not os.path.exists(bak):
                shutil.copy2(dst, bak)
            shutil.copy2(src, dst)
    print("installed into figures/0922_figures")
