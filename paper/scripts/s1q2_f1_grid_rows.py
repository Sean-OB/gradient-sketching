"""Appendix cross-prompt Gram grid, models as rows: base and trained checkpoint on ONE shared colour scale
(the collapse of coherence shows as fading), plus the trained checkpoint again on its OWN scale (its own 99%
|off-diagonal| quantile), which shows whether the residual cosines have structure or are unstructured noise.

Data and encodings from the pipeline's s1q2_f1_grid.py (matrix(): per-prompt GRPO gradients at full pool depth,
flat sketch D = 4,096, prompts with both outcomes, sorted by pass rate, diagonal masked; pass-rate strip above).
Writes out/s1q2_f1_grid.{png,pdf} and out/s1q2_f1_grid_rows.csv (colour limits and summaries per panel);
--install copies the PNG over figures/0922_figures/s1q2_f1_grid.png (pipeline version backed up in out/).
"""
import csv
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "kit_full", "0921-paper", "code")
sys.path.insert(0, KIT)
os.chdir(KIT)
import paper_style as P            # noqa: E402
import s1q2_f1_grid as GR          # noqa: E402

OUT = os.path.join(HERE, "..", "out")
PAPER = os.path.join(HERE, "..", "..", "figures", "0922_figures", "s1q2_f1_grid.png")
MODELS = {"q06": "Qwen3-0.6B", "q17": "Qwen3-1.7B", "q4b": "Qwen3-4B", "l8b": "Llama-3.1-8B-Instruct"}

W = P.TEXTWIDTH
S = 1.36                    # panel side (in)
STRIP, SPAD = 0.11, 0.02    # pass-rate strip
ROWGAP = 0.16
LAB = 0.22                  # row-label column
G12, CB_W = 0.05, 0.06
TOP, BOT = 0.42, 0.22       # column titles + geometry label; x label


def q99(M):
    return float(np.quantile(np.abs(M[~np.isnan(M)]), 0.99))


def nice(v):
    e = np.floor(np.log10(v)) - 1
    return float(np.floor(v / 10 ** e) * 10 ** e)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    P.apply()
    cmap = LinearSegmentedColormap.from_list("div", list(P.DIVERGE)).copy()
    cmap.set_bad(P.SURFACE)
    data = {c: GR.matrix(c) for _, cells in GR.ROWS for c in cells}
    shared = max(q99(M) for M, _, _ in data.values())
    n = len(GR.ROWS)
    H = TOP + n * (STRIP + SPAD + S) + (n - 1) * ROWGAP + BOT
    rows_csv = []
    with plt.rc_context({**P.PRINT_RC}):
        fig = plt.figure(figsize=(W, H), facecolor=P.SURFACE)
        # x positions: [label][base][g][trained][g][shared cb + ticks][gap][trained, own][own cb + ticks]
        x1 = LAB
        x2 = x1 + S + G12
        xcb = x2 + S + 0.05
        x3 = xcb + CB_W + 0.42
        xcb3 = x3 + S + 0.05
        assert xcb3 + CB_W + 0.36 <= W + 1e-6, xcb3 + CB_W + 0.36
        im_shared = None
        for r, (key, cells) in enumerate(GR.ROWS):
            y = BOT + (n - 1 - r) * (STRIP + SPAD + S + ROWGAP)
            base, trained = cells
            stage = GR.stage_of(trained)
            for c, (cell, x, lim) in enumerate(((base, x1, shared), (trained, x2, shared),
                                                (trained, x3, q99(data[trained][0])))):
                M, V, d = data[cell]
                ax = fig.add_axes([x / W, y / H, S / W, S / H])
                sx = fig.add_axes([x / W, (y + S + SPAD) / H, S / W, STRIP / H])
                im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest",
                               origin="lower", aspect="auto", rasterized=True)
                m = len(V)
                sx.fill_between(np.arange(m), 0, V, color=P.CAT[0], alpha=0.35, lw=0)
                sx.plot(np.arange(m), V, color=P.CAT[0], lw=0.6)
                sx.set_xlim(-0.5, m - 0.5); sx.set_ylim(0, 1)
                for a in (ax, sx):
                    a.set_xticks([]); a.set_yticks([]); a.set_facecolor(P.SURFACE)
                    for s_ in a.spines.values():
                        s_.set_visible(False)
                if c == 1:
                    im_shared = im
                    if key == "l8b":
                        sx.set_title("step 90", color=P.INK, pad=2, fontsize=8)
                if c == 2:
                    cax = fig.add_axes([xcb3 / W, y / H, CB_W / W, S / H])
                    cb = fig.colorbar(im, cax=cax)
                    t = nice(lim)
                    cb.set_ticks([-t, 0, t]); cb.set_ticklabels([f"−{t:.2g}", "0", f"{t:.2g}"])
                    cb.ax.tick_params(colors=P.INK2, length=2, pad=1.5)
                    cb.outline.set_visible(False)
                    if key == "l8b":
                        sx.set_title("step 90", color=P.INK, pad=2, fontsize=8)
                off = M[~np.isnan(M)]
                rows_csv.append([MODELS[key], GR.stage_of(cell), ["shared", "shared", "own"][c],
                                 f"{lim:.5f}", len(V), f"{off.mean():+.5f}", f"{off.std():.5f}",
                                 f"{(off > 0).mean():.4f}", f"{1 / np.sqrt(GR.WIDTH):.5f}"])
            fig.text(0.02 / W, (y + S / 2) / H, MODELS[key], rotation=90, ha="left", va="center",
                     color=P.INK, fontsize=8)
        # one shared colour bar for the first two columns, spanning all rows
        ytop = BOT + (n - 1) * (STRIP + SPAD + S + ROWGAP) + S
        cax = fig.add_axes([xcb / W, BOT / H, CB_W / W, (ytop - BOT) / H])
        cb = fig.colorbar(im_shared, cax=cax)
        t = nice(shared)
        cb.set_ticks([-t, -t / 2, 0, t / 2, t])
        cb.set_ticklabels([f"−{t:.2g}", f"−{t / 2:.2g}", "0", f"{t / 2:.2g}", f"{t:.2g}"])
        cb.set_label("cosine", color=P.INK2, labelpad=1)
        cb.ax.tick_params(colors=P.INK2, length=2, pad=1.5)
        cb.outline.set_visible(False)
        yt = H - TOP + 0.05
        for x, lab in ((x1, "base"), (x2, "trained"), (x3, "trained, own scale")):
            fig.text((x + S / 2) / W, yt / H, lab, ha="center", va="bottom", color=P.INK, fontsize=9)
        fig.text(0.004, 0.998, "raw gradient", ha="left", va="top", color=P.INK, fontsize=8)
        fig.text((x1 + x3 + S) / 2 / W, 0.02 / H, "prompts, ordered by pass rate", ha="center",
                 va="bottom", color=P.INK2)
        mt = P.min_text_pt(fig)
        assert mt >= 7.5, mt
        os.makedirs(OUT, exist_ok=True)
        fig.savefig(os.path.join(OUT, "s1q2_f1_grid.pdf"), facecolor=P.SURFACE)
        P.write_png(fig, os.path.join(OUT, "s1q2_f1_grid.png"))
        plt.close(fig)
    with open(os.path.join(OUT, "s1q2_f1_grid_rows.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "stage", "scale", "colour_limit", "n_prompts", "mean_offdiag", "sd_offdiag",
                    "frac_positive", "sketch_noise_floor"])
        w.writerows(rows_csv)
    print(f"{W} x {H:.2f} in, panels {S} in, shared limit {shared:.4f}; min text {mt} pt")
    for r in rows_csv:
        print("  ", r)
    if "--install" in sys.argv:
        bak = os.path.join(OUT, "s1q2_f1_grid.pipeline_backup.png")
        if not os.path.exists(bak):
            shutil.copy2(PAPER, bak)
        shutil.copy2(os.path.join(OUT, "s1q2_f1_grid.png"), PAPER)
        print("installed over", os.path.normpath(PAPER))


if __name__ == "__main__":
    plot()
