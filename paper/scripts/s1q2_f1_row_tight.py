"""Main-text Figure 2 (cross-prompt Gram at base and step 200 + per-prompt reliability), redrawn with the
two heatmaps adjacent and larger, and larger panel text. Same data, encodings and colour scale as the
pipeline's s1q2_f1_row_print (shared diverging limit = base 99% |off-diagonal| quantile; pass-rate strip;
masked diagonal); panel (c) is drawn by the pipeline's own s1q1_f1_reliability_curves.one().

Writes figure_reconstruction/out/s1q2_f1_row_tight.{pdf,png} (opaque RGB PNG, 300 dpi).
usage: python s1q2_f1_row_tight.py [--install]   (--install copies both files into figures/0922_figures)
"""
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "kit_full", "0921-paper", "code")
sys.path.insert(0, KIT)
os.chdir(KIT)                                   # the kit's paths are relative to its code/

import paper_style as P                         # noqa: E402
import s1_data as S                             # noqa: E402
import s1q1_f1_reliability_curves as R          # noqa: E402
import s1q2_f1_row_print as RP                  # noqa: E402

NAME = "s1q2_f1_row_tight"
OUT = os.path.join(HERE, "..", "out")
PAPER_FIGS = os.path.join(HERE, "..", "..", "figures", "0922_figures")

W, H = P.TEXTWIDTH, 1.91          # inches
S_ = 1.28                        # heatmap side
GAP = 0.05                       # between the two heatmaps
STRIP, SPAD = 0.16, 0.03         # pass-rate strip height and gap (inches)
XLAB = 0.24                      # room for the shared x label under the heatmaps
CB_W, CB_PAD = 0.07, 0.05
TITLE_PT = 11


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    P.apply()
    R.WHICH = S.PRIMARY
    hm = {w: RP._heat(w) for w in ("base", "l200")}
    vmax = max(h["q99"] for h in hm.values())
    e = np.floor(np.log10(vmax)) - 1
    t = float(np.floor(vmax / 10 ** e) * 10 ** e)
    cmap = LinearSegmentedColormap.from_list("div", list(P.DIVERGE)).copy()
    cmap.set_bad(P.SURFACE)
    with plt.rc_context(P.PRINT10_RC):
        fig = plt.figure(figsize=(W, H), facecolor=P.SURFACE)
        vlab_w = 0.16                                        # room for the "V" strip label
        x0 = vlab_w
        xs_ = (x0, x0 + S_ + GAP)
        yb = XLAB
        axh, axs = [], []
        for k, (w, title) in enumerate((("base", "(a) base"), ("l200", "(b) step 200"))):
            h = hm[w]
            ax = fig.add_axes([xs_[k] / W, yb / H, S_ / W, S_ / H])
            sx = fig.add_axes([xs_[k] / W, (yb + S_ + SPAD) / H, S_ / W, STRIP / H])
            im = ax.imshow(h["M"], cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest",
                           origin="lower", aspect="auto", rasterized=True)
            n = len(h["V"])
            sx.fill_between(np.arange(n), 0, h["V"], color=P.CAT[0], alpha=0.35, lw=0)
            sx.plot(np.arange(n), h["V"], color=P.CAT[0], lw=0.8)
            sx.set_xlim(-0.5, n - 0.5); sx.set_ylim(0, 1)
            sx.set_title(title, loc="left", color=P.INK, pad=2, fontsize=TITLE_PT)
            for a in (ax, sx):
                a.set_xticks([]); a.set_yticks([]); a.set_facecolor(P.SURFACE)
                for s in a.spines.values():
                    s.set_visible(False)
            axh.append(ax); axs.append(sx)
        axs[0].set_ylabel("$V$", color=P.INK2, rotation=0, ha="right", va="center", labelpad=2)
        xc = xs_[1] + S_ + CB_PAD
        cax = fig.add_axes([xc / W, yb / H, CB_W / W, S_ / H])
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([-t, 0, t]); cb.set_ticklabels([f"−{t:.3g}", "0", f"{t:.3g}"])
        cb.set_label("cosine", color=P.INK2, labelpad=0)
        cb.ax.tick_params(colors=P.INK2, length=2, pad=1.5)
        cb.outline.set_visible(False)
        fig.text((x0 + S_ + GAP / 2) / W, 0.02 / H, "prompts, ordered by pass rate", ha="center",
                 va="bottom", color=P.INK2)
        # panel (c): place after measuring the colour bar's labels
        axr = fig.add_axes([0.8, yb / H, 0.15, S_ / H])
        P.ax_style(axr, "rollouts per prompt", "E[cos]")
        R.one(axr, S.HERO)
        axr.set_yticks([0, 0.5, 1]); axr.set_yticklabels(["0", "0.5", "1"])
        R._xticks(axr)
        axr.set_title("(c) reliability, step 20", loc="left", color=P.INK, pad=2, fontsize=TITLE_PT)
        for _ in range(2):
            fig.canvas.draw()
            cbr = RP._ext(fig, cax)[1]
            rl, rr, rb, _ = RP._ext(fig, axr)
            xr = xc + CB_W + cbr + 0.10 + rl
            wr = W - 0.02 - rr - xr
            top = yb + S_ + SPAD + STRIP                     # top of (c) = top of the strips
            yr = rb + 0.02
            axr.set_position([xr / W, yr / H, wr / W, (top - yr) / H])
        # no geometry label: every main-text figure is the raw gradient (authors, 2026-09-26)
        mt = P.min_text_pt(fig)
        assert mt >= 10, mt
        print(f"heatmaps {S_:.2f} in, gap {GAP:.2f} in; panel (c) {wr:.2f} in wide; min text {mt} pt")
        os.makedirs(OUT, exist_ok=True)
        fig.savefig(os.path.join(OUT, NAME + ".pdf"), facecolor=P.SURFACE)
        P.write_png(fig, os.path.join(OUT, NAME + ".png"))
        plt.close(fig)
    if "--install" in sys.argv:
        for ext in (".pdf", ".png"):
            shutil.copy2(os.path.join(OUT, NAME + ext), os.path.join(PAPER_FIGS, NAME + ext))
        print("installed into figures/0922_figures")


if __name__ == "__main__":
    plot()
