"""Fig.2 (Nature Communications grade) — task-conditioned substitution frontier.

Compact multi-panel composite (180 mm double-column width), Arial/Helvetica,
semantic palette, frameless spines, vector PDF + 600 dpi PNG.

Panels:
  a–c  Label-efficiency curves (C1: RiNALMo-650M LoRA vs mega Full-FT reference)
       for modification / secondary-structure / mrl (random split). Blue = LoRA
       per-seed curves; red band = Full-FT full-data reference (3 seeds); green
       marker = substitution event (near-match 0.02); grey arrow = right-censored.
  d    Frontier summary heatmap: comparison (C1–C4) x task x split, colour =
       confirmatory median actual_n_ratio (log); * = Holm<0.05; x = right-censored;
       grey = low-signal (descriptive only). Denominator = true reference full-data N.

Data: label_curves_snapshot_20261212.csv, frontier.csv, frontier_stats.csv,
      reference_targets_tuned_20261125.csv (amendment_20261215 denominator).
Reproducible: python fig2_frontier_nature.py
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "fig2_frontier_nature"

# --- house palette (semantic, fixed across figures) -------------------------
BLUE = "#0F4D92"; BLUE2 = "#3775BA"; BLUE3 = "#7FA8D4"
RED = "#B64342"; RED_L = "#E9A6A1"
GREEN = "#8BCF8B"; GREEN_D = "#3E8E41"
GREY = "#CFCECE"; GREY_D = "#767676"; INK = "#222222"
LORA_SHADES = [BLUE, BLUE2, BLUE3]

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 9,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})

TASKS = ["modification", "secondary-structure", "mrl", "crispr-off-target"]
TASK_SHORT = {"modification": "Modification", "secondary-structure": "SSP",
              "mrl": "mRL", "crispr-off-target": "CRISPRoff"}
SPLITS = ["random", "family"]
COMPS = ["C1", "C2", "C3", "C4"]
COMP_LABEL = {"C1": "C1  650M LoRA / mega Full", "C2": "C2  mega LoRA / micro Full",
              "C3": "C3  300M LoRA / 100M Full", "C4": "C4  100M LoRA / 30M Full"}


def load():
    lc = list(csv.DictReader(open(HERE / "label_curves_snapshot_20261212.csv")))
    fr = {(r["comparison"], r["task"], r["split"]): r
          for r in csv.DictReader(open(HERE / "frontier.csv"))}
    st = {(r["comparison"], r["task"], r["split"]): r
          for r in csv.DictReader(open(HERE / "frontier_stats.csv"))}
    tref = {}
    for r in csv.DictReader(open(DATA / "reference_targets_tuned_20261125.csv")):
        if r["strategy"] == "full":
            for s in (17, 29, 43):
                v = r.get(f"seed{s}")
                if v:
                    tref[(r["model"], r["task"], r["split"], s)] = float(v)
    return lc, fr, st, tref


def curves(lc, model, task, split):
    d = {s: {} for s in (17, 29, 43)}
    for r in lc:
        if (r["model"] == model and r["strategy"] == "lora" and r["task"] == task
                and r["split"] == split and r["stage"] == "S1"):
            d[int(r["seed"])][int(float(r["requested_n"]))] = float(r["test_value"])
    return d


def curve_panel(ax, lc, tref, task, ylabel, ylim, title, ref_model="RiNALMo-mega"):
    d = curves(lc, "RiNALMo-650M", task, "random")
    ns = [1000, 2000, 3000]
    refs = [tref.get((ref_model, task, "random", s)) for s in (17, 29, 43)]
    refs = [x for x in refs if x is not None]
    # Full-FT reference band (3 seeds) + mean dashed line
    if refs:
        ax.axhspan(min(refs), max(refs), color=RED_L, alpha=0.30, zorder=1)
        ax.axhline(np.mean(refs), color=RED, ls=(0, (4, 2)), lw=1.3, zorder=2)
    reached_any = False
    for i, s in enumerate((17, 29, 43)):
        c = d[s]
        ys = [c.get(n) for n in ns]
        xs = [n for n, y in zip(ns, ys) if y is not None]
        yy = [y for y in ys if y is not None]
        ax.plot(xs, yy, "-o", color=LORA_SHADES[i], lw=1.6, ms=4.5,
                mfc="white", mew=1.3, zorder=3, label=f"seed {s}" if i == 0 else None)
        # substitution event: first reach ref_mean - 0.02
        if refs:
            thr = np.mean(refs) - 0.02
            for n, y in zip(xs, yy):
                if y >= thr:
                    ax.scatter([n], [y], s=70, facecolor=GREEN, edgecolor=GREEN_D,
                               lw=1.2, zorder=5)
                    reached_any = True
                    break
    ax.set_xscale("linear")
    ax.set_xticks(ns)
    ax.set_xticklabels(["1k", "2k", "3k"])
    ax.set_xlim(700, 3300)
    ax.set_ylim(*ylim)
    ax.set_xlabel("labels $n_{train}$", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", pad=6)
    ax.tick_params(labelsize=8.5)
    if not reached_any:
        ax.annotate("right-censored", xy=(3000, ylim[0] + 0.06 * (ylim[1] - ylim[0])),
                    xytext=(2350, ylim[0] + 0.02 * (ylim[1] - ylim[0])),
                    fontsize=8, color=GREY_D,
                    arrowprops=dict(arrowstyle="-|>", color=GREY_D, lw=1.0))
    return reached_any


def main():
    lc, fr, st, tref = load()
    fig = plt.figure(figsize=(7.2, 7.0))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.15],
                  hspace=0.42, wspace=0.34,
                  left=0.075, right=0.985, top=0.955, bottom=0.075)

    # Row 1: label-efficiency curves (a, b, c)
    a = fig.add_subplot(gs[0, 0])
    curve_panel(a, lc, tref, "modification", "m6A AUC", (0.55, 1.0),
                "Modification · random")
    b = fig.add_subplot(gs[0, 1])
    curve_panel(b, lc, tref, "secondary-structure", "pair-F1", (0.15, 0.33),
                "SSP · random")
    c = fig.add_subplot(gs[0, 2])
    curve_panel(c, lc, tref, "mrl", "Pearson r", (0.55, 0.86),
                "mRL · random")
    for ax, lab in zip((a, b, c), ("a", "b", "c")):
        ax.text(-0.16, 1.12, lab, transform=ax.transAxes, fontsize=12,
                fontweight="bold", va="top")
    # shared legend for curves
    handles = [plt.Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=4.5,
                          mfc="white", mew=1.3, label="650M LoRA (per seed)"),
               plt.Line2D([], [], color=RED, ls=(0, (4, 2)), lw=1.3,
                          label="mega Full-FT reference"),
               plt.scatter([], [], s=70, facecolor=GREEN, edgecolor=GREEN_D,
                           lw=1.2, label="substitution event")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.995), frameon=False, handletextpad=0.5,
               columnspacing=1.4)

    # Row 2: frontier heatmap (d)
    d = fig.add_subplot(gs[1, :])
    cols = [(t, s) for t in TASKS for s in SPLITS]
    mat = np.full((len(COMPS), len(cols)), np.nan)
    sig = np.zeros((len(COMPS), len(cols)), bool)
    cens = np.zeros((len(COMPS), len(cols)), bool)
    low = np.zeros((len(COMPS), len(cols)), bool)
    for i, cid in enumerate(COMPS):
        for j, (t, s) in enumerate(cols):
            r = fr.get((cid, t, s)); ss = st.get((cid, t, s), {})
            if not r:
                continue
            nreach = int(r["n_reached"]); nseed = int(r["n_seeds"])
            nlow = int(r["n_low_signal"])
            val = r["confirmatory_median_ratio"] or r["median_actual_n_ratio"]
            if nreach == 0:
                cens[i, j] = True
            if nlow == nseed:
                low[i, j] = True
            if val:
                mat[i, j] = float(val)
            if ss.get("significant_saving_holm05") == "1":
                sig[i, j] = True
    # colour: log ratio; low-signal greyed; censored hatched
    cmap = matplotlib.colormaps["Blues_r"].copy()
    cmap.set_bad("#F4F4F4")
    norm = LogNorm(vmin=0.002, vmax=1.0)
    masked = np.ma.masked_invalid(mat)
    im = d.imshow(masked, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(COMPS)):
        for j in range(len(cols)):
            if low[i, j]:
                d.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                            facecolor="#E7E7E7", edgecolor="white", lw=1.0, zorder=2))
                d.text(j, i, "low\nsignal", ha="center", va="center",
                       fontsize=6.5, color=GREY_D, zorder=3)
            elif cens[i, j]:
                d.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                            facecolor="white", edgecolor=GREY, lw=0.8,
                            hatch="///", zorder=2))
                d.text(j, i, "×", ha="center", va="center", fontsize=10,
                       color=GREY_D, zorder=3)
            elif not np.isnan(mat[i, j]):
                star = "*" if sig[i, j] else ""
                d.text(j, i, f"{mat[i, j]:.3f}{star}", ha="center", va="center",
                       fontsize=7.2, color="white" if mat[i, j] < 0.08 else INK,
                       fontweight="bold" if sig[i, j] else "normal", zorder=3)
    d.set_xticks(np.arange(len(cols)))
    d.set_xticklabels([f"{TASK_SHORT[t]}\n{s}" for t, s in cols], fontsize=7.6)
    d.set_yticks(np.arange(len(COMPS)))
    d.set_yticklabels([COMP_LABEL[c] for c in COMPS], fontsize=8)
    d.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    d.set_yticks(np.arange(-0.5, len(COMPS), 1), minor=True)
    d.grid(which="minor", color="white", lw=1.2)
    d.tick_params(which="minor", length=0)
    d.tick_params(which="major", length=0)
    for sp in d.spines.values():
        sp.set_visible(False)
    d.set_title("Substitution frontier  ·  median actual_n ratio (candidate / reference full-data)",
                fontsize=10, fontweight="bold", loc="left", pad=8)
    d.text(-0.055, 1.06, "d", transform=d.transAxes, fontsize=12, fontweight="bold", va="top")
    cb = fig.colorbar(im, ax=d, fraction=0.025, pad=0.015, shrink=0.85)
    cb.set_label("median ratio  (<1 = label saving)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_linewidth(0.6)
    # annotation legend
    d.text(0.0, -0.16, "* Holm < 0.05 (6 units)   × right-censored   grey = low-signal (descriptive)",
           transform=d.transAxes, fontsize=7.8, color=GREY_D)

    saved = []
    for ext in ("pdf", "png", "svg"):
        p = OUT.with_suffix("." + ext)
        fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.04)
        saved.append(str(p))
    plt.close(fig)
    print("saved:", saved)


if __name__ == "__main__":
    main()