"""Fig.1 (Nature Communications grade) — study design & estimand schematic.

Refined two-panel schematic (180 mm width), Arial/Helvetica, light fills with
thin semantic borders, dark text, clean flow arrows, panel labels a/b.
No experimental data; protocol elements from preregistration_20261207.json.

  a  Protocol-symmetric factor design (model ladder x strategy x tuned LR x
     task x split x label budget x seeds).
  b  Resource axes -> substitution-event decision (near-match reach vs
     right-censoring; uncertainty explicit).

Reproducible: python fig1_nature.py
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "fig1_nature"

BLUE = "#0F4D92"; BLUE2 = "#3775BA"; BLUE_L = "#E8EFF7"
RED = "#B64342"; RED_L = "#FBEDEC"
GREEN = "#3E8E41"; GREEN_L = "#EAF4EA"
TEAL = "#42949E"; TEAL_L = "#E7F1F2"
VIOLET = "#9A4D8E"; VIOLET_L = "#F2EAF1"
GREY = "#767676"; GREY_L = "#F2F2F2"; INK = "#222222"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 9, "axes.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.dpi": 150, "savefig.dpi": 600,
})


def card(ax, x, y, w, h, title, body, edge, fill, tfs=9.5, bfs=8.2):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.012,rounding_size=0.06",
                 fc=fill, ec=edge, lw=1.2))
    ax.text(x + 0.18, y + h - 0.20, title, ha="left", va="top",
            color=edge, fontsize=tfs, fontweight="bold")
    if body:
        ax.text(x + 0.18, y + h - 0.52, body, ha="left", va="top",
                color=INK, fontsize=bfs, linespacing=1.35)


def arrow(ax, p0, p1, color=GREY, lw=1.3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=lw, shrinkA=2, shrinkB=2))


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.7))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    a, b = axes
    a.text(-0.04, 1.04, "a", transform=a.transAxes, fontsize=12, fontweight="bold", va="top")
    b.text(-0.04, 1.04, "b", transform=b.transAxes, fontsize=12, fontweight="bold", va="top")
    a.text(0.0, 9.95, "Protocol-symmetric factor design", fontsize=10.5, fontweight="bold", color=INK)
    b.text(0.0, 9.95, "Resource axes → substitution event", fontsize=10.5, fontweight="bold", color=INK)

    # Panel a — factor design stack
    card(a, 0.2, 8.0, 9.6, 1.5, "Model ladder",
         "RiNALMo micro / mega / 650M   ·   RNA-Sc 30 / 100 / 300M", BLUE2, BLUE_L)
    card(a, 0.2, 6.2, 4.6, 1.5, "Full-FT", "baseline strategy", RED, RED_L)
    card(a, 5.2, 6.2, 4.6, 1.5, "LoRA", "rank 8 · α 4", BLUE, BLUE_L)
    card(a, 0.2, 4.4, 9.6, 1.5, "Symmetric validation-only tuned LR",
         "no test tuning · fixed-default vs tuned = two estimands", TEAL, TEAL_L)
    card(a, 0.2, 2.6, 4.6, 1.5, "4 tasks", "mod · SSP · mRL · CRISPR", VIOLET, VIOLET_L, bfs=7.8)
    card(a, 5.2, 2.6, 4.6, 1.5, "2 splits", "random / family", VIOLET, VIOLET_L, bfs=7.8)
    card(a, 0.2, 0.8, 9.6, 1.5, "Label budgets × seeds",
         "n = 1000 / 2000 / 3000   ·   seeds 17 / 29 / 43 (+101 / 127)", GREY, GREY_L)
    for y0, y1 in [(8.0, 7.7), (6.2, 5.9), (4.4, 4.1), (2.6, 2.3)]:
        arrow(a, (5.0, y0), (5.0, y1))

    # Panel b — resource axes -> event decision
    card(b, 0.2, 7.9, 9.6, 1.7, "Record per cell",
         "actual_n · GPU-hours · peak memory · checkpoint · latency", BLUE2, BLUE_L)
    arrow(b, (5.0, 7.9), (5.0, 7.4))
    card(b, 0.2, 5.7, 9.6, 1.7, "Reach Full-FT reference within budget?",
         "near-match margin 0.02 · per-seed reference", TEAL, TEAL_L)
    arrow(b, (3.0, 5.7), (2.6, 5.2), color=GREEN)
    arrow(b, (7.0, 5.7), (7.4, 5.2), color=GREY)
    card(b, 0.2, 3.3, 4.6, 1.9, "YES → substitution",
         "label saving\nratio < 1", GREEN, GREEN_L)
    card(b, 5.2, 3.3, 4.6, 1.9, "NO → right-censored",
         "retain, never\nimpute 0 / ∞", GREY, GREY_L)
    arrow(b, (5.0, 3.3), (5.0, 2.85))
    card(b, 0.2, 0.9, 9.6, 1.95, "Inference",
         "paired-seed bootstrap CI · Holm (32 units)\nTOST only if declared · CI covering 0 ≠ equivalence", RED, RED_L)
    b.text(5.0, 0.55, "uncertainty explicit: NA / censored / low-signal",
           ha="center", fontsize=8, color=GREY, style="italic")

    fig.tight_layout(pad=1.2)
    saved = []
    for ext in ("pdf", "png", "svg"):
        p = OUT.with_suffix("." + ext)
        fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.04)
        saved.append(str(p))
    plt.close(fig)
    print("saved:", saved)


if __name__ == "__main__":
    main()