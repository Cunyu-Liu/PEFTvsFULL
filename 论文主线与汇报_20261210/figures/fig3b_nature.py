"""Fig.3B (Nature Communications grade) — fixed-recipe vs symmetric-tuned crossing.

Compact two-panel (180 mm width), Arial/Helvetica, semantic palette, vector.
  a  Dumbbell of per-task-split crossing label-ratio: fixed-recipe (E1, red) vs
     symmetric-tuned (F, blue); ratio=1 reference; <1 = label saving.
  b  Fraction of crossings with ratio<1: 76.09% (fixed) -> 53.19% (tuned),
     a ~23 pp shrinkage of apparent LoRA label-saving under protocol symmetry.

Data: 最终投稿交付_20261124/analysis_deep_20261129/f_crossing/f_crossing_comparison.json
      (canonical, SHA e13aaeb4..., fail-closed verification).
Reproducible: python fig3b_nature.py
"""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
OLD = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_微调策略评测")
SRC = OLD / "最终投稿交付_20261124/analysis_deep_20261129/f_crossing/f_crossing_comparison.json"
EXPECTED_SHA = "e13aaeb4858d8a5263a62087dd99a7e979a84ba82fc71183750b4d1cd6a5dc26"
OUT = HERE / "fig3b_nature"

BLUE = "#0F4D92"; RED = "#B64342"; GREY = "#CFCECE"; GREY_D = "#767676"; INK = "#222222"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 9, "axes.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.dpi": 150, "savefig.dpi": 600,
})


def main():
    sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA:
        sys.exit(f"SOURCE SHA MISMATCH: {sha} != {EXPECTED_SHA}")
    d = json.loads(SRC.read_text())
    fc, ec = d["f_real_crossings"], d["e1_real_crossings"]
    assert fc["n_real"] == 47 and abs(fc["median"] - 0.9107330392774627) < 1e-9
    assert abs(fc["frac_lt1"] - 0.5319148936170213) < 1e-9
    assert ec["n_real"] == 46 and abs(ec["frac_lt1"] - 0.7608695652173914) < 1e-9
    rows = [r for r in d["per_task_comparison"]
            if r.get("f_covered") and r.get("f_crossing_median") is not None
            and r.get("e1_crossing_median") is not None]
    rows.sort(key=lambda r: r["f_crossing_median"])
    labels = [r["task_split"].replace("|", " / ") for r in rows]
    e1 = np.array([r["e1_crossing_median"] for r in rows])
    f = np.array([r["f_crossing_median"] for r in rows])
    y = np.arange(len(rows))

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[2.35, 1.0], wspace=0.32,
                  left=0.235, right=0.985, top=0.90, bottom=0.13)

    # Panel a — dumbbell
    a = fig.add_subplot(gs[0, 0])
    for i in range(len(rows)):
        a.plot([e1[i], f[i]], [y[i], y[i]], color=GREY, lw=1.4, zorder=1)
    a.scatter(e1, y, s=42, color=RED, label="fixed-recipe (E1)", zorder=3,
              edgecolor="white", linewidth=0.6)
    a.scatter(f, y, s=42, color=BLUE, label="symmetric tuned (F)", zorder=3,
              edgecolor="white", linewidth=0.6)
    a.axvline(1.0, color=GREY_D, ls=(0, (4, 2)), lw=1.0, zorder=0)
    a.text(1.02, -0.7, "ratio = 1", color=GREY_D, fontsize=7.5, va="bottom")
    a.set_yticks(y); a.set_yticklabels(labels, fontsize=7.8)
    a.set_xlabel("crossing label-ratio (candidate / reference $n$)", fontsize=9)
    a.set_xlim(0.3, 1.6)
    a.set_ylim(len(rows) - 0.5, -1.0)
    a.tick_params(labelsize=8)
    a.legend(loc="lower right", fontsize=8, handletextpad=0.4, borderaxespad=0.3)
    a.set_title("Per-task-split crossing ratio", fontsize=10, fontweight="bold", loc="left", pad=6)
    a.text(-0.30, 1.06, "a", transform=a.transAxes, fontsize=12, fontweight="bold", va="top")

    # Panel b — fraction summary
    b = fig.add_subplot(gs[0, 1])
    e1f = ec["frac_lt1"] * 100; ff = fc["frac_lt1"] * 100
    bars = b.bar([0, 1], [e1f, ff], width=0.62, color=[RED, BLUE],
                 edgecolor="white", linewidth=0.8, zorder=3)
    for x, v in zip([0, 1], [e1f, ff]):
        b.text(x, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    b.set_xticks([0, 1]); b.set_xticklabels(["fixed", "tuned"], fontsize=9)
    b.set_ylim(0, 100)
    b.set_ylabel("crossings with ratio < 1 (%)", fontsize=9)
    b.tick_params(labelsize=8)
    b.annotate("", xy=(1, 90), xytext=(0, 90),
               arrowprops=dict(arrowstyle="-|>", color=GREY_D, lw=1.3))
    b.text(0.5, 92.5, f"−{e1f - ff:.1f} pp", ha="center",
           fontsize=9, color=GREY_D, fontweight="bold")
    b.set_title("Apparent saving shrinks", fontsize=10, fontweight="bold", loc="left", pad=6)
    b.text(-0.18, 1.06, "b", transform=b.transAxes, fontsize=12, fontweight="bold", va="top")

    saved = []
    for ext in ("pdf", "png", "svg"):
        p = OUT.with_suffix("." + ext)
        fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.04)
        saved.append(str(p))
    plt.close(fig)
    print("source SHA verified:", sha[:12])
    print("saved:", saved)
    print(f"E1 frac<1={e1f:.2f}%  F frac<1={ff:.2f}%  n_task_splits={len(rows)}")


if __name__ == "__main__":
    main()