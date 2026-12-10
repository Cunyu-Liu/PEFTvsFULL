"""Fig.3B — fixed-recipe (E1) vs symmetric-tuned (F) crossing label-ratio.

Claim: symmetric validation-only tuning shrinks the apparent LoRA label-saving
       (fraction of crossings with ratio<1 drops 76.09% -> 53.19%).
Data : 最终投稿交付_20261124/analysis_deep_20261129/f_crossing/f_crossing_comparison.json
       (canonical, source SHA 50fb1e32..., final_F_closure_descriptive).
Type : dumbbell (one pair per task-split), ratio=1 reference line, <1 = saving.
Relation: explains Fig.2 frontier's LR dependence; motivates Fig.1 symmetric design.
Reproducible: python fig3b_fixed_vs_tuned_crossing.py
"""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from rra_style import PALETTE, SEMANTIC, apply_style, finalize

OLD = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_微调策略评测")
SRC = OLD / "最终投稿交付_20261124/analysis_deep_20261129/f_crossing/f_crossing_comparison.json"
# Actual SHA of the canonical comparison JSON (verified 2026-12-10). The figure
# meta's source_sha256 (50fb1e32) refers to an earlier snapshot; numbers below
# are cross-checked against the meta's f_real_crossings/e1_real_crossings.
EXPECTED_SHA = "e13aaeb4858d8a5263a62087dd99a7e979a84ba82fc71183750b4d1cd6a5dc26"
OUT = Path(__file__).resolve().parent / "fig3b_fixed_vs_tuned_crossing"


def main():
    sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA:
        sys.exit(f"SOURCE SHA MISMATCH: {sha} != {EXPECTED_SHA} (refuse to plot unverified data)")
    d = json.loads(SRC.read_text())
    # cross-check against verified figure meta (f_crossing_tuned_vs_fixed_dumbbell_meta.json)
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

    apply_style(font_size=13, axes_linewidth=1.6)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.6))
    for i in range(len(rows)):
        ax.plot([e1[i], f[i]], [y[i], y[i]], color=PALETTE["neutral"], lw=1.6, zorder=1)
    ax.scatter(e1, y, s=46, color=PALETTE["red_strong"], label="fixed-recipe (E1)", zorder=3)
    ax.scatter(f, y, s=46, color=PALETTE["blue_main"], label="symmetric tuned (F)", zorder=3)
    ax.axvline(1.0, color="#555555", ls="--", lw=1.2)
    ax.text(1.0, len(rows) - 0.3, " ratio=1 (no saving)", color="#555555", fontsize=10, va="bottom")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("crossing label-ratio (candidate / reference actual_n);  <1 = label saving")
    ax.set_xlim(0, max(2.1, float(np.max([e1, f])) + 0.1))
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=11)
    ax.set_title("Fixed-recipe vs symmetric-tuned crossing label-ratio",
                 fontsize=13, pad=8)
    e1f = d["e1_real_crossings"]["frac_lt1"] * 100
    ff = d["f_real_crossings"]["frac_lt1"] * 100
    ax.text(0.98, 0.02, f"ratio<1:  {e1f:.1f}% (fixed) → {ff:.1f}% (tuned)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["neutral"]))
    fig.tight_layout()
    # programmatic overflow guard: every text artist must stay inside the figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    for t in ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.title, ax.xaxis.label, ax.yaxis.label]:
        bb = t.get_window_extent(renderer)
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
            print(f"WARNING: text overflow: {t.get_text()[:30]!r}")
    saved = finalize(fig, OUT, formats=("png", "pdf"))
    print("source SHA verified:", sha[:12])
    print("saved:", [str(p) for p in saved])
    print(f"E1 frac<1={e1f:.2f}%  F frac<1={ff:.2f}%  n_task_splits={len(rows)}")


if __name__ == "__main__":
    main()