"""Fig.2 — substitution frontier (label-to-target). S2 closed; C1–C4 computed.

Claim: under symmetric tuned LR, larger-LoRA-for-smaller-Full substitution is
       task-conditioned and budget-dependent (not universal).
Data : analysis_canonical/frontier.csv + substitution_events.csv (stage 6).
       Denominator = actual reference full-data N per (task,split) per preregistration
       estimand (amendment_20261215; corrects prior hardcoded 20000). C1/C2 (RiNALMo)
       from S1 + tuned references; C3/C4 (RNA-Sc) from S2 full-data reference (closed).
Type : forest of median actual_n_ratio per comparison x task x split (log x),
       right-censored units marked, low-signal units greyed (descriptive only).
Relation: headline; follows Fig.1 event definition; Fig.3 LR dependence.
Reproducible: python fig2_frontier.py
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from rra_style import PALETTE, SEMANTIC, apply_style, finalize

HERE = Path(__file__).resolve().parent
FRONTIER = HERE / "frontier.csv"
OUT = HERE / "fig2_frontier"
TASK_ORDER = ["modification", "mrl", "secondary-structure", "crispr-off-target"]
FLOORS = {"modification": 0.55, "mrl": 0.1, "secondary-structure": 0.2, "crispr-off-target": 0.2}


def main():
    rows = list(csv.DictReader(open(FRONTIER)))
    # order rows: comparison C1..C4, task order, split random/family
    rows.sort(key=lambda r: (r["comparison"], TASK_ORDER.index(r["task"]), r["split"]))
    apply_style(font_size=12, axes_linewidth=1.5)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 2))
    y = np.arange(len(rows))
    labels = []
    for i, r in enumerate(rows):
        cid, task, split = r["comparison"], r["task"], r["split"]
        labels.append(f"{cid} · {task} · {split}")
        pending = int(r["n_pending"]) == int(r["n_seeds"])
        low = int(r["n_low_signal"]) > 0 and int(r["n_reached"]) == int(r["n_low_signal"])
        med = r["confirmatory_median_ratio"] or r["median_actual_n_ratio"]
        if pending:
            ax.text(0.02, y[i], "PENDING (S2 reference)", va="center", fontsize=9, color=PALETTE["neutral"])
            ax.plot([0.01, 0.015], [y[i], y[i]], color=PALETTE["neutral"], lw=6, alpha=0.5)
            continue
        if med:
            v = float(med)
            color = PALETTE["neutral"] if low else SEMANTIC["lora"]
            ax.scatter([v], [y[i]], s=70, color=color, zorder=3,
                       marker="o" if split == "random" else "s")
            ax.text(v * 1.15, y[i], f"{v:.3f}", va="center", fontsize=9, color=color)
        n_cens = int(r["n_right_censored"])
        if n_cens:
            ax.text(0.02, y[i], f"→ censored {n_cens}/{r['n_seeds']}", va="center",
                    fontsize=8, color=SEMANTIC["full"])
    ax.axvline(1.0, color="#555555", ls="--", lw=1)
    ax.text(1.0, len(rows) - 0.2, " ratio=1", fontsize=9, color="#555555", va="bottom")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.001, 2.0)
    ax.set_xlabel("median actual_n ratio (candidate / reference full-data);  <1 = label saving")
    ax.invert_yaxis()
    ax.set_title("Substitution frontier (S2 closed; C1–C4 computed, full-data denominator)\n"
                 "blue=LoRA candidate, square=family split, grey=low-signal/descriptive",
                 fontsize=12, pad=10)
    fig.tight_layout()
    saved = finalize(fig, OUT, formats=("png", "pdf"))
    print("saved:", [str(p) for p in saved])
    print("NOTE: C1–C4 computed (S2 closed); low-signal greyed descriptive; right-censored marked.")


if __name__ == "__main__":
    main()