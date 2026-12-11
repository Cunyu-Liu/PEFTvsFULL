"""Fig.1 — study design & estimand (schematic, no experimental data).

Claim: substitution frontier must be estimated under protocol symmetry +
       validation/test separation + an explicit substitution-event definition;
       fixed-default comparison is systematically biased.
Data : design schematic only; protocol elements from preregistration_20261207.json.
Type : two-panel schematic (factor matrix -> resource axes -> event decision).
Relation: opens the paper; defines Fig.2 event and Fig.3 symmetric tuning.
Reproducible: python fig1_design.py
"""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from rra_style import PALETTE, SEMANTIC, apply_style, finalize

OUT = Path(__file__).resolve().parent / "fig1_design"


def box(ax, x, y, w, h, text, fc, tc="white", fs=11, bold=True):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.02", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold" if bold else "normal")


def main():
    apply_style(font_size=14, axes_linewidth=1.5)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    # Panel A: factor design
    a = axes[0]
    a.text(5, 9.6, "A  Protocol-symmetric factor design", ha="center", fontsize=14, fontweight="bold")
    box(a, 0.3, 7.6, 9.4, 1.2, "Model ladder\nRiNALMo micro/mega/650M  ·  RNA-Sc 30/100/300M", SEMANTIC["family_rinalmo"], fs=11)
    box(a, 0.3, 5.9, 4.5, 1.2, "Full-FT", SEMANTIC["full"], fs=13)
    box(a, 5.2, 5.9, 4.5, 1.2, "LoRA (rank 8, α 4)", SEMANTIC["lora"], fs=13)
    box(a, 0.3, 4.2, 9.4, 1.2, "Symmetric validation-only tuned LR  (no test tuning)", PALETTE["teal"], fs=11)
    box(a, 0.3, 2.5, 4.5, 1.2, "4 tasks", PALETTE["violet"], fs=12)
    box(a, 5.2, 2.5, 4.5, 1.2, "random / family split", PALETTE["violet"], fs=11)
    box(a, 0.3, 0.6, 9.4, 1.2, "n = 1000/2000/3000  ·  seeds 17/29/43 (+101/127)", PALETTE["neutral"], tc="#222222", fs=11)
    a.text(5, 0.15, "fixed-default vs symmetric-tuned = two estimands", ha="center", fontsize=10, color="#555555", style="italic")

    # Panel B: resource axes -> event decision
    b = axes[1]
    b.text(5, 9.6, "B  Resource axes → substitution event", ha="center", fontsize=14, fontweight="bold")
    box(b, 0.3, 7.4, 9.4, 1.4, "Record per cell:\nactual_n · GPU-hours · peak memory · checkpoint · latency", PALETTE["blue_secondary"], fs=11)
    b.annotate("", xy=(5, 6.9), xytext=(5, 7.4), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.5))
    box(b, 0.3, 5.4, 9.4, 1.4, "Reach reference performance within budget?", PALETTE["teal"], fs=12)
    b.annotate("", xy=(2.6, 4.9), xytext=(3.5, 5.4), arrowprops=dict(arrowstyle="-|>", color=SEMANTIC["saving"], lw=1.5))
    b.annotate("", xy=(7.4, 4.9), xytext=(6.5, 5.4), arrowprops=dict(arrowstyle="-|>", color=PALETTE["neutral"], lw=1.5))
    box(b, 0.3, 3.2, 4.5, 1.6, "YES + near-match\n→ substitution event", SEMANTIC["saving"], tc="#1a3a1a", fs=11)
    box(b, 5.2, 3.2, 4.5, 1.6, "NO\n→ right-censored\n(keep, not imputed)", PALETTE["neutral"], tc="#222222", fs=11)
    box(b, 0.3, 1.0, 9.4, 1.5, "paired-seed bootstrap CI · Holm (32 units)\nTOST only if declared; CI covering 0 ≠ equivalence", PALETTE["red_2"], tc="#3a1a1a", fs=10)
    b.text(5, 0.4, "uncertainty shown explicitly: NA / censored / low-signal", ha="center", fontsize=10, color="#555555", style="italic")

    fig.tight_layout()
    saved = finalize(fig, OUT, formats=("png", "pdf"))
    print("saved:", [str(p) for p in saved])


if __name__ == "__main__":
    main()