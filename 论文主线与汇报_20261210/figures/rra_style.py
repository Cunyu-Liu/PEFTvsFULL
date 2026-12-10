"""Unified publication style for RNA-LM substitution-frontier figures.

Implements the scientific-figure-making house conventions (semantic PALETTE,
frameless spines/legend, vector export). Import once before plotting:

    from rra_style import PALETTE, SEMANTIC, apply_style, finalize
    apply_style()

All main figures and the group-meeting PPT share SEMANTIC color roles so that
strategy / family / split never change color across figures.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}

# Semantic roles fixed across every figure / slide.
SEMANTIC = {
    "lora": PALETTE["blue_main"],        # proposed / key strategy
    "full": PALETTE["red_strong"],       # baseline / contrast
    "saving": PALETTE["green_3"],        # improvement / label saving
    "family_rinalmo": PALETTE["blue_secondary"],
    "family_rnasc": PALETTE["teal"],
    "family_rnafm": PALETTE["violet"],
    "family_ernie": PALETTE["green_2"],
    "censored": PALETTE["neutral"],      # right-censored / not reached
    "low_signal_edge": PALETTE["highlight"],
}


def apply_style(font_size: int = 16, axes_linewidth: float = 2.0):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": font_size,
        "axes.linewidth": axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,   # editable vector text
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def finalize(fig, out_path, formats=("png", "pdf"), dpi=300, pad=0.06):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in formats:
        p = out.with_suffix("." + ext)
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=pad)
        saved.append(p)
    plt.close(fig)
    return saved