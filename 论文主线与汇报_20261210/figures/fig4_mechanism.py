"""Fig.4 — mechanism diagnostics. PENDING verified data (S5 + stage 6).

Claim: substitution / non-substitution is distinguished by competing signatures of
       optimization reachability, expressive capacity, and retention — not one correlation.
Data : S5 mechanism_diagnostics.csv (update energy / grad norm, validation gap,
       representation drift, retention probe, LoRA rank spectrum).
Type : multi-panel competing signatures; descriptive interactions, NOT causal.
Relation: explains the "why" behind Fig.2 frontier and Fig.5 rule.

GUARD: refuses to plot until S5 closed and mechanism_diagnostics.csv exists.
Run: python fig4_mechanism.py   (exits PENDING until data ready)
"""
from __future__ import annotations
import sys
from pathlib import Path

CANON = Path("/home/cunyuliu/rna-resource-adaptation")
REQUIRED = ["mechanism_diagnostics.csv"]


def main():
    analysis = CANON / "analysis_canonical"
    missing = [f for f in REQUIRED if not (analysis / f).exists()]
    if missing:
        sys.exit(f"PENDING: {missing} missing; S5 must close before Fig.4. No figure produced.")
    raise NotImplementedError("Fig.4 implementation to be completed on verified S5 data.")


if __name__ == "__main__":
    main()