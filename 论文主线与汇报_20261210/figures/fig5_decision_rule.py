"""Fig.5 — decision-rule generalization. PENDING verified data (S3/S4 + stage 7).

Claim: a resource-aware decision rule beats fixed-LoRA / fixed-Full / largest-PEFT /
       smallest-Full baselines in the low-budget regime and generalizes across tasks/families.
Data : stage-7 decision_rule_metrics.csv (near-best rate / regret / budget violation)
       + S3 confirmation + S4 external + leave-one-task/family-out.
Type : (A) rule vs baselines near-best rate / regret (LOTO/LOFO);
       (B) budget-regime benefit curve (large at low budget, shrinks when generous).
Relation: turns Fig.2 frontier into a generalizable rule (Q4); Fig.4 mechanism.

GUARD: refuses to plot until stage-7 decision_rule_metrics.csv exists.
Run: python fig5_decision_rule.py   (exits PENDING until data ready)
"""
from __future__ import annotations
import sys
from pathlib import Path

CANON = Path("/home/cunyuliu/rna-resource-adaptation")
REQUIRED = ["decision_rule_metrics.csv"]


def main():
    analysis = CANON / "analysis_canonical"
    missing = [f for f in REQUIRED if not (analysis / f).exists()]
    if missing:
        sys.exit(f"PENDING: {missing} missing; stage 7 must run before Fig.5. No figure produced.")
    raise NotImplementedError("Fig.5 implementation to be completed on verified stage-7 data.")


if __name__ == "__main__":
    main()