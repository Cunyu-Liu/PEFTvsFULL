"""Fig.2 — substitution frontier (HEADLINE). PENDING verified data.

Claim: under symmetric tuned LR, larger-LoRA-for-smaller-Full substitution is
       task-conditioned and budget-dependent; label and compute frontiers differ.
Data : canonical analysis (stage 6) outputs label_curves.csv / substitution_events.csv
       / frontier.csv from S1 (C1-C4) + S6 compute-to-target + right-censored table.
Type : two-panel (A label-to-target ratio forest/dumbbell with paired-seed bootstrap
       CI + right-censor arrows + near-match band; B compute-to-target same schema).
Relation: follows Fig.1 event definition; headline; Fig.3 LR dependence, Fig.5 rule.

GUARD: refuses to plot until S1/S2 closed and stage-6 canonical CSVs exist with
       proof-accepted cells. Never renders unfinished experiments as results.
Run: python fig2_frontier.py   (exits PENDING until data ready)
"""
from __future__ import annotations
import sys
from pathlib import Path

CANON = Path("/home/cunyuliu/rna-resource-adaptation")  # on primary; adapt if local
REQUIRED = ["label_curves.csv", "substitution_events.csv", "frontier.csv"]


def main():
    analysis = CANON / "analysis_canonical"
    missing = [f for f in REQUIRED if not (analysis / f).exists()]
    if missing:
        sys.exit(f"PENDING: stage-6 canonical outputs missing {missing}; "
                 f"S1/S2 must close and analysis run before Fig.2 is drawn. "
                 f"No figure produced (refuse to plot unfinished experiments).")
    # When data ready: load CSVs, build paired-seed bootstrap CI, right-censor arrows,
    # near-match descriptive band; panel A label-to-target, panel B compute-to-target.
    # from rra_style import apply_style, finalize, SEMANTIC
    # ... (implementation filled once canonical CSVs land)
    raise NotImplementedError("Fig.2 plot implementation to be completed on verified data.")


if __name__ == "__main__":
    main()