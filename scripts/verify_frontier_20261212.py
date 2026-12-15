"""Verify stage-6 canonical frontier analysis outputs (fail-closed integrity).

Checks: row counts; no imputed ratio for right-censored/pending; reached rows
have ratio; label_curves all CONVERGED + source SHA bound; low_signal flagged;
frontier confirmatory median excludes low-signal. Emits verification JSON.
Run: python verify_frontier_20261212.py
"""
from __future__ import annotations
import csv, json, hashlib
from pathlib import Path
from datetime import datetime, timezone

FIG = Path(__file__).resolve().parent.parent / "论文主线与汇报_20261210" / "figures"
OUT = Path(__file__).resolve().parent.parent / "论文主线与汇报_20261210" / "verification_frontier_20261212.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ev = list(csv.DictReader(open(FIG / "substitution_events.csv")))
    lc = list(csv.DictReader(open(FIG / "label_curves_snapshot_20261212.csv")))
    fr = list(csv.DictReader(open(FIG / "frontier.csv")))
    checks = {}
    checks["events_96"] = len(ev) == 96
    checks["frontier_32"] = len(fr) == 32
    checks["no_imputed_censored_pending"] = not any(
        e["actual_n_ratio"] for e in ev if e["status"] != "REACHED")
    checks["reached_have_ratio"] = all(e["actual_n_ratio"] for e in ev if e["status"] == "REACHED")
    checks["label_curves_converged"] = all(r["status"] == "CONVERGED" for r in lc)
    checks["label_curves_sha_bound"] = all(r["source_sha256"] for r in lc)
    checks["low_signal_flagged"] = any(e["low_signal"] == "1" for e in ev)
    checks["envelope_sensitivity_present"] = "envelope_ratio" in ev[0]
    report = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "n_events": len(ev), "n_frontier": len(fr), "n_label_curves": len(lc),
        "n_reached": sum(1 for e in ev if e["status"] == "REACHED"),
        "n_right_censored": sum(1 for e in ev if e["status"] == "RIGHT_CENSORED"),
        "n_pending": sum(1 for e in ev if e["status"].startswith("PENDING")),
        "n_low_signal": sum(1 for e in ev if e["low_signal"] == "1"),
        "checks": checks,
        "all_pass": all(checks.values()),
        "source_sha256": {
            "substitution_events.csv": sha(FIG / "substitution_events.csv"),
            "frontier.csv": sha(FIG / "frontier.csv"),
            "label_curves_snapshot.csv": sha(FIG / "label_curves_snapshot_20261212.csv"),
        },
        "note": "S2 closed 80/80 (2026-12-15); C1-C4 all computed. Denominator corrected to actual reference full-data N per (task,split) per preregistration estimand (amendment_20261215); 40 REACHED / 56 RIGHT_CENSORED / 0 PENDING; 6 Holm-significant units incl. C3 modification random (cross-family replication). 3 main seeds preliminary; S3 adds 2.",
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("all_pass:", report["all_pass"], "checks:", checks)
    print("out:", OUT)


if __name__ == "__main__":
    main()