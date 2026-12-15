"""Stage-6 canonical analysis: build label_curves.csv from S1/S2 CONVERGED results.

Fail-closed: only status==CONVERGED cells enter; right-censored / NA kept as flags,
never imputed. Each row binds run_id + source result SHA for traceability.
Reuse of f_crossing methodology (actual_n dedup, reference interpolation) happens
in the downstream frontier script once S2 reference closes.

Run on primary: python build_label_curves_20261212.py
Output: /home/cunyuliu/rna-resource-adaptation/analysis_canonical/label_curves_5seed.csv
"""
from __future__ import annotations
import json, glob, hashlib, csv, os
from pathlib import Path

CANON = Path("/home/cunyuliu/rna-resource-adaptation/results")
OUT = Path("/home/cunyuliu/rna-resource-adaptation/analysis_canonical")
FIELDS = ["run_id", "stage", "model", "strategy", "task", "split", "seed",
          "requested_n", "actual_n", "metric", "test_value", "best_val_metric",
          "best_val_metric_name", "lr", "status", "epochs_trained", "stop_reason",
          "peak_mem_mb", "wall_sec", "source_sha256"]


def actual_n(r):
    de = r.get("data_evidence") or {}
    if isinstance(de, dict):
        for k in ("actual_n", "n_train_actual", "n_used"):
            if de.get(k) is not None:
                return de[k]
    return r.get("actual_n") if r.get("actual_n") is not None else r.get("n_train")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    n_conv = n_other = 0
    for stage in ("s1", "s2", "s3"):
        for f in sorted(glob.glob(str(CANON / f"*_ra_{stage}" / "result.json"))):
            r = json.load(open(f))
            if r.get("status") != "CONVERGED":
                n_other += 1
                continue
            n_conv += 1
            sha = hashlib.sha256(Path(f).read_bytes()).hexdigest()
            rows.append({
                "run_id": r["run_id"], "stage": stage.upper(),
                "model": r.get("model"), "strategy": r.get("strategy"),
                "task": r.get("task"), "split": r.get("split"), "seed": r.get("seed"),
                "requested_n": r.get("n_train"), "actual_n": actual_n(r),
                "metric": r.get("metric"), "test_value": r.get("value"),
                "best_val_metric": r.get("best_val_metric"),
                "best_val_metric_name": r.get("best_val_metric_name"),
                "lr": r.get("lr"), "status": r.get("status"),
                "epochs_trained": r.get("epochs_trained"), "stop_reason": r.get("stop_reason"),
                "peak_mem_mb": r.get("peak_mem_mb"), "wall_sec": r.get("wall_sec"),
                "source_sha256": sha,
            })
    out = OUT / "label_curves_5seed.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    print(f"label_curves.csv: {len(rows)} CONVERGED rows ({n_other} non-converged excluded), out={out}")
    import collections
    print("by_stage:", dict(collections.Counter(r["stage"] for r in rows)))
    print("by_comparison_model:", dict(collections.Counter(r["model"] for r in rows)))


if __name__ == "__main__":
    main()