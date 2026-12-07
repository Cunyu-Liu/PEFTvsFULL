#!/usr/bin/env python3
"""S0 RNA-Sc validation-only LR selector (frozen preregistration 20261207).

Reads S0 result.json files plus the independent ledger, groups the 120 S0 jobs
into the 40 preregistered (model, task, split, strategy) keys, and selects one
LR per key using ONLY the validation-side signal:

  * canonical signal: ``best_val`` (held-out validation loss, minimize) from
    rnafteval bestval_v1 result.json -- the same validation signal the frozen
    runner uses for checkpoint selection;
  * optional explicit validation task-metric fields (``best_val_metric`` /
    ``val_metric`` / ``validation_metric`` / ``best_validation_metric``,
    maximize) are used only when present; ``--signal`` pins the choice.

Test-side fields (``value``, ``metric``, ``mse``, ``n_test``, ``test_*``) are
never read for selection; result extraction is whitelist-only.

Rules (preregistration_20261207.json lr_policy.rna_sc_tuning):
  * full grid [1e-5, 3e-5, 1e-4] for RNA-Sc-30M/100M/300M;
    lora grid [1e-4, 3e-4, 1e-3] for RNA-Sc-100M/300M; seed 17, n_train 1000;
  * tie-break: lower LR, then earlier checkpoint (smaller best_epoch);
  * non-finite / documented-diverged candidates are excluded with evidence;
  * a key is final only when all 3 LRs are resolved (converged or documented
    diverged) and >=1 converged; missing cells are never imputed.

Outputs (atomic write):
  queue/rnasc_lr_selection_20261207.csv   one row per key, incl. source SHA
  queue/rnasc_lr_selection_20261207.json  full per-candidate evidence + SHAs

Exit codes: 0 = all 40 keys selected (or --allow-partial with >=1 selected and
no blocked key); 2 = incomplete/blocked keys; 1 = usage/IO/protocol error.
Never launches training, never touches the network.

Selftest: ``python3 scripts/select_rnasc_lr_20261207.py --selftest`` builds
temporary fixtures covering ties, divergence, missing cells and the
test-field read prohibition.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREREG = PROJECT_ROOT / "preregistration_20261207.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "queue"
CSV_NAME = "rnasc_lr_selection_20261207.csv"
JSON_NAME = "rnasc_lr_selection_20261207.json"

TASKS = ("modification", "mrl", "secondary-structure", "crispr-off-target")
SPLITS = ("random", "family")
FULL_MODELS = ("RNA-Sc-30M", "RNA-Sc-100M", "RNA-Sc-300M")
LORA_MODELS = ("RNA-Sc-100M", "RNA-Sc-300M")
FULL_GRID = (1e-5, 3e-5, 1e-4)
LORA_GRID = (1e-4, 3e-4, 1e-3)
S0_SEED = 17
S0_N_TRAIN = 1000

TASK_MODULE = {
    "modification": "rnafteval.finetune_base",
    "mrl": "rnafteval.finetune_mrl",
    "secondary-structure": "rnafteval.finetune_ssp",
    "crispr-off-target": "rnafteval.finetune_clf",
}

# Whitelist for result.json extraction. Anything not listed here (in
# particular test-side fields) is never read by the selector.
RESULT_WHITELIST = (
    "run_id", "status", "smoke", "protocol", "loss_source",
    "model", "task", "split", "strategy", "seed", "lr",
    "n_train", "requested_n", "best_val", "best_epoch", "epochs_trained",
    "stop_reason",
    "best_val_metric", "val_metric", "validation_metric",
    "best_validation_metric",
)
VAL_METRIC_FIELDS = (
    "best_val_metric", "val_metric", "validation_metric",
    "best_validation_metric",
)
TEST_FIELDS = frozenset({
    "value", "metric", "mse", "n_test", "test_value", "test_metric",
    "test_score", "test_auc", "test_f1", "test_pr_auc", "test_pearson",
})
DIVERGED_STATUSES = frozenset({
    "DIVERGED", "FAILED", "NON_FINITE", "NONFINITE", "ERROR", "NAN",
})
PENDING_STATUSES = frozenset({"RUNNING", "PENDING", "STARTED", "QUEUED"})
NONFINITE_RE = re.compile(r"non-finite|FloatingPointError|\bnan\b|diverg", re.I)

CSV_COLUMNS = [
    "model", "task", "split", "strategy", "status",
    "selected_lr", "selected_run_id", "selection_signal",
    "selection_direction", "selection_value", "selected_best_epoch",
    "n_expected", "n_resolved", "n_converged", "n_diverged", "n_missing",
    "n_other_excluded", "diverged_lrs", "missing_lrs", "provisional",
    "runner_up_lr", "margin", "selected_result_sha256",
]

REQUIRED_JOB_FIELDS = (
    "stage", "model", "strategy", "task", "split", "seed", "n_train",
    "lr", "run_id", "out_root", "out_suffix",
)


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt_lr(value):
    return format(float(value), ".0e")


def key_id(model, task, split, strategy):
    return "|".join((model, task, split, strategy))


def finite_or_none(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class SelectorError(Exception):
    pass


# --------------------------------------------------------------------------
# Protocol / queue loading
# --------------------------------------------------------------------------

def load_prereg(path):
    doc = json.loads(Path(path).read_text())
    tune = doc.get("lr_policy", {}).get("rna_sc_tuning", {})
    if sorted(tune.get("models", [])) != sorted(set(FULL_MODELS) | set(LORA_MODELS)):
        raise SelectorError("prereg rna_sc_tuning.models differs from frozen S0 scope")
    if tuple(tune.get("full_lr_grid", [])) != FULL_GRID:
        raise SelectorError("prereg full_lr_grid differs from frozen grid")
    if tuple(tune.get("lora_lr_grid", [])) != LORA_GRID:
        raise SelectorError("prereg lora_lr_grid differs from frozen grid")
    if int(tune.get("n_train", -1)) != S0_N_TRAIN or int(tune.get("seed", -1)) != S0_SEED:
        raise SelectorError("prereg S0 n_train/seed differs from frozen protocol")
    if tuple(doc.get("tasks_ids", [t["id"] for t in doc.get("tasks", [])])) != TASKS:
        raise SelectorError("prereg tasks differ from frozen S0 tasks")
    if tuple(doc.get("splits", [])) != SPLITS:
        raise SelectorError("prereg splits differ from frozen S0 splits")
    return doc


def expected_keys():
    keys = []
    for model in FULL_MODELS:
        for task in TASKS:
            for split in SPLITS:
                keys.append((model, task, split, "full"))
    for model in LORA_MODELS:
        for task in TASKS:
            for split in SPLITS:
                keys.append((model, task, split, "lora"))
    return keys


def grid_for(strategy):
    if strategy == "full":
        return FULL_GRID
    if strategy == "lora":
        return LORA_GRID
    raise SelectorError(f"unsupported S0 strategy: {strategy}")


def _job_from_row(row):
    job = dict(row)
    if isinstance(job.get("args"), str):
        job["args"] = json.loads(job["args"]) if job["args"] else []
    if job.get("overlap_of") in ("", None):
        job["overlap_of"] = None
    for field in ("seed", "n_train", "requested_n", "rank", "alpha",
                  "batch_size", "epochs", "gate_mb", "priority"):
        if job.get(field) not in (None, ""):
            job[field] = int(job[field])
    job["lr"] = float(job["lr"])
    return job


def load_queue(path):
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
    else:
        doc = json.loads(text)
        rows = doc.get("jobs", doc) if isinstance(doc, dict) else doc
    jobs = []
    seen = {}
    for row in rows:
        # Skip non-S0 placeholders (e.g. PENDING_S0 with unset/non-numeric lr)
        # before any type conversion or required-field validation, so the full
        # 808-job queue stays readable.
        if row.get("stage") != "S0":
            continue
        job = _job_from_row(row)
        missing = [f for f in REQUIRED_JOB_FIELDS if job.get(f) in (None, "")]
        if missing:
            raise SelectorError(f"queue job {job.get('run_id', '?')} missing fields: {missing}")
        key = (job["model"], job["task"], job["split"], job["strategy"])
        if key not in expected_keys():
            raise SelectorError(f"queue job {job['run_id']} outside frozen S0 keys: {key}")
        if not any(math.isclose(job["lr"], lr, rel_tol=1e-9, abs_tol=1e-12)
                   for lr in grid_for(job["strategy"])):
            raise SelectorError(f"queue job {job['run_id']} lr {job['lr']} outside frozen grid")
        if job["seed"] != S0_SEED or job["n_train"] != S0_N_TRAIN:
            raise SelectorError(f"queue job {job['run_id']} violates S0 seed17/n1000")
        if job.get("module") and job["module"] != TASK_MODULE[job["task"]]:
            raise SelectorError(f"queue job {job['run_id']} module mismatch for task")
        rid = job["run_id"]
        if rid in seen:
            if seen[rid] != job:
                raise SelectorError(f"conflicting duplicate run_id in queue: {rid}")
            continue
        seen[rid] = job
        jobs.append(job)
    return jobs


# --------------------------------------------------------------------------
# Evidence loading
# --------------------------------------------------------------------------

def scan_results(root):
    """Index every result.json under root by its run_id (layout-agnostic)."""
    index, warnings = {}, []
    root = Path(root)
    if not root.is_dir():
        raise SelectorError(f"s0 root not a directory: {root}")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if "result.json" not in filenames:
            continue
        p = Path(dirpath) / "result.json"
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError) as exc:
            warnings.append({"path": str(p), "warning": f"unreadable result.json: {exc}"})
            continue
        rid = doc.get("run_id")
        if not rid:
            warnings.append({"path": str(p), "warning": "result.json without run_id"})
            continue
        index.setdefault(rid, []).append(
            {"path": str(p), "sha256": sha256_file(p), "doc": doc})
    return index, warnings


def load_ledger(path):
    """Latest ledger row per run_id (last occurrence wins)."""
    latest, n_rows = {}, 0
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            rid = row.get("run_id") or row.get("rid")
            if not rid:
                continue
            latest[rid] = row
            n_rows += 1
    return latest, n_rows


def extract_validation(doc):
    """Whitelist-only view of result.json; test-side fields are never read."""
    return {k: doc[k] for k in RESULT_WHITELIST if k in doc}


def identity_mismatches(job, view):
    bad = []
    for field in ("model", "task", "split", "strategy"):
        if field in view and view[field] != job[field]:
            bad.append(field)
    if "seed" in view and int(view["seed"]) != job["seed"]:
        bad.append("seed")
    if "lr" in view and not math.isclose(float(view["lr"]), job["lr"],
                                         rel_tol=1e-9, abs_tol=1e-12):
        bad.append("lr")
    return bad


def resolve_signal(view, mode):
    """Return (signal_name, direction, value) or (None, None, reason)."""
    metric_field = next((f for f in VAL_METRIC_FIELDS if f in view), None)
    if mode == "val_metric":
        if metric_field is None:
            return None, None, "missing_val_metric_field"
        value = finite_or_none(view[metric_field])
        if value is None:
            return None, None, "nonfinite_val_metric"
        return metric_field, "maximize", value
    if mode == "best_val":
        if "best_val" not in view:
            return None, None, "missing_best_val"
        value = finite_or_none(view["best_val"])
        if value is None:
            return None, None, "nonfinite_best_val"
        return "best_val", "minimize", value
    # auto: explicit validation task metric when present, else validation loss
    if metric_field is not None:
        value = finite_or_none(view[metric_field])
        if value is None:
            return None, None, "nonfinite_val_metric"
        return metric_field, "maximize", value
    if "best_val" not in view:
        return None, None, "missing_best_val"
    value = finite_or_none(view["best_val"])
    if value is None:
        return None, None, "nonfinite_best_val"
    return "best_val", "minimize", value


def classify_candidate(job, entries, ledger_row, ledger_given, signal_mode):
    """Build one auditable candidate record for a queued S0 job."""
    lr = job["lr"]
    base = {"lr": lr, "run_id": job["run_id"], "job_id": job.get("job_id"),
            "out_root": job.get("out_root"), "out_suffix": job.get("out_suffix")}
    if not entries:
        if ledger_row is not None:
            status = str(ledger_row.get("status", "")).lower()
            note = str(ledger_row.get("note", ""))
            if status in ("failed", "diverged") or NONFINITE_RE.search(note):
                return {**base, "state": "diverged",
                        "reason": "documented divergence in ledger (no result.json)",
                        "ledger_status": status, "ledger_note": note}
        return {**base, "state": "missing", "reason": "no result.json found"}
    shas = {e["sha256"] for e in entries}
    if len(shas) > 1:
        return {**base, "state": "excluded", "reason": "duplicate_conflict",
                "paths": [e["path"] for e in entries]}
    entry = entries[0]
    view = extract_validation(entry["doc"])
    rec = {**base, "state": None, "result_path": entry["path"],
           "result_sha256": entry["sha256"],
           "best_epoch": view.get("best_epoch"),
           "epochs_trained": view.get("epochs_trained"),
           "actual_n": view.get("n_train"),
           "result_status": view.get("status")}
    mismatches = identity_mismatches(job, view)
    if mismatches:
        return {**rec, "state": "excluded",
                "reason": "identity_mismatch:" + ",".join(mismatches)}
    if view.get("smoke", False):
        return {**rec, "state": "excluded", "reason": "smoke_run"}
    if view.get("protocol", "bestval_v1") != "bestval_v1":
        return {**rec, "state": "excluded",
                "reason": "protocol_mismatch:" + str(view.get("protocol"))}
    status = str(view.get("status", "")).upper()
    if status in DIVERGED_STATUSES:
        return {**rec, "state": "diverged", "reason": f"result_status:{status}"}
    if status in PENDING_STATUSES:
        return {**rec, "state": "pending", "reason": f"result_status:{status}"}
    if status != "CONVERGED":
        return {**rec, "state": "excluded", "reason": f"unknown_status:{status}"}
    signal, direction, value = resolve_signal(view, signal_mode)
    if signal is None:
        state = "diverged" if value.startswith("nonfinite") else "excluded"
        return {**rec, "state": state, "reason": value}
    rec.update({"selection_signal": signal, "selection_direction": direction,
                "selection_value": value})
    if ledger_given:
        if ledger_row is None:
            return {**rec, "state": "excluded", "reason": "ledger_missing"}
        lstatus = str(ledger_row.get("status", "")).lower()
        lnote = str(ledger_row.get("note", ""))
        rec["ledger_status"] = lstatus
        if lstatus in ("failed", "diverged") or NONFINITE_RE.search(lnote):
            return {**rec, "state": "diverged",
                    "reason": "ledger_failed:" + (lnote or lstatus)}
        if lstatus != "done":
            return {**rec, "state": "pending", "reason": f"ledger_status:{lstatus}"}
        if signal == "best_val" and ledger_row.get("best_val") is not None:
            lv = finite_or_none(ledger_row.get("best_val"))
            if lv is None or not math.isclose(lv, value, rel_tol=1e-6, abs_tol=1e-9):
                return {**rec, "state": "excluded",
                        "reason": "ledger_result_best_val_mismatch",
                        "ledger_best_val": ledger_row.get("best_val")}
    return {**rec, "state": "converged"}


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def sort_key(candidate):
    value = candidate["selection_value"]
    score = value if candidate["selection_direction"] == "minimize" else -value
    epoch = candidate.get("best_epoch")
    epoch = float(epoch) if epoch is not None else math.inf
    return (score, float(candidate["lr"]), epoch)


def select_for_key(converged):
    """Pure tie-break: best validation signal, then lower LR, then earlier
    checkpoint (smaller best_epoch). Returns (ordered, selected, margin)."""
    if not converged:
        return [], None, None
    ordered = sorted(converged, key=sort_key)
    best = ordered[0]
    margin = None
    if len(ordered) > 1:
        second = ordered[1]
        if best["selection_direction"] == "minimize":
            margin = second["selection_value"] - best["selection_value"]
        else:
            margin = best["selection_value"] - second["selection_value"]
    return ordered, best, margin


def select_key(key, candidates, expected_lrs):
    model, task, split, strategy = key
    converged = [c for c in candidates if c["state"] == "converged"]
    diverged = [c for c in candidates if c["state"] == "diverged"]
    missing = [c for c in candidates if c["state"] == "missing"]
    pending = [c for c in candidates if c["state"] == "pending"]
    other = [c for c in candidates if c["state"] == "excluded"]
    unresolved = missing + pending + other
    n_resolved = len(converged) + len(diverged)
    signals = {(c["selection_signal"], c["selection_direction"]) for c in converged}
    if len(signals) > 1:
        status = "blocked_mixed_signal"
    elif not converged:
        status = ("blocked_no_converged" if n_resolved == len(expected_lrs)
                  else "incomplete_no_converged")
    elif unresolved or n_resolved != len(expected_lrs):
        status = "incomplete"
    else:
        status = "selected"
    ordered, best, margin = select_for_key(converged)
    provisional = status == "incomplete" and best is not None
    if status.startswith("blocked"):
        best, margin, ordered = None, None, []
    return {
        "model": model, "task": task, "split": split, "strategy": strategy,
        "status": status,
        "expected_lrs": [fmt_lr(x) for x in expected_lrs],
        "n_expected": len(expected_lrs), "n_resolved": n_resolved,
        "n_converged": len(converged), "n_diverged": len(diverged),
        "n_missing": len(missing), "n_other_excluded": len(other) + len(pending),
        "selected_lr": fmt_lr(best["lr"]) if best else "",
        "selected_run_id": best["run_id"] if best else "",
        "selection_signal": best["selection_signal"] if best else "",
        "selection_direction": best["selection_direction"] if best else "",
        "selection_value": best["selection_value"] if best else None,
        "selected_best_epoch": best.get("best_epoch") if best else None,
        "selected_result_sha256": best.get("result_sha256", "") if best else "",
        "provisional": provisional,
        "runner_up_lr": fmt_lr(ordered[1]["lr"]) if len(ordered) > 1 else "",
        "margin": margin,
        "diverged_lrs": ";".join(fmt_lr(c["lr"]) for c in diverged),
        "missing_lrs": ";".join(fmt_lr(c["lr"]) for c in missing),
        "candidates": ordered + [c for c in candidates if c["state"] != "converged"],
    }


def csv_row(rec):
    row = {}
    for col in CSV_COLUMNS:
        value = rec.get(col, "")
        if value is None:
            value = ""
        if isinstance(value, bool):
            value = "true" if value else "false"
        row[col] = value
    return row


def write_outputs(out_dir, records, meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out_dir / CSV_NAME, out_dir / JSON_NAME
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for rec in records:
        writer.writerow(csv_row(rec))
    tmp = csv_path.with_suffix(".csv.tmp")
    tmp.write_text(buf.getvalue())
    tmp.replace(csv_path)
    doc = dict(meta)
    doc["outputs"] = {"csv": str(csv_path), "csv_sha256": sha256_file(csv_path)}
    doc["keys"] = {key_id(r["model"], r["task"], r["split"], r["strategy"]): r
                   for r in records}
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(json_path)
    return csv_path, json_path


def run_selection(queue_path, s0_root, prereg_path, out_dir, ledger_path=None,
                  signal_mode="auto", keys_from="prereg", allow_partial=False):
    prereg_path = Path(prereg_path)
    load_prereg(prereg_path)
    jobs = load_queue(queue_path)
    index, scan_warnings = scan_results(s0_root)
    ledger, ledger_rows = ({}, 0)
    if ledger_path:
        ledger, ledger_rows = load_ledger(ledger_path)
    by_key = {}
    for job in jobs:
        key = (job["model"], job["task"], job["split"], job["strategy"])
        by_key.setdefault(key, []).append(job)
    if keys_from == "prereg":
        keys = expected_keys()
    else:
        keys = sorted(by_key)
    records = []
    for key in keys:
        grid = grid_for(key[3])
        candidates = []
        for lr in grid:
            matched = [j for j in by_key.get(key, [])
                       if math.isclose(j["lr"], lr, rel_tol=1e-9, abs_tol=1e-12)]
            if not matched:
                candidates.append({"lr": lr, "run_id": None, "state": "missing",
                                   "reason": "no queued job for this LR"})
                continue
            for job in matched:
                candidates.append(classify_candidate(
                    job, index.get(job["run_id"], []),
                    ledger.get(job["run_id"]), bool(ledger_path), signal_mode))
        records.append(select_key(key, candidates, grid))
    counts = {
        "keys_expected": len(keys),
        "keys_selected": sum(r["status"] == "selected" for r in records),
        "keys_incomplete": sum(r["status"].startswith("incomplete") for r in records),
        "keys_blocked": sum(r["status"].startswith("blocked") for r in records),
        "jobs_queued": len(jobs),
        "jobs_expected": 3 * len(keys),
        "candidates_converged": sum(r["n_converged"] for r in records),
        "candidates_diverged": sum(r["n_diverged"] for r in records),
        "candidates_missing": sum(r["n_missing"] for r in records),
    }
    meta = {
        "created_at": now_utc(),
        "selector": {"path": str(Path(__file__).resolve()),
                     "sha256": sha256_file(__file__)},
        "preregistration": {"path": str(prereg_path),
                            "sha256": sha256_file(prereg_path)},
        "queue": {"path": str(Path(queue_path).resolve()),
                  "sha256": sha256_file(queue_path), "n_jobs": len(jobs)},
        "ledger": ({"path": str(Path(ledger_path).resolve()),
                    "sha256": sha256_file(ledger_path), "n_rows": ledger_rows}
                   if ledger_path else None),
        "s0_root": str(Path(s0_root).resolve()),
        "signal_mode": signal_mode,
        "keys_from": keys_from,
        "selection_rule": {
            "selection_metric": "validation signal only (best_val loss minimize; "
                                "explicit validation task metric maximize when present)",
            "tie_break": "lower LR, then earlier checkpoint (smaller best_epoch)",
            "exclusion": "non-finite / documented-diverged / smoke / identity or "
                         "ledger mismatch candidates excluded with evidence",
            "closure": "final selection requires all 3 LRs resolved and >=1 converged; "
                       "missing cells never imputed",
            "test_fields": "never read (whitelist extraction)",
        },
        "counts": counts,
        "scan_warnings": scan_warnings,
    }
    csv_path, json_path = write_outputs(out_dir, records, meta)
    print(json.dumps(counts, ensure_ascii=False))
    print(f"csv: {csv_path}\njson: {json_path}")
    if counts["keys_selected"] == counts["keys_expected"]:
        return 0
    if allow_partial and counts["keys_selected"] >= 1 and counts["keys_blocked"] == 0:
        return 0
    return 2


# --------------------------------------------------------------------------
# Selftest (temporary fixtures only; no project files are written)
# --------------------------------------------------------------------------

def _fixture_result(run_id, model, task, split, strategy, lr, best_val,
                    best_epoch, status="CONVERGED", test_value=0.5,
                    extra=None):
    doc = {
        "run_id": run_id, "model": model, "task": task, "split": split,
        "strategy": strategy, "seed": S0_SEED, "lr": lr, "n_train": S0_N_TRAIN,
        "metric": "TASK_METRIC", "value": test_value, "mse": 0.1,
        "n_test": 7600, "protocol": "bestval_v1", "loss_source": "validation",
        "best_val": best_val, "best_epoch": best_epoch, "epochs_trained": 5,
        "status": status, "smoke": False,
    }
    if extra:
        doc.update(extra)
    return doc


def _write_fixture(root, ledger_rows, specs):
    """specs: list of (key, lr, result_doc_or_None, ledger_row_or_None)."""
    jobs = []
    for i, (key, lr, doc, lrow) in enumerate(specs):
        model, task, split, strategy = key
        rid = f"s0_{model}_{task}_{split}_{strategy}_lr{fmt_lr(lr)}_s17_v1".replace("-", "_").replace(".", "p")
        job = {
            "job_id": f"S0-{i:03d}", "stage": "S0", "priority": 1,
            "model": model, "strategy": strategy, "task": task, "split": split,
            "seed": S0_SEED, "n_train": S0_N_TRAIN, "requested_n": S0_N_TRAIN,
            "lr": lr, "rank": 8 if strategy == "lora" else None,
            "alpha": 4 if strategy == "lora" else None,
            "batch_size": 8, "epochs": 10, "gate_mb": 8000,
            "module": TASK_MODULE[task],
            "args": ["--converge", "--convergence-mode", "bestval",
                     "--patience", "3", "--min-delta", "0.02", "--device", "0",
                     "--out-suffix", "_s0lr_v1"],
            "out_root": str(root / "S0"), "out_suffix": "_s0lr_v1",
            "run_id": rid, "depends_on": [], "overlap_of": None,
        }
        jobs.append(job)
        if doc is not None:
            d = root / "S0" / rid
            d.mkdir(parents=True, exist_ok=True)
            doc = {**doc, "run_id": rid}
            (d / "result.json").write_text(json.dumps(doc))
        if lrow is not None:
            ledger_rows.append({"run_id": rid, **lrow})
    return jobs


def selftest():
    checks = []

    def ok(name, cond, detail=""):
        if not cond:
            raise AssertionError(f"selftest FAILED: {name} {detail}")
        checks.append(name)

    # 0. frozen scope enumeration
    keys = expected_keys()
    ok("scope_40_keys_120_jobs", len(keys) == 40 and 3 * len(keys) == 120,
       f"got {len(keys)}")
    ok("scope_module_mapping", all(TASK_MODULE[t].startswith("rnafteval.finetune_")
                                   for t in TASKS))

    # 1. pure tie-break unit checks (incl. same-LR earlier-checkpoint rule)
    def cand(lr, value, epoch, direction="minimize"):
        return {"lr": lr, "selection_value": value,
                "selection_direction": direction, "best_epoch": epoch,
                "run_id": f"r{lr}_{epoch}"}
    ordered, best, _ = select_for_key([cand(3e-5, 0.5, 1), cand(1e-5, 0.5, 9)])
    ok("tie_lower_lr", best["lr"] == 1e-5)
    ordered, best, _ = select_for_key([cand(1e-4, 0.5, 7), cand(1e-4, 0.5, 2)])
    ok("tie_earlier_checkpoint", best["best_epoch"] == 2)
    ordered, best, margin = select_for_key(
        [cand(3e-4, 0.8, 1, "maximize"), cand(1e-4, 0.9, 5, "maximize")])
    ok("maximize_direction", best["lr"] == 1e-4 and abs(margin - 0.1) < 1e-12)
    ok("empty_no_selection", select_for_key([])[1] is None)

    with tempfile.TemporaryDirectory(prefix="rnasc_lr_selftest_") as td:
        root = Path(td)
        k1 = ("RNA-Sc-30M", "modification", "random", "full")
        k2 = ("RNA-Sc-100M", "mrl", "family", "lora")
        k3 = ("RNA-Sc-300M", "secondary-structure", "random", "full")
        k4 = ("RNA-Sc-100M", "crispr-off-target", "family", "full")
        k5 = ("RNA-Sc-300M", "mrl", "random", "lora")
        ledger_rows = []
        specs = [
            # k1: exact best_val tie between 1e-5 and 3e-5; test value favours
            # 3e-5 and 1e-4 -> selection must ignore test entirely.
            (k1, 1e-5, _fixture_result("x", *k1[:3], "full", 1e-5, 0.50, 3,
                                       test_value=0.10), {"status": "done", "best_val": 0.50}),
            (k1, 3e-5, _fixture_result("x", *k1[:3], "full", 3e-5, 0.50, 1,
                                       test_value=0.99), {"status": "done", "best_val": 0.50}),
            (k1, 1e-4, _fixture_result("x", *k1[:3], "full", 1e-4, 0.60, 1,
                                       test_value=0.999), {"status": "done", "best_val": 0.60}),
            # k2: 1e-4 documented diverged; 3e-4 wins on validation.
            (k2, 1e-4, _fixture_result("x", *k2[:3], "lora", 1e-4, float("nan"), 1,
                                       status="DIVERGED"),
             {"status": "failed", "note": "non-finite primary metric"}),
            (k2, 3e-4, _fixture_result("x", *k2[:3], "lora", 3e-4, 0.40, 2,
                                       test_value=0.2), {"status": "done", "best_val": 0.40}),
            (k2, 1e-3, _fixture_result("x", *k2[:3], "lora", 1e-3, 0.45, 1,
                                       test_value=0.9), {"status": "done", "best_val": 0.45}),
            # k3: 3e-5 cell missing entirely -> incomplete, provisional only.
            (k3, 1e-5, _fixture_result("x", *k3[:3], "full", 1e-5, 0.30, 2),
             {"status": "done", "best_val": 0.30}),
            (k3, 3e-5, None, None),
            (k3, 1e-4, _fixture_result("x", *k3[:3], "full", 1e-4, 0.20, 1),
             {"status": "done", "best_val": 0.20}),
            # k4: all three diverged -> blocked, never invent an LR.
            (k4, 1e-5, None, {"status": "failed", "note": "FloatingPointError"}),
            (k4, 3e-5, None, {"status": "failed", "note": "non-finite primary metric"}),
            (k4, 1e-4, _fixture_result("x", *k4[:3], "full", 1e-4, float("inf"), 1,
                                       status="CONVERGED"),
             {"status": "done", "best_val": None}),
            # k5: CONVERGED but non-finite best_val -> excluded as diverged.
            (k5, 1e-4, _fixture_result("x", *k5[:3], "lora", 1e-4, float("inf"), 1),
             {"status": "done"}),
            (k5, 3e-4, _fixture_result("x", *k5[:3], "lora", 3e-4, 0.33, 2),
             {"status": "done", "best_val": 0.33}),
            (k5, 1e-3, _fixture_result("x", *k5[:3], "lora", 1e-3, 0.31, 1),
             {"status": "done", "best_val": 0.31}),
        ]
        jobs = _write_fixture(root, ledger_rows, specs)
        queue_path = root / "s0_queue.json"
        queue_path.write_text(json.dumps(jobs))
        ledger_path = root / "ledger.jsonl"
        ledger_path.write_text("\n".join(json.dumps(r) for r in ledger_rows) + "\n")
        out_dir = root / "queue"

        rc = run_selection(queue_path, root / "S0", DEFAULT_PREREG, out_dir,
                           ledger_path=ledger_path, keys_from="queue")
        ok("strict_exit_incomplete", rc == 2, f"rc={rc}")
        doc = json.loads((out_dir / JSON_NAME).read_text())
        recs = doc["keys"]
        r1 = recs[key_id(*k1)]
        ok("e2e_tie_lower_lr", r1["selected_lr"] == "1e-05"
           and r1["status"] == "selected", str(r1["selected_lr"]))
        ok("e2e_tie_ignores_test", r1["selection_value"] == 0.50)
        r2 = recs[key_id(*k2)]
        ok("e2e_diverged_excluded", r2["selected_lr"] == "3e-04"
           and r2["diverged_lrs"] == "1e-04" and r2["n_diverged"] == 1)
        r3 = recs[key_id(*k3)]
        ok("e2e_missing_cell", r3["status"] == "incomplete"
           and r3["missing_lrs"] == "3e-05" and r3["provisional"] is True
           and r3["selected_lr"] == "1e-04")
        r4 = recs[key_id(*k4)]
        ok("e2e_all_diverged_blocked", r4["status"] == "blocked_no_converged"
           and r4["selected_lr"] == "" and r4["n_diverged"] == 3)
        r5 = recs[key_id(*k5)]
        ok("e2e_nonfinite_excluded", r5["selected_lr"] == "1e-03"
           and r5["n_diverged"] == 1 and r5["status"] == "selected")
        ok("e2e_source_sha", all(
            recs[key_id(*k)]["selected_result_sha256"] ==
            sha256_file(next(c["result_path"] for c in recs[key_id(*k)]["candidates"]
                             if c.get("run_id") == recs[key_id(*k)]["selected_run_id"]))
            for k in (k1, k2, k5)))
        ok("e2e_ledger_sha", doc["ledger"]["sha256"] == sha256_file(ledger_path))
        csv_lines = (out_dir / CSV_NAME).read_text().splitlines()
        ok("e2e_csv_rows", len(csv_lines) == 1 + 5)

        # test-field prohibition: perturb every test-side field; selection
        # must be bit-identical and extraction must never expose test fields.
        for p in (root / "S0").glob("*/result.json"):
            d = json.loads(p.read_text())
            ok("whitelist_no_test_fields",
               not (set(extract_validation(d)) & TEST_FIELDS))
            d["value"] = 0.999 if d.get("value", 0) < 0.5 else 0.001
            d["metric"] = "TRAP"
            d["mse"] = 123.0
            d["test_value"] = 0.999
            d["test_metric"] = "TRAP"
            p.write_text(json.dumps(d))
        out_dir2 = root / "queue2"
        run_selection(queue_path, root / "S0", DEFAULT_PREREG, out_dir2,
                      ledger_path=ledger_path, keys_from="queue")
        doc2 = json.loads((out_dir2 / JSON_NAME).read_text())
        same = all(
            doc["keys"][k]["selected_lr"] == doc2["keys"][k]["selected_lr"]
            and doc["keys"][k]["selection_value"] == doc2["keys"][k]["selection_value"]
            and doc["keys"][k]["status"] == doc2["keys"][k]["status"]
            for k in doc["keys"])
        ok("test_field_perturbation_invariant", same)

        # regression: full 808-job queue with PENDING_S0 placeholders whose lr
        # is unset/non-numeric must load (skip before conversion/validation)
        placeholders = []
        stages = ("PENDING_S0", "S1", "S2", "S3", "S4", "S5", "S6")
        for i in range(808 - len(jobs)):
            stage = stages[i % len(stages)]
            placeholders.append({
                "job_id": f"P-{i:04d}", "stage": stage, "priority": 2,
                "model": "RiNALMo-650M", "strategy": "lora",
                "task": "modification", "split": "random", "seed": None,
                "n_train": None, "requested_n": None,
                "lr": "pending" if stage == "PENDING_S0" else None,
                "rank": None, "alpha": None, "batch_size": None,
                "epochs": None, "gate_mb": None, "module": None,
                "args": None, "out_root": None, "out_suffix": None,
                "run_id": f"pending_{i:04d}", "depends_on": [],
                "overlap_of": None,
            })
        full_queue = jobs + placeholders
        ok("full808_size", len(full_queue) == 808)
        qfull = root / "s0_queue_full808.json"
        qfull.write_text(json.dumps(full_queue))
        loaded = load_queue(qfull)
        ok("full808_pending_s0_json", len(loaded) == len(jobs)
           and all(j["stage"] == "S0" for j in loaded))
        rc = run_selection(qfull, root / "S0", DEFAULT_PREREG, root / "queue_full",
                           ledger_path=ledger_path, keys_from="queue")
        docf = json.loads((root / "queue_full" / JSON_NAME).read_text())
        ok("full808_selection_invariant", rc == 2 and all(
            doc["keys"][k]["selected_lr"] == docf["keys"][k]["selected_lr"]
            and doc["keys"][k]["status"] == docf["keys"][k]["status"]
            for k in doc["keys"]))
        qcsv = root / "s0_queue_full808.csv"
        cols = list(jobs[0].keys())
        with qcsv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            writer.writeheader()
            for j in full_queue:
                row = {k2: ("" if v is None else v) for k2, v in j.items()}
                row["args"] = json.dumps(j["args"]) if j["args"] is not None else ""
                writer.writerow(row)
        loaded_csv = load_queue(qcsv)
        ok("full808_pending_s0_csv", len(loaded_csv) == len(jobs)
           and all(j["stage"] == "S0" for j in loaded_csv))

        # allow-partial on a clean subset (k1+k2 only) exits 0
        subset = [j for j in jobs if (j["model"], j["task"], j["split"], j["strategy"])
                  in (k1, k2)]
        qsub = root / "s0_queue_subset.json"
        qsub.write_text(json.dumps(subset))
        rc = run_selection(qsub, root / "S0", DEFAULT_PREREG, root / "queue3",
                           ledger_path=ledger_path, keys_from="queue",
                           allow_partial=True)
        ok("allow_partial_clean_subset", rc == 0, f"rc={rc}")

        # explicit val_metric signal path (maximize) with test trap
        vm_root = Path(td) / "vm"
        vm_ledger = []
        vm_specs = [
            (k1, 1e-5, _fixture_result("x", *k1[:3], "full", 1e-5, 0.9, 3,
                                       test_value=0.99,
                                       extra={"best_val_metric": 0.70}),
             {"status": "done", "best_val": 0.9}),
            (k1, 3e-5, _fixture_result("x", *k1[:3], "full", 3e-5, 0.1, 1,
                                       test_value=0.01,
                                       extra={"best_val_metric": 0.80}),
             {"status": "done", "best_val": 0.1}),
            (k1, 1e-4, _fixture_result("x", *k1[:3], "full", 1e-4, 0.2, 1,
                                       extra={"best_val_metric": 0.75}),
             {"status": "done", "best_val": 0.2}),
        ]
        vm_jobs = _write_fixture(vm_root, vm_ledger, vm_specs)
        vmq = vm_root / "q.json"
        vmq.write_text(json.dumps(vm_jobs))
        vml = vm_root / "ledger.jsonl"
        vml.write_text("\n".join(json.dumps(r) for r in vm_ledger) + "\n")
        rc = run_selection(vmq, vm_root / "S0", DEFAULT_PREREG, vm_root / "out",
                           ledger_path=vml, keys_from="queue", signal_mode="val_metric")
        vdoc = json.loads((vm_root / "out" / JSON_NAME).read_text())
        vr = vdoc["keys"][key_id(*k1)]
        ok("val_metric_maximize", rc == 0 and vr["selected_lr"] == "3e-05"
           and vr["selection_direction"] == "maximize"
           and vr["selection_value"] == 0.80)

    print(f"SELFTEST PASS ({len(checks)} checks)")
    for name in checks:
        print("  ok:", name)
    return 0


# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true",
                        help="run temporary-fixture selftest and exit")
    parser.add_argument("--queue", help="S0 queue manifest (JSON list/{jobs:[...]}/CSV)")
    parser.add_argument("--s0-root", help="local S0 artifact root to scan for result.json")
    parser.add_argument("--ledger", help="independent ledger.jsonl path")
    parser.add_argument("--prereg", default=str(DEFAULT_PREREG))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--signal", choices=("auto", "best_val", "val_metric"),
                        default="auto")
    parser.add_argument("--keys-from", choices=("prereg", "queue"), default="prereg")
    parser.add_argument("--allow-partial", action="store_true",
                        help="exit 0 with incomplete keys if >=1 selected and none blocked")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.queue or not args.s0_root:
        parser.error("--queue and --s0-root are required (or use --selftest)")
    try:
        return run_selection(args.queue, args.s0_root, args.prereg, args.out_dir,
                             ledger_path=args.ledger, signal_mode=args.signal,
                             keys_from=args.keys_from, allow_partial=args.allow_partial)
    except SelectorError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())