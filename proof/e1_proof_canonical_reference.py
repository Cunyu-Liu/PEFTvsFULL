#!/usr/bin/env python3
"""Offline E1 proof planning/acceptance and canonical label-budget analysis.

This program never submits training or evaluation.  ``plan`` inspects the frozen
426-job manifest, formal results and a ledger snapshot.  ``accept-proof`` checks
independent evaluator artifacts.  ``canonical`` requires all 426 accepted proofs
before deriving actual_n seed cells, three-seed curves and exploratory crossings.
``preflight`` uses synthetic fixtures only and writes no scientific result.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

SCHEMA = "e1_proof_canonical_v1"
SEEDS = (17, 29, 43)
T_CRIT_DF2 = 4.302652729911275
REFERENCE = ("RiNALMo-mega", "full")
CANDIDATE = ("RiNALMo-650M", "lora")
ARMS = {
    REFERENCE: {"role": "reference", "name": "mega-full", "lr": 1e-5},
    CANDIDATE: {"role": "candidate", "name": "giga-lora", "lr": 3e-4},
}
GRID = {
    "noncoding-rna-family": {"random": [1000, 1500, 2000, 2500, 3000], "family": []},
    "crispr-off-target": {"random": [1000, 1500, 2000, 2500, 3000], "family": [1000, 1500, 2000, 2500, 3000]},
    "modification": {"random": [1000, 1500, 2000, 2500, 3000], "family": [1000, 1500, 2000, 2500, 3000]},
    "mrl": {"random": [1000, 1500, 2000, 2500, 3000], "family": [1000, 1500, 2000, 2500, 3000]},
    "spliceai": {"random": [1000, 1500, 2000, 2500, 3000], "family": [1000, 1500, 2000, 2500, 3000]},
    "secondary-structure": {"random": [1000, 1500, 2000, 2500, 3000], "family": [1000, 1500, 2000, 2500, 3000]},
    "degradation": {"random": [1000, 1500, 2000], "family": [1000, 1500, 2000]},
    "ssi": {"random": [1000, 1500, 2000, 2500, 3000], "family": [1000, 1500, 2000, 2500, 3000]},
}
CAP = {("degradation", "random", 2000): 1552,
       ("degradation", "family", 2000): 1680}
METRICS = {
    "noncoding-rna-family": "ACC", "crispr-off-target": "PR-AUC",
    "modification": "m6A AUC", "mrl": "Pearson r", "spliceai": "macro-F1",
    "secondary-structure": "pair-F1", "degradation": "PCC", "ssi": "PCC",
}
MIN_SIGNAL = {"crispr-off-target": 0.2, "spliceai": 1 / 3 + 0.02}
PROOF_FILES = ("evaluation_summary.json", "per_sample_test_predictions.npz", "test_manifest.json")
CANONICAL_FILES = (
    "canonical_seed_values.csv", "actual_n_duplicate_audit.csv", "curve_points.csv",
    "all_candidate_matches.csv", "all_reach_candidates.csv", "nsq_by_target.csv",
    "crossing_intervals.csv",
)
CANONICAL_FIELDS = ["task", "model", "strategy", "split", "seed", "actual_n", "metric", "lr",
                    "value", "value_median_technical", "value_min", "value_max", "value_range",
                    "n_distinct_values", "n_technical_records", "requested_n_values", "wall_sec",
                    "peak_mem_mb", "run_ids"]
MATCH_FIELDS = ["task", "split", "metric", "reference_model", "reference_strategy", "reference_actual_n",
                "q", "candidate_model", "candidate_strategy", "candidate_actual_n", "candidate_mean",
                "paired_delta_mean", "paired_delta_sample_sd", "paired_delta_t_ci95", "paired_delta_seed17",
                "paired_delta_seed29", "paired_delta_seed43", "reaches_q",
                "near_match_abs_delta_le_0_02_descriptive_only", "statistical_equivalence_claimed",
                "low_signal_descriptive_only", "reference_lr", "candidate_lr"]
NSQ_FIELDS = ["task", "split", "metric", "reference_model", "reference_strategy", "reference_actual_n", "q",
              "candidate_model", "candidate_strategy", "N_s_q", "label_ratio_N_s_over_n_ref",
              "label_saving_fold_n_ref_over_N_s", "all_reaching_actual_n", "status", "bootstrap_design",
              "bootstrap_N_s_p02_5", "bootstrap_N_s_p97_5", "bootstrap_not_reached_fraction",
              "bootstrap_right_censored_upper", "bootstrap_label_ratio_p02_5", "bootstrap_label_ratio_p97_5",
              "low_signal_descriptive_only", "statistical_equivalence_claimed"]
CROSS_FIELDS = ["task", "split", "reference_model", "reference_strategy", "reference_actual_n", "q",
                "candidate_model", "candidate_strategy", "crossing_type", "actual_n_left", "actual_n_right",
                "interpolated_actual_n", "delta_left", "delta_right", "low_signal_descriptive_only"]
EMPTY_FIELDS = {"canonical_seed_values.csv": CANONICAL_FIELDS,
                "actual_n_duplicate_audit.csv": CANONICAL_FIELDS,
                "all_candidate_matches.csv": MATCH_FIELDS, "all_reach_candidates.csv": MATCH_FIELDS,
                "nsq_by_target.csv": NSQ_FIELDS, "crossing_intervals.csv": CROSS_FIELDS}


class PipelineError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PipelineError(f"invalid JSON: {path}: {exc}") from exc


def write_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    if read_json(path) != document:
        raise PipelineError(f"JSON read-back mismatch: {path}")


def write_csv(path: Path, rows, fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def finite(value, label) -> float:
    if value is None or value == "":
        raise PipelineError(f"NA is not a numeric scientific result: {label}")
    try:
        answer = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineError(f"invalid numeric value: {label}={value!r}") from exc
    if not math.isfinite(answer):
        raise PipelineError(f"non-finite scientific result: {label}")
    return answer


def close(a, b, tolerance=1e-12) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)


def result_path(job) -> Path:
    if job.get("result_path"):
        return Path(job["result_path"])
    if job.get("result_dir"):
        return Path(job["result_dir"]) / "result.json"
    raise PipelineError(f"job lacks result_path/result_dir: {job.get('rid')}")


def expected_grid():
    expected = {}
    for arm in (REFERENCE, CANDIDATE):
        role = ARMS[arm]["role"]
        for task, splits in GRID.items():
            for split, budgets in splits.items():
                for requested_n in budgets:
                    for seed in SEEDS:
                        key = (role, task, split, seed, requested_n)
                        expected[key] = {
                            "role": role, "model": arm[0], "strategy": arm[1],
                            "task": task, "split": split, "seed": seed,
                            "requested_n": requested_n,
                            "actual_n": CAP.get((task, split, requested_n), requested_n),
                            "metric": METRICS[task], "lr": ARMS[arm]["lr"],
                        }
    assert len(expected) == 426
    return expected


def load_ledger(path: Path):
    rows = {}
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise PipelineError(f"malformed ledger line {line_number}: {path}") from exc
                rid = row.get("run_id", row.get("rid"))
                if not rid:
                    raise PipelineError(f"ledger line lacks run_id: {line_number}")
                rows[rid] = row
        return rows
    document = read_json(path)
    rows = document.get("rows", document) if isinstance(document, dict) else document
    if isinstance(rows, dict):
        for key, row in rows.items():
            if row.get("run_id", row.get("rid")) != key:
                raise PipelineError(f"ledger snapshot key/run_id mismatch: {key}")
        return dict(rows)
    if isinstance(rows, list):
        output = {}
        for row in rows:
            rid = row.get("run_id", row.get("rid"))
            if not rid or rid in output:
                raise PipelineError(f"missing/duplicate ledger snapshot RID: {rid}")
            output[rid] = row
        return output
    raise PipelineError(f"unsupported ledger snapshot: {path}")


def load_cells(jobs_path: Path, ledger_path: Path):
    jobs = read_json(jobs_path)
    if not isinstance(jobs, list):
        raise PipelineError("jobs manifest must be a list")
    expected = expected_grid()
    seen = {}
    for job in jobs:
        rid = job.get("rid", job.get("run_id"))
        if not rid or rid in seen:
            raise PipelineError(f"missing/duplicate job RID: {rid}")
        seen[rid] = job
        arm = (job.get("model"), job.get("strategy"))
        if arm not in ARMS:
            raise PipelineError(f"wrong E1 reference/candidate arm: {rid}: {arm}")
        role = ARMS[arm]["role"]
        key = (role, job.get("task"), job.get("split"), int(job.get("seed")),
               int(job.get("n_train", job.get("requested_n"))))
        if key not in expected:
            raise PipelineError(f"missing/duplicate/out-of-grid cell: {rid}: {key}")
        exp = expected[key]
        if not close(finite(job.get("lr"), rid + ".lr"), exp["lr"]):
            raise PipelineError(f"wrong learning rate: {rid}")
        if job.get("protocol", "bestval_v1") != "bestval_v1":
            raise PipelineError(f"wrong protocol: {rid}")
    if len(jobs) != 426 or set(seen) != {j.get("rid", j.get("run_id")) for j in jobs}:
        raise PipelineError(f"expected 426 unique jobs, got {len(jobs)}")
    cells = []
    used_keys = set()
    for job in jobs:
        arm = (job["model"], job["strategy"])
        role = ARMS[arm]["role"]
        key = (role, job["task"], job["split"], int(job["seed"]), int(job["n_train"]))
        if key in used_keys:
            raise PipelineError(f"duplicate scientific cell: {key}")
        used_keys.add(key)
        exp = expected[key]
        rid = job.get("rid", job.get("run_id"))
        path = result_path(job)
        result = read_json(path) if path.is_file() else None
        if result is not None:
            if result.get("run_id", result.get("rid")) != rid:
                raise PipelineError(f"result RID mismatch: {rid}")
            for field in ("model", "task", "strategy", "split"):
                if field in result and result[field] != exp[field]:
                    raise PipelineError(f"result {field} mismatch: {rid}")
            if "seed" in result and int(result["seed"]) != exp["seed"]:
                raise PipelineError(f"result seed mismatch: {rid}")
            if result.get("protocol", "bestval_v1") != "bestval_v1":
                raise PipelineError(f"result protocol mismatch: {rid}")
            if result.get("status") != "CONVERGED" or result.get("smoke", False):
                raise PipelineError(f"result is not a converged formal run: {rid}")
            actual_n = int(result.get("n_train"))
            if actual_n != exp["actual_n"]:
                raise PipelineError(
                    f"actual_n/cap mismatch: {rid}: actual={actual_n}, expected={exp['actual_n']}, "
                    f"requested={exp['requested_n']}")
            if "requested_n" in result and int(result["requested_n"]) != exp["requested_n"]:
                raise PipelineError(f"requested_n mismatch: {rid}")
            finite(result.get("value"), rid + ".value")
        cells.append({"key": key, "expected": exp, "job": job, "rid": rid,
                      "result_path": path, "result": result})
    if used_keys != set(expected):
        missing = sorted(set(expected) - used_keys)
        raise PipelineError(f"scientific grid mismatch; first missing key: {missing[0]}")
    ledger = load_ledger(ledger_path)
    for cell in cells:
        cell["ledger"] = ledger.get(cell["rid"])
        row = cell["ledger"]
        result = cell["result"]
        if row is not None and result is not None and row.get("status") == "done":
            if row.get("value") is not None and not close(row["value"], result["value"]):
                raise PipelineError(f"ledger/result metric mismatch: {cell['rid']}")
            if row.get("n_train") is not None and int(row["n_train"]) != cell["expected"]["actual_n"]:
                raise PipelineError(f"ledger/result actual_n mismatch: {cell['rid']}")
    cells.sort(key=lambda c: c["key"])
    return cells


def proof_paths(proof_root: Path, rid: str):
    directory = proof_root / rid
    return {name: directory / name for name in PROOF_FILES}


def json_sha256(document) -> str:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def recompute_proof_metric(task, arrays, details, n_test):
    import numpy as np

    y = arrays["y_true"]
    pred = arrays["y_pred"]
    sequence = arrays["sequence_index"]
    if not np.issubdtype(sequence.dtype, np.integer):
        raise PipelineError("sequence_index must be an integer array")
    if sequence.ndim != 1 or len(sequence) != len(y) or len(pred) != len(y):
        raise PipelineError("prediction arrays must have matching first dimensions")
    if np.any(sequence < 0) or np.any(sequence >= n_test):
        raise PipelineError("prediction sequence_index is outside the test manifest")
    expected_schemas = {
        "noncoding-rna-family": "per_sequence_class_probability",
        "crispr-off-target": "per_sequence_class_probability",
        "modification": "per_sequence_per_modification_probability",
        "mrl": "per_sequence_scalar",
        "spliceai": "per_base_class_probability",
        "secondary-structure": "pair_union_predictions_true_negatives_omitted",
        "degradation": "per_base_scalar",
        "ssi": "per_base_scalar",
    }
    if "prediction_schema" not in arrays or str(arrays["prediction_schema"].item()) != expected_schemas[task]:
        raise PipelineError(f"wrong prediction_schema for {task}")

    if task in ("noncoding-rna-family", "crispr-off-target"):
        if y.ndim != 1 or pred.ndim != 2 or pred.shape[0] != n_test:
            raise PipelineError(f"wrong classification prediction shape for {task}")
        if not np.array_equal(np.unique(sequence), np.arange(n_test)):
            raise PipelineError("classification predictions must cover every test sequence exactly once")
        if np.any(y < 0) or np.any(y >= pred.shape[1]) or not np.all(y == np.floor(y)):
            raise PipelineError("classification labels are outside the probability columns")
        if task == "crispr-off-target":
            if pred.shape[1] != 2 or not np.all((y == 0) | (y == 1)):
                raise PipelineError("CRISPR proof must contain binary labels and two probability columns")
            from sklearn.metrics import average_precision_score
            return float(average_precision_score(y, pred[:, 1]))
        return float(np.mean(y == pred.argmax(axis=1)))

    if task == "modification":
        target = arrays.get("target_index")
        if target is None or target.ndim != 1 or not np.issubdtype(target.dtype, np.integer):
            raise PipelineError("modification proof lacks integer target_index")
        if y.ndim != 1 or pred.ndim != 1 or len(target) != len(y) or len(y) != n_test * 12:
            raise PipelineError("modification proof must contain 12 labels per test sequence")
        if not np.all((y == 0) | (y == 1)) or np.any(target < 0) or np.any(target >= 12):
            raise PipelineError("invalid modification labels or target_index")
        for index in range(n_test):
            if not np.array_equal(np.sort(target[sequence == index]), np.arange(12)):
                raise PipelineError("each modification test sequence must have each target exactly once")
        selected = target == 7
        if len(np.unique(y[selected])) < 2:
            return 0.5
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y[selected], pred[selected]))

    if task in ("mrl", "degradation", "ssi"):
        if y.ndim != 1 or pred.ndim != 1:
            raise PipelineError(f"wrong regression prediction shape for {task}")
        if task == "mrl" and (len(y) != n_test or
                              not np.array_equal(np.unique(sequence), np.arange(n_test))):
            raise PipelineError("MRL proof must contain one prediction per test sequence")
        return float(np.corrcoef(y, pred)[0, 1])

    if task == "spliceai":
        if y.ndim != 1 or pred.ndim != 1 or not np.all(y == np.floor(y)) or not np.all(pred == np.floor(pred)):
            raise PipelineError("SpliceAI prediction NPZ must contain integer classes")
        from sklearn.metrics import f1_score
        return float(f1_score(y, pred, average="macro"))

    threshold = finite(details.get("threshold"), "secondary-structure.threshold")
    base_i, base_j = arrays.get("base_i"), arrays.get("base_j")
    if base_i is None or base_j is None or y.ndim != 1 or pred.ndim != 1:
        raise PipelineError("SSP proof lacks pair coordinates")
    if len(base_i) != len(y) or len(base_j) != len(y) or not np.all((y == 0) | (y == 1)):
        raise PipelineError("SSP pair arrays have mismatched lengths or non-binary labels")
    pairs = list(zip(sequence.tolist(), base_i.tolist(), base_j.tolist()))
    if len(set(pairs)) != len(pairs) or any(i < 0 or j <= i for _, i, j in pairs):
        raise PipelineError("SSP pair coordinates must be unique with base_i < base_j")
    predicted, gold = pred > threshold, y == 1
    tp = int(np.sum(predicted & gold))
    fp = int(np.sum(predicted & ~gold))
    fn = int(np.sum(~predicted & gold))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return round(2 * precision * recall / max(1e-9, precision + recall), 4)


def recompute_proof_secondary(task, arrays):
    import numpy as np
    y, pred, sequence = arrays["y_true"], arrays["y_pred"], arrays["sequence_index"]
    if task == "crispr-off-target":
        from sklearn.metrics import roc_auc_score
        return "value2", float(roc_auc_score(y, pred[:, 1]))
    if task == "mrl":
        return "mse", float(np.mean((y - pred) ** 2))
    if task == "spliceai":
        from sklearn.metrics import f1_score
        return "value2", float(f1_score(y, pred, average="micro"))
    if task in ("degradation", "ssi"):
        mse = [float(np.mean((y[sequence == index] - pred[sequence == index]) ** 2))
               for index in np.unique(sequence)]
        return "mcrmse", float(np.sqrt(np.mean(mse)))
    return None


def validate_proof(cell, proof_root: Path):
    paths = proof_paths(proof_root, cell["rid"])
    if not paths["evaluation_summary.json"].is_file():
        return False, "proof_missing", {}
    try:
        summary = read_json(paths["evaluation_summary.json"])
        checks = {
            "pass": summary.get("pass") is True,
            "run_id": summary.get("run_id") == cell["rid"],
            "full_test_metric_match": summary.get("full_test_metric_match") is True,
            "secondary_metric_match": summary.get("secondary_metric_match", True) is True,
            "split_evidence_ok": summary.get("split_evidence_ok") is True,
            "restored_tensor_match": summary.get("restored_tensor_match") is True,
            "plateau_class": summary.get("plateau_class") == "CONVERGED",
            "runtime_cuda": summary.get("runtime_cuda") is True,
            "cuda_ok": summary.get("cuda_ok") is True,
            "ledger_done": summary.get("ledger_done") is True,
            "trainable_match": summary.get("trainable_match") is not False,
        }
        for field in ("model", "task", "strategy", "split"):
            checks[field] = summary.get(field) == cell["expected"][field]
        checks["seed"] = int(summary.get("seed")) == cell["expected"]["seed"]
        checks["protocol"] = summary.get("protocol") == "bestval_v1"
        checks["lr"] = close(finite(summary.get("lr"), "proof.lr"), cell["expected"]["lr"])
        source = finite(summary.get("source_metric"), cell["rid"] + ".source_metric")
        independent = finite(summary.get("independent_metric"), cell["rid"] + ".independent_metric")
        checks["source_equals_result"] = close(source, cell["result"]["value"], 1e-12)
        checks["independent_agrees"] = close(source, independent, 1e-8)
        checks["absolute_difference"] = close(
            finite(summary.get("absolute_difference"), "absolute_difference"),
            abs(source - independent), 1e-12)
        checks["actual_n"] = int(summary.get("n_train")) == cell["expected"]["actual_n"]
        for name, key in (("per_sample_test_predictions.npz", "prediction_file"),
                          ("test_manifest.json", "test_manifest")):
            checks[key + "_path"] = Path(summary.get(key, "")).resolve() == paths[name].resolve()
            checks[key + "_file"] = paths[name].is_file()
        if not all(checks.values()):
            return False, "proof_check_failed", {"failed_checks": sorted(k for k, v in checks.items() if not v)}
        import numpy as np
        with np.load(paths["per_sample_test_predictions.npz"], allow_pickle=False) as data:
            for required in ("y_true", "y_pred", "sequence_index"):
                if required not in data:
                    raise PipelineError(f"prediction NPZ lacks {required}: {cell['rid']}")
            arrays = {name: data[name] for name in data.files}
            numeric = [arrays[name] for name in ("y_true", "y_pred", "sequence_index")]
            lengths = {len(array) for array in numeric}
            if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
                raise PipelineError(f"prediction NPZ length mismatch: {cell['rid']}")
            if not all(np.all(np.isfinite(array)) for array in numeric):
                raise PipelineError(f"prediction NPZ contains NA/non-finite values: {cell['rid']}")
            n_predictions = lengths.pop()
        manifest = read_json(paths["test_manifest.json"])
        if (not isinstance(manifest.get("rows"), list) or
                manifest.get("n_rows") != len(manifest["rows"]) or
                int(summary.get("n_test")) != len(manifest["rows"])):
            raise PipelineError(f"test manifest count mismatch: {cell['rid']}")
        n_test = len(manifest["rows"])
        if [row.get("sequence_index") for row in manifest["rows"]] != list(range(n_test)):
            raise PipelineError(f"test manifest sequence_index mismatch: {cell['rid']}")
        summary_details = summary.get("details", {})
        reported = summary_details.get("n_predictions")
        if reported is not None and int(reported) != n_predictions:
            raise PipelineError(f"proof prediction count mismatch: {cell['rid']}")
        recomputed = finite(recompute_proof_metric(cell["expected"]["task"], arrays, summary_details, n_test),
                            cell["rid"] + ".npz_metric")
        if not close(recomputed, independent, 1e-8):
            raise PipelineError(f"NPZ metric does not match independent_metric: {cell['rid']}")
        secondary = recompute_proof_secondary(cell["expected"]["task"], arrays)
        recomputed_secondary = None
        if secondary is not None:
            secondary_key, recomputed_secondary = secondary
            if not close(finite(summary.get("independent_secondary"), "independent_secondary"),
                         recomputed_secondary, 1e-8):
                raise PipelineError(f"NPZ secondary metric does not match independent_secondary: {cell['rid']}")
            if not close(finite(summary.get("source_secondary"), "source_secondary"),
                         finite(cell["result"].get(secondary_key), "result." + secondary_key), 1e-12):
                raise PipelineError(f"proof secondary metric does not match result: {cell['rid']}")
        details = {"n_predictions": n_predictions, "n_test": n_test,
                   "npz_metric": recomputed, "npz_metric_independently_recomputed": True,
                   "npz_secondary_metric": recomputed_secondary,
                   "npz_secondary_metric_independently_recomputed": secondary is not None,
                   "result_sha256": sha256(cell["result_path"]),
                   "ledger_row_sha256": json_sha256(cell["ledger"]),
                   "artifact_sha256": {name: sha256(path) for name, path in paths.items()}}
        return True, "proof_accepted", details
    except (OSError, ValueError, TypeError, KeyError, PipelineError) as exc:
        return False, "proof_check_failed", {"error": str(exc)}


def ready(cell) -> bool:
    return (cell["result"] is not None and cell["ledger"] is not None and
            cell["ledger"].get("status") == "done")


def command_template(cell, proof_root: Path, evaluator: Path, device: str):
    job_path = proof_root / cell["rid"] / "job.json"
    return ["python", str(evaluator), "--job-json", str(job_path),
            "--out-root", str(proof_root), "--device", device]


def build_plan(cells, jobs_path: Path, ledger_path: Path, proof_root: Path,
               evaluator: Path, device: str):
    rows = []
    for cell in cells:
        exp = cell["expected"]
        is_ready = ready(cell)
        proof_ok, proof_status, proof_detail = (validate_proof(cell, proof_root) if is_ready
                                                 else (False, "upstream_pending", {}))
        status = "proof_accepted" if proof_ok else ("proof_pending" if is_ready and proof_status == "proof_missing"
                  else "proof_rejected" if is_ready else "upstream_pending")
        payload = copy.deepcopy(cell["job"])
        payload["_ledger_done"] = is_ready
        paths = proof_paths(proof_root, cell["rid"])
        rows.append({
            "run_id": cell["rid"], "role": exp["role"], "arm": ARMS[(exp["model"], exp["strategy"])]["name"],
            "model": exp["model"], "strategy": exp["strategy"], "lr": exp["lr"],
            "task": exp["task"], "split": exp["split"], "seed": exp["seed"],
            "requested_n": exp["requested_n"], "actual_n": exp["actual_n"],
            "cap_applied": (exp["task"], exp["split"], exp["requested_n"]) in CAP,
            "metric": exp["metric"], "protocol": "bestval_v1", "status": status,
            "ready_to_schedule": status == "proof_pending",
            "result_path": str(cell["result_path"]),
            "result_sha256": sha256(cell["result_path"]) if cell["result"] is not None else None,
            "ledger_status": cell["ledger"].get("status") if cell["ledger"] else None,
            "proof_status": proof_status, "proof_detail": proof_detail,
            "job_payload": payload,
            "command_template": command_template(cell, proof_root, evaluator, device),
            "acceptance_inputs": {"job_json": str(proof_root / cell["rid"] / "job.json"),
                                  "result_json": str(cell["result_path"]),
                                  "ledger_run_id": cell["rid"]},
            "acceptance_outputs": {name: str(path) for name, path in paths.items()},
        })
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("upstream_pending", "proof_pending", "proof_rejected", "proof_accepted")}
    return {
        "schema": SCHEMA, "mode": "offline_plan_only", "expected_runs": 426,
        "reference": "mega-full", "candidate": "giga-lora", "seeds": list(SEEDS),
        "protocol": "bestval_v1", "jobs_path": str(jobs_path), "jobs_sha256": sha256(jobs_path),
        "ledger_path": str(ledger_path), "ledger_sha256": sha256(ledger_path),
        "proof_root": str(proof_root), "evaluator": str(evaluator), "device": device,
        "status_counts": counts,
        "all_426_result_ledger_done": counts["proof_pending"] + counts["proof_rejected"] + counts["proof_accepted"] == 426,
        "all_426_proof_pass": counts["proof_accepted"] == 426,
        "result_is_not_proof": True, "canonical_analysis_complete": False,
        "execution_authorization": "Plan/acceptance templates only; this script never launches evaluation or training.",
        "ncRNA_family_design": [],
        "degradation_caps": [{"task": t, "split": s, "requested_n": n, "actual_n": a}
                             for (t, s, n), a in sorted(CAP.items())],
        "rows": rows,
    }


def build_proof_report(cells, proof_root: Path, jobs_path: Path = None, ledger_path: Path = None):
    rows = []
    for cell in cells:
        if not ready(cell):
            rows.append({"run_id": cell["rid"], "pass": False, "status": "upstream_pending"})
            continue
        ok, status, detail = validate_proof(cell, proof_root)
        rows.append({"run_id": cell["rid"], "pass": ok, "status": status, "detail": detail})
    return {"schema": SCHEMA, "mode": "offline_proof_acceptance", "n_cells": len(rows),
            "n_pass": sum(row["pass"] for row in rows), "pass": len(rows) == 426 and all(row["pass"] for row in rows),
            "source_jobs": {"path": str(jobs_path), "sha256": sha256(jobs_path)} if jobs_path else None,
            "source_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)} if ledger_path else None,
            "source_result_sha256": {cell["rid"]: sha256(cell["result_path"])
                                     for cell in cells if cell["result"] is not None},
            "result_is_not_proof": True, "canonical_analysis_complete": False, "rows": rows}


def canonicalize(cells):
    rows = []
    for cell in cells:
        exp, result = cell["expected"], cell["result"]
        rows.append({"run_id": cell["rid"], "task": exp["task"], "model": exp["model"],
                     "strategy": exp["strategy"], "split": exp["split"], "seed": exp["seed"],
                     "metric": exp["metric"], "value": finite(result["value"], cell["rid"]),
                     "actual_n": exp["actual_n"], "requested_n": exp["requested_n"], "lr": exp["lr"],
                     "wall_sec": result.get("wall_sec"), "peak_mem_mb": result.get("peak_mem_mb")})
    groups = defaultdict(list)
    for row in rows:
        key = (row["task"], row["model"], row["strategy"], row["split"], row["seed"], row["actual_n"])
        groups[key].append(row)
    canonical, duplicates = [], []
    for key, items in sorted(groups.items()):
        task, model, strategy, split, seed, actual_n = key
        values = [item["value"] for item in items]
        walls = [finite(item["wall_sec"], "wall_sec") for item in items if item["wall_sec"] not in (None, "")]
        peaks = [finite(item["peak_mem_mb"], "peak_mem_mb") for item in items if item["peak_mem_mb"] not in (None, "")]
        out = {"task": task, "model": model, "strategy": strategy, "split": split, "seed": seed,
               "actual_n": actual_n, "metric": items[0]["metric"], "lr": items[0]["lr"],
               "value": statistics.mean(values), "value_median_technical": statistics.median(values),
               "value_min": min(values), "value_max": max(values), "value_range": max(values) - min(values),
               "n_distinct_values": len(set(values)), "n_technical_records": len(items),
               "requested_n_values": ";".join(map(str, sorted({item["requested_n"] for item in items}))),
               "wall_sec": statistics.median(walls) if walls else None,
               "peak_mem_mb": max(peaks) if peaks else None,
               "run_ids": ";".join(sorted(item["run_id"] for item in items))}
        canonical.append(out)
        if len(items) > 1:
            duplicates.append(out.copy())
    return canonical, duplicates


def sample_sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def t_ci(values):
    return T_CRIT_DF2 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def make_curve_points(canonical):
    groups = defaultdict(list)
    for row in canonical:
        groups[(row["task"], row["model"], row["strategy"], row["split"], row["actual_n"])].append(row)
    points = []
    for key, items in sorted(groups.items()):
        task, model, strategy, split, actual_n = key
        by_seed = {row["seed"]: row for row in items}
        if len(by_seed) != len(items):
            raise PipelineError(f"duplicate canonical seed: {key}")
        values = [by_seed[seed]["value"] for seed in SEEDS if seed in by_seed]
        medians = [by_seed[seed]["value_median_technical"] for seed in SEEDS if seed in by_seed]
        walls = [by_seed[seed]["wall_sec"] for seed in SEEDS if seed in by_seed and by_seed[seed]["wall_sec"] is not None]
        peaks = [by_seed[seed]["peak_mem_mb"] for seed in SEEDS if seed in by_seed and by_seed[seed]["peak_mem_mb"] is not None]
        points.append({"task": task, "model": model, "strategy": strategy, "split": split,
                       "actual_n": actual_n, "metric": METRICS[task], "n_seeds": len(by_seed),
                       "missing_seeds": ";".join(map(str, (s for s in SEEDS if s not in by_seed))),
                       "eligible": len(by_seed) == 3, "mean": statistics.mean(values) if values else None,
                       "sample_sd": sample_sd(values), "t_ci95": t_ci(values),
                       "mean_median_technical_sensitivity": statistics.mean(medians) if medians else None,
                       "wall_sec_median": statistics.median(walls) if walls else None,
                       "peak_mem_mb_max": max(peaks) if peaks else None,
                       "n_technical_records": sum(row["n_technical_records"] for row in items),
                       "seed_values": ";".join(f"{s}:{by_seed[s]['value']:.17g}" for s in SEEDS if s in by_seed),
                       "canonical_keys": ";".join(f"{r['task']}|{r['model']}|{r['strategy']}|{r['split']}|{r['seed']}|{r['actual_n']}"
                                                  for r in sorted(items, key=lambda x: x["seed"])),
                       "low_signal_descriptive_only": False, "_by_seed": by_seed})
    return points


def low_signal_map(points):
    output = {}
    for task in GRID:
        for split in ("random", "family"):
            eligible = [p for p in points if p["task"] == task and p["split"] == split and p["eligible"]]
            floor = MIN_SIGNAL.get(task)
            peak = max((p["mean"] for p in eligible), default=None)
            low = floor is not None and (peak is None or peak < floor)
            output[(task, split)] = {"low_signal": low, "curve_peak": peak, "floor": floor}
    for point in points:
        point["low_signal_descriptive_only"] = output[(point["task"], point["split"])]["low_signal"]
    return output


def percentile(values, probability):
    values = sorted(values)
    if not values:
        return None
    h = (len(values) - 1) * probability
    lo, hi = math.floor(h), math.ceil(h)
    return values[lo] + (h - lo) * (values[hi] - values[lo])


def analyze_targets(points, low):
    eligible = [p for p in points if p["eligible"]]
    references = sorted((p for p in eligible if (p["model"], p["strategy"]) == REFERENCE),
                        key=lambda p: (p["task"], p["split"], p["actual_n"]))
    candidates, reaches, nsq_rows, crossings = [], [], [], []
    for ref in references:
        task, split, n_ref, q = ref["task"], ref["split"], ref["actual_n"], ref["mean"]
        curve = sorted((p for p in eligible if p["task"] == task and p["split"] == split
                        and (p["model"], p["strategy"]) == CANDIDATE), key=lambda p: p["actual_n"])
        reached = []
        for cand in curve:
            deltas = [cand["_by_seed"][s]["value"] - ref["_by_seed"][s]["value"] for s in SEEDS]
            row = {"task": task, "split": split, "metric": METRICS[task],
                   "reference_model": REFERENCE[0], "reference_strategy": REFERENCE[1],
                   "reference_actual_n": n_ref, "q": q, "candidate_model": CANDIDATE[0],
                   "candidate_strategy": CANDIDATE[1], "candidate_actual_n": cand["actual_n"],
                   "candidate_mean": cand["mean"], "paired_delta_mean": statistics.mean(deltas),
                   "paired_delta_sample_sd": sample_sd(deltas), "paired_delta_t_ci95": t_ci(deltas),
                   "paired_delta_seed17": deltas[0], "paired_delta_seed29": deltas[1],
                   "paired_delta_seed43": deltas[2], "reaches_q": cand["mean"] >= q,
                   "near_match_abs_delta_le_0_02_descriptive_only": abs(statistics.mean(deltas)) <= 0.02,
                   "statistical_equivalence_claimed": False,
                   "low_signal_descriptive_only": low[(task, split)]["low_signal"],
                   "reference_lr": ARMS[REFERENCE]["lr"], "candidate_lr": ARMS[CANDIDATE]["lr"]}
            candidates.append(row)
            if row["reaches_q"]:
                reached.append(cand["actual_n"])
                reaches.append(row.copy())
        point_n = min(reached) if reached else None
        boot_values, boot_missing = [], 0
        for indices in itertools.product(range(3), repeat=3):
            ref_values = [ref["_by_seed"][s]["value"] for s in SEEDS]
            q_boot = statistics.mean(ref_values[i] for i in indices)
            hit = None
            for cand in curve:
                values = [cand["_by_seed"][s]["value"] for s in SEEDS]
                if statistics.mean(values[i] for i in indices) >= q_boot:
                    hit = cand["actual_n"]
                    break
            if hit is None:
                boot_missing += 1
            else:
                boot_values.append(hit)
        lower = percentile(boot_values, 0.025)
        upper = percentile(boot_values, 0.975) if boot_missing == 0 else None
        nsq_rows.append({"task": task, "split": split, "metric": METRICS[task],
                         "reference_model": REFERENCE[0], "reference_strategy": REFERENCE[1],
                         "reference_actual_n": n_ref, "q": q, "candidate_model": CANDIDATE[0],
                         "candidate_strategy": CANDIDATE[1], "N_s_q": point_n,
                         "label_ratio_N_s_over_n_ref": point_n / n_ref if point_n is not None else None,
                         "label_saving_fold_n_ref_over_N_s": n_ref / point_n if point_n is not None else None,
                         "all_reaching_actual_n": ";".join(map(str, reached)),
                         "status": "reached" if reached else "not_reached_within_observed_actual_n",
                         "bootstrap_design": "exact paired seed resampling; all 27 index tuples",
                         "bootstrap_N_s_p02_5": lower, "bootstrap_N_s_p97_5": upper,
                         "bootstrap_not_reached_fraction": boot_missing / 27,
                         "bootstrap_right_censored_upper": boot_missing > 0,
                         "bootstrap_label_ratio_p02_5": lower / n_ref if lower is not None else None,
                         "bootstrap_label_ratio_p97_5": upper / n_ref if upper is not None else None,
                         "low_signal_descriptive_only": low[(task, split)]["low_signal"],
                         "statistical_equivalence_claimed": False})
        for cand in curve:
            delta = cand["mean"] - q
            if abs(delta) <= 1e-15:
                crossings.append({"task": task, "split": split,
                                  "reference_model": REFERENCE[0], "reference_strategy": REFERENCE[1],
                                  "reference_actual_n": n_ref, "q": q,
                                  "candidate_model": CANDIDATE[0], "candidate_strategy": CANDIDATE[1],
                                  "crossing_type": "exact_observed_mean_hit", "actual_n_left": cand["actual_n"],
                                  "actual_n_right": cand["actual_n"], "interpolated_actual_n": cand["actual_n"],
                                  "delta_left": delta, "delta_right": delta,
                                  "low_signal_descriptive_only": low[(task, split)]["low_signal"]})
        for left, right in zip(curve, curve[1:]):
            d0, d1 = left["mean"] - q, right["mean"] - q
            if d0 < 0 < d1 or d0 > 0 > d1:
                n0, n1 = left["actual_n"], right["actual_n"]
                crossings.append({"task": task, "split": split,
                                  "reference_model": REFERENCE[0], "reference_strategy": REFERENCE[1],
                                  "reference_actual_n": n_ref, "q": q,
                                  "candidate_model": CANDIDATE[0], "candidate_strategy": CANDIDATE[1],
                                  "crossing_type": "adjacent_mean_sign_change", "actual_n_left": n0,
                                  "actual_n_right": n1,
                                  "interpolated_actual_n": n0 + (-d0) * (n1 - n0) / (d1 - d0),
                                  "delta_left": d0, "delta_right": d1,
                                  "low_signal_descriptive_only": low[(task, split)]["low_signal"]})
    return candidates, reaches, nsq_rows, crossings


def verify_canonical_outputs(out: Path, expected_counts):
    tables = {name: read_csv(out / name) for name in CANONICAL_FILES}
    for name, count in expected_counts.items():
        if len(tables[name]) != count:
            raise PipelineError(f"output read-back count mismatch: {name}: {len(tables[name])} != {count}")
    canonical = tables["canonical_seed_values.csv"]
    curves = tables["curve_points.csv"]
    by_group = defaultdict(list)
    for row in canonical:
        by_group[(row["task"], row["model"], row["strategy"], row["split"], row["actual_n"])].append(row)
    for row in curves:
        key = (row["task"], row["model"], row["strategy"], row["split"], row["actual_n"])
        values = [float(item["value"]) for item in by_group[key]]
        if len(values) != 3 or not close(statistics.mean(values), row["mean"]):
            raise PipelineError(f"cross-file curve mean mismatch: {key}")
        expected_ci = t_ci(values)
        if not close(expected_ci, row["t_ci95"]):
            raise PipelineError(f"cross-file three-seed t interval mismatch: {key}")
        if row["low_signal_descriptive_only"] not in ("True", "False"):
            raise PipelineError(f"missing per-cell low-signal flag: {key}")
    for name in ("all_candidate_matches.csv", "all_reach_candidates.csv", "nsq_by_target.csv", "crossing_intervals.csv"):
        for row in tables[name]:
            if ((row["reference_model"], row["reference_strategy"]) != REFERENCE or
                    (row["candidate_model"], row["candidate_strategy"]) != CANDIDATE):
                raise PipelineError(f"wrong reference/candidate in {name}")
            if name != "crossing_intervals.csv" and row["statistical_equivalence_claimed"] != "False":
                raise PipelineError(f"equivalence claim forbidden: {name}")
    degradation = [row for row in canonical if row["task"] == "degradation" and row["requested_n_values"] == "2000"]
    if len(degradation) != 12 or {(row["split"], int(row["actual_n"])) for row in degradation} != {("random", 1552), ("family", 1680)}:
        raise PipelineError("degradation requested_n/actual_n cap read-back failed")
    if any(row["task"] == "noncoding-rna-family" and row["split"] == "family" for row in canonical + curves):
        raise PipelineError("ncRNA family must remain empty")
    return tables


def run_canonical(cells, out: Path, jobs_path: Path = None, ledger_path: Path = None):
    if len(cells) != 426 or not all(ready(cell) for cell in cells):
        raise PipelineError("canonical requires 426 formal results with latest ledger=done")
    proof_details = {cell["rid"]: validate_proof(cell, Path(cell.get("proof_root", ""))) for cell in cells}
    rejected = [rid for rid, (ok, _, _) in proof_details.items() if not ok]
    if rejected:
        raise PipelineError(f"canonical requires 426 independent proofs; first rejected: {rejected[0]}")
    canonical, duplicates = canonicalize(cells)
    points = make_curve_points(canonical)
    low = low_signal_map(points)
    candidates, reaches, nsq, crossings = analyze_targets(points, low)
    public_points = [{key: value for key, value in point.items() if not key.startswith("_")} for point in points]
    outputs = {"canonical_seed_values.csv": canonical, "actual_n_duplicate_audit.csv": duplicates,
               "curve_points.csv": public_points, "all_candidate_matches.csv": candidates,
               "all_reach_candidates.csv": reaches, "nsq_by_target.csv": nsq,
               "crossing_intervals.csv": crossings}
    for name, rows in outputs.items():
        write_csv(out / name, rows, fields=list(rows[0]) if rows else EMPTY_FIELDS.get(name))
    counts = {name: len(rows) for name, rows in outputs.items()}
    tables = verify_canonical_outputs(out, counts)
    summary = {
        "schema": SCHEMA, "analysis": "exploratory_approximate_matching_not_statistical_equivalence",
        "status": "canonical_complete_only_after_426_independent_proofs", "proof_accepted": 426,
        "formal_results": 426, "result_is_not_proof": True, "reference": "mega-full", "candidate": "giga-lora",
        "seeds": list(SEEDS), "student_t_0_975_df2": T_CRIT_DF2, "paired_bootstrap_resamples": 27,
        "counts": counts, "ncRNA_family_design": [],
        "degradation_caps": [{"split": split, "requested_n": 2000, "actual_n": actual}
                             for (_, split, _), actual in sorted(CAP.items())],
        "low_signal_by_task_split": {f"{task}|{split}": value for (task, split), value in sorted(low.items())},
        "source_jobs": {"path": str(jobs_path), "sha256": sha256(jobs_path)} if jobs_path else None,
        "source_ledger": {"path": str(ledger_path), "sha256": sha256(ledger_path)} if ledger_path else None,
        "source_result_sha256": {cell["rid"]: sha256(cell["result_path"]) for cell in cells},
        "proof_artifact_sha256": {rid: detail[2]["artifact_sha256"] for rid, detail in proof_details.items()},
        "artifact_sha256": {name: sha256(out / name) for name in CANONICAL_FILES},
        "read_back_and_cross_file_checks_pass": True,
        "claim_boundaries": ["CI covering zero is not statistical equivalence.",
                             "Low-signal cells are descriptive only; no scaling or stable-trend claim.",
                             "actual_n is used for curves; requested_n and degradation caps remain explicit.",
                             "Figure/manuscript release is a separate, unreleased gate."],
    }
    if len(tables["curve_points.csv"]) != 142:
        raise PipelineError("complete E1 canonical analysis must contain 142 eligible curve points")
    write_json(out / "analysis_summary.json", summary)
    return summary


def fixture_predictions(task, role):
    import numpy as np
    better = role == "candidate"
    if task == "noncoding-rna-family":
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        pred = np.full((4, 2), 0.1)
        pred[np.arange(4), y if better else np.array([0, 1, 0, 1])] = 0.9
        arrays = {"y_true": y, "y_pred": pred, "sequence_index": np.arange(4, dtype=np.int32),
                  "prediction_schema": np.array("per_sequence_class_probability")}
        n_test = 4
    elif task == "crispr-off-target":
        y = np.zeros(20, dtype=np.int64); y[-1] = 1
        positive_score = 0.5
        negative_scores = np.linspace(0.55, 0.95, 19) if not better else np.array(
            [0.9] * 5 + [0.1] * 14)
        scores = np.concatenate((negative_scores, [positive_score]))
        arrays = {"y_true": y, "y_pred": np.column_stack((1 - scores, scores)),
                  "sequence_index": np.arange(20, dtype=np.int32),
                  "prediction_schema": np.array("per_sequence_class_probability")}
        n_test = 20
    elif task == "modification":
        n_test = 4
        y = np.zeros((n_test, 12), dtype=np.int8)
        y[::2, 7] = 1
        scores = np.zeros((n_test, 12), dtype=float)
        scores[:, 7] = y[:, 7] if better else 1 - y[:, 7]
        arrays = {"y_true": y.reshape(-1), "y_pred": scores.reshape(-1),
                  "sequence_index": np.repeat(np.arange(n_test, dtype=np.int32), 12),
                  "target_index": np.tile(np.arange(12, dtype=np.int32), n_test),
                  "prediction_schema": np.array("per_sequence_per_modification_probability")}
    elif task in ("mrl", "degradation", "ssi"):
        n_test = 4 if task == "mrl" else 2
        y = np.array([0., 1., 2., 3.])
        sequence = np.arange(4, dtype=np.int32) if task == "mrl" else np.repeat(np.arange(2, dtype=np.int32), 2)
        arrays = {"y_true": y, "y_pred": y if better else 3 - y, "sequence_index": sequence,
                  "prediction_schema": np.array("per_sequence_scalar" if task == "mrl" else "per_base_scalar")}
    elif task == "spliceai":
        n_test = 3
        y = np.arange(3, dtype=np.int64)
        pred = np.zeros(3, dtype=np.int64) if better else (y + 1) % 3
        arrays = {"y_true": y, "y_pred": pred, "sequence_index": np.arange(3, dtype=np.int32),
                  "prediction_schema": np.array("per_base_class_probability")}
    else:
        n_test = 2
        y = np.array([1, 1], dtype=np.int8)
        pred = np.array([0.6, 0.6]) if better else np.array([0.4, 0.4])
        arrays = {"y_true": y, "y_pred": pred, "sequence_index": np.arange(2, dtype=np.int32),
                  "base_i": np.zeros(2, dtype=np.int16), "base_j": np.ones(2, dtype=np.int16),
                  "prediction_schema": np.array("pair_union_predictions_true_negatives_omitted")}
    details = {"n_predictions": int(len(arrays["y_true"]))}
    if task == "secondary-structure":
        details["threshold"] = 0.5
    value = recompute_proof_metric(task, arrays, details, n_test)
    return value, arrays, n_test, details


def make_fixture(root: Path):
    import numpy as np
    jobs, ledger = [], []
    results = root / "results"
    proofs = root / "proofs"
    for key, exp in expected_grid().items():
        rid = f"synthetic_{exp['role']}_{exp['task']}_{exp['split']}_s{exp['seed']}_n{exp['requested_n']}"
        directory = results / rid
        directory.mkdir(parents=True)
        value, arrays, n_test, prediction_details = fixture_predictions(exp["task"], exp["role"])
        job = {"rid": rid, "model": exp["model"], "strategy": exp["strategy"], "task": exp["task"],
               "split": exp["split"], "seed": exp["seed"], "n_train": exp["requested_n"],
               "requested_n": exp["requested_n"], "lr": exp["lr"], "protocol": "bestval_v1",
               "result_path": str(directory / "result.json")}
        result = dict(job, run_id=rid, n_train=exp["actual_n"], value=value, metric=exp["metric"],
                      status="CONVERGED", smoke=False, n_test=n_test, wall_sec=10.0, peak_mem_mb=100.0)
        secondary = recompute_proof_secondary(exp["task"], arrays)
        if secondary is not None:
            result[secondary[0]] = secondary[1]
        (directory / "result.json").write_text(json.dumps(result) + "\n")
        jobs.append(job)
        ledger.append({"run_id": rid, "status": "done", "value": value, "n_train": exp["actual_n"]})
        proof_dir = proofs / rid
        proof_dir.mkdir(parents=True)
        np.savez_compressed(proof_dir / "per_sample_test_predictions.npz", **arrays)
        manifest = {"n_rows": n_test, "rows": [{"sequence_index": i} for i in range(n_test)]}
        (proof_dir / "test_manifest.json").write_text(json.dumps(manifest) + "\n")
        summary = {"pass": True, "run_id": rid, "model": exp["model"], "strategy": exp["strategy"],
                   "task": exp["task"], "split": exp["split"], "seed": exp["seed"], "protocol": "bestval_v1",
                   "lr": exp["lr"], "source_metric": value, "independent_metric": value, "absolute_difference": 0.0,
                   "full_test_metric_match": True, "secondary_metric_match": True, "split_evidence_ok": True,
                   "restored_tensor_match": True, "plateau_class": "CONVERGED", "runtime_cuda": True,
                   "cuda_ok": True, "ledger_done": True, "trainable_match": True,
                   "n_train": exp["actual_n"], "n_test": n_test,
                   "prediction_file": str(proof_dir / "per_sample_test_predictions.npz"),
                   "test_manifest": str(proof_dir / "test_manifest.json"),
                   "details": prediction_details}
        if secondary is not None:
            summary.update(source_secondary=secondary[1], independent_secondary=secondary[1])
        (proof_dir / "evaluation_summary.json").write_text(json.dumps(summary) + "\n")
    jobs_path = root / "jobs.json"
    jobs_path.write_text(json.dumps(jobs) + "\n")
    ledger_path = root / "ledger.jsonl"
    ledger_path.write_text("".join(json.dumps(row) + "\n" for row in ledger))
    return jobs_path, ledger_path, proofs


def expect_reject(callback, contains=None):
    try:
        callback()
    except PipelineError as exc:
        if contains and contains not in str(exc):
            raise AssertionError(f"unexpected rejection: {exc}")
        return str(exc)
    raise AssertionError("invalid fixture was accepted")


def run_independent_math_checks():
    import numpy as np

    checks, details = {}, {}

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    expected_metrics = {
        "noncoding-rna-family": (0.5, 1.0), "crispr-off-target": (0.05, 1 / 6),
        "modification": (0.0, 1.0), "mrl": (-1.0, 1.0), "spliceai": (0.0, 1 / 6),
        "secondary-structure": (0.0, 1.0), "degradation": (-1.0, 1.0), "ssi": (-1.0, 1.0),
    }
    expected_secondary = {"crispr-off-target": (0.0, 14 / 19), "mrl": (5.0, 0.0),
                          "spliceai": (0.0, 1 / 3), "degradation": (math.sqrt(5), 0.0),
                          "ssi": (math.sqrt(5), 0.0)}
    metric_errors, secondary_errors = [], []
    for task, expected in expected_metrics.items():
        for role, target in zip(("reference", "candidate"), expected):
            value, arrays, n_test, prediction_details = fixture_predictions(task, role)
            recomputed = recompute_proof_metric(task, arrays, prediction_details, n_test)
            metric_errors.append(abs(recomputed - target))
            require(close(recomputed, target, 1e-12), f"known metric oracle failed: {task}/{role}")
            if task in expected_secondary:
                secondary = recompute_proof_secondary(task, arrays)
                secondary_target = expected_secondary[task][role == "candidate"]
                secondary_errors.append(abs(secondary[1] - secondary_target))
                require(close(secondary[1], secondary_target, 1e-12),
                        f"known secondary metric oracle failed: {task}/{role}")
    checks["independent_eight_task_metric_oracles"] = True
    checks["independent_secondary_metric_oracles"] = True
    details["metric_oracle_max_abs_error"] = max(metric_errors)
    details["secondary_metric_oracle_max_abs_error"] = max(secondary_errors)

    def curve(task, reference_values, candidate_values):
        canonical = []
        for arm, values_by_n in ((REFERENCE, {1000: reference_values}), (CANDIDATE, candidate_values)):
            for actual_n, values in values_by_n.items():
                for seed, value in zip(SEEDS, values):
                    canonical.append({"task": task, "model": arm[0], "strategy": arm[1], "split": "random",
                                      "seed": seed, "actual_n": actual_n, "metric": METRICS[task], "lr": ARMS[arm]["lr"],
                                      "value": value, "value_median_technical": value, "wall_sec": 10.0,
                                      "peak_mem_mb": 100.0, "n_technical_records": 1})
        return make_curve_points(canonical)

    points = curve("mrl", [10., 10., 10.], {1000: [11., 12., 13.]})
    low = low_signal_map(points)
    matches, _, _, _ = analyze_targets(points, low)
    delta = matches[0]
    expected_halfwidth = T_CRIT_DF2 / math.sqrt(3)
    require(delta["paired_delta_seed17"] == 1 and delta["paired_delta_seed29"] == 2 and
            delta["paired_delta_seed43"] == 3, "same-seed pairing failed")
    require(close(delta["paired_delta_sample_sd"], 1.0) and
            close(delta["paired_delta_t_ci95"], expected_halfwidth), "three-seed t interval failed")
    checks["independent_same_seed_pairing_and_df2_t"] = True
    details["known_delta_t_ci95"] = expected_halfwidth

    points = curve("mrl", [0., 0., 3.], {1000: [0., 3., 0.]})
    low = low_signal_map(points)
    _, _, nsq, crossings = analyze_targets(points, low)
    independent_missing = 0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                indices = (i, j, k)
                q = sum([0., 0., 3.][index] for index in indices) / 3
                candidate = sum([0., 3., 0.][index] for index in indices) / 3
                independent_missing += candidate < q
    require(independent_missing == 10, "independent bootstrap oracle failed")
    require(nsq[0]["bootstrap_not_reached_fraction"] == 10 / 27 and
            nsq[0]["bootstrap_N_s_p02_5"] == 1000 and nsq[0]["bootstrap_N_s_p97_5"] is None and
            nsq[0]["bootstrap_right_censored_upper"] is True, "paired bootstrap index/censoring failed")
    require(len(crossings) == 1 and crossings[0]["crossing_type"] == "exact_observed_mean_hit" and
            crossings[0]["interpolated_actual_n"] == 1000, "exact crossing failed")
    checks["independent_paired_bootstrap_27_and_right_censor"] = True
    details["paired_bootstrap_known_not_reached"] = "10/27"
    details["paired_bootstrap_index_tuples"] = [list(x) for x in itertools.product(range(3), repeat=3)]

    points = curve("mrl", [1., 1., 1.], {1000: [0., 0., 0.], 2000: [0., 0., 0.]})
    low = low_signal_map(points)
    _, _, nsq, _ = analyze_targets(points, low)
    require(nsq[0]["N_s_q"] is None and nsq[0]["status"] == "not_reached_within_observed_actual_n" and
            nsq[0]["label_ratio_N_s_over_n_ref"] is None and nsq[0]["bootstrap_not_reached_fraction"] == 1 and
            nsq[0]["bootstrap_N_s_p02_5"] is None and nsq[0]["bootstrap_N_s_p97_5"] is None,
            "unreached target was not right-censored")
    checks["independent_nsq_not_reached_never_numeric_imputed"] = True

    points = curve("ssi", [1., 1., 1.], {1000: [0.5] * 3, 1500: [1.] * 3,
                                        2000: [1.5] * 3, 2500: [0.75] * 3})
    low = low_signal_map(points)
    _, reaches, nsq, crossings = analyze_targets(points, low)
    exact = [row for row in crossings if row["crossing_type"] == "exact_observed_mean_hit"]
    changes = [row for row in crossings if row["crossing_type"] == "adjacent_mean_sign_change"]
    expected_interpolation = 2000 + 0.5 * 500 / 0.75
    require(len(exact) == 1 and exact[0]["actual_n_left"] == 1500 and len(changes) == 1 and
            changes[0]["actual_n_left"] == 2000 and changes[0]["actual_n_right"] == 2500 and
            close(changes[0]["interpolated_actual_n"], expected_interpolation), "crossing enumeration failed")
    require(nsq[0]["N_s_q"] == 1500 and nsq[0]["all_reaching_actual_n"] == "1500;2000" and
            len(reaches) == 2, "first-observed N_s(q) or all-reaching list failed")
    checks["independent_exact_sign_change_and_first_reached"] = True
    details["known_sign_change_interpolation"] = expected_interpolation

    low_points = curve("crispr-off-target", [0.1] * 3, {1000: [0.1] * 3})
    family_points = curve("crispr-off-target", [0.1] * 3, {1000: [0.3] * 3})
    for point in family_points:
        point["split"] = "family"
    splice_points = curve("spliceai", [0.1] * 3, {1000: [MIN_SIGNAL["spliceai"]] * 3})
    low = low_signal_map(low_points + family_points + splice_points)
    require(low[("crispr-off-target", "random")]["low_signal"] is True and
            low[("crispr-off-target", "family")]["low_signal"] is False and
            low[("spliceai", "random")]["low_signal"] is False,
            "low-signal flag leaked across splits or used a non-strict threshold")
    checks["independent_low_signal_per_task_split_strict_floor"] = True

    duplicate_rows = []
    for requested_n, value, wall, peak in ((1000, 1.0, 10.0, 100.0), (2000, 3.0, 20.0, 200.0)):
        duplicate_rows.append({"rid": str(requested_n),
                               "expected": {"task": "mrl", "model": REFERENCE[0], "strategy": REFERENCE[1],
                                            "split": "random", "seed": 17, "actual_n": 1552,
                                            "requested_n": requested_n, "lr": 1e-5, "metric": "Pearson r"},
                               "result": {"value": value, "wall_sec": wall, "peak_mem_mb": peak}})
    canonical, duplicates = canonicalize(duplicate_rows)
    require(len(canonical) == 1 and len(duplicates) == 1 and canonical[0]["value"] == 2 and
            canonical[0]["requested_n_values"] == "1000;2000" and canonical[0]["wall_sec"] == 15 and
            canonical[0]["peak_mem_mb"] == 200, "actual_n technical-repeat aggregation failed")
    require(expected_grid()[("reference", "degradation", "random", 17, 2000)]["actual_n"] == 1552 and
            expected_grid()[("reference", "degradation", "family", 17, 2000)]["actual_n"] == 1680,
            "degradation requested/actual cap failed")
    checks["independent_actual_n_duplicates_and_cap"] = True

    import importlib.util
    import pandas as pd
    builder_path = Path(__file__).resolve().with_name("build_conclusion4_twoarm.py")
    spec = importlib.util.spec_from_file_location("conclusion4_twoarm_preflight", builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    frame = pd.DataFrame([
        {"task": "mrl", "split": "random", "reference_model": REFERENCE[0], "reference_strategy": REFERENCE[1],
         "candidate_model": CANDIDATE[0], "candidate_strategy": CANDIDATE[1]},
        {"task": "mrl", "split": "random", "reference_model": "RiNALMo-micro", "reference_strategy": "full",
         "candidate_model": CANDIDATE[0], "candidate_strategy": CANDIDATE[1]},
    ])
    selected = builder.filter_crossings(frame, "mrl", "random", REFERENCE, CANDIDATE)
    require(len(selected) == 1 and selected.iloc[0]["reference_model"] == REFERENCE[0],
            "two-arm crossing reference filter failed")
    for invalid in (frame.drop(columns=["reference_model", "reference_strategy"]),
                    frame.drop(columns=["reference_model"])):
        try:
            builder.filter_crossings(invalid, "mrl", "random", REFERENCE, CANDIDATE)
        except ValueError:
            continue
        raise AssertionError("E1 crossings without complete reference identity were accepted")
    checks["twoarm_builder_reference_identity_fail_closed"] = True
    checks["twoarm_builder_no_hardcoded_v209_source"] = "v209" not in builder.source_footnote("synthetic")
    return checks, details


def run_preflight(report_path: Path):
    checks, math_details = run_independent_math_checks()
    queue_path = Path(__file__).resolve().parents[1] / "e1_queue_status.json"
    queue = read_json(queue_path)
    counts = queue["global_counts"]
    checks["historical_snapshot_cross_file"] = (
        queue["total_runs"] == 426 and
        counts["result_and_ledger_done"] == counts["mega_full_new_done"] + counts["giga_lora_done"] and
        counts["giga_lora_done"] == counts["giga_lora_new_crispr_done"] + counts["giga_lora_reused_ssp_done"] and
        counts["not_complete"] == queue["total_runs"] - counts["result_and_ledger_done"] and
        counts["not_complete"] == counts["no_record"] + counts["pending"] + counts["ledger_running"] and
        f"{counts['result_and_ledger_done']}/426" in queue["acceptance_rounds"][0] and
        queue["first_new_giga"]["independent_proof_passed"] is True and
        queue["acceptance_rounds"][1].endswith("not started in this round."))
    with tempfile.TemporaryDirectory(prefix="e1_synthetic_preflight_") as temporary:
        base = Path(temporary)
        jobs_path, ledger_path, proofs = make_fixture(base)
        cells = load_cells(jobs_path, ledger_path)
        plan = build_plan(cells, jobs_path, ledger_path, proofs, Path("/synthetic/evaluate_main_checkpoint.py"), "cuda:0")
        checks["forward_426_plan_and_proof"] = plan["all_426_proof_pass"] and plan["status_counts"]["proof_accepted"] == 426
        write_json(base / "plan.json", plan)
        write_json(base / "plan_repeat.json", build_plan(
            cells, jobs_path, ledger_path, proofs, Path("/synthetic/evaluate_main_checkpoint.py"), "cuda:0"))
        checks["deterministic_plan_readback"] = (base / "plan.json").read_bytes() == (base / "plan_repeat.json").read_bytes()
        report = build_proof_report(cells, proofs, jobs_path, ledger_path)
        write_json(base / "proof_acceptance.json", report)
        checks["proof_report_readback"] = read_json(base / "proof_acceptance.json")["pass"] is True
        accepted = next(row for row in report["rows"] if row["pass"])
        bound_cell = next(cell for cell in cells if cell["rid"] == accepted["run_id"])
        checks["proof_result_ledger_sha_binding"] = (
            report["source_jobs"]["sha256"] == sha256(jobs_path) and
            report["source_ledger"]["sha256"] == sha256(ledger_path) and
            accepted["detail"]["result_sha256"] == sha256(bound_cell["result_path"]) and
            accepted["detail"]["ledger_row_sha256"] == json_sha256(bound_cell["ledger"]) and
            set(accepted["detail"]["artifact_sha256"]) == set(PROOF_FILES) and
            accepted["detail"]["npz_metric_independently_recomputed"] is True)
        for cell in cells:
            cell["proof_root"] = str(proofs)
        summary = run_canonical(cells, base / "canonical", jobs_path, ledger_path)
        checks["forward_canonical_counts"] = summary["counts"]["canonical_seed_values.csv"] == 426 and summary["counts"]["curve_points.csv"] == 142
        curves = read_csv(base / "canonical/curve_points.csv")
        checks["cap_preserved"] = {(row["split"], row["actual_n"]) for row in curves if row["task"] == "degradation"} == {("random", "1000"), ("random", "1500"), ("random", "1552"), ("family", "1000"), ("family", "1500"), ("family", "1680")}
        checks["ncRNA_family_empty"] = not any(row["task"] == "noncoding-rna-family" and row["split"] == "family" for row in curves)
        checks["per_cell_low_signal"] = all(row["low_signal_descriptive_only"] == "True" for row in curves if row["task"] in MIN_SIGNAL) and all(row["low_signal_descriptive_only"] == "False" for row in curves if row["task"] == "mrl")
        crossings = read_csv(base / "canonical/crossing_intervals.csv")
        checks["reference_candidate_locked"] = all(row["reference_model"] == REFERENCE[0] and row["candidate_model"] == CANDIDATE[0] for row in crossings)

        missing = base / "missing"
        missing.mkdir()
        m_jobs, m_ledger, m_proofs = make_fixture(missing)
        first = read_json(m_jobs)[0]
        Path(first["result_path"]).unlink()
        m_cells = load_cells(m_jobs, m_ledger)
        m_plan = build_plan(m_cells, m_jobs, m_ledger, m_proofs, Path("evaluator"), "cuda:0")
        checks["missing_cell_pending"] = m_plan["status_counts"]["upstream_pending"] == 1
        for cell in m_cells:
            cell["proof_root"] = str(m_proofs)
        checks["missing_cell_canonical_reject"] = bool(expect_reject(lambda: run_canonical(m_cells, missing / "canonical"), "426"))

        duplicate = base / "duplicate.json"
        payload = read_json(jobs_path)
        payload.append(copy.deepcopy(payload[0]))
        duplicate.write_text(json.dumps(payload) + "\n")
        checks["duplicate_reject"] = bool(expect_reject(lambda: load_cells(duplicate, ledger_path), "duplicate"))

        wrong = base / "wrong_reference.json"
        payload = read_json(jobs_path)
        target = next(row for row in payload if row["model"] == REFERENCE[0])
        target["model"] = "RiNALMo-micro"
        wrong.write_text(json.dumps(payload) + "\n")
        checks["wrong_reference_reject"] = bool(expect_reject(lambda: load_cells(wrong, ledger_path), "wrong E1"))

        cap_result = Path(next(row for row in read_json(jobs_path)
                               if row["task"] == "degradation" and row["requested_n"] == 2000)["result_path"])
        cap_doc = read_json(cap_result)
        cap_doc["n_train"] = cap_doc["requested_n"]
        cap_result.write_text(json.dumps(cap_doc) + "\n")
        checks["wrong_cap_reject"] = bool(expect_reject(lambda: load_cells(jobs_path, ledger_path), "cap mismatch"))
        cap_doc["n_train"] = CAP[(cap_doc["task"], cap_doc["split"], cap_doc["requested_n"])]
        cap_result.write_text(json.dumps(cap_doc) + "\n")

        na_result = Path(read_json(jobs_path)[0]["result_path"])
        na_doc = read_json(na_result)
        original_value = na_doc["value"]
        na_doc["value"] = None
        na_result.write_text(json.dumps(na_doc) + "\n")
        checks["NA_reject_not_zero"] = bool(expect_reject(lambda: load_cells(jobs_path, ledger_path), "NA"))
        na_doc["value"] = original_value
        na_result.write_text(json.dumps(na_doc) + "\n")
        na_doc["status"] = "NOT_CONVERGED"
        na_result.write_text(json.dumps(na_doc) + "\n")
        checks["nonconverged_result_reject"] = bool(expect_reject(
            lambda: load_cells(jobs_path, ledger_path), "converged formal"))
        na_doc["status"] = "CONVERGED"
        na_result.write_text(json.dumps(na_doc) + "\n")

        tampered_summary = proof_paths(proofs, read_json(jobs_path)[0]["rid"])["evaluation_summary.json"]
        tampered = read_json(tampered_summary)
        tampered["source_metric"] += 1.0
        tampered_summary.write_text(json.dumps(tampered) + "\n")
        t_cells = load_cells(jobs_path, ledger_path)
        checks["proof_tamper_reject"] = not build_proof_report(t_cells, proofs)["pass"]
        tampered["source_metric"] -= 1.0
        tampered_summary.write_text(json.dumps(tampered) + "\n")
        tampered["lr"] = 0.5
        tampered_summary.write_text(json.dumps(tampered) + "\n")
        checks["proof_wrong_lr_reject"] = not build_proof_report(load_cells(jobs_path, ledger_path), proofs)["pass"]
        tampered["lr"] = next(job["lr"] for job in read_json(jobs_path) if job["rid"] == tampered["run_id"])
        tampered_summary.write_text(json.dumps(tampered) + "\n")

        npz_cell = next(cell for cell in load_cells(jobs_path, ledger_path)
                        if cell["expected"]["task"] == "crispr-off-target")
        secondary_summary_path = proof_paths(proofs, npz_cell["rid"])["evaluation_summary.json"]
        secondary_summary = read_json(secondary_summary_path)
        secondary_summary["independent_secondary"] += 0.1
        secondary_summary_path.write_text(json.dumps(secondary_summary) + "\n")
        checks["proof_secondary_tamper_reject"] = not build_proof_report(
            load_cells(jobs_path, ledger_path), proofs)["pass"]
        secondary_summary["independent_secondary"] -= 0.1
        secondary_summary_path.write_text(json.dumps(secondary_summary) + "\n")

        npz_path = proof_paths(proofs, npz_cell["rid"])["per_sample_test_predictions.npz"]
        npz_original = npz_path.read_bytes()
        import numpy as np
        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        arrays["y_pred"] = arrays["y_pred"][::-1].copy()
        np.savez_compressed(npz_path, **arrays)
        forged = build_proof_report(load_cells(jobs_path, ledger_path), proofs)
        forged_row = next(row for row in forged["rows"] if row["run_id"] == npz_cell["rid"])
        checks["forged_pass_summary_with_mismatched_npz_reject"] = (
            not forged["pass"] and not forged_row["pass"] and
            "NPZ metric" in forged_row["detail"].get("error", ""))
        npz_path.write_bytes(npz_original)

        manifest_path = proof_paths(proofs, npz_cell["rid"])["test_manifest.json"]
        manifest_original = manifest_path.read_bytes()
        manifest = read_json(manifest_path)
        manifest["rows"][0]["sequence_index"] = 1
        manifest_path.write_text(json.dumps(manifest) + "\n")
        checks["proof_manifest_index_tamper_reject"] = not build_proof_report(
            load_cells(jobs_path, ledger_path), proofs)["pass"]
        manifest_path.write_bytes(manifest_original)

        ledger_original = ledger_path.read_bytes()
        latest = dict(npz_cell["ledger"], status="running")
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(latest) + "\n")
        latest_cells = load_cells(jobs_path, ledger_path)
        latest_plan = build_plan(latest_cells, jobs_path, ledger_path, proofs, Path("evaluator"), "cuda:0")
        checks["latest_ledger_running_prevents_proof_acceptance"] = (
            not ready(next(cell for cell in latest_cells if cell["rid"] == npz_cell["rid"])) and
            latest_plan["status_counts"]["upstream_pending"] == 1 and not latest_plan["all_426_proof_pass"])
        ledger_path.write_bytes(ledger_original)

        ledger_doc = [json.loads(line) for line in ledger_path.read_text().splitlines()]
        ledger_doc[0]["value"] += 1.0
        ledger_path.write_text("".join(json.dumps(row) + "\n" for row in ledger_doc))
        checks["ledger_tamper_reject"] = bool(expect_reject(lambda: load_cells(jobs_path, ledger_path), "metric mismatch"))
    script_path = Path(__file__).resolve()
    builder_path = script_path.with_name("build_conclusion4_twoarm.py")
    contract_path = script_path.parents[2] / "交接文档/02_statistical_analysis_contract.md"
    document = {
        "schema": "e1_pipeline_preflight_v2_independent_audit", "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks, "n_checks": len(checks), "n_pass": sum(checks.values()),
        "independent_math_details": math_details,
        "synthetic_fixtures_only": True, "scientific_output_created": False,
        "training_or_evaluation_launched": False, "ssh_used": False, "E1_complete": False,
        "scope": "Offline deterministic proof planning/acceptance and canonical-analysis preflight; not E1 closure or release.",
        "independent_audit": {
            "date": "2026-11-26",
            "statistical_contract": {"path": "交接文档/02_statistical_analysis_contract.md",
                                     "sha256": sha256(contract_path)},
            "audited_scripts": {
                "最终投稿交付_20261124/scripts/e1_proof_canonical_20261125.py": sha256(script_path),
                "最终投稿交付_20261124/scripts/build_conclusion4_twoarm.py": sha256(builder_path)},
            "baseline_preflight": "FAIL: historical_snapshot_cross_file only; stale 159 assertion versus the 167/426 timestamped snapshot",
            "confirmed_defects_fixed": [
                "HIGH: summary-only proof acceptance did not recompute NPZ primary/secondary metrics or validate manifest indices; reproduced with result 0.07013000000000001 versus inconsistent synthetic NPZ AP 1.0 accepted.",
                "MEDIUM: proof acceptance reports lacked jobs/ledger/result/ledger-row hash binding; added fail-closed source and per-cell hashes.",
                "LOW: preflight hard-coded a stale 159/426 snapshot; replaced with internal arithmetic and cross-file checks."],
            "risk_after_fix": "MEDIUM residual provenance risk: offline acceptance now independently recomputes every task metric and binds artifact/result/ledger hashes, but checkpoint identity, CUDA execution, split evidence and trainable counts remain attestations from the frozen production evaluator; this is not a cryptographic defense against a fully malicious evaluator.",
            "build_conclusion4_twoarm": "No mathematical or arm-filtering defect confirmed. Reference/candidate filtering, partial/missing reference rejection, dynamic source footnote and two-arm low-signal calculation passed synthetic checks; no figure was generated.",
            "scientific_scope": "No real E1 result, canonical output, PPT, manuscript, spec or tasks content was created or changed."},
        "historical_snapshot": {"path": "最终投稿交付_20261124/e1_queue_status.json",
                                "sha256": sha256(queue_path), "as_of": queue["as_of"],
                                "result_and_ledger_done": queue["global_counts"]["result_and_ledger_done"],
                                "total_runs": queue["total_runs"],
                                "note": "Timestamped input contract only; not refreshed and not a live count."},
        "source_scripts": ["最终投稿交付_20261124/scripts/e1_gen_queue.py",
                           "交接文档/投稿证据链_20261113/label_efficiency_reanalysis.py",
                           "交接文档/投稿证据链_20261116/reproducibility_20261116/production_code/scripts/evaluate_main_checkpoint.py"],
        "validation_layers": {"source_data": "426 exact grid/RID/arm/LR/protocol, CONVERGED finite result, actual_n/cap, latest ledger and proof artifacts",
                              "independent_math": "Known-answer oracles for eight NPZ metrics, paired df=2 t CI, all 27 common-index bootstrap tuples, right censoring, exact/sign-change crossings, N_s(q), low signal and actual_n duplicates",
                              "output_readback": "JSON equality, CSV counts, per-cell low-signal, cap and empty-family checks",
                              "cross_file_consistency": "Curve means/t95 recomputed from canonical seed cells; all target tables locked to mega-full/giga-lora; proof/result/ledger SHA256 bound"},
    }
    write_json(report_path, document)
    print(json.dumps({"status": document["status"], "report": str(report_path), "checks": checks}, indent=2))
    if document["status"] != "PASS":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "accept-proof", "canonical"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--jobs", type=Path, required=True)
        cmd.add_argument("--ledger", type=Path, required=True)
        cmd.add_argument("--proof-root", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if name == "plan":
            cmd.add_argument("--evaluator", type=Path, default=Path("/home/cunyuliu/rna-ft-eval/scripts/evaluate_main_checkpoint.py"))
            cmd.add_argument("--device", default="cuda:0")
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        run_preflight(args.out)
        return
    cells = load_cells(args.jobs, args.ledger)
    if args.command == "plan":
        document = build_plan(cells, args.jobs, args.ledger, args.proof_root, args.evaluator, args.device)
        write_json(args.out, document)
        print(json.dumps({"out": str(args.out), "status_counts": document["status_counts"],
                          "all_426_proof_pass": document["all_426_proof_pass"]}, indent=2))
    elif args.command == "accept-proof":
        document = build_proof_report(cells, args.proof_root, args.jobs, args.ledger)
        write_json(args.out, document)
        print(json.dumps({"out": str(args.out), "n_pass": document["n_pass"], "pass": document["pass"]}, indent=2))
        if not document["pass"]:
            raise SystemExit(2)
    else:
        for cell in cells:
            cell["proof_root"] = str(args.proof_root)
        summary = run_canonical(cells, args.out, args.jobs, args.ledger)
        print(json.dumps({"out": str(args.out), "status": summary["status"], "counts": summary["counts"]}, indent=2))


if __name__ == "__main__":
    main()
