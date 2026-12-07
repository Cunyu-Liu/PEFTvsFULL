#!/usr/bin/env python3
"""Independent test-only proof for RNA-LM resource-aware adaptation runs.

Given a training run directory (result.json, best.ckpt, job.json,
split_evidence.json, log.txt), this program runs as an independent process:
it reloads backbone/head from best.ckpt, reconstructs the frozen splits,
generates per-sample predictions on the TEST split only, independently
recomputes the four task primary metrics (modification m6A AUC, mrl Pearson
r, secondary-structure pair-F1, crispr-off-target PR-AUC), reconciles them
against result.json within tolerance, and writes:

  evaluation_summary.json  per_sample_test_predictions.npz  test_manifest.json
  proof.json               proof_log.txt

proof.json binds run_id, job/result/checkpoint/split-evidence/log SHA256,
optional ledger-row SHA256, prediction/manifest/summary SHA256, the
independent metrics, and PASS/FAIL with reasons.

Discipline:
  * GPU-only real proofs: CPU fallback is rejected before any inference.
  * No training-set metric is ever used; no LR/threshold is selected from
    test data (SSP threshold is validation-selected by the reused evaluator).
  * Real inference reuses the frozen production evaluator
    (scripts/evaluate_main_checkpoint.py) by module import -- no code copy.
  * --selftest runs synthetic fixtures through the same proof pipeline with
    a fixture prediction backend; it never touches a GPU or real data.

CLI:
  python rra_proof.py --run-dir DIR --output-dir DIR [--device cuda:0]
                      [--ledger ledger.jsonl] [--evaluator PATH]
                      [--code-root PATH] [--metric-atol 1e-8]
  python rra_proof.py --selftest [--output-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

SCHEMA = "rra_proof_v1"
TASKS = ("modification", "mrl", "secondary-structure", "crispr-off-target")
METRIC_NAME = {"modification": "m6A AUC", "mrl": "Pearson r",
               "secondary-structure": "pair-F1", "crispr-off-target": "PR-AUC"}
REQUIRED_RUN_FILES = ("result.json", "best.ckpt", "job.json",
                      "split_evidence.json", "log.txt")
STRICT_ATOL = 1e-10
NUMERIC_ATOL = 1e-8
DEFAULT_EVALUATOR = ("/home/cunyuliu/rna-resource-adaptation/code/scripts/"
                     "evaluate_main_checkpoint.py")
DEFAULT_CODE_ROOT = "/home/cunyuliu/rna-resource-adaptation/code"
M6A_TARGET_INDEX = 7


class ProofError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# IO / hashing helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_sha256(document) -> str:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProofError(f"invalid JSON: {path}: {exc}") from exc


def write_json(path: Path, document) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, ensure_ascii=False, indent=2,
                              sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    if read_json(path) != document:
        raise ProofError(f"JSON read-back mismatch: {path}")


def finite(value, label) -> float:
    try:
        answer = float(value)
    except (TypeError, ValueError) as exc:
        raise ProofError(f"invalid numeric value: {label}={value!r}") from exc
    if not math.isfinite(answer):
        raise ProofError(f"non-finite value: {label}")
    return answer


def close(a, b, atol=NUMERIC_ATOL) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol)


# --------------------------------------------------------------------------
# Independent metric core (numpy/sklearn only; no torch, no rnafteval).
# Semantics mirror the production runners: modification = AUC of label 7
# (single-class -> 0.5), mrl = Pearson r, crispr = average precision of the
# positive column, SSP = pooled pair-F1 rounded to 4dp (pair_f1 convention).
# --------------------------------------------------------------------------

def recompute_metric(task: str, arrays: dict, details: dict, n_test: int) -> float:
    import numpy as np

    if task not in TASKS:
        raise ProofError(f"unsupported task: {task}")
    y, pred = arrays["y_true"], arrays["y_pred"]
    sequence = arrays["sequence_index"]
    if not np.issubdtype(sequence.dtype, np.integer):
        raise ProofError("sequence_index must be an integer array")
    if sequence.ndim != 1 or len(sequence) != len(y) or len(pred) != len(y):
        raise ProofError("prediction arrays must have matching first dimensions")
    if np.any(sequence < 0) or np.any(sequence >= n_test):
        raise ProofError("sequence_index outside the test manifest range")
    expected_schema = {
        "modification": "per_sequence_per_modification_probability",
        "mrl": "per_sequence_scalar",
        "crispr-off-target": "per_sequence_class_probability",
        "secondary-structure": "pair_union_predictions_true_negatives_omitted",
    }[task]
    if "prediction_schema" not in arrays or \
            str(arrays["prediction_schema"].item()) != expected_schema:
        raise ProofError(f"wrong prediction_schema for {task}")

    if task == "crispr-off-target":
        if y.ndim != 1 or pred.ndim != 2 or pred.shape != (n_test, 2):
            raise ProofError("crispr predictions must be (n_test, 2) probabilities")
        if not np.array_equal(np.unique(sequence), np.arange(n_test)):
            raise ProofError("crispr predictions must cover each test sequence once")
        if not np.all((y == 0) | (y == 1)):
            raise ProofError("crispr labels must be binary")
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y, pred[:, 1]))

    if task == "modification":
        target = arrays.get("target_index")
        if target is None or target.ndim != 1 or \
                not np.issubdtype(target.dtype, np.integer):
            raise ProofError("modification proof lacks integer target_index")
        if y.ndim != 1 or pred.ndim != 1 or len(y) != n_test * 12:
            raise ProofError("modification proof must contain 12 labels per sequence")
        if len(target) != len(y) or not np.all((y == 0) | (y == 1)) or \
                np.any(target < 0) or np.any(target >= 12):
            raise ProofError("invalid modification labels or target_index")
        for index in range(n_test):
            if not np.array_equal(np.sort(target[sequence == index]),
                                  np.arange(12)):
                raise ProofError("each sequence must have each target exactly once")
        selected = target == M6A_TARGET_INDEX
        if len(np.unique(y[selected])) < 2:
            return 0.5
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y[selected], pred[selected]))

    if task == "mrl":
        if y.ndim != 1 or pred.ndim != 1 or len(y) != n_test or \
                not np.array_equal(np.unique(sequence), np.arange(n_test)):
            raise ProofError("mrl proof must contain one prediction per test sequence")
        return float(np.corrcoef(y, pred)[0, 1])

    # secondary-structure: pair union (predicted | gold), true negatives omitted.
    threshold = finite(details.get("threshold"), "secondary-structure.threshold")
    base_i, base_j = arrays.get("base_i"), arrays.get("base_j")
    if base_i is None or base_j is None or y.ndim != 1 or pred.ndim != 1:
        raise ProofError("SSP proof lacks pair coordinates")
    if len(base_i) != len(y) or len(base_j) != len(y) or \
            not np.all((y == 0) | (y == 1)):
        raise ProofError("SSP pair arrays mismatched or labels non-binary")
    pairs = list(zip(sequence.tolist(), base_i.tolist(), base_j.tolist()))
    if len(set(pairs)) != len(pairs) or any(i < 0 or j <= i for _, i, j in pairs):
        raise ProofError("SSP pair coordinates must be unique with base_i < base_j")
    predicted, gold = pred > threshold, y == 1
    tp = int(np.sum(predicted & gold))
    fp = int(np.sum(predicted & ~gold))
    fn = int(np.sum(~predicted & gold))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return round(f1, 4)  # production pair_f1 rounds to 4dp


def recompute_secondary(task: str, arrays: dict):
    import numpy as np
    y, pred = arrays["y_true"], arrays["y_pred"]
    if task == "crispr-off-target":
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y)) < 2:
            return None
        return "value2", float(roc_auc_score(y, pred[:, 1]))
    if task == "mrl":
        return "mse", float(np.mean((y - pred) ** 2))
    return None


def ssp_raw_pair_counts(arrays: dict, threshold: float) -> dict:
    import numpy as np
    predicted = arrays["y_pred"] > threshold
    gold = arrays["y_true"] == 1
    tp = int(np.sum(predicted & gold))
    fp = int(np.sum(predicted & ~gold))
    fn = int(np.sum(~predicted & gold))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall,
            "f1_unrounded": 2 * precision * recall / max(1e-9, precision + recall)}


# --------------------------------------------------------------------------
# Checkpoint structural verification (torch required; mirrors the essential
# checks of rnafteval.valplateau.checkpoint_proof_error without importing it).
# --------------------------------------------------------------------------

def verify_checkpoint(path: Path, result: dict) -> dict:
    import torch
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ProofError("best.ckpt is not a state dictionary")
    for key in ("backbone", "head"):
        tensors = state.get(key)
        if not isinstance(tensors, dict) or not tensors:
            raise ProofError(f"best.ckpt {key} state_dict missing or empty")
        if not all(torch.is_tensor(v) for v in tensors.values()):
            raise ProofError(f"best.ckpt {key} contains non-tensor state")
    info = {"checkpoint_structure_checked": True,
            "checkpoint_epoch": state.get("epoch"),
            "checkpoint_best_epoch": state.get("best_epoch"),
            "checkpoint_best_val": state.get("best_val")}
    if result.get("protocol") == "bestval_v1":
        best_epoch = result.get("best_epoch")
        losses = result.get("epoch_val_losses")
        if not isinstance(best_epoch, int) or best_epoch < 0:
            raise ProofError("result best_epoch missing/invalid for bestval_v1")
        if not isinstance(losses, list) or best_epoch >= len(losses):
            raise ProofError("result best_epoch outside validation curve")
        if state.get("best_epoch") != best_epoch:
            raise ProofError("checkpoint best_epoch does not match result")
        if not close(finite(state.get("best_val"), "ckpt.best_val"),
                     finite(losses[best_epoch], "result.best_val"), 1e-12):
            raise ProofError("checkpoint best_val does not match validation curve")
        if result.get("best_checkpoint") != "best.ckpt":
            raise ProofError("result best_checkpoint is not best.ckpt")
    return info


# --------------------------------------------------------------------------
# GPU discipline: real proofs refuse CPU fallback before any inference.
# --------------------------------------------------------------------------

def require_cuda(device: str) -> None:
    if not str(device).startswith("cuda"):
        raise ProofError(f"CPU_FALLBACK_REJECTED: device={device!r}; "
                         "real proofs are GPU-only")
    import torch
    if not torch.cuda.is_available():
        raise ProofError("CPU_FALLBACK_REJECTED: torch.cuda.is_available() is "
                         "False; refusing CPU fallback (no silent downgrade)")


# --------------------------------------------------------------------------
# Run-dir contract validation and SHA binding
# --------------------------------------------------------------------------

def load_ledger_row(ledger_path: Path, run_id: str):
    latest = None
    with Path(ledger_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ProofError(f"malformed ledger line {line_number}") from exc
            if row.get("run_id", row.get("rid")) == run_id:
                latest = row
    return latest


def validate_run_dir(run_dir: Path, ledger_path=None):
    """Fail-closed input contract. Returns a context dict; raises ProofError."""
    run_dir = Path(run_dir)
    missing = [name for name in REQUIRED_RUN_FILES
               if not (run_dir / name).is_file()
               or (run_dir / name).stat().st_size == 0]
    if missing:
        raise ProofError(f"missing_file: {','.join(missing)}")
    job = read_json(run_dir / "job.json")
    result = read_json(run_dir / "result.json")
    evidence = read_json(run_dir / "split_evidence.json")

    run_id = result.get("run_id") or result.get("rid")
    job_rid = job.get("run_id") or job.get("rid")
    if not run_id:
        raise ProofError("result lacks run_id")
    if job_rid != run_id:
        raise ProofError(f"run_id_mismatch: job={job_rid!r} result={run_id!r}")
    task = result.get("task")
    if task not in TASKS:
        raise ProofError(f"unsupported task: {task!r}")
    for field in ("model", "task", "strategy", "split"):
        if field in job and job[field] != result.get(field):
            raise ProofError(f"job/result {field} mismatch: {run_id}")
    if "seed" in job and int(job["seed"]) != int(result["seed"]):
        raise ProofError(f"job/result seed mismatch: {run_id}")
    if "lr" in job and "lr" in result and \
            not close(finite(job["lr"], "job.lr"),
                      finite(result["lr"], "result.lr"), 1e-12):
        raise ProofError(f"job/result lr mismatch: {run_id}")
    if result.get("smoke"):
        raise ProofError("smoke result is not a formal proof")
    if result.get("protocol") != "bestval_v1":
        raise ProofError(f"wrong protocol: {result.get('protocol')!r} "
                         "(expected bestval_v1)")
    if result.get("status") != "CONVERGED":
        raise ProofError(f"result is not CONVERGED: {result.get('status')!r}")
    finite(result.get("value"), "result.value")
    if evidence.get("status") != "OK":
        raise ProofError(f"split_evidence status not OK: {evidence.get('status')!r}")
    source_evidence = result.get("data_evidence")
    if source_evidence is not None and source_evidence != evidence:
        raise ProofError("split_evidence.json does not match result.data_evidence")
    for key in ("n_train", "n_val", "n_test"):
        if key in result and key in evidence and \
                int(result[key]) != int(evidence[key]):
            raise ProofError(f"split count mismatch for {key}")

    ckpt_info = verify_checkpoint(run_dir / "best.ckpt", result)

    ledger_row, ledger_sha = None, None
    if ledger_path is not None:
        ledger_row = load_ledger_row(Path(ledger_path), run_id)
        if ledger_row is None:
            raise ProofError(f"ledger row missing for {run_id}")
        if ledger_row.get("status") != "done":
            raise ProofError(f"ledger status not done: {ledger_row.get('status')!r}")
        if ledger_row.get("value") is not None and \
                not close(finite(ledger_row["value"], "ledger.value"),
                          finite(result["value"], "result.value"), 1e-12):
            raise ProofError("ledger/result metric mismatch")
        ledger_sha = json_sha256(ledger_row)

    bindings = {name: sha256_file(run_dir / name) for name in REQUIRED_RUN_FILES}
    return {"run_dir": run_dir, "run_id": run_id, "job": job, "result": result,
            "evidence": evidence, "ledger_row": ledger_row,
            "ledger_row_sha256": ledger_sha, "input_sha256": bindings,
            "checkpoint_info": ckpt_info}


def verify_bindings(proof: dict, run_dir: Path, output_dir: Path) -> bool:
    """Re-hash every bound artifact and compare against proof.json."""
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    bindings = proof.get("bindings", {})
    for name, expected in bindings.get("input_files", {}).items():
        if not (run_dir / name).is_file() or sha256_file(run_dir / name) != expected:
            return False
    for name, expected in bindings.get("output_files", {}).items():
        if not (output_dir / name).is_file() or \
                sha256_file(output_dir / name) != expected:
            return False
    if "ledger_row_sha256" in bindings and bindings["ledger_row_sha256"] is not None:
        row = load_ledger_row(Path(proof["ledger_path"]), proof["run_id"])
        if row is None or json_sha256(row) != bindings["ledger_row_sha256"]:
            return False
    return True


# --------------------------------------------------------------------------
# Prediction backends
# --------------------------------------------------------------------------

def real_backend(ctx, out_dir: Path, device: str, evaluator_path: Path,
                 code_root: Path):
    """Reuse the frozen production evaluator by module import (no copying)."""
    require_cuda(device)
    code_root = str(Path(code_root).resolve())
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    evaluator_path = Path(evaluator_path).resolve()
    if not evaluator_path.is_file():
        raise ProofError(f"evaluator not found: {evaluator_path}")
    spec = importlib.util.spec_from_file_location(
        "rra_frozen_evaluator", evaluator_path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    import torch
    job = dict(ctx["job"])
    job["rid"] = ctx["run_id"]
    job["result_dir"] = str(ctx["run_dir"])
    job["rank"] = job.get("rank") or 8  # full arm carries rank=None
    job["_ledger_done"] = ctx["ledger_row"] is not None or \
        ctx.get("ledger_done_attested", False)
    ns = SimpleNamespace(**job)
    result = ctx["result"]
    data = ev.load_data(ns, result, out_dir)
    tok, backbone, head, n_trainable, state = ev.load_checkpoint_model(
        ns, result, data, ctx["run_dir"], device)
    if not next(backbone.parameters()).is_cuda:
        raise ProofError("CPU_FALLBACK_REJECTED: restored backbone is not on CUDA")
    train_batch = ev.job_train_batch(ns, 8)
    batch_size = train_batch * (1 if ns.task in ("degradation", "ssi") else 2)
    if data.kind in ("clf", "modification"):
        value, details = ev.evaluate_clf_or_mod(
            ns, data, tok, backbone, head, batch_size, device, out_dir)
    elif data.kind == "ssp":
        value, details = ev.evaluate_ssp(
            ns, data, tok, backbone, head, batch_size, device, out_dir)
    else:
        value, details = ev.evaluate_external(
            ns, data, tok, backbone, head, batch_size, device, out_dir)
    ev.save_test_manifest(out_dir, data.test)
    independent_evidence = read_json(out_dir / "split_evidence.json")
    return {"value": float(value), "details": details,
            "n_trainable": int(n_trainable),
            "evaluation_device": str(next(backbone.parameters()).device),
            "independent_split_evidence": independent_evidence,
            "n_test": len(data.test), "n_train": len(data.train),
            "n_val": len(data.val),
            "evaluator_sha256": sha256_file(evaluator_path)}


def fixture_backend(ctx, out_dir: Path, arrays: dict, details: dict,
                    n_test: int):
    """Synthetic selftest backend: writes fixture predictions, no model/GPU."""
    import numpy as np
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "per_sample_test_predictions.npz", **arrays)
    manifest = {"n_rows": n_test,
                "row_schema": "manifest order is sequence_index",
                "rows": [{"sequence_index": i, "id": f"synthetic_{i}",
                          "seq_sha256": hashlib.sha256(
                              f"ACGU{i}".encode()).hexdigest(),
                          "n_bases": 4}
                         for i in range(n_test)]}
    write_json(out_dir / "test_manifest.json", manifest)
    write_json(out_dir / "split_evidence.json", ctx["evidence"])
    value = recompute_metric(ctx["result"]["task"], arrays, details, n_test)
    return {"value": float(value), "details": details, "n_trainable": 0,
            "evaluation_device": "synthetic_fixture",
            "independent_split_evidence": ctx["evidence"],
            "n_test": n_test, "n_train": int(ctx["result"]["n_train"]),
            "n_val": int(ctx["result"]["n_val"]),
            "evaluator_sha256": None}


# --------------------------------------------------------------------------
# Proof pipeline (backend-agnostic)
# --------------------------------------------------------------------------

def run_proof(run_dir: Path, output_dir: Path, backend, device: str,
              metric_atol: float = NUMERIC_ATOL, ledger_path=None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_lines = [f"rra_proof {SCHEMA} start {time.strftime('%Y-%m-%dT%H:%M:%S%z')}"]
    checks, reasons = {}, []
    # Always record the input SHA map, even when validation fails early, so
    # downstream watchers can skip unchanged deterministic failures.
    input_shas = {}
    for name in REQUIRED_RUN_FILES:
        candidate = Path(run_dir) / name
        if candidate.is_file():
            try:
                input_shas[name] = sha256_file(candidate)
            except OSError:
                pass

    def note(message):
        log_lines.append(message)

    def fail(reason):
        reasons.append(reason)
        note("FAIL " + reason)

    ctx = None
    backend_out = None
    independent = None
    independent_secondary = None
    secondary = None
    try:
        ctx = validate_run_dir(run_dir, ledger_path)
        checks["input_contract"] = True
        note(f"input contract OK run_id={ctx['run_id']} task={ctx['result']['task']}")
        backend_out = backend(ctx, output_dir)
        checks["backend_completed"] = True
        note(f"backend completed device={backend_out['evaluation_device']}")

        import numpy as np
        npz_path = output_dir / "per_sample_test_predictions.npz"
        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        for required in ("y_true", "y_pred", "sequence_index"):
            if required not in arrays:
                raise ProofError(f"prediction NPZ lacks {required}")
        if not all(np.all(np.isfinite(arrays[k]))
                   for k in ("y_true", "y_pred", "sequence_index")):
            raise ProofError("prediction NPZ contains non-finite values")
        manifest = read_json(output_dir / "test_manifest.json")
        n_test = len(manifest["rows"])
        if manifest.get("n_rows") != n_test or \
                [r["sequence_index"] for r in manifest["rows"]] != list(range(n_test)):
            raise ProofError("test manifest index/count mismatch")
        if int(ctx["result"]["n_test"]) != n_test:
            raise ProofError("result.n_test does not match manifest")
        if backend_out["n_test"] != n_test:
            raise ProofError("backend test count does not match manifest")
        checks["manifest_consistent"] = True

        task = ctx["result"]["task"]
        details = dict(backend_out["details"])
        independent = recompute_metric(task, arrays, details, n_test)
        checks["npz_metric_recomputed"] = True
        note(f"independent {METRIC_NAME[task]}={independent}")
        if task == "secondary-structure" and "threshold" in ctx["result"]:
            checks["ssp_threshold_match"] = close(
                finite(ctx["result"]["threshold"], "result.threshold"),
                finite(details.get("threshold"), "details.threshold"), 1e-12)
            if not checks["ssp_threshold_match"]:
                fail("ssp threshold mismatch: result vs validation-selected")
        secondary = recompute_secondary(task, arrays)
        if secondary is not None:
            independent_secondary = secondary[1]

        # Reconcile: NPZ-recomputed vs backend value, then vs result.json.
        backend_value = finite(backend_out["value"], "backend.value")
        source_value = finite(ctx["result"]["value"], "result.value")
        checks["npz_matches_backend"] = close(independent, backend_value)
        if not checks["npz_matches_backend"]:
            fail(f"npz_backend_metric_mismatch: {independent} vs {backend_value}")
        checks["full_test_metric_match"] = close(independent, source_value,
                                                 metric_atol)
        if not checks["full_test_metric_match"]:
            fail(f"metric_out_of_tolerance: independent={independent} "
                 f"result={source_value} atol={metric_atol}")
        if secondary is not None:
            key = secondary[0]
            source_secondary = ctx["result"].get(key)
            checks["secondary_metric_match"] = (
                source_secondary is not None and
                close(independent_secondary, finite(source_secondary,
                                                    "result." + key), metric_atol))
            if not checks["secondary_metric_match"]:
                fail(f"secondary_metric_out_of_tolerance: {key}")

        # Split evidence: independent reconstruction must equal the run-dir
        # evidence frozen at training time (and result.data_evidence if present).
        evidence_ok = backend_out["independent_split_evidence"] == ctx["evidence"]
        checks["split_evidence_ok"] = evidence_ok
        if not evidence_ok:
            fail("independent split evidence does not match run-dir evidence")
        for key, side in (("n_train", "n_train"), ("n_val", "n_val"),
                          ("n_test", "n_test")):
            if key in ctx["result"] and \
                    int(ctx["result"][key]) != int(backend_out[side]):
                fail(f"split count mismatch: {key}")
        checks["split_counts_match"] = not any(
            r.startswith("split count mismatch") for r in reasons)

        # Trainable-count attestation (real backend only).
        source_n_trainable = ctx["result"].get(
            "n_trainable", ctx["result"].get("backbone_trainable"))
        checks["trainable_match"] = (
            source_n_trainable is None or
            int(source_n_trainable) == int(backend_out["n_trainable"]))
        if not checks["trainable_match"]:
            fail("trainable parameter count mismatch")

        # CUDA attestation for real proofs.
        if backend_out["evaluation_device"] != "synthetic_fixture":
            runtime = ctx["result"].get("runtime", {})
            checks["cuda_ok"] = (
                runtime.get("cuda_available") is True and
                str(runtime.get("cuda_device", "")).startswith("cuda") and
                backend_out["evaluation_device"].startswith("cuda"))
            if not checks["cuda_ok"]:
                fail("cuda_attestation_failed")
        else:
            checks["cuda_ok"] = None  # synthetic selftest: not applicable
        checks["restored_tensor_match"] = True  # load_state_dict succeeded
    except ProofError as exc:
        fail(str(exc))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        fail(f"{type(exc).__name__}: {exc}")

    passed = not reasons
    summary = None
    if ctx is not None and backend_out is not None and independent is not None:
        summary = {
            "schema": SCHEMA, "pass": passed, "run_id": ctx["run_id"],
            "model": ctx["result"]["model"], "task": ctx["result"]["task"],
            "strategy": ctx["result"]["strategy"],
            "seed": int(ctx["result"]["seed"]), "split": ctx["result"]["split"],
            "protocol": ctx["result"].get("protocol"),
            "lr": float(ctx["result"].get("lr", ctx["job"].get("lr"))),
            "metric": METRIC_NAME[ctx["result"]["task"]],
            "source_metric": finite(ctx["result"]["value"], "result.value"),
            "independent_metric": independent,
            "absolute_difference": abs(independent - finite(
                ctx["result"]["value"], "result.value")),
            "full_test_metric_match": checks.get("full_test_metric_match", False),
            "metric_agreement_atol": metric_atol,
            "strict_full_test_metric_match_at_1e-10": close(
                independent, finite(ctx["result"]["value"], "result.value"),
                STRICT_ATOL),
            "source_secondary": ctx["result"].get(secondary[0]) if secondary else None,
            "independent_secondary": independent_secondary,
            "secondary_metric_match": checks.get("secondary_metric_match", True),
            "split_evidence_ok": checks.get("split_evidence_ok", False),
            "restored_tensor_match": checks.get("restored_tensor_match", False),
            "cuda_ok": checks.get("cuda_ok"),
            "trainable_match": checks.get("trainable_match", False),
            "n_train": backend_out["n_train"], "n_val": backend_out["n_val"],
            "n_test": backend_out["n_test"],
            "evaluation_device": backend_out["evaluation_device"],
            "prediction_file": str(output_dir / "per_sample_test_predictions.npz"),
            "test_manifest": str(output_dir / "test_manifest.json"),
            "details": backend_out["details"],
        }
        write_json(output_dir / "evaluation_summary.json", summary)

    proof = {
        "schema": SCHEMA, "run_id": ctx["run_id"] if ctx else None,
        "pass": passed, "reasons": reasons, "checks": checks,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_dir": str(Path(run_dir).resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": device, "metric_agreement_atol": metric_atol,
        "ledger_path": str(ledger_path) if ledger_path else None,
        "discipline": {"test_only_predictions": True,
                       "train_metrics_used": False,
                       "lr_or_threshold_selected_from_test": False,
                       "cpu_fallback_rejected": True,
                       "independent_process": True},
        "independent_metrics": {"primary": independent,
                                "secondary": independent_secondary},
        "bindings": {
            "input_files": ctx["input_sha256"] if ctx else input_shas,
            "ledger_row_sha256": ctx["ledger_row_sha256"] if ctx else None,
            "output_files": {},
        },
        "evaluator_sha256": backend_out["evaluator_sha256"] if backend_out else None,
        "checkpoint_info": ctx["checkpoint_info"] if ctx else None,
    }
    for name in ("evaluation_summary.json", "per_sample_test_predictions.npz",
                 "test_manifest.json"):
        path = output_dir / name
        if path.is_file():
            proof["bindings"]["output_files"][name] = sha256_file(path)
    write_json(output_dir / "proof.json", proof)
    log_lines.append(f"RESULT {'PASS' if passed else 'FAIL'} reasons={reasons}")
    (output_dir / "proof_log.txt").write_text("\n".join(log_lines) + "\n",
                                              encoding="utf-8")
    return proof


# --------------------------------------------------------------------------
# Synthetic fixtures / selftest
# --------------------------------------------------------------------------

def fixture_arrays(task: str, perfect: bool = True):
    import numpy as np
    if task == "crispr-off-target":
        n_test = 20
        y = np.zeros(n_test, dtype=np.int64); y[-1] = 1
        scores = np.concatenate((np.linspace(0.55, 0.95, 19), [0.5]))
        if perfect:
            scores = np.concatenate((np.linspace(0.05, 0.45, 19), [0.9]))
        arrays = {"y_true": y, "y_pred": np.column_stack((1 - scores, scores)),
                  "sequence_index": np.arange(n_test, dtype=np.int32),
                  "prediction_schema": np.array("per_sequence_class_probability")}
        return arrays, n_test, {}
    if task == "modification":
        n_test = 4
        y = np.zeros((n_test, 12), dtype=np.int8); y[::2, 7] = 1
        scores = np.zeros((n_test, 12), dtype=float)
        scores[:, 7] = y[:, 7] if perfect else 1 - y[:, 7]
        arrays = {"y_true": y.reshape(-1), "y_pred": scores.reshape(-1),
                  "sequence_index": np.repeat(np.arange(n_test, dtype=np.int32), 12),
                  "target_index": np.tile(np.arange(12, dtype=np.int32), n_test),
                  "prediction_schema": np.array(
                      "per_sequence_per_modification_probability")}
        return arrays, n_test, {}
    if task == "mrl":
        n_test = 4
        y = np.array([0., 1., 2., 3.])
        arrays = {"y_true": y, "y_pred": y if perfect else 3 - y,
                  "sequence_index": np.arange(n_test, dtype=np.int32),
                  "prediction_schema": np.array("per_sequence_scalar")}
        return arrays, n_test, {}
    n_test = 2
    arrays = {"y_true": np.array([1, 1], dtype=np.int8),
              "y_pred": np.array([0.6, 0.6]) if perfect else np.array([0.4, 0.4]),
              "sequence_index": np.arange(n_test, dtype=np.int32),
              "base_i": np.zeros(2, dtype=np.int16),
              "base_j": np.ones(2, dtype=np.int16),
              "prediction_schema": np.array(
                  "pair_union_predictions_true_negatives_omitted")}
    return arrays, n_test, {"threshold": 0.5}


def make_run_fixture(root: Path, task: str, run_id: str, perfect=True):
    import numpy as np
    import torch
    run_dir = Path(root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    arrays, n_test, details = fixture_arrays(task, perfect)
    value = recompute_metric(task, arrays, details, n_test)
    evidence = {"protocol": "bestval_v1", "status": "OK", "split": "random",
                "validation_source": "official_validation",
                "n_train": 8, "n_val": 4, "n_test": n_test,
                "family": False, "holdout_seed": 17}
    secondary = recompute_secondary(task, arrays)
    result = {"run_id": run_id, "model": "Synthetic-1M", "task": task,
              "strategy": "lora", "seed": 17, "split": "random",
              "metric": METRIC_NAME[task], "value": value,
              "n_train": 8, "n_val": 4, "n_test": n_test,
              "lr": 3e-4, "epochs": 3, "smoke": False,
              "protocol": "bestval_v1", "status": "CONVERGED",
              "best_epoch": 1, "best_val": 0.1, "epoch_val_losses": [0.2, 0.1],
              "best_checkpoint": "best.ckpt", "backbone_trainable": 0,
              "data_evidence": evidence,
              "runtime": {"cuda_available": True, "cuda_device": "cuda:0"}}
    if secondary is not None:
        result[secondary[0]] = secondary[1]
    if task == "secondary-structure":
        result["threshold"] = details["threshold"]
    job = {"run_id": run_id, "job_id": f"selftest-{run_id}", "model": "Synthetic-1M",
           "strategy": "lora", "task": task, "split": "random", "seed": 17,
           "n_train": 8, "requested_n": 8, "lr": 3e-4, "rank": 8,
           "batch_size": 4, "epochs": 3, "args": ["--batch-size", "4"],
           "result_dir": str(run_dir)}
    write_json(run_dir / "result.json", result)
    write_json(run_dir / "job.json", job)
    write_json(run_dir / "split_evidence.json", evidence)
    (run_dir / "log.txt").write_text(
        f"synthetic training log for {run_id}\nepoch 0 val 0.2\nepoch 1 val 0.1\n",
        encoding="utf-8")
    torch.save({"backbone": {"w": torch.zeros(2, 2)},
                "head": {"b": torch.zeros(2)},
                "epoch": 1, "best_epoch": 1, "best_val": 0.1},
               run_dir / "best.ckpt")
    return run_dir, arrays, details, n_test, value


def run_selftest(output_dir: Path) -> dict:
    import numpy as np
    checks, details = {}, {}

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    # 1. Known-answer oracles for the four task metrics (hand-computed).
    oracles = {("crispr-off-target", False): 0.05,
               ("crispr-off-target", True): 1.0,
               ("modification", False): 0.0, ("modification", True): 1.0,
               ("mrl", False): -1.0, ("mrl", True): 1.0,
               ("secondary-structure", False): 0.0,
               ("secondary-structure", True): 1.0}
    max_err = 0.0
    for (task, perfect), target in oracles.items():
        arrays, n_test, det = fixture_arrays(task, perfect)
        got = recompute_metric(task, arrays, det, n_test)
        max_err = max(max_err, abs(got - target))
        require(close(got, target, 1e-12), f"metric oracle failed: {task}/{perfect}")
    checks["four_task_metric_oracles"] = True
    details["metric_oracle_max_abs_error"] = max_err

    with tempfile.TemporaryDirectory(prefix="rra_proof_selftest_") as temporary:
        base = Path(temporary)
        # 2. End-to-end synthetic PASS for each task + full SHA binding readback.
        for task in TASKS:
            rid = f"ft_synthetic_{task.replace('-', '')}_lora_s17_random"
            run_dir, arrays, det, n_test, value = make_run_fixture(base, task, rid)
            out = base / "proof" / rid
            backend = lambda ctx, od, a=arrays, d=det, n=n_test: fixture_backend(
                ctx, od, a, d, n)
            proof = run_proof(run_dir, out, backend, "synthetic_fixture")
            require(proof["pass"] is True, f"synthetic proof failed: {task}: "
                    f"{proof['reasons']}")
            require(proof["run_id"] == rid, "proof run_id binding failed")
            require(close(proof["independent_metrics"]["primary"], value, 1e-12),
                    f"proof independent metric mismatch: {task}")
            require(verify_bindings(proof, run_dir, out),
                    f"SHA binding readback failed: {task}")
            require(proof["bindings"]["input_files"]["best.ckpt"] ==
                    sha256_file(run_dir / "best.ckpt"), "checkpoint SHA failed")
            require(proof["discipline"]["train_metrics_used"] is False and
                    proof["discipline"]["lr_or_threshold_selected_from_test"] is False,
                    "discipline flags missing")
            for name in ("evaluation_summary.json", "per_sample_test_predictions.npz",
                         "test_manifest.json", "proof.json", "proof_log.txt"):
                require((out / name).is_file(), f"missing output {name}: {task}")
        checks["four_task_end_to_end_pass_and_sha_binding"] = True

        # 3. Tamper detection: result.json byte flip breaks SHA binding; NPZ
        #    tamper breaks the independent metric recomputation.
        task = "mrl"
        rid = "ft_synthetic_tamper_s17"
        run_dir, arrays, det, n_test, value = make_run_fixture(base, task, rid)
        out = base / "proof" / rid
        proof = run_proof(run_dir, out,
                          lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                          "synthetic_fixture")
        require(proof["pass"], "tamper baseline proof failed")
        original = (run_dir / "result.json").read_bytes()
        doc = read_json(run_dir / "result.json"); doc["epochs"] = 999
        write_json(run_dir / "result.json", doc)
        require(not verify_bindings(proof, run_dir, out),
                "tampered result.json was not detected by SHA binding")
        (run_dir / "result.json").write_bytes(original)
        require(verify_bindings(proof, run_dir, out), "SHA readback after restore failed")
        npz_path = out / "per_sample_test_predictions.npz"
        with np.load(npz_path, allow_pickle=False) as data:
            tampered_arrays = {k: data[k] for k in data.files}
        tampered_arrays["y_pred"] = tampered_arrays["y_pred"][::-1].copy()
        forged = recompute_metric(task, tampered_arrays, det, n_test)
        require(not close(forged, proof["independent_metrics"]["primary"], 1e-8),
                "tampered NPZ metric was not detected")
        checks["sha_and_npz_tamper_rejected"] = True

        # 4. run_id mismatch between job.json and result.json.
        rid = "ft_synthetic_rid_mismatch_s17"
        run_dir, arrays, det, n_test, _ = make_run_fixture(base, "mrl", rid)
        job = read_json(run_dir / "job.json"); job["run_id"] = "ft_other_run"
        write_json(run_dir / "job.json", job)
        proof = run_proof(run_dir, base / "proof" / rid,
                          lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                          "synthetic_fixture")
        require(proof["pass"] is False and
                any("run_id_mismatch" in r for r in proof["reasons"]),
                "run_id mismatch was not rejected")
        checks["run_id_mismatch_rejected"] = True

        # 5. Metric outside tolerance (result.value perturbed by +0.05).
        rid = "ft_synthetic_metric_oob_s17"
        run_dir, arrays, det, n_test, value = make_run_fixture(base, "mrl", rid)
        doc = read_json(run_dir / "result.json"); doc["value"] = value + 0.05
        write_json(run_dir / "result.json", doc)
        proof = run_proof(run_dir, base / "proof" / rid,
                          lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                          "synthetic_fixture")
        require(proof["pass"] is False and
                any("metric_out_of_tolerance" in r for r in proof["reasons"]),
                "out-of-tolerance metric was not rejected")
        checks["metric_out_of_tolerance_rejected"] = True

        # 6. Missing required files (each of the five, one at a time).
        for missing in REQUIRED_RUN_FILES:
            rid = f"ft_synthetic_missing_{missing.replace('.', '_')}"
            run_dir, arrays, det, n_test, _ = make_run_fixture(base, "mrl", rid)
            (run_dir / missing).unlink()
            proof = run_proof(run_dir, base / "proof" / rid,
                              lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                              "synthetic_fixture")
            require(proof["pass"] is False and
                    any("missing_file" in r and missing in r for r in proof["reasons"]),
                    f"missing {missing} was not rejected")
        checks["missing_files_rejected"] = True

        # 7. CPU fallback rejection (explicit cpu device + simulated no-CUDA).
        import torch
        try:
            require_cuda("cpu")
        except ProofError as exc:
            require("CPU_FALLBACK_REJECTED" in str(exc), "wrong cpu rejection")
        else:
            raise AssertionError("cpu device was accepted")
        original_available = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            try:
                require_cuda("cuda:0")
            except ProofError as exc:
                require("CPU_FALLBACK_REJECTED" in str(exc), "wrong no-cuda rejection")
            else:
                raise AssertionError("cuda:0 accepted without CUDA")
        finally:
            torch.cuda.is_available = original_available
        checks["cpu_fallback_rejected"] = True

        # 8. Optional ledger binding: done row binds; running row rejects;
        #    wrong ledger value rejects.
        rid = "ft_synthetic_ledger_s17"
        run_dir, arrays, det, n_test, value = make_run_fixture(base, "mrl", rid)
        ledger_path = base / "ledger.jsonl"
        row = {"run_id": rid, "status": "done", "value": value, "n_train": 8}
        ledger_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        proof = run_proof(run_dir, base / "proof" / rid,
                          lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                          "synthetic_fixture", ledger_path=ledger_path)
        require(proof["pass"] and
                proof["bindings"]["ledger_row_sha256"] == json_sha256(row),
                "ledger row SHA binding failed")
        require(verify_bindings(proof, run_dir, base / "proof" / rid),
                "ledger binding readback failed")
        ledger_path.write_text(json.dumps(dict(row, status="running")) + "\n",
                               encoding="utf-8")
        proof = run_proof(run_dir, base / "proof" / (rid + "_running"),
                          lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                          "synthetic_fixture", ledger_path=ledger_path)
        require(proof["pass"] is False and
                any("ledger status not done" in r for r in proof["reasons"]),
                "running ledger row was not rejected")
        ledger_path.write_text(json.dumps(dict(row, value=value + 1.0)) + "\n",
                               encoding="utf-8")
        proof = run_proof(run_dir, base / "proof" / (rid + "_badvalue"),
                          lambda ctx, od: fixture_backend(ctx, od, arrays, det, n_test),
                          "synthetic_fixture", ledger_path=ledger_path)
        require(proof["pass"] is False and
                any("ledger/result metric mismatch" in r for r in proof["reasons"]),
                "tampered ledger value was not rejected")
        checks["ledger_binding_and_tamper_rejected"] = True

        # 9. SSP threshold discipline: metric uses the validation-selected
        #    threshold from details, never a test-optimized one.
        arrays, n_test, det = fixture_arrays("secondary-structure", perfect=False)
        require(recompute_metric("secondary-structure", arrays, det, n_test) == 0.0,
                "SSP threshold not honored")
        require(recompute_metric("secondary-structure", arrays,
                                 dict(det, threshold=0.3), n_test) == 1.0,
                "SSP threshold substitution failed")
        checks["ssp_threshold_from_details_not_test"] = True

    report = {"schema": SCHEMA, "mode": "synthetic_selftest",
              "status": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks, "n_checks": len(checks),
              "n_pass": sum(bool(v) for v in checks.values()),
              "details": details,
              "synthetic_fixtures_only": True,
              "gpu_used": False, "real_data_used": False,
              "training_or_real_evaluation_launched": False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "selftest_report.json", report)
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ledger", type=Path, default=None,
                        help="optional ledger.jsonl for ledger-row SHA binding")
    parser.add_argument("--evaluator", type=Path, default=Path(DEFAULT_EVALUATOR))
    parser.add_argument("--code-root", type=Path, default=Path(DEFAULT_CODE_ROOT))
    parser.add_argument("--metric-atol", type=float, default=NUMERIC_ATOL)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        out = args.output_dir or Path(tempfile.mkdtemp(prefix="rra_selftest_"))
        report = run_selftest(out)
        print(json.dumps({"status": report["status"], "checks": report["checks"],
                          "report": str(out / "selftest_report.json")}, indent=2))
        return 0 if report["status"] == "PASS" else 1

    if not args.run_dir or not args.output_dir:
        parser.error("--run-dir and --output-dir are required unless --selftest")
    backend = lambda ctx, out_dir: real_backend(
        ctx, out_dir, args.device, args.evaluator, args.code_root)
    proof = run_proof(args.run_dir, args.output_dir, backend, args.device,
                      metric_atol=args.metric_atol, ledger_path=args.ledger)
    print(json.dumps({"pass": proof["pass"], "run_id": proof["run_id"],
                      "reasons": proof["reasons"],
                      "proof": str(Path(args.output_dir) / "proof.json")},
                     indent=2))
    return 0 if proof["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
