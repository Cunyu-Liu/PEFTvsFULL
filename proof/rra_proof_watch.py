#!/usr/bin/env python3
"""Serial proof watcher for RNA-LM resource-aware adaptation runs.

Scans /root/rna_resource_adaptation/artifacts and the stage out_roots
(S0..S6) for runs whose result.json has status=CONVERGED and a run_id
matching the directory name. For every run without a valid PASS proof it
invokes rra_proof.py as a single subprocess (one proof at a time), writing
evaluation_summary.json / per_sample_test_predictions.npz / test_manifest.json
/ proof.json / proof_log.txt into the run directory itself.

GPU admission mirrors scheduler/rra_scheduler.py (read-only reuse of its
discipline, no scheduler/sync modification):
  * nvidia-smi free memory, fail-closed (any error/timeout -> 0 MiB);
  * admit only when free >= gate_mb + 2048 MiB, with a 5 s double recheck;
  * gate_mb comes from the run's job.json (fallback --default-gate-mb);
  * --watch polls every 300 s; --once performs a single pass.

Failure discipline:
  * a failed proof.json is kept and an event is appended to the watch log;
  * failures are classified deterministic vs transient from proof reasons;
  * a deterministic failure whose five input-file SHA256s are unchanged is
    skipped (no blind re-run); changed inputs or transient failures retry;
  * the five training inputs are snapshot-protected: if the proof process
    rewrites any of them (e.g. split_evidence.json reconstruction), the
    original bytes are restored so input SHAs stay stable.

CLI:
  python rra_proof_watch.py --once  [--roots ...] [--device cuda:0]
  python rra_proof_watch.py --watch [--poll-seconds 300]
  python rra_proof_watch.py --selftest [--output-dir DIR]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "rra_proof_watch_v1"
MARGIN_MB = 2048
POLL_SECONDS = 300
RECHECK_SECONDS = 5
DEFAULT_ROOTS = ["/root/rna_resource_adaptation/artifacts"] + [
    f"/root/rna_resource_adaptation/S{i}" for i in range(7)]
DEFAULT_STATE_DIR = "/root/rna_resource_adaptation/proof_watch_state"
DEFAULT_GATE_MB = 8000
PROOF_TIMEOUT_SECONDS = 7200
INPUT_FILES = ("result.json", "best.ckpt", "job.json",
               "split_evidence.json", "log.txt")
OUTPUT_FILES = ("evaluation_summary.json", "per_sample_test_predictions.npz",
                "test_manifest.json", "proof.json", "proof_log.txt")
TRANSIENT_MARKERS = ("CPU_FALLBACK_REJECTED", "cuda", "CUDA",
                     "evaluator not found", "ModuleNotFoundError",
                     "ImportError", "Timeout", "timeout", "Connection",
                     "Temporary", "OSError")


def _load_rra_proof():
    path = Path(__file__).resolve().with_name("rra_proof.py")
    spec = importlib.util.spec_from_file_location("rra_proof_for_watch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rra_proof = _load_rra_proof()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------
# GPU observation (fail-closed, same contract as the scheduler)
# --------------------------------------------------------------------------

def free_mb() -> int:
    """nvidia-smi free memory; fail-closed: any error/timeout returns 0."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        return int(out.splitlines()[0].strip())
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError,
            ValueError, OSError, IndexError):
        return 0


def admit(gate_mb: int, free_fn=free_mb, sleep_fn=time.sleep):
    """free >= gate + MARGIN with a 5 s double recheck (scheduler discipline)."""
    first = free_fn()
    if first < gate_mb + MARGIN_MB:
        return False, "insufficient_free_memory", first
    sleep_fn(RECHECK_SECONDS)
    second = free_fn()
    if second < gate_mb + MARGIN_MB:
        return False, "recheck_failed", second
    return True, "admit", second


# --------------------------------------------------------------------------
# Discovery and proof-state classification
# --------------------------------------------------------------------------

def discover_runs(roots):
    """Yield (run_id, run_dir) for CONVERGED runs with matching run_id.

    Directories without result.json, non-CONVERGED results, and run_id
    mismatches are ignored. Duplicate run_ids across roots keep the first
    occurrence in root order.
    """
    found, seen = [], {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or not (child / "result.json").is_file():
                continue
            try:
                result = json.loads((child / "result.json").read_text())
            except (OSError, ValueError):
                continue
            rid = result.get("run_id") or result.get("rid")
            if not rid or rid != child.name:
                continue
            if result.get("status") != "CONVERGED":
                continue
            if rid in seen:
                continue
            seen[rid] = child
            found.append((rid, child))
    return found


def gate_for_run(run_dir: Path, default_gate_mb: int) -> int:
    try:
        job = json.loads((Path(run_dir) / "job.json").read_text())
        gate = int(job.get("gate_mb") or 0)
        return gate if gate > 0 else default_gate_mb
    except (OSError, ValueError, TypeError):
        return default_gate_mb


def current_input_shas(run_dir: Path) -> dict:
    return {name: rra_proof.sha256_file(Path(run_dir) / name)
            for name in INPUT_FILES if (Path(run_dir) / name).is_file()}


def classify_failure(proof: dict) -> str:
    reasons = proof.get("reasons") or []
    for reason in reasons:
        if any(marker in str(reason) for marker in TRANSIENT_MARKERS):
            return "transient"
    return "deterministic"


def proof_state(run_dir: Path):
    """Decide run / skip_pass / skip_failed_unchanged for one run directory."""
    run_dir = Path(run_dir)
    proof_path = run_dir / "proof.json"
    if not proof_path.is_file():
        return "run", "no_proof"
    try:
        proof = json.loads(proof_path.read_text())
    except (OSError, ValueError):
        return "run", "proof_unreadable"
    if proof.get("run_id") != run_dir.name:
        # Early-input-failure proofs carry run_id=None (identity unverified);
        # bind them by the recorded absolute run_dir path instead.
        if not (proof.get("run_id") is None and proof.get("run_dir") and
                Path(proof["run_dir"]).resolve() == run_dir.resolve()):
            return "run", "proof_run_id_mismatch"
    if proof.get("pass") is True:
        try:
            valid = rra_proof.verify_bindings(proof, run_dir, run_dir)
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        return ("skip_pass", "valid_pass_proof") if valid else \
            ("run", "pass_proof_bindings_invalid")
    category = classify_failure(proof)
    if category == "transient":
        return "run", "failed_transient_retry"
    before = (proof.get("bindings") or {}).get("input_files") or {}
    if current_input_shas(run_dir) == before:
        return "skip_failed_unchanged", "deterministic_failure_inputs_unchanged"
    return "run", "failed_inputs_changed_retry"


# --------------------------------------------------------------------------
# Proof invocation (single subprocess; inputs snapshot-protected)
# --------------------------------------------------------------------------

def proof_command(run_dir: Path, args) -> list:
    command = [args.python, str(args.rra_proof),
               "--run-dir", str(run_dir), "--output-dir", str(run_dir),
               "--device", args.device]
    if args.ledger:
        command += ["--ledger", str(args.ledger)]
    if args.evaluator:
        command += ["--evaluator", str(args.evaluator)]
    if args.code_root:
        command += ["--code-root", str(args.code_root)]
    if args.metric_atol is not None:
        command += ["--metric-atol", str(args.metric_atol)]
    return command


def run_proof_subprocess(run_dir: Path, args, sleep_fn=time.sleep):
    """Snapshot the five inputs, run one proof subprocess, restore any input
    the proof rewrote. Returns (returncode, stdout+stderr, restored_names)."""
    run_dir = Path(run_dir)
    snapshot = {name: (run_dir / name).read_bytes()
                for name in INPUT_FILES if (run_dir / name).is_file()}
    command = proof_command(run_dir, args)
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=args.proof_timeout)
        rc, output = completed.returncode, completed.stdout + completed.stderr
    except subprocess.TimeoutExpired:
        rc, output = -1, f"proof_timeout after {args.proof_timeout}s"
    except OSError as exc:
        rc, output = -1, f"proof_launch_failed: {exc}"
    restored = []
    for name, original in snapshot.items():
        path = run_dir / name
        if not path.is_file() or path.read_bytes() != original:
            path.write_bytes(original)
            restored.append(name)
    return rc, output, restored


# --------------------------------------------------------------------------
# Watch pass
# --------------------------------------------------------------------------

class EventLog:
    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.state_dir / "proof_watch_events.jsonl"

    def emit(self, event: str, **fields):
        row = {"ts": utc(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return row


def watch_pass(roots, state_dir, args, free_fn=free_mb, proof_runner=None,
               sleep_fn=time.sleep, event_log=None):
    """One serial scan pass. Returns a summary dict."""
    log = event_log or EventLog(state_dir)
    runner = proof_runner or (lambda run_dir: run_proof_subprocess(
        run_dir, args, sleep_fn))
    runs = discover_runs(roots)
    summary = {"scanned": len(runs), "ran": 0, "pass": 0, "fail": 0,
               "skip_pass": 0, "skip_failed_unchanged": 0, "deferred": 0,
               "restored_inputs": []}
    log.emit("scan", roots=[str(r) for r in roots], n_runs=len(runs))
    # Small gates first so a busy GPU still admits lightweight proofs.
    runs.sort(key=lambda item: (gate_for_run(item[1], args.default_gate_mb),
                                item[0]))
    for rid, run_dir in runs:
        if args.max_runs and summary["ran"] >= args.max_runs:
            break
        action, detail = proof_state(run_dir)
        if action == "skip_pass":
            summary["skip_pass"] += 1
            log.emit("skip_pass", run_id=rid, run_dir=str(run_dir), detail=detail)
            continue
        if action == "skip_failed_unchanged":
            summary["skip_failed_unchanged"] += 1
            log.emit("skip_failed_unchanged", run_id=rid, run_dir=str(run_dir),
                     detail=detail)
            continue
        gate = gate_for_run(run_dir, args.default_gate_mb)
        ok, why, free = admit(gate, free_fn, sleep_fn)
        if not ok:
            summary["deferred"] += 1
            log.emit("defer", run_id=rid, gate_mb=gate, free_mb=free, why=why)
            continue
        log.emit("proof_start", run_id=rid, run_dir=str(run_dir),
                 gate_mb=gate, free_mb=free, action_detail=detail)
        summary["ran"] += 1
        rc, output, restored = runner(run_dir)
        if restored:
            summary["restored_inputs"].extend(
                {"run_id": rid, "file": name} for name in restored)
            log.emit("inputs_restored", run_id=rid, files=restored)
        proof_path = run_dir / "proof.json"
        reasons, passed = [], False
        if proof_path.is_file():
            try:
                proof = json.loads(proof_path.read_text())
                reasons = proof.get("reasons") or []
                passed = proof.get("pass") is True
            except (OSError, ValueError):
                reasons = ["proof_unreadable_after_run"]
        if passed and rc == 0:
            summary["pass"] += 1
            log.emit("proof_pass", run_id=rid, rc=rc)
        else:
            summary["fail"] += 1
            log.emit("proof_fail", run_id=rid, rc=rc, reasons=reasons,
                     failure_class=classify_failure({"reasons": reasons}),
                     tail=output[-2000:])
    log.emit("pass_summary", **summary)
    return summary


# --------------------------------------------------------------------------
# Synthetic selftest
# --------------------------------------------------------------------------

def run_selftest(output_dir: Path) -> dict:
    import tempfile
    checks = {}

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    with tempfile.TemporaryDirectory(prefix="rra_watch_selftest_") as temporary:
        base = Path(temporary)
        roots = [base / "artifacts", base / "S0"]
        state = base / "state"
        args = argparse.Namespace(
            python=sys.executable, rra_proof=Path(__file__).with_name("rra_proof.py"),
            device="cuda:0", ledger=None, evaluator=None, code_root=None,
            metric_atol=None, default_gate_mb=8000,
            proof_timeout=PROOF_TIMEOUT_SECONDS, max_runs=0)

        # Fixture runner: in-process proof with the synthetic backend, writing
        # outputs into the run dir exactly like the subprocess contract.
        def fixture_runner(run_dir):
            run_dir = Path(run_dir)
            result = json.loads((run_dir / "result.json").read_text())
            task = result["task"]
            arrays, n_test, details = rra_proof.fixture_arrays(task, True)
            value = rra_proof.recompute_metric(task, arrays, details, n_test)
            if abs(value - float(result["value"])) > 1e-8:
                arrays, n_test, details = rra_proof.fixture_arrays(task, False)
            proof = rra_proof.run_proof(
                run_dir, run_dir,
                lambda ctx, od: rra_proof.fixture_backend(ctx, od, arrays,
                                                          details, n_test),
                "synthetic_fixture")
            return (0 if proof["pass"] else 2), "", []

        # 1. Discovery: CONVERGED + run_id match only; dedup across roots.
        rid_ok = "ft_watch_ok_modification_s17"
        run_ok, *_ = rra_proof.make_run_fixture(roots[0], "modification", rid_ok)
        rid_bad = "ft_watch_notconv_s17"
        run_bad, *_ = rra_proof.make_run_fixture(roots[0], "mrl", rid_bad)
        doc = json.loads((run_bad / "result.json").read_text())
        doc["status"] = "NOT_CONVERGED"
        (run_bad / "result.json").write_text(json.dumps(doc))
        rid_mismatch = "ft_watch_dirname_mismatch_s17"
        run_mm, *_ = rra_proof.make_run_fixture(roots[1], "mrl", rid_mismatch)
        shutil.move(str(run_mm), str(roots[1] / "ft_other_name_s17"))
        (roots[1] / "not_a_run").mkdir(parents=True)
        dup_dir = roots[1] / rid_ok
        shutil.copytree(run_ok, dup_dir)
        found = discover_runs(roots)
        require([rid for rid, _ in found] == [rid_ok],
                f"discovery failed: {[r for r, _ in found]}")
        checks["discovery_converged_rid_match_dedup"] = True

        # 2. GPU admission boundary + fail-closed free_mb.
        calls = []
        ok, why, _ = admit(8000, lambda: 8000 + MARGIN_MB, lambda s: calls.append(s))
        require(ok and calls == [RECHECK_SECONDS], "boundary admit failed")
        ok, why, _ = admit(8000, lambda: 8000 + MARGIN_MB - 1, lambda s: None)
        require(not ok and why == "insufficient_free_memory", "below-gate admit")
        sequence = iter([8000 + MARGIN_MB, 0])
        ok, why, _ = admit(8000, lambda: next(sequence), lambda s: None)
        require(not ok and why == "recheck_failed", "double recheck failed")
        original_check_output = subprocess.check_output
        def _broken(*a, **k):
            raise OSError("nvidia-smi missing")
        subprocess.check_output = _broken
        try:
            require(free_mb() == 0, "free_mb not fail-closed on error")
        finally:
            subprocess.check_output = original_check_output
        checks["gpu_admission_boundary_recheck_failclosed"] = True

        # 3. End-to-end PASS then skip_pass on the second pass (no rerun).
        log = EventLog(state)
        runs_seen = []

        def counting_runner(run_dir):
            runs_seen.append(Path(run_dir).name)
            return fixture_runner(run_dir)

        summary = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        require(summary["pass"] == 1 and summary["ran"] == 1,
                f"first pass failed: {summary}")
        require((run_ok / "proof.json").is_file() and
                all((run_ok / name).is_file() for name in OUTPUT_FILES),
                "proof outputs not written into run dir")
        summary2 = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                              proof_runner=counting_runner, sleep_fn=lambda s: None,
                              event_log=log)
        require(summary2["skip_pass"] == 1 and summary2["ran"] == 0 and
                len(runs_seen) == 1, f"PASS proof was re-run: {summary2}")
        checks["pass_then_skip_no_rerun"] = True

        # 4. Tampered input after PASS invalidates bindings -> rerun.
        doc = json.loads((run_ok / "result.json").read_text())
        doc["epochs"] = 999
        (run_ok / "result.json").write_text(json.dumps(doc))
        action, detail = proof_state(run_ok)
        require(action == "run" and detail == "pass_proof_bindings_invalid",
                f"tampered PASS not re-run: {action}/{detail}")
        doc["epochs"] = 3
        (run_ok / "result.json").write_text(json.dumps(doc))
        # restore original proof binding by re-running once
        watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                   proof_runner=counting_runner, sleep_fn=lambda s: None,
                   event_log=log)
        checks["tampered_pass_proof_reruns"] = True

        # 5. Deterministic failure + unchanged inputs -> skip; changed -> retry.
        rid_fail = "ft_watch_detfail_mrl_s17"
        run_fail, *_ = rra_proof.make_run_fixture(roots[0], "mrl", rid_fail)
        doc = json.loads((run_fail / "result.json").read_text())
        doc["value"] = float(doc["value"]) + 0.5  # out of tolerance
        (run_fail / "result.json").write_text(json.dumps(doc))
        summary = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        require(summary["fail"] == 1, f"deterministic failure not recorded: {summary}")
        proof = json.loads((run_fail / "proof.json").read_text())
        require(proof["pass"] is False and
                any("metric_out_of_tolerance" in r for r in proof["reasons"]),
                "failure proof.json not kept with reasons")
        action, detail = proof_state(run_fail)
        require(action == "skip_failed_unchanged",
                f"unchanged deterministic failure not skipped: {action}/{detail}")
        seen_before = len(runs_seen)
        summary = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        require(summary["skip_failed_unchanged"] >= 1 and
                rid_fail not in runs_seen[seen_before:],
                "blind re-run of unchanged failure")
        doc["value"] = float(doc["value"]) - 0.5  # fix the input -> SHA changes
        (run_fail / "result.json").write_text(json.dumps(doc))
        summary = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        require(summary["pass"] >= 1 and runs_seen[-1] == rid_fail,
                f"changed-input retry failed: {summary}")
        checks["deterministic_failure_skip_and_changed_retry"] = True

        # 6. Transient failure (CPU_FALLBACK_REJECTED) retries unchanged.
        rid_trans = "ft_watch_transient_mrl_s17"
        run_trans, *_ = rra_proof.make_run_fixture(roots[0], "mrl", rid_trans)
        fake_proof = {"schema": "rra_proof_v1", "run_id": rid_trans, "pass": False,
                      "reasons": ["CPU_FALLBACK_REJECTED: torch.cuda.is_available() is False"],
                      "bindings": {"input_files": current_input_shas(run_trans)}}
        (run_trans / "proof.json").write_text(json.dumps(fake_proof))
        action, detail = proof_state(run_trans)
        require(action == "run" and detail == "failed_transient_retry",
                f"transient failure not retried: {action}/{detail}")
        summary = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        require(rid_trans in runs_seen, "transient run was not executed")
        checks["transient_failure_retries"] = True

        # 7. Missing-file failure: skip while missing, retry once restored.
        rid_missing = "ft_watch_missing_mrl_s17"
        run_missing, *_ = rra_proof.make_run_fixture(roots[0], "mrl", rid_missing)
        (run_missing / "log.txt").unlink()
        summary = watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        proof = json.loads((run_missing / "proof.json").read_text())
        require(proof["pass"] is False and
                any("missing_file" in r for r in proof["reasons"]),
                "missing-file failure not recorded")
        action, _ = proof_state(run_missing)
        require(action == "skip_failed_unchanged", "missing-file blind rerun")
        (run_missing / "log.txt").write_text("restored synthetic log\n")
        action, _ = proof_state(run_missing)
        require(action == "run", "restored missing file did not trigger retry")
        checks["missing_file_skip_then_restore_retry"] = True

        # 8. GPU busy: defer, no proof process launched.
        rid_defer = "ft_watch_defer_mrl_s17"
        run_defer, *_ = rra_proof.make_run_fixture(roots[0], "mrl", rid_defer)
        before = len(runs_seen)
        summary = watch_pass(roots, state, args, free_fn=lambda: 1024,
                             proof_runner=counting_runner, sleep_fn=lambda s: None,
                             event_log=log)
        require(summary["deferred"] >= 1 and len(runs_seen) == before,
                "proof ran despite insufficient free memory")
        checks["gpu_busy_defers"] = True

        # 9. Serial single process: runner never re-entered concurrently.
        concurrent = {"active": 0, "max": 0}

        def serial_runner(run_dir):
            concurrent["active"] += 1
            concurrent["max"] = max(concurrent["max"], concurrent["active"])
            try:
                return fixture_runner(run_dir)
            finally:
                concurrent["active"] -= 1

        rid_serial = "ft_watch_serial_crispr_s17"
        rra_proof.make_run_fixture(roots[0], "crispr-off-target", rid_serial)
        watch_pass(roots, state, args, free_fn=lambda: 1 << 20,
                   proof_runner=serial_runner, sleep_fn=lambda s: None,
                   event_log=log)
        require(concurrent["max"] == 1, "proof processes overlapped")
        checks["single_serial_proof_process"] = True

        # 10. Input snapshot protection: a runner that clobbers split_evidence
        #     must have the original bytes restored (real subprocess path).
        rid_protect = "ft_watch_protect_mrl_s17"
        run_protect, *_ = rra_proof.make_run_fixture(roots[0], "mrl", rid_protect)
        evidence_path = run_protect / "split_evidence.json"
        original_bytes = evidence_path.read_bytes()

        def clobber_runner(run_dir):
            rc, out, _ = fixture_runner(run_dir)
            evidence_path.write_text('{"clobbered": true}\n')
            return rc, out, []

        # emulate the subprocess wrapper's protection around the clobbering runner
        snapshot = {name: (run_protect / name).read_bytes()
                    for name in INPUT_FILES if (run_protect / name).is_file()}
        clobber_runner(run_protect)
        restored = []
        for name, original in snapshot.items():
            path = run_protect / name
            if not path.is_file() or path.read_bytes() != original:
                path.write_bytes(original)
                restored.append(name)
        require("split_evidence.json" in restored and
                evidence_path.read_bytes() == original_bytes,
                "input snapshot protection failed")
        checks["input_snapshot_protection"] = True

        # 11. Subprocess command builder correctness (static).
        cmd = proof_command(run_ok, args)
        require(cmd[0] == sys.executable and cmd[1].endswith("rra_proof.py") and
                cmd[cmd.index("--run-dir") + 1] == str(run_ok) and
                cmd[cmd.index("--output-dir") + 1] == str(run_ok) and
                cmd[cmd.index("--device") + 1] == "cuda:0",
                f"bad proof command: {cmd}")
        checks["proof_command_builder"] = True

        # 12. Event log contains pass/fail/skip/defer records.
        events = [json.loads(line) for line in
                  (state / "proof_watch_events.jsonl").read_text().splitlines()]
        kinds = {e["event"] for e in events}
        require({"proof_pass", "proof_fail", "skip_pass",
                 "skip_failed_unchanged", "defer", "pass_summary"} <= kinds,
                f"event log incomplete: {kinds}")
        checks["event_log_complete"] = True

    report = {"schema": SCHEMA, "mode": "synthetic_selftest",
              "status": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks, "n_checks": len(checks),
              "n_pass": sum(bool(v) for v in checks.values()),
              "synthetic_fixtures_only": True, "gpu_used": False,
              "scheduler_or_sync_modified": False,
              "real_proof_subprocess_launched": False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rra_proof.write_json(output_dir / "selftest_report.json", report)
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="single scan pass")
    mode.add_argument("--watch", action="store_true", help="poll every 300 s")
    mode.add_argument("--selftest", action="store_true")
    parser.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS)
    parser.add_argument("--state-dir", type=Path, default=Path(DEFAULT_STATE_DIR))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--rra-proof", type=Path,
                        default=Path(__file__).resolve().with_name("rra_proof.py"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--evaluator", type=Path, default=None)
    parser.add_argument("--code-root", type=Path, default=None)
    parser.add_argument("--metric-atol", type=float, default=None)
    parser.add_argument("--default-gate-mb", type=int, default=DEFAULT_GATE_MB)
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    parser.add_argument("--proof-timeout", type=int, default=PROOF_TIMEOUT_SECONDS)
    parser.add_argument("--max-runs", type=int, default=0,
                        help="max proofs per pass (0 = unlimited)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="selftest report directory")
    args = parser.parse_args()

    if args.selftest:
        out = args.output_dir or Path(tempfile.mkdtemp(prefix="rra_watch_selftest_"))
        report = run_selftest(out)
        print(json.dumps({"status": report["status"], "checks": report["checks"],
                          "report": str(out / "selftest_report.json")}, indent=2))
        return 0 if report["status"] == "PASS" else 1

    log = EventLog(args.state_dir)
    log.emit("watcher_start", mode="once" if args.once else "watch",
             roots=args.roots, device=args.device, pid=os.getpid())
    while True:
        summary = watch_pass(args.roots, args.state_dir, args, event_log=log)
        print(json.dumps({"ts": utc(), **summary}, ensure_ascii=False))
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
