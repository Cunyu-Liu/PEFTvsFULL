#!/usr/bin/env python3
"""Daily read-only status snapshot for RNA-LM resource-aware adaptation.

Project: RNA_LM_资源感知适配与模型替代_20261207. Produces the five daily
deliverables required by execution_schedule_20261207.md section 6:
progress.json, ledger_slice.jsonl, proof_status.json, sync_manifest.json,
daily_note.md, under <out-dir>/<UTC date>/.

Roles:
  secondary (default): reads <base>/scheduler_state/worker_0/progress.json,
    <base>/ledger.jsonl, <base>/proof_state/proof_watch_events.jsonl,
    <base>/artifacts/**/proof.json, and (optional, when present)
    <project>/manifests/_watch_report.json.
  primary: reads the canonical <project>/manifests/_watch_report.json and
    <project>/proof/**/*.sync_import.json; the ledger slice comes from the
    canonical <project>/ledger.jsonl, NEVER the secondary ledger.

Queue fallback (secondary only): while a cell is running the worker
progress.json carries only running_heartbeat and no queue_snapshot. With
--queue QUEUE_JSON the daily report then computes total/done/remaining from
the queue's run_ids: done requires the latest ledger row for the run_id to
have status=done AND a bound result.json (artifacts/<rid>/, the job's
out_root/<rid>/, or result_path) with status=CONVERGED (simple rule). The
queue path is recorded as the queue source. A worker queue_snapshot always
takes precedence; primary never reads the queue; a corrupt/missing/invalid
queue is fail-closed.

sync_manifest.json lists every regular file under the shared small-file
bridge (path relative to the bridge, bytes, sha256); directories themselves
are never listed. The bridge location defaults to the rra_sync.py contract
and can be overridden with the RRA_BRIDGE_DIR environment variable.

Fail-closed: every corrupt/unreadable input is recorded in read_errors and
daily_note.md; unknown numbers stay null and are never guessed. A missing
ledger (secondary or primary canonical) or a missing artifacts tree is the
normal pre-first-run empty state: treated as empty (rows_total=0 / zero
proofs) and flagged empty_before_first_run in progress.json and
daily_note.md, NOT as a read error. Present-but-unusable inputs (corrupt
JSON, permission errors, wrong path kind) stay fail-closed; corrupt JSON
lines inside an existing ledger/event log and unreadable proof.json files
are read errors too. Read-only
towards all inputs: no remote commands, no GPU queries, no writes outside
the output directory.

Usage:
  python scripts/daily_status_20261207.py [--role secondary|primary]
      [--base-dir DIR] [--project-dir DIR] [--out-dir DIR] [--date YYYY-MM-DD]
      [--queue QUEUE_JSON]
  python scripts/daily_status_20261207.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

SCHEMA = "rra_daily_status_v1"
DEFAULT_BASE_DIR = "/root/rna_resource_adaptation"
DEFAULT_PROJECT_DIR = "/home/cunyuliu/rna-resource-adaptation"
DEFAULT_BRIDGE = "/teams/HoulabData_1788502323/liucunyu/rna-resource-adaptation/bridge"
WORKER_PROGRESS_REL = "scheduler_state/worker_0/progress.json"
PROOF_EVENTS_REL = "proof_state/proof_watch_events.jsonl"
WATCH_REPORT_REL = "manifests/_watch_report.json"
# Worker heartbeats refresh every 60 s while running and every 300 s poll
# while waiting; older than two poll cycles is flagged as an anomaly.
STALE_HEARTBEAT_SECONDS = 600


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(stamp):
    """ISO-8601 -> aware UTC datetime; naive stamps are treated as UTC.
    Returns None when unparseable (fail-closed, never guessed)."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    if path.read_bytes() != data:
        raise RuntimeError(f"atomic write readback mismatch: {path}")


def atomic_json(path: Path, payload) -> None:
    atomic_bytes(path, (json.dumps(payload, indent=2, sort_keys=True,
                                   ensure_ascii=False, allow_nan=False) + "\n").encode())


def read_json(path: Path, errors: list, required=True):
    """Strict JSON read. Missing/unreadable/invalid -> None plus a recorded
    error (required inputs) or a 'missing' observation (optional inputs)."""
    path = Path(path)
    if not path.is_file():
        if required:
            errors.append({"source": str(path), "error": "missing"})
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        errors.append({"source": str(path), "error": f"unreadable: {exc}"})
        return None


def probe_path(path: Path, kind: str):
    """(present, error). A genuinely absent path is the legitimate
    pre-first-run empty state -> (False, None). An existing path of the
    wrong kind, or a stat failure other than absence (e.g. permission),
    is fail-closed -> error string."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return False, None
    except OSError as exc:
        return False, f"stat failed: {exc}"
    if kind == "file" and not stat.S_ISREG(st.st_mode):
        return True, "present but not a regular file"
    if kind == "dir" and not stat.S_ISDIR(st.st_mode):
        return True, "present but not a directory"
    return True, None


def proof_verdict(path: Path) -> str:
    """Same contract as sync/rra_sync.py: pass==true or status/verdict PASS
    -> PASS; unreadable/non-object -> UNREADABLE; anything else -> FAIL."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return "UNREADABLE"
    if not isinstance(doc, dict):
        return "UNREADABLE"
    if doc.get("pass") is True:
        return "PASS"
    if str(doc.get("status", doc.get("verdict", ""))).upper() == "PASS":
        return "PASS"
    return "FAIL"


# --- collectors ---------------------------------------------------------------

def collect_worker(base: Path, errors: list, now: datetime):
    path = base / WORKER_PROGRESS_REL
    doc = read_json(path, errors)
    if doc is None:
        return None
    if not isinstance(doc, dict):
        errors.append({"source": str(path), "error": "progress.json is not an object"})
        return None
    updated = parse_utc(doc.get("updated_utc"))
    age = round((now - updated).total_seconds(), 3) if updated else None
    return {
        "source": str(path),
        "state": doc.get("state"),
        "pid": doc.get("pid"),
        "run_id": doc.get("run_id"),
        "updated_utc": doc.get("updated_utc"),
        "age_seconds": age,
        "completed_this_worker": doc.get("completed_this_worker"),
        "skipped_done": doc.get("skipped_done"),
        "free_mb": doc.get("free_mb"),
        "disk_free_gb": doc.get("disk_free_gb"),
        "reason": doc.get("reason"),
        "blocked_cell": doc.get("blocked_cell"),
        "queue_snapshot": doc.get("queue_snapshot"),
    }


def collect_ledger_slice(ledger_path: Path, date: str, errors: list):
    """Today's ledger rows, original line bytes preserved, plus the latest
    status per run_id (file order, latest wins — scheduler contract) for the
    queue fallback. Rows without a parseable updated_utc are excluded from
    the slice and counted, never guessed. A missing ledger is the
    pre-first-run empty state (rows_total=0), not an error; a
    present-but-unreadable ledger stays fail-closed."""
    ledger_path = Path(ledger_path)
    stats = {"source": str(ledger_path), "rows_total": None, "rows_today": None,
             "bad_json_lines": 0, "missing_updated_utc": 0,
             "unparseable_updated_utc": 0, "other_day": 0,
             "missing_treated_empty": False}
    present, probe_err = probe_path(ledger_path, "file")
    if probe_err:
        errors.append({"source": str(ledger_path), "error": probe_err})
        return [], stats, {}
    if not present:
        stats["rows_total"] = 0
        stats["rows_today"] = 0
        stats["missing_treated_empty"] = True
        return [], stats, {}
    today_lines = []
    latest = {}
    total = 0
    try:
        with ledger_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                try:
                    row = json.loads(line)
                except ValueError:
                    stats["bad_json_lines"] += 1
                    continue
                if not isinstance(row, dict):
                    stats["missing_updated_utc"] += 1
                    continue
                rid = row.get("run_id")
                if rid:
                    latest[rid] = row.get("status")
                if "updated_utc" not in row:
                    stats["missing_updated_utc"] += 1
                    continue
                stamp = parse_utc(row.get("updated_utc"))
                if stamp is None:
                    stats["unparseable_updated_utc"] += 1
                    continue
                if stamp.strftime("%Y-%m-%d") == date:
                    today_lines.append(line.rstrip("\n") + "\n")
                else:
                    stats["other_day"] += 1
    except OSError as exc:
        errors.append({"source": str(ledger_path), "error": f"unreadable: {exc}"})
        return [], stats, {}
    stats["rows_total"] = total
    stats["rows_today"] = len(today_lines)
    if stats["bad_json_lines"]:
        errors.append({"source": str(ledger_path),
                       "error": f"corrupt JSON lines: {stats['bad_json_lines']}"})
    return today_lines, stats, latest


def load_queue_jobs(queue_path: Path, errors: list):
    """Queue JSON (a list, or {"jobs": [...]}) -> job dicts with a non-empty
    string run_id, duplicates kept once. Missing/corrupt/unreadable queue is
    fail-closed (None + error); invalid entries are recorded, never silently
    dropped."""
    queue_path = Path(queue_path)
    present, probe_err = probe_path(queue_path, "file")
    if probe_err:
        errors.append({"source": str(queue_path), "error": probe_err})
        return None
    if not present:
        errors.append({"source": str(queue_path), "error": "missing"})
        return None
    try:
        raw = json.loads(queue_path.read_text())
    except (OSError, ValueError) as exc:
        errors.append({"source": str(queue_path), "error": f"unreadable: {exc}"})
        return None
    if isinstance(raw, dict):
        raw = raw.get("jobs")
    if not isinstance(raw, list):
        errors.append({"source": str(queue_path),
                       "error": 'queue must be a list (or {"jobs": [...]})'})
        return None
    jobs, seen, invalid = [], set(), 0
    for entry in raw:
        rid = entry.get("run_id") if isinstance(entry, dict) else None
        if not isinstance(rid, str) or not rid or rid in seen:
            invalid += 1
            continue
        seen.add(rid)
        jobs.append(entry)
    if invalid:
        errors.append({"source": str(queue_path),
                       "error": f"invalid or duplicate queue entries: {invalid}"})
    return jobs


def result_converged(job: dict, base: Path, rid: str) -> bool:
    """Simple done-binding rule (simplified scheduler contract): a candidate
    result.json must carry run_id == rid and status == CONVERGED. Candidates:
    artifacts/<rid>/result.json, the job's out_root/<rid>/result.json, and an
    explicit result_path. Unreadable candidates never count as done."""
    candidates = [base / "artifacts" / rid / "result.json"]
    out_root = job.get("out_root")
    if isinstance(out_root, str) and out_root:
        candidates.append(Path(out_root) / rid / "result.json")
    result_path = job.get("result_path")
    if isinstance(result_path, str) and result_path:
        candidates.append(Path(result_path))
    for path in candidates:
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get("run_id") == rid \
                and doc.get("status") == "CONVERGED":
            return True
    return False


def queue_fallback_snapshot(queue_path: Path, base: Path, latest: dict, errors: list):
    """total/done/remaining from queue run_ids x latest ledger status x
    CONVERGED result binding. Returns None when the queue is unusable
    (fail-closed error already recorded)."""
    jobs = load_queue_jobs(queue_path, errors)
    if jobs is None:
        return None
    done, by_stage = 0, {}
    for job in jobs:
        rid = job["run_id"]
        is_done = latest.get(rid) == "done" and result_converged(job, base, rid)
        done += int(is_done)
        stage = job.get("stage")
        if isinstance(stage, str) and stage:
            row = by_stage.setdefault(stage, {"total": 0, "done": 0})
            row["total"] += 1
            row["done"] += int(is_done)
    return {"total": len(jobs), "done": done, "remaining": len(jobs) - done,
            "by_stage": by_stage, "source": str(queue_path)}


def collect_artifact_proofs(base: Path, errors: list):
    root = base / "artifacts"
    present, probe_err = probe_path(root, "dir")
    if probe_err:
        errors.append({"source": str(root), "error": probe_err})
        return None
    if not present:
        return {"source": str(root), "total": 0,
                "counts": {"PASS": 0, "FAIL": 0, "UNREADABLE": 0},
                "runs": [], "missing_treated_empty": True}
    runs = []
    counts = {"PASS": 0, "FAIL": 0, "UNREADABLE": 0}
    for path in sorted(root.rglob("proof.json")):
        verdict = proof_verdict(path)
        counts[verdict] += 1
        if verdict == "UNREADABLE":
            errors.append({"source": str(path),
                           "error": "unreadable or invalid proof.json"})
        rid = path.parent.name
        entry = {"rid": rid, "path": str(path), "verdict": verdict}
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, dict):
            proof_rid = doc.get("run_id")
            entry["run_id"] = proof_rid
            entry["rid_matches_dir"] = proof_rid == rid
        runs.append(entry)
    return {"source": str(root), "total": len(runs), "counts": counts, "runs": runs}


def collect_proof_events(base: Path, date: str, errors: list):
    path = base / PROOF_EVENTS_REL
    if not path.is_file():
        errors.append({"source": str(path), "error": "missing"})
        return None
    by_event, total, today, bad = {}, 0, 0, 0
    last_ts = None
    try:
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                try:
                    row = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(row, dict):
                    bad += 1
                    continue
                event = row.get("event", "<missing>")
                by_event[event] = by_event.get(event, 0) + 1
                stamp = parse_utc(row.get("ts"))
                if stamp is not None:
                    last_ts = row.get("ts")
                    if stamp.strftime("%Y-%m-%d") == date:
                        today += 1
    except OSError as exc:
        errors.append({"source": str(path), "error": f"unreadable: {exc}"})
        return None
    if bad:
        errors.append({"source": str(path), "error": f"corrupt JSON lines: {bad}"})
    return {"source": str(path), "total": total, "today": today,
            "bad_lines": bad, "by_event": by_event, "last_ts": last_ts}


def collect_watch_report(project: Path, errors: list, required: bool):
    path = project / WATCH_REPORT_REL
    if not path.is_file():
        if required:
            errors.append({"source": str(path), "error": "missing"})
        return {"present": False, "source": str(path)}
    doc = read_json(path, errors)
    if doc is None:
        return {"present": True, "parsed": False, "source": str(path)}
    if not isinstance(doc, dict):
        errors.append({"source": str(path), "error": "_watch_report.json is not an object"})
        return {"present": True, "parsed": False, "source": str(path)}
    keys = ("updated_utc", "host", "paused", "pause_reason", "n_imported",
            "n_up_to_date", "n_rejected", "n_accepted", "n_rejected_evidence",
            "n_canonical_accepted", "n_nonformal")
    out = {"present": True, "parsed": True, "source": str(path)}
    out.update({k: doc.get(k) for k in keys})
    return out


def collect_primary_receipts(project: Path, errors: list):
    root = project / "proof"
    if not root.is_dir():
        errors.append({"source": str(root), "error": "missing proof directory"})
        return None
    receipts = []
    counts = {"accepted": 0, "rejected_evidence": 0, "no_proof": 0, "unreadable": 0,
              "canonical_accepted_true": 0, "canonical_accepted_false": 0,
              "canonical_accepted_null": 0}
    for path in sorted(root.rglob("*.sync_import.json")):
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            doc = None
        if not isinstance(doc, dict):
            counts["unreadable"] += 1
            errors.append({"source": str(path), "error": "unreadable sync_import receipt"})
            receipts.append({"path": str(path), "status": "UNREADABLE"})
            continue
        status = doc.get("proof_status")
        if status in ("accepted", "rejected_evidence", "no_proof"):
            counts[status] += 1
        else:
            counts["unreadable"] += 1
        accepted = doc.get("canonical_accepted")
        key = {True: "canonical_accepted_true", False: "canonical_accepted_false"}.get(
            accepted, "canonical_accepted_null")
        counts[key] += 1
        receipts.append({"path": str(path), "rid": doc.get("rid"),
                         "stage": doc.get("stage"), "proof_status": status,
                         "proof_verdict": doc.get("proof_verdict"),
                         "canonical_accepted": accepted,
                         "acceptance_reason": doc.get("acceptance_reason"),
                         "imported_utc": doc.get("imported_utc")})
    return {"source": str(root), "total": len(receipts), "counts": counts,
            "receipts": receipts}


def collect_bridge_manifest(bridge: Path, errors: list):
    """Every regular file under the bridge: relative path, bytes, sha256.
    Directories themselves are never listed; an unreadable file is recorded
    as an error and skipped, never given a guessed hash."""
    bridge = Path(bridge)
    out = {"schema": SCHEMA, "bridge": str(bridge), "present": bridge.is_dir(),
           "n_files": None, "total_bytes": None, "n_run_manifests": None,
           "n_ledger_slices": None, "files": []}
    if not out["present"]:
        errors.append({"source": str(bridge), "error": "missing bridge directory"})
        return out
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(bridge):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if not path.is_file():
                continue
            try:
                size = path.stat().st_size
                digest = sha256_file(path)
            except OSError as exc:
                errors.append({"source": str(path), "error": f"unreadable: {exc}"})
                continue
            rel = str(path.relative_to(bridge))
            out["files"].append({"path": rel, "bytes": size, "sha256": digest})
            total_bytes += size
    out["files"].sort(key=lambda r: r["path"])
    out["n_files"] = len(out["files"])
    out["total_bytes"] = total_bytes
    out["n_run_manifests"] = sum(
        1 for r in out["files"]
        if r["path"].startswith("runs/") and r["path"].endswith("/manifest.json"))
    out["n_ledger_slices"] = sum(
        1 for r in out["files"]
        if r["path"].startswith("ledger/") and r["path"].endswith(".jsonl"))
    return out


# --- daily assembly -------------------------------------------------------------

def build_note(payload, proof_status, sync_manifest, ledger_stats) -> str:
    lines = [f"# Daily status {payload['date_utc']} ({payload['role']})", ""]
    lines.append(f"- generated_utc: {payload['generated_utc']}")
    lines.append(f"- base_dir: {payload['base_dir']}")
    lines.append(f"- project_dir: {payload['project_dir']}")
    lines.append(f"- ok (no read errors): {payload['ok']}")
    if payload["empty_before_first_run"]:
        lines.append("- empty_before_first_run: True（实验前正常空状态，缺失输入按空处理，"
                     "不计 read_error）: "
                     + ", ".join(payload["empty_before_first_run_inputs"]))
    else:
        lines.append("- empty_before_first_run: False")
    q = payload["queue"]
    lines.append(f"- queue: total={q['total']} done={q['done']} remaining={q['remaining']}"
                 f" (source: {q['source']})")
    g = payload["gpu"]
    lines.append(f"- gpu: free_mb={g['free_mb']} used_mb={g['used_mb']} ({g['note']})")
    w = payload.get("worker")
    if w:
        lines.append(f"- worker: state={w['state']} pid={w['pid']} run_id={w['run_id']}"
                     f" updated_utc={w['updated_utc']} age_s={w['age_seconds']}")
    if payload.get("watcher"):
        lines.append(f"- watcher: {json.dumps(payload['watcher'], ensure_ascii=False)}")
    p = payload["proof"]
    lines.append(f"- proof: {json.dumps(p['counts'], ensure_ascii=False, sort_keys=True)}")
    s = payload["sync"]
    lines.append(f"- sync: {json.dumps(s, ensure_ascii=False, sort_keys=True)}")
    lines.append(f"- ledger slice: {json.dumps(ledger_stats, ensure_ascii=False, sort_keys=True)}")
    lines.append("")
    lines.append("## 阻塞原因")
    if payload["blocking_reasons"]:
        for reason in payload["blocking_reasons"]:
            lines.append(f"- {json.dumps(reason, ensure_ascii=False, sort_keys=True)}")
    else:
        lines.append("- 无已记录阻塞。")
    lines.append("")
    lines.append("## 读取失败（fail-closed，未伪造任何数值）")
    if payload["read_errors"]:
        for err in payload["read_errors"]:
            lines.append(f"- {err['source']}: {err['error']}")
    else:
        lines.append("- 无。")
    lines.append("")
    lines.append("## 异常与 amendment 评审（人工判断，脚本不做决定）")
    anomalies = payload["anomalies"]
    if anomalies:
        for item in anomalies:
            lines.append(f"- {item}")
    else:
        lines.append("- 未发现脚本可见异常；是否需要 amendment 由人工评审。")
    lines.append("")
    lines.append("## 产物")
    lines.append("- progress.json / ledger_slice.jsonl / proof_status.json /"
                 " sync_manifest.json / daily_note.md")
    lines.append(f"- bridge 文件数: {sync_manifest['n_files']}"
                 f"（仅文件，不含目录本身；sha256 见 sync_manifest.json）")
    lines.append("")
    lines.append("由 scripts/daily_status_20261207.py 生成；只读输入，无远程命令、无 GPU 查询。")
    return "\n".join(lines) + "\n"


def run_daily(role="secondary", base_dir=DEFAULT_BASE_DIR,
              project_dir=DEFAULT_PROJECT_DIR, out_dir=None,
              bridge=None, date=None, now=None, queue=None):
    """Collect, write the five deliverables, return (payload, exit_code).
    exit_code: 0 = clean, 1 = fail-closed read errors recorded (outputs still
    written). Nothing outside <out_dir>/<date>/ is ever written."""
    now = now or utc_now()
    date = date or now.strftime("%Y-%m-%d")
    base = Path(base_dir)
    project = Path(project_dir)
    bridge = Path(bridge if bridge is not None
                  else os.environ.get("RRA_BRIDGE_DIR", DEFAULT_BRIDGE))
    out_root = Path(out_dir) if out_dir is not None else base / "daily"
    day_dir = out_root / date
    errors = []

    if role == "secondary":
        worker = collect_worker(base, errors, now)
        ledger_path = base / "ledger.jsonl"
        proofs = collect_artifact_proofs(base, errors)
        events = collect_proof_events(base, date, errors)
        watch = collect_watch_report(project, errors, required=False)
        watcher = None
        proof_status = {"schema": SCHEMA, "role": role, "date_utc": date,
                        "artifacts": proofs, "watch_events": events}
    else:
        worker = None
        ledger_path = project / "ledger.jsonl"  # canonical ledger, never secondary
        proofs = None
        events = None
        watch = collect_watch_report(project, errors, required=True)
        receipts = collect_primary_receipts(project, errors)
        watcher = {k: watch.get(k) for k in ("updated_utc", "host", "paused", "pause_reason")}
        proof_status = {"schema": SCHEMA, "role": role, "date_utc": date,
                        "sync_imports": receipts}

    today_lines, ledger_stats, ledger_latest = collect_ledger_slice(
        ledger_path, date, errors)
    sync_manifest = collect_bridge_manifest(bridge, errors)
    sync_manifest.update({"role": role, "date_utc": date,
                          "generated_utc": now.isoformat()})

    # Queue / GPU / process: only what the recorded state actually carries.
    # A worker queue_snapshot always wins; otherwise the secondary may fall
    # back to --queue + latest ledger status + CONVERGED result binding.
    queue_path = Path(queue) if queue is not None else None
    snapshot = (worker or {}).get("queue_snapshot")
    if isinstance(snapshot, dict):
        queue = {"total": snapshot.get("total"), "done": snapshot.get("done"),
                 "remaining": snapshot.get("remaining"),
                 "by_stage": snapshot.get("by_stage"),
                 "quarantined": snapshot.get("quarantined"),
                 "cooldowns": snapshot.get("cooldowns"),
                 "source": (worker or {}).get("source")}
    elif role == "secondary" and queue_path is not None:
        fallback = queue_fallback_snapshot(queue_path, base, ledger_latest, errors)
        if fallback is not None:
            queue = {"total": fallback["total"], "done": fallback["done"],
                     "remaining": fallback["remaining"],
                     "by_stage": fallback["by_stage"],
                     "quarantined": None, "cooldowns": None,
                     "source": fallback["source"],
                     "note": "fallback: queue run_ids x latest ledger status=done"
                             " + result.json CONVERGED (simple rule)"}
        else:
            queue = {"total": None, "done": None, "remaining": None, "by_stage": None,
                     "quarantined": None, "cooldowns": None,
                     "source": str(queue_path),
                     "note": "queue fallback failed; not guessed"}
    else:
        queue = {"total": None, "done": None, "remaining": None, "by_stage": None,
                 "quarantined": None, "cooldowns": None,
                 "source": (worker or {}).get("source"),
                 "note": "queue_snapshot unavailable; not guessed"}
    if role == "secondary":
        gpu = {"free_mb": (worker or {}).get("free_mb"), "used_mb": None,
               "source": (worker or {}).get("source"),
               "note": "free_mb as last recorded by the worker; used_mb is not"
                       " recorded and live GPU queries are forbidden"}
        proof_counts = (proofs or {}).get("counts")
    else:
        gpu = {"free_mb": None, "used_mb": None, "source": None,
               "note": "primary does not train; no GPU state recorded"}
        queue["note"] = "queue totals are secondary-side state; unavailable on primary"
        proof_counts = (proof_status.get("sync_imports") or {}).get("counts")

    sync = {"watch_report_present": watch.get("present"),
            "watch_report_parsed": watch.get("parsed"),
            "n_imported": watch.get("n_imported"),
            "n_up_to_date": watch.get("n_up_to_date"),
            "n_rejected": watch.get("n_rejected"),
            "n_accepted": watch.get("n_accepted"),
            "n_rejected_evidence": watch.get("n_rejected_evidence"),
            "n_canonical_accepted": watch.get("n_canonical_accepted"),
            "n_nonformal": watch.get("n_nonformal"),
            "watch_paused": watch.get("paused"),
            "watch_pause_reason": watch.get("pause_reason"),
            "bridge_files": sync_manifest["n_files"],
            "bridge_bytes": sync_manifest["total_bytes"],
            "bridge_run_manifests": sync_manifest["n_run_manifests"],
            "bridge_ledger_slices": sync_manifest["n_ledger_slices"]}

    blocking = []
    if worker and worker.get("state") == "waiting":
        blocking.append({"reason": worker.get("reason") or "waiting_unspecified",
                         "blocked_cell": worker.get("blocked_cell"),
                         "source": worker.get("source")})
    elif worker and worker.get("state") in ("cuda_unavailable_abort",
                                            "worker_stopped_cuda_abort"):
        blocking.append({"reason": worker.get("state"), "run_id": worker.get("run_id"),
                         "source": worker.get("source")})
    if watch.get("paused"):
        blocking.append({"reason": "watch_paused",
                         "detail": watch.get("pause_reason"), "source": watch.get("source")})
    if role == "secondary" and queue["total"] is None:
        blocking.append({"reason": "queue_snapshot_unavailable",
                         "source": (worker or {}).get("source")})
    for err in errors:
        blocking.append({"reason": "read_failure", "source": err["source"],
                         "error": err["error"]})

    anomalies = []
    if worker and worker.get("age_seconds") is not None \
            and worker["age_seconds"] > STALE_HEARTBEAT_SECONDS:
        anomalies.append(f"worker heartbeat stale: age_s={worker['age_seconds']}"
                         f" state={worker['state']}（仅观测，不推断进程死活）")
    if worker and worker.get("updated_utc") and worker.get("age_seconds") is None:
        anomalies.append("worker updated_utc unparseable")
    if proofs:
        if proofs["counts"]["FAIL"]:
            anomalies.append(f"proof FAIL runs: {proofs['counts']['FAIL']}")
        if proofs["counts"]["UNREADABLE"]:
            anomalies.append(f"proof UNREADABLE files: {proofs['counts']['UNREADABLE']}")
        mismatched = [r["rid"] for r in proofs["runs"] if r.get("rid_matches_dir") is False]
        if mismatched:
            anomalies.append(f"proof run_id != dir name: {mismatched}")
    if events and events.get("bad_lines"):
        anomalies.append(f"proof_watch_events bad lines: {events['bad_lines']}")
    if ledger_stats["bad_json_lines"]:
        anomalies.append(f"ledger bad JSON lines: {ledger_stats['bad_json_lines']}")
    if ledger_stats["missing_updated_utc"] or ledger_stats["unparseable_updated_utc"]:
        anomalies.append("ledger rows without parseable updated_utc excluded from slice: "
                         f"missing={ledger_stats['missing_updated_utc']} "
                         f"unparseable={ledger_stats['unparseable_updated_utc']}")
    if role == "secondary" and not watch.get("present"):
        anomalies.append("primary _watch_report.json absent (optional input);"
                         " sync counts unknown, not guessed")
    if proof_status.get("sync_imports"):
        c = proof_status["sync_imports"]["counts"]
        if c["rejected_evidence"] or c["unreadable"]:
            anomalies.append(f"canonical rejected_evidence={c['rejected_evidence']}"
                             f" unreadable_receipts={c['unreadable']}")

    empty_inputs = []
    if ledger_stats.get("missing_treated_empty"):
        empty_inputs.append(str(ledger_path))
    if proofs and proofs.get("missing_treated_empty"):
        empty_inputs.append(str(base / "artifacts"))

    payload = {
        "schema": SCHEMA, "role": role, "date_utc": date,
        "generated_utc": now.isoformat(),
        "base_dir": str(base), "project_dir": str(project),
        "out_dir": str(day_dir), "bridge": str(bridge),
        "queue": queue, "gpu": gpu, "worker": worker, "watcher": watcher,
        "proof": {"counts": proof_counts,
                  "watch_events_total": (events or {}).get("total"),
                  "watch_events_today": (events or {}).get("today")},
        "sync": sync, "ledger_slice": ledger_stats,
        "blocking_reasons": blocking, "read_errors": errors,
        "anomalies": anomalies, "ok": not errors,
        "empty_before_first_run": bool(empty_inputs),
        "empty_before_first_run_inputs": empty_inputs,
    }

    atomic_json(day_dir / "progress.json", payload)
    atomic_bytes(day_dir / "ledger_slice.jsonl", "".join(today_lines).encode())
    atomic_json(day_dir / "proof_status.json", proof_status)
    atomic_json(day_dir / "sync_manifest.json", sync_manifest)
    atomic_bytes(day_dir / "daily_note.md",
                 build_note(payload, proof_status, sync_manifest, ledger_stats).encode())
    return payload, (0 if not errors else 1)


# --- selftest (temp fixtures only; no real paths touched) -----------------------

def selftest():
    import tempfile
    checks = []
    date = "2026-12-07"
    now = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)

    def stamp(day, hour=10):
        return f"{day}T{hour:02d}:00:00+00:00"

    def write(path: Path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def jwrite(path: Path, doc):
        write(path, json.dumps(doc))

    impl = Path(__file__).read_text().split("def selftest")[0]
    assert "subprocess" not in impl and "nvidia-smi" not in impl
    assert "os.system" not in impl and "paramiko" not in impl
    checks.append("no_remote_no_gpu_no_shell_in_implementation")

    with tempfile.TemporaryDirectory(prefix="rra_daily_selftest_") as td:
        td = Path(td)

        # 1. Empty directories / missing inputs: fail-closed, nothing guessed.
        base = td / "empty_base"
        base.mkdir()
        project = td / "empty_project"
        project.mkdir()
        out = td / "out_empty"
        payload, code = run_daily("secondary", base, project, out,
                                  bridge=td / "absent_bridge", date=date, now=now)
        assert code == 1 and payload["ok"] is False
        day = out / date
        for name in ("progress.json", "ledger_slice.jsonl", "proof_status.json",
                     "sync_manifest.json", "daily_note.md"):
            assert (day / name).is_file(), name
        assert payload["queue"]["total"] is None and payload["gpu"]["free_mb"] is None
        assert payload["proof"]["counts"] == {"PASS": 0, "FAIL": 0, "UNREADABLE": 0}
        assert payload["ledger_slice"]["rows_total"] == 0
        assert payload["ledger_slice"]["rows_today"] == 0
        assert payload["ledger_slice"]["missing_treated_empty"] is True
        assert payload["empty_before_first_run"] is True
        assert str(base / "ledger.jsonl") in payload["empty_before_first_run_inputs"]
        assert str(base / "artifacts") in payload["empty_before_first_run_inputs"]
        assert payload["sync"]["n_imported"] is None
        assert payload["sync"]["watch_report_present"] is False
        assert (day / "ledger_slice.jsonl").read_bytes() == b""
        sm = json.loads((day / "sync_manifest.json").read_text())
        assert sm["present"] is False and sm["files"] == [] and sm["n_files"] is None
        sources = {e["source"] for e in payload["read_errors"]}
        assert str(base / WORKER_PROGRESS_REL) in sources
        assert str(base / PROOF_EVENTS_REL) in sources
        assert str(td / "absent_bridge") in sources
        assert str(base / "ledger.jsonl") not in sources
        assert str(base / "artifacts") not in sources
        note = (day / "daily_note.md").read_text()
        assert "fail-closed" in note and "读取失败" in note
        assert "empty_before_first_run: True" in note
        assert not list(day.glob("*.tmp.*"))
        checks.append("empty_dirs_missing_ledger_artifacts_empty_others_fail_closed")

        # 1b. Missing ledger/artifacts ALONE are the pre-first-run empty
        #     state: with every other input healthy the run is clean (exit 0).
        base = td / "prefirst_base"
        jwrite(base / WORKER_PROGRESS_REL,
               {"state": "waiting", "updated_utc": now.isoformat(), "free_mb": 9000,
                "queue_snapshot": {"total": 808, "done": 0, "remaining": 808}})
        write(base / PROOF_EVENTS_REL, "")
        empty_bridge = td / "empty_bridge"
        empty_bridge.mkdir()
        out = td / "out_prefirst"
        payload, code = run_daily("secondary", base, project, out,
                                  bridge=empty_bridge, date=date, now=now)
        assert code == 0 and payload["ok"] is True and payload["read_errors"] == []
        assert payload["empty_before_first_run"] is True
        assert payload["ledger_slice"]["rows_total"] == 0
        assert payload["ledger_slice"]["rows_today"] == 0
        assert payload["proof"]["counts"] == {"PASS": 0, "FAIL": 0, "UNREADABLE": 0}
        assert payload["queue"]["total"] == 808
        assert "empty_before_first_run: True" in (out / date / "daily_note.md").read_text()
        checks.append("missing_ledger_artifacts_alone_exit0_empty_before_first_run")

        # 2. Corrupt JSON everywhere: recorded, never fatal, never guessed.
        base = td / "corrupt_base"
        write(base / WORKER_PROGRESS_REL, "{broken")
        write(base / "ledger.jsonl", "not-json\n" + json.dumps(
            {"run_id": "ft_a_ra_s0", "status": "done", "updated_utc": stamp(date)}) + "\n")
        write(base / PROOF_EVENTS_REL, "not-json\n" + json.dumps(
            {"ts": stamp(date), "event": "proof_pass", "run_id": "ft_a_ra_s0"}) + "\n")
        jwrite(base / "artifacts/ft_a_ra_s0/proof.json",
               {"run_id": "ft_a_ra_s0", "pass": True})
        jwrite(base / "artifacts/ft_b_ra_s0/proof.json",
               {"run_id": "ft_b_ra_s0", "pass": False, "reasons": ["metric mismatch"]})
        write(base / "artifacts/ft_c_ra_s0/proof.json", "{broken")
        write(base / "artifacts/ft_d_ra_s0/proof.json", "[]")
        write(project / WATCH_REPORT_REL, "{broken")
        out = td / "out_corrupt"
        payload, code = run_daily("secondary", base, project, out,
                                  bridge=td / "absent_bridge", date=date, now=now)
        assert code == 1
        assert payload["worker"] is None
        assert payload["proof"]["counts"] == {"PASS": 1, "FAIL": 1, "UNREADABLE": 2}
        assert payload["sync"]["watch_report_present"] is True
        assert payload["sync"]["watch_report_parsed"] is False
        assert payload["sync"]["n_imported"] is None
        assert payload["ledger_slice"]["bad_json_lines"] == 1
        assert payload["ledger_slice"]["rows_today"] == 1
        err_sources = {e["source"] for e in payload["read_errors"]}
        assert str(base / "ledger.jsonl") in err_sources
        assert str(base / PROOF_EVENTS_REL) in err_sources
        assert str(base / "artifacts/ft_c_ra_s0/proof.json") in err_sources
        assert str(base / "artifacts/ft_d_ra_s0/proof.json") in err_sources
        ps = json.loads((out / date / "proof_status.json").read_text())
        assert ps["watch_events"]["bad_lines"] == 1
        assert ps["watch_events"]["by_event"] == {"proof_pass": 1}
        assert ps["watch_events"]["today"] == 1
        checks.append("corrupt_json_fail_closed_verdicts_and_counts")

        # 2b. A corrupt ledger ALONE (everything else healthy) is fail-closed:
        #     ok=false, exit 1, and it is NOT the pre-first-run empty state.
        base = td / "corrupt_ledger_base"
        jwrite(base / WORKER_PROGRESS_REL,
               {"state": "waiting", "updated_utc": now.isoformat(),
                "queue_snapshot": {"total": 808, "done": 0, "remaining": 808}})
        write(base / PROOF_EVENTS_REL, "")
        (base / "artifacts").mkdir(parents=True)
        write(base / "ledger.jsonl", "{broken\n")
        clean_project = td / "clean_project"
        clean_project.mkdir()
        out = td / "out_corrupt_ledger"
        payload, code = run_daily("secondary", base, clean_project, out,
                                  bridge=empty_bridge, date=date, now=now)
        assert code == 1 and payload["ok"] is False
        assert payload["empty_before_first_run"] is False
        assert payload["ledger_slice"]["missing_treated_empty"] is False
        assert payload["ledger_slice"]["bad_json_lines"] == 1
        assert payload["ledger_slice"]["rows_today"] == 0
        assert [e["source"] for e in payload["read_errors"]] == [str(base / "ledger.jsonl")]
        checks.append("corrupt_ledger_alone_fail_closed_not_empty_state")

        # 3. Ledger day filter: only target-UTC-date rows, original bytes kept.
        base = td / "filter_base"
        rows = [
            ({"run_id": "r_today", "status": "done", "updated_utc": stamp(date)}, True),
            ({"run_id": "r_yesterday", "status": "done", "updated_utc": stamp("2026-12-06")}, False),
            ({"run_id": "r_tomorrow", "status": "done", "updated_utc": stamp("2026-12-08")}, False),
            ({"run_id": "r_zulu", "status": "done", "updated_utc": f"{date}T23:59:59Z"}, True),
            ({"run_id": "r_naive", "status": "done", "updated_utc": f"{date}T00:00:00"}, True),
            ({"run_id": "r_offset", "status": "done",
              "updated_utc": "2026-12-08T00:30:00+08:00"}, True),  # 2026-12-07T16:30Z
            ({"run_id": "r_missing"}, False),
            ({"run_id": "r_badtime", "updated_utc": "not-a-time"}, False),
        ]
        lines = [json.dumps(r) + "\n" for r, _ in rows]
        write(base / "ledger.jsonl", "".join(lines) + "garbage\n")
        jwrite(base / WORKER_PROGRESS_REL, {"state": "waiting", "updated_utc": stamp(date)})
        write(base / PROOF_EVENTS_REL, "")
        (base / "artifacts").mkdir(parents=True)
        out = td / "out_filter"
        payload, code = run_daily("secondary", base, project, out,
                                  bridge=td / "absent_bridge", date=date, now=now)
        sliced = (out / date / "ledger_slice.jsonl").read_text().splitlines(keepends=True)
        expected = [line for line, (_, keep) in zip(lines, rows) if keep]
        assert sliced == expected
        st = payload["ledger_slice"]
        assert st["rows_total"] == 9 and st["rows_today"] == 4
        assert st["other_day"] == 2 and st["bad_json_lines"] == 1
        assert st["missing_updated_utc"] == 1 and st["unparseable_updated_utc"] == 1
        checks.append("ledger_slice_utc_day_filter_original_bytes")

        # 4. Bridge SHA manifest: files only, correct bytes/sha256, no dirs.
        bridge = td / "bridge"
        payloads = {
            "runs/ft_x_ra_s0/result.json": b'{"run_id": "ft_x_ra_s0", "status": "CONVERGED"}',
            "runs/ft_x_ra_s0/manifest.json": b'{"schema": "rra_sync_manifest_v1"}',
            "runs/ft_x_ra_s0/nested/deep.txt": b"deep file",
            "ledger/ft_x_ra_s0.jsonl": b'{"run_id": "ft_x_ra_s0"}\n',
            "sync_report.json": b'{"paused": false}',
        }
        for rel, data in payloads.items():
            path = bridge / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (bridge / "empty_dir").mkdir()
        out = td / "out_sha"
        payload, code = run_daily("secondary", base, project, out,
                                  bridge=bridge, date=date, now=now)
        sm = json.loads((out / date / "sync_manifest.json").read_text())
        assert sm["present"] is True and sm["n_files"] == len(payloads)
        assert sm["total_bytes"] == sum(len(d) for d in payloads.values())
        assert sm["n_run_manifests"] == 1 and sm["n_ledger_slices"] == 1
        assert {r["path"] for r in sm["files"]} == set(payloads)
        for entry in sm["files"]:
            data = payloads[entry["path"]]
            assert entry["bytes"] == len(data)
            assert entry["sha256"] == hashlib.sha256(data).hexdigest()
            assert (bridge / entry["path"]).is_file()  # never a directory entry
        assert not any(e["path"] in ("runs", "ledger", "empty_dir") for e in sm["files"])
        assert payload["sync"]["bridge_files"] == len(payloads)
        checks.append("sha_manifest_files_only_bytes_sha256")

        # 5. Healthy secondary end-to-end: recorded numbers propagate, exit 0.
        base = td / "healthy_base"
        progress = {"worker_id": 0, "pid": 4242, "state": "waiting",
                    "run_id": None, "updated_utc": now.isoformat(),
                    "completed_this_worker": 3, "skipped_done": 2,
                    "free_mb": 9000, "disk_free_gb": 150,
                    "reason": "insufficient_free_memory",
                    "blocked_cell": {"run_id": "ft_heavy_ra_s0", "gate_mb": 20000},
                    "queue_snapshot": {"total": 808, "done": 5, "remaining": 803,
                                       "by_stage": {"S0": {"total": 120, "done": 5}},
                                       "quarantined": [], "cooldowns": []}}
        jwrite(base / WORKER_PROGRESS_REL, progress)
        write(base / "ledger.jsonl", json.dumps(
            {"run_id": "ft_a_ra_s0", "status": "done", "updated_utc": stamp(date)}) + "\n")
        write(base / PROOF_EVENTS_REL, json.dumps(
            {"ts": stamp(date), "event": "pass_summary", "ran": 1, "pass": 1}) + "\n")
        jwrite(base / "artifacts/ft_a_ra_s0/proof.json",
               {"run_id": "ft_a_ra_s0", "pass": True})
        watch_doc = {"schema": "rra_watch_report_v1", "updated_utc": stamp(date),
                     "host": "primary", "paused": False, "n_imported": 1,
                     "n_up_to_date": 2, "n_rejected": 0, "n_accepted": 1,
                     "n_rejected_evidence": 0, "n_canonical_accepted": 1, "n_nonformal": 0}
        healthy_project = td / "healthy_project"
        jwrite(healthy_project / WATCH_REPORT_REL, watch_doc)
        out = td / "out_healthy"
        payload, code = run_daily("secondary", base, healthy_project, out,
                                  bridge=bridge, date=date, now=now)
        assert code == 0 and payload["ok"] is True and payload["read_errors"] == []
        assert payload["queue"]["total"] == 808 and payload["queue"]["done"] == 5
        assert payload["queue"]["remaining"] == 803
        assert payload["gpu"]["free_mb"] == 9000 and payload["gpu"]["used_mb"] is None
        assert payload["worker"]["state"] == "waiting" and payload["worker"]["pid"] == 4242
        assert payload["worker"]["age_seconds"] is not None
        assert payload["proof"]["counts"] == {"PASS": 1, "FAIL": 0, "UNREADABLE": 0}
        assert payload["sync"]["n_imported"] == 1 and payload["sync"]["n_canonical_accepted"] == 1
        assert {"reason": "insufficient_free_memory",
                "blocked_cell": progress["blocked_cell"],
                "source": str(base / WORKER_PROGRESS_REL)} in payload["blocking_reasons"]
        reloaded = json.loads((out / date / "progress.json").read_text())
        assert reloaded == payload
        checks.append("healthy_secondary_propagates_recorded_state_exit0")

        # 6. Primary: canonical watch report + receipts; canonical ledger slice;
        #    the secondary ledger is never read.
        canonical = td / "canonical"
        jwrite(canonical / WATCH_REPORT_REL, dict(watch_doc, paused=False))
        jwrite(canonical / "proof/ft_a_ra_s0.sync_import.json",
               {"schema": "rra_sync_import_v1", "rid": "ft_a_ra_s0", "stage": "S0",
                "proof_status": "accepted", "proof_verdict": "PASS",
                "canonical_accepted": True, "acceptance_reason": "formal_stage",
                "imported_utc": stamp(date)})
        jwrite(canonical / "proof/sub/ft_b_ra_s0.sync_import.json",
               {"rid": "ft_b_ra_s0", "stage": "S0", "proof_status": "rejected_evidence",
                "proof_verdict": "FAIL", "canonical_accepted": False,
                "acceptance_reason": "proof_not_pass", "imported_utc": stamp(date)})
        write(canonical / "proof/ft_bad_ra_s0.sync_import.json", "{broken")
        write(canonical / "ledger.jsonl", json.dumps(
            {"run_id": "ft_a_ra_s0", "status": "done", "updated_utc": stamp(date)}) + "\n"
            + json.dumps({"run_id": "ft_old_ra_s0", "status": "done",
                          "updated_utc": stamp("2026-12-06")}) + "\n")
        # Secondary ledger with a today row that must NOT leak into primary.
        write(base / "ledger.jsonl", json.dumps(
            {"run_id": "SECONDARY_MUST_NOT_APPEAR", "status": "done",
             "updated_utc": stamp(date)}) + "\n")
        out = td / "out_primary"
        payload, code = run_daily("primary", base, canonical, out,
                                  bridge=bridge, date=date, now=now)
        assert code == 1  # one unreadable receipt recorded
        assert payload["queue"]["total"] is None and payload["gpu"]["free_mb"] is None
        assert payload["worker"] is None and payload["watcher"]["host"] == "primary"
        counts = payload["proof"]["counts"]
        assert counts["accepted"] == 1 and counts["rejected_evidence"] == 1
        assert counts["unreadable"] == 1 and counts["canonical_accepted_true"] == 1
        sliced = (out / date / "ledger_slice.jsonl").read_text()
        assert "ft_a_ra_s0" in sliced and "SECONDARY_MUST_NOT_APPEAR" not in sliced
        assert "ft_old_ra_s0" not in sliced
        assert payload["ledger_slice"]["source"] == str(canonical / "ledger.jsonl")
        assert payload["sync"]["n_imported"] == 1
        ps = json.loads((out / date / "proof_status.json").read_text())
        assert ps["sync_imports"]["total"] == 3
        checks.append("primary_canonical_only_never_secondary_ledger")

        # 7. Primary without a watch report: required input, fail-closed.
        bare = td / "bare_canonical"
        bare.mkdir()
        out = td / "out_primary_bare"
        payload, code = run_daily("primary", base, bare, out,
                                  bridge=bridge, date=date, now=now)
        assert code == 1
        assert any(e["source"] == str(bare / WATCH_REPORT_REL)
                   for e in payload["read_errors"])
        assert any(e["source"] == str(bare / "proof") for e in payload["read_errors"])
        assert payload["proof"]["counts"] is None
        assert payload["ledger_slice"]["rows_total"] == 0
        assert payload["ledger_slice"]["rows_today"] == 0
        assert payload["ledger_slice"]["missing_treated_empty"] is True
        assert payload["empty_before_first_run"] is True
        assert not any(e["source"] == str(bare / "ledger.jsonl")
                       for e in payload["read_errors"])
        checks.append("primary_missing_watch_report_fail_closed_ledger_empty")

        # 8. Stale heartbeat and proof rid mismatch surface as anomalies.
        stale_base = td / "stale_base"
        jwrite(stale_base / WORKER_PROGRESS_REL,
               {"state": "running", "updated_utc": "2026-12-07T00:00:00+00:00",
                "free_mb": 100})
        write(stale_base / "ledger.jsonl", "")
        write(stale_base / PROOF_EVENTS_REL, "")
        jwrite(stale_base / "artifacts/ft_dir_ra_s0/proof.json",
               {"run_id": "ft_other_ra_s0", "pass": True})
        stale_project = td / "stale_project"
        stale_project.mkdir()
        out = td / "out_stale"
        payload, code = run_daily("secondary", stale_base, stale_project, out,
                                  bridge=bridge, date=date, now=now)
        assert code == 0
        assert any("stale" in a for a in payload["anomalies"])
        assert any("run_id != dir" in a for a in payload["anomalies"])
        checks.append("stale_heartbeat_and_rid_mismatch_anomalies")

        # 9. Present-but-unusable inputs stay fail-closed, never "empty":
        #    wrong path kind (dir where a file belongs, file where a dir
        #    belongs) and, for non-root, a chmod-000 unreadable ledger.
        bad_base = td / "unusable_base"
        jwrite(bad_base / WORKER_PROGRESS_REL,
               {"state": "waiting", "updated_utc": now.isoformat()})
        write(bad_base / PROOF_EVENTS_REL, "")
        (bad_base / "ledger.jsonl").mkdir(parents=True)
        write(bad_base / "artifacts", "not a directory")
        out = td / "out_unusable"
        payload, code = run_daily("secondary", bad_base, stale_project, out,
                                  bridge=bridge, date=date, now=now)
        assert code == 1 and payload["empty_before_first_run"] is False
        assert payload["ledger_slice"]["rows_total"] is None
        assert payload["proof"]["counts"] is None
        errs = {e["source"]: e["error"] for e in payload["read_errors"]}
        assert "not a regular file" in errs[str(bad_base / "ledger.jsonl")]
        assert "not a directory" in errs[str(bad_base / "artifacts")]
        if os.geteuid() != 0:
            perm_base = td / "perm_base"
            jwrite(perm_base / WORKER_PROGRESS_REL,
                   {"state": "waiting", "updated_utc": now.isoformat()})
            write(perm_base / PROOF_EVENTS_REL, "")
            ledger = perm_base / "ledger.jsonl"
            write(ledger, "")
            (perm_base / "artifacts").mkdir()
            ledger.chmod(0)
            try:
                payload, code = run_daily("secondary", perm_base, stale_project,
                                          td / "out_perm", bridge=bridge,
                                          date=date, now=now)
                assert code == 1
                assert payload["ledger_slice"]["rows_total"] is None
                assert payload["ledger_slice"]["missing_treated_empty"] is False
                assert any(e["source"] == str(ledger) and "unreadable" in e["error"]
                           for e in payload["read_errors"])
            finally:
                ledger.chmod(0o644)
        checks.append("present_but_unusable_ledger_artifacts_still_fail_closed")

        # 10. Queue fallback: running_heartbeat progress has no queue_snapshot;
        #     --queue + latest ledger status (latest wins) + CONVERGED binding.
        fb_base = td / "fb_base"
        jwrite(fb_base / WORKER_PROGRESS_REL,
               {"state": "running_heartbeat", "pid": 7, "run_id": "ft_r1_ra_s0",
                "updated_utc": now.isoformat(), "free_mb": 3000, "elapsed_s": 120})
        write(fb_base / PROOF_EVENTS_REL, "")
        (fb_base / "artifacts").mkdir(parents=True)
        rows = [
            {"run_id": "ft_r1_ra_s0", "status": "running", "updated_utc": stamp(date)},
            {"run_id": "ft_r2_ra_s0", "status": "running", "updated_utc": stamp(date)},
            {"run_id": "ft_r2_ra_s0", "status": "done", "updated_utc": stamp(date)},
            {"run_id": "ft_r3_ra_s0", "status": "done", "updated_utc": stamp(date)},
            {"run_id": "ft_r4_ra_s0", "status": "done", "updated_utc": stamp(date)},
        ]
        write(fb_base / "ledger.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        jwrite(fb_base / "artifacts/ft_r2_ra_s0/result.json",
               {"run_id": "ft_r2_ra_s0", "status": "CONVERGED"})
        jwrite(fb_base / "artifacts/ft_r3_ra_s0/result.json",
               {"run_id": "ft_r3_ra_s0", "status": "RUNNING"})
        jwrite(fb_base / "artifacts/ft_r5_ra_s0/result.json",
               {"run_id": "ft_r5_ra_s0", "status": "CONVERGED"})  # no ledger row
        jobs = [{"job_id": f"j{i}", "run_id": f"ft_r{i}_ra_s0", "stage": "S0"}
                for i in range(1, 6)]
        qpath = td / "jobs.json"
        jwrite(qpath, jobs)
        out = td / "out_fb"
        payload, code = run_daily("secondary", fb_base, stale_project, out,
                                  bridge=empty_bridge, date=date, now=now, queue=qpath)
        assert code == 0 and payload["ok"] is True, payload["read_errors"]
        q = payload["queue"]
        assert (q["total"], q["done"], q["remaining"]) == (5, 1, 4)
        assert q["source"] == str(qpath)
        assert q["by_stage"] == {"S0": {"total": 5, "done": 1}}
        assert q["quarantined"] is None and q["cooldowns"] is None
        assert not any(b.get("reason") == "queue_snapshot_unavailable"
                       for b in payload["blocking_reasons"])
        assert json.loads((out / date / "progress.json").read_text())["queue"] == q
        # out_root candidate: r4's CONVERGED result lives outside artifacts/.
        alt = td / "fb_alt"
        jwrite(alt / "ft_r4_ra_s0/result.json",
               {"run_id": "ft_r4_ra_s0", "status": "CONVERGED"})
        jobs[3]["out_root"] = str(alt)
        jwrite(qpath, jobs)
        payload, code = run_daily("secondary", fb_base, stale_project, td / "out_fb2",
                                  bridge=empty_bridge, date=date, now=now, queue=qpath)
        assert code == 0 and (payload["queue"]["done"], payload["queue"]["remaining"]) == (2, 3)
        # {"jobs": [...]} dict form is accepted too.
        jwrite(qpath, {"jobs": jobs})
        payload, code = run_daily("secondary", fb_base, stale_project, td / "out_fb3",
                                  bridge=empty_bridge, date=date, now=now, queue=qpath)
        assert code == 0 and payload["queue"]["total"] == 5
        checks.append("queue_fallback_heartbeat_latest_wins_converged_binding")

        # 11. Corrupt / missing / invalid queue: fail-closed, never guessed.
        write(qpath, "{broken")
        payload, code = run_daily("secondary", fb_base, stale_project, td / "out_fq1",
                                  bridge=empty_bridge, date=date, now=now, queue=qpath)
        assert code == 1 and payload["queue"]["total"] is None
        assert any(e["source"] == str(qpath) for e in payload["read_errors"])
        assert any(b.get("reason") == "queue_snapshot_unavailable"
                   for b in payload["blocking_reasons"])
        payload, code = run_daily("secondary", fb_base, stale_project, td / "out_fq2",
                                  bridge=empty_bridge, date=date, now=now,
                                  queue=td / "absent_jobs.json")
        assert code == 1 and payload["queue"]["total"] is None
        jwrite(qpath, [{"run_id": "ft_ok_ra_s0"}, "not-a-dict",
                       {"job_id": "no_rid"}, {"run_id": "ft_ok_ra_s0"}])
        payload, code = run_daily("secondary", fb_base, stale_project, td / "out_fq3",
                                  bridge=empty_bridge, date=date, now=now, queue=qpath)
        assert code == 1 and payload["queue"]["total"] == 1
        assert any("invalid or duplicate" in e["error"] for e in payload["read_errors"])
        checks.append("corrupt_missing_invalid_queue_fail_closed")

        # 12. A worker queue_snapshot always wins over --queue (the queue file
        #     is not even read); primary ignores --queue entirely.
        snap_base = td / "snap_base"
        jwrite(snap_base / WORKER_PROGRESS_REL,
               {"state": "waiting", "updated_utc": now.isoformat(),
                "queue_snapshot": {"total": 808, "done": 5, "remaining": 803}})
        write(snap_base / "ledger.jsonl", "")
        write(snap_base / PROOF_EVENTS_REL, "")
        (snap_base / "artifacts").mkdir()
        write(qpath, "{broken")
        payload, code = run_daily("secondary", snap_base, stale_project, td / "out_snap",
                                  bridge=empty_bridge, date=date, now=now, queue=qpath)
        assert code == 0 and payload["queue"]["total"] == 808
        assert payload["queue"]["source"] == str(snap_base / WORKER_PROGRESS_REL)
        payload, code = run_daily("primary", snap_base, canonical, td / "out_pq",
                                  bridge=bridge, date=date, now=now, queue=qpath)
        assert payload["queue"]["total"] is None
        assert not any(e["source"] == str(qpath) for e in payload["read_errors"])
        checks.append("snapshot_precedence_and_primary_ignores_queue")

    print(json.dumps({"selftest": "pass", "n_checks": len(checks), "checks": checks},
                     indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=("secondary", "primary"), default="secondary")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR,
                        help="secondary storage root (default /root/rna_resource_adaptation)")
    parser.add_argument("--project-dir", default=DEFAULT_PROJECT_DIR,
                        help="project/canonical root (default /home/cunyuliu/rna-resource-adaptation)")
    parser.add_argument("--out-dir", default=None,
                        help="output root (default <base-dir>/daily); writes go to <out>/<date>/")
    parser.add_argument("--date", default=None,
                        help="UTC date YYYY-MM-DD (default today UTC)")
    parser.add_argument("--queue", default=None,
                        help="queue JSON fallback (secondary only; ignored for"
                             " primary) when worker progress has no queue_snapshot,"
                             " e.g. queue/jobs_20261207.json")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    date = args.date
    if date is not None:
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            parser.error(f"--date must be YYYY-MM-DD, got {date!r}")
    payload, code = run_daily(args.role, args.base_dir, args.project_dir,
                              args.out_dir, date=date, queue=args.queue)
    print(json.dumps({"date_utc": payload["date_utc"], "role": payload["role"],
                      "ok": payload["ok"], "out_dir": payload["out_dir"],
                      "empty_before_first_run": payload["empty_before_first_run"],
                      "n_read_errors": len(payload["read_errors"]),
                      "queue": {k: payload["queue"][k]
                                for k in ("total", "done", "remaining")},
                      "blocking_reasons": [b.get("reason")
                                           for b in payload["blocking_reasons"]]},
                     ensure_ascii=False, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())