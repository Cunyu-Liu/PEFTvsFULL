#!/usr/bin/env python3
"""Secondary-node exporter for RNA-LM resource-adaptation (project rra).

Copies ONLY the small per-run artifacts of each finished run into the shared
/teams bridge, together with the run's ledger slice and a SHA-256 manifest.
best.ckpt (and any other bulk checkpoint) is NEVER copied.

Bridge layout (single writer per run package, manifest published last):
    <bridge>/runs/<rid>/{result.json,plateau.json,split_evidence.json,
                         head.pt,job.json,log.txt,manifest.json}
    plus optional proof artifacts when present in the run dir:
        {evaluation_summary.json,per_sample_test_predictions.npz,
         test_manifest.json,proof.json,proof_log.txt}
    <bridge>/ledger/<rid>.jsonl
    <bridge>/sync_report.json

A run is exportable when its run dir holds result.json + job.json, the result
status is terminal (default CONVERGED), result.run_id == job.run_id, and the
job belongs to THIS project: the real runner emits ``ft_`` run_ids shared with
other projects, so ownership = RID prefix ``ft_`` AND job.out_suffix starting
with ``_ra_`` (e.g. run_id ``ft_..._ra_s0``, out_suffix ``_ra_s0_cal``).
Foreign ``ft_`` jobs without the ``_ra_`` suffix are never exported. Missing
optional files are recorded as present=false in the manifest; required files
are result.json and job.json. The NPZ prediction file obeys the same per-file
size cap (default 256MB) as everything else; best.ckpt stays forbidden. The
manifest records proof_verdict (PASS/FAIL/UNREADABLE/null) for observability;
the primary watcher re-derives acceptance from proof.json itself. Re-running
the exporter is idempotent: unchanged runs are skipped, changed runs are
republished atomically (files first, manifest last).

The primary-side importer is rra_primary_watch.py, which shares the helpers
and the manifest schema defined here.

Usage:
    python rra_sync.py --once
    python rra_sync.py --watch --interval 300
    python rra_sync.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = 'rna-resource-adaptation'
MANIFEST_SCHEMA = 'rra_sync_manifest_v1'
RID_PREFIX = 'ft_'
OUT_SUFFIX_PREFIX = '_ra_'

DEFAULT_BRIDGE = Path('/teams/HoulabData_1788502323/liucunyu/rna-resource-adaptation/bridge')
DEFAULT_RUNS_ROOT = Path('/root/rna_resource_adaptation')
DEFAULT_LEDGER_NAME = 'ledger.jsonl'

TASK_MODULE = {
    'modification': 'rnafteval.finetune_base',
    'mrl': 'rnafteval.finetune_mrl',
    'secondary-structure': 'rnafteval.finetune_ssp',
    'crispr-off-target': 'rnafteval.finetune_clf',
}

JOB_REQUIRED_KEYS = (
    'job_id', 'stage', 'priority', 'model', 'strategy', 'task', 'split', 'seed',
    'n_train', 'requested_n', 'lr', 'rank', 'alpha', 'batch_size', 'epochs',
    'gate_mb', 'module', 'args', 'out_root', 'out_suffix', 'run_id',
    'depends_on', 'overlap_of',
)

PROOF_FILE_NAMES = ('evaluation_summary.json', 'per_sample_test_predictions.npz',
                    'test_manifest.json', 'proof.json', 'proof_log.txt')
SYNC_FILE_NAMES = ('result.json', 'plateau.json', 'split_evidence.json',
                   'head.pt', 'job.json', 'log.txt') + PROOF_FILE_NAMES
REQUIRED_SYNC_FILES = ('result.json', 'job.json')
DONE_STATUSES = ('CONVERGED',)

# Hard checkpoint denylist: head.pt is the only weight file allowed across the
# bridge; best.ckpt and every other bulk weight format stays on the secondary.
FORBIDDEN_EXACT = {'best.ckpt'}
FORBIDDEN_SUFFIXES = ('.ckpt', '.bin', '.safetensors', '.pth', '.pt')
ALLOWED_WEIGHT_NAMES = {'head.pt'}

MAX_FILE_MB_DEFAULT = 256
MIN_FREE_GB_DEFAULT = 5
REQUIRED_PROTOCOL_FLAGS = ('--converge', '--convergence-mode', '--patience',
                           '--min-delta', '--device', '--out-suffix')


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
    except FileNotFoundError:
        return None
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path, data, verify=True, retries=12):
    """tmp + os.replace, then readback SHA verify with retries: the fuse /teams
    mount can lag read-after-write, so a lagging readback is retried, not fatal.
    Used for every bridge payload file so the manifest is never published ahead
    of durable data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_bytes(data)
    os.replace(tmp, path)
    if not verify:
        return
    expected = sha256_bytes(data)
    for attempt in range(retries):
        try:
            if sha256_file(path) == expected:
                return
        except OSError:
            pass
        time.sleep(0.3 * (attempt + 1))
    raise RuntimeError(f'atomic_write_bytes readback mismatch after retries: {path}')


def atomic_json(path, payload, verify=True):
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    atomic_write_bytes(path, data, verify=verify)


def load_json(path):
    return json.loads(Path(path).read_text())


def proof_verdict(path):
    """Verdict from proof.json. rra_proof.py writes "pass": true/false; also
    accept legacy status/verdict == 'PASS'. Anything else is FAIL; unreadable
    or non-object content is UNREADABLE. Never raises."""
    try:
        doc = load_json(path)
    except (OSError, ValueError):
        return 'UNREADABLE'
    if not isinstance(doc, dict):
        return 'UNREADABLE'
    if doc.get('pass') is True:
        return 'PASS'
    if str(doc.get('status', doc.get('verdict', ''))).upper() == 'PASS':
        return 'PASS'
    return 'FAIL'


def disk_free_gb(path):
    """Bounded statvfs: a hung network mount must not wedge the loop. Returns
    None on timeout/error so callers can fail closed (pause)."""
    result = {}

    def _query():
        try:
            result['v'] = shutil.disk_usage(str(path)).free / (1024 ** 3)
        except OSError:
            result['v'] = None

    worker = threading.Thread(target=_query, daemon=True)
    worker.start()
    worker.join(5)
    return result.get('v')


def nearest_existing_ancestor(path):
    """Nearest existing path at or above `path`, for statvfs on bridge trees
    that do not exist yet (first sync must not fail closed just because the
    directory was never created). The filesystem root always exists."""
    path = Path(path).resolve()
    while not path.exists():
        parent = path.parent
        if parent == path:
            break
        path = parent
    return path


def is_forbidden_file(name):
    if name in ALLOWED_WEIGHT_NAMES:
        return False
    if name in FORBIDDEN_EXACT:
        return True
    return name.endswith(FORBIDDEN_SUFFIXES)


def rid_owned(rid, rid_prefix=RID_PREFIX):
    return isinstance(rid, str) and rid.startswith(rid_prefix) and len(rid) > len(rid_prefix)


def validate_job(job, rid_prefix=RID_PREFIX):
    """Ownership + common-schema validation. Returns a list of error strings
    (empty = valid). rank/alpha may be null for Full-FT; overlap_of may be null."""
    errors = []
    if not isinstance(job, dict):
        return ['job.json is not an object']
    for key in JOB_REQUIRED_KEYS:
        if key not in job:
            errors.append(f'missing job key: {key}')
    if errors:
        return errors
    if not isinstance(job['args'], list):
        errors.append('args must be a list')
    if not isinstance(job['depends_on'], list):
        errors.append('depends_on must be a list')
    task = job['task']
    if task not in TASK_MODULE:
        errors.append(f'unknown task: {task}')
    elif job['module'] != TASK_MODULE[task]:
        errors.append(f'module {job["module"]} does not match task {task}')
    if not rid_owned(job['run_id'], rid_prefix):
        errors.append(f'run_id not owned by project prefix {rid_prefix}: {job["run_id"]}')
    suffix = job['out_suffix']
    if not isinstance(suffix, str) or not suffix.startswith(OUT_SUFFIX_PREFIX):
        errors.append(f'out_suffix must start with {OUT_SUFFIX_PREFIX} '
                      f'(project isolation): {suffix!r}')
    if isinstance(job['args'], list) and '--out-suffix' not in job['args']:
        errors.append('args must contain --out-suffix')
    return errors


def protocol_warnings(job):
    """Non-blocking record of missing formal-protocol flags (dry-run jobs may
    legitimately lack them; the queue owner enforces protocol, not the bridge)."""
    args = job.get('args') or []
    return [f'missing protocol flag: {flag}' for flag in REQUIRED_PROTOCOL_FLAGS
            if flag not in args]


def discover_runs(runs_root, rid_prefix=RID_PREFIX, done_statuses=DONE_STATUSES,
                  max_depth=4):
    """Find finished run dirs (result.json + job.json side by side). Returns
    (runs, skipped); each run = {rid, dir, result, job}. Foreign RIDs, invalid
    schemas and non-terminal results are skipped with a reason, never exported."""
    runs, skipped = [], []
    runs_root = Path(runs_root)
    if not runs_root.is_dir():
        return runs, skipped
    root_depth = len(runs_root.parts)
    for dirpath, dirnames, filenames in os.walk(runs_root):
        depth = len(Path(dirpath).parts) - root_depth
        if depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        if 'result.json' not in filenames:
            continue
        run_dir = Path(dirpath)
        try:
            result = load_json(run_dir / 'result.json')
        except (OSError, ValueError):
            skipped.append({'dir': str(run_dir), 'reason': 'unreadable result.json'})
            continue
        rid = result.get('run_id')
        if not rid_owned(rid, rid_prefix):
            skipped.append({'dir': str(run_dir), 'reason': f'foreign rid: {rid}'})
            continue
        if result.get('status') not in done_statuses:
            skipped.append({'dir': str(run_dir), 'rid': rid,
                            'reason': f'not terminal: {result.get("status")}'})
            continue
        if 'job.json' not in filenames:
            skipped.append({'dir': str(run_dir), 'rid': rid, 'reason': 'missing job.json'})
            continue
        try:
            job = load_json(run_dir / 'job.json')
        except (OSError, ValueError):
            skipped.append({'dir': str(run_dir), 'rid': rid, 'reason': 'unreadable job.json'})
            continue
        errors = validate_job(job, rid_prefix)
        if errors:
            skipped.append({'dir': str(run_dir), 'rid': rid, 'reason': '; '.join(errors)})
            continue
        if job.get('run_id') != rid:
            skipped.append({'dir': str(run_dir), 'rid': rid,
                            'reason': 'result.run_id != job.run_id'})
            continue
        runs.append({'rid': rid, 'dir': run_dir, 'result': result, 'job': job})
    runs.sort(key=lambda r: r['rid'])
    return runs, skipped


def ledger_rows_for(ledger_path, rid):
    """All ledger rows for one RID, in file order (the run's ledger slice)."""
    rows = []
    ledger_path = Path(ledger_path)
    if not ledger_path.is_file():
        return rows
    with ledger_path.open() as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('run_id') == rid:
                rows.append(row)
    return rows


def _package_payload(run, ledger_path, max_file_mb):
    """Collect (name -> bytes) for the bridge package plus the ledger slice.
    Enforces the checkpoint denylist and the per-file size cap."""
    run_dir = Path(run['dir'])
    payload, files_meta, missing = {}, {}, []
    for name in SYNC_FILE_NAMES:
        src = run_dir / name
        if is_forbidden_file(name):
            raise RuntimeError(f'forbidden file in sync list: {name}')
        if not src.is_file():
            if name in REQUIRED_SYNC_FILES:
                raise RuntimeError(f'{run["rid"]}: required file missing: {name}')
            missing.append(name)
            files_meta[name] = {'present': False}
            continue
        size = src.stat().st_size
        if size > max_file_mb * 1024 * 1024:
            raise RuntimeError(f'{run["rid"]}: {name} exceeds {max_file_mb}MB cap ({size} bytes)')
        data = src.read_bytes()
        payload[name] = data
        files_meta[name] = {'present': True, 'bytes': size, 'sha256': sha256_bytes(data)}
    rows = ledger_rows_for(ledger_path, run['rid'])
    slice_bytes = ''.join(json.dumps(r, sort_keys=True, allow_nan=False) + '\n'
                          for r in rows).encode()
    return payload, files_meta, missing, slice_bytes, len(rows)


def sync_run(run, bridge, ledger_path, max_file_mb=MAX_FILE_MB_DEFAULT):
    """Export one run package. Idempotent: identical content -> up_to_date."""
    bridge = Path(bridge)
    rid = run['rid']
    pkg_dir = bridge / 'runs' / rid
    manifest_path = pkg_dir / 'manifest.json'
    payload, files_meta, missing, slice_bytes, n_rows = _package_payload(
        run, ledger_path, max_file_mb)
    slice_rel = f'ledger/{rid}.jsonl'
    slice_meta = ({'present': True, 'bytes': len(slice_bytes),
                   'sha256': sha256_bytes(slice_bytes), 'n_rows': n_rows}
                  if n_rows else {'present': False, 'n_rows': 0})

    if manifest_path.is_file():
        try:
            old = load_json(manifest_path)
            same_files = all(
                old.get('files', {}).get(name) == meta
                for name, meta in files_meta.items())
            old_slice = old.get('ledger_slice') or {'present': False, 'n_rows': 0}
            same_slice = (old_slice.get('present') == slice_meta['present']
                          and old_slice.get('sha256') == slice_meta.get('sha256')
                          and old_slice.get('n_rows') == slice_meta['n_rows'])
            if same_files and same_slice:
                return {'rid': rid, 'action': 'up_to_date', 'missing': missing}
            attempt = int(old.get('attempt', 1)) + 1
        except (OSError, ValueError):
            attempt = 1
    else:
        attempt = 1

    # Payload first, manifest last: the watcher only imports complete packages.
    for name, data in payload.items():
        atomic_write_bytes(pkg_dir / name, data)
    if n_rows:
        atomic_write_bytes(bridge / slice_rel, slice_bytes)
    manifest = {
        'schema': MANIFEST_SCHEMA,
        'project': PROJECT,
        'rid': rid,
        'run_id': rid,
        'job_id': run['job'].get('job_id'),
        'stage': run['job'].get('stage'),
        'result_status': run['result'].get('status'),
        'proof_verdict': (proof_verdict(run['dir'] / 'proof.json')
                          if files_meta.get('proof.json', {}).get('present') else None),
        'source_dir': str(run['dir']),
        'source_host': socket.gethostname(),
        'synced_utc': utc(),
        'attempt': attempt,
        'files': files_meta,
        'ledger_slice': dict(slice_meta, path=slice_rel),
        'protocol_warnings': protocol_warnings(run['job']),
    }
    atomic_json(manifest_path, manifest)
    return {'rid': rid, 'action': 'synced', 'attempt': attempt,
            'files': sum(1 for m in files_meta.values() if m.get('present')),
            'bytes': sum(m.get('bytes', 0) for m in files_meta.values()),
            'ledger_rows': n_rows, 'missing': missing}


def sync_pass(runs_root=DEFAULT_RUNS_ROOT, bridge=DEFAULT_BRIDGE, ledger=None,
              rid_prefix=RID_PREFIX, done_statuses=DONE_STATUSES,
              max_file_mb=MAX_FILE_MB_DEFAULT, min_free_gb=MIN_FREE_GB_DEFAULT,
              dry_run=False):
    runs_root = Path(runs_root)
    bridge = Path(bridge)
    ledger = Path(ledger) if ledger else runs_root / DEFAULT_LEDGER_NAME
    report = {'schema': 'rra_sync_report_v1', 'project': PROJECT,
              'host': socket.gethostname(), 'updated_utc': utc(),
              'runs_root': str(runs_root), 'bridge': str(bridge),
              'paused': False, 'synced': [], 'up_to_date': [], 'errors': [],
              'skipped': []}
    free = disk_free_gb(nearest_existing_ancestor(bridge))
    report['bridge_free_gb'] = free
    if free is None or free < min_free_gb:
        report['paused'] = True
        report['pause_reason'] = f'bridge free {free}GB < {min_free_gb}GB (or unreadable)'
        report['n_synced'] = report['n_up_to_date'] = report['n_errors'] = 0
        return report
    runs, skipped = discover_runs(runs_root, rid_prefix, done_statuses)
    report['skipped'] = skipped
    for run in runs:
        if dry_run:
            report['synced'].append({'rid': run['rid'], 'action': 'dry_run'})
            continue
        try:
            outcome = sync_run(run, bridge, ledger, max_file_mb)
        except (OSError, RuntimeError, ValueError) as exc:
            report['errors'].append({'rid': run['rid'], 'error': str(exc)})
            continue
        key = 'up_to_date' if outcome['action'] == 'up_to_date' else 'synced'
        report[key].append(outcome)
    report['n_synced'] = len(report['synced'])
    report['n_up_to_date'] = len(report['up_to_date'])
    report['n_errors'] = len(report['errors'])
    if not dry_run:
        try:
            atomic_json(bridge / 'sync_report.json', report, verify=False)
        except (OSError, RuntimeError):
            pass
    return report


# --- selftest ---------------------------------------------------------------

def make_fixture_job(rid, stage='S0', task='modification', strategy='full',
                     model='RNA-Sc-30M', out_root='/root/rna_resource_adaptation/S0',
                     out_suffix=None):
    suffix = out_suffix if out_suffix is not None else f'_ra_{stage.lower()}_cal'
    return {
        'job_id': rid, 'stage': stage, 'priority': 1, 'model': model,
        'strategy': strategy, 'task': task, 'split': 'random', 'seed': 17,
        'n_train': 1000, 'requested_n': 1000, 'lr': 1e-4,
        'rank': None if strategy == 'full' else 8,
        'alpha': None if strategy == 'full' else 4,
        'batch_size': 8, 'epochs': 10, 'gate_mb': 8000,
        'module': TASK_MODULE[task],
        'args': ['--converge', '--convergence-mode', 'bestval', '--patience', '3',
                 '--min-delta', '0.02', '--device', '0', '--lr', '0.0001',
                 '--out-suffix', suffix],
        'out_root': out_root, 'out_suffix': suffix,
        'run_id': rid, 'depends_on': [], 'overlap_of': None,
    }


def build_selftest_fixture(root):
    """Temp runs_root + ledger with one finished owned run (real-runner style
    ``ft_..._ra_s0`` RID, incl. a forbidden best.ckpt that must never leave the
    node), one RUNNING run, and one foreign ``ft_`` run WITHOUT the ``_ra_``
    out_suffix (another project sharing the same runner)."""
    root = Path(root)
    runs_root = root / 'runs'
    rid = 'ft_rnasc30m_full_modification_random_s17_n1000_lr1e-4_ra_s0'
    run_dir = runs_root / 'S0' / rid
    run_dir.mkdir(parents=True)
    job = make_fixture_job(rid)
    (run_dir / 'job.json').write_text(json.dumps(job))
    (run_dir / 'result.json').write_text(json.dumps(
        {'run_id': rid, 'status': 'CONVERGED', 'best_val': 0.71, 'actual_n': 1000}))
    (run_dir / 'plateau.json').write_text(json.dumps({'run_id': rid, 'plateau_epoch': 4}))
    (run_dir / 'split_evidence.json').write_text(json.dumps({'run_id': rid, 'split': 'random'}))
    (run_dir / 'head.pt').write_bytes(b'fake-head-weights' * 100)
    (run_dir / 'log.txt').write_text('=== START ===\nepoch 1 val 0.71\n=== END RC=0 ===\n')
    (run_dir / 'best.ckpt').write_bytes(b'BULK-CHECKPOINT' * 1000)
    # Full PASS proof set (rra_proof.py writes these into the run dir).
    (run_dir / 'evaluation_summary.json').write_text(json.dumps(
        {'schema': 'rra_proof_v1', 'run_id': rid, 'pass': True, 'value': 0.71}))
    (run_dir / 'per_sample_test_predictions.npz').write_bytes(b'PK\x03\x04fake-npz' * 500)
    (run_dir / 'test_manifest.json').write_text(json.dumps({'run_id': rid, 'n_test': 128}))
    (run_dir / 'proof.json').write_text(json.dumps(
        {'schema': 'rra_proof_v1', 'run_id': rid, 'pass': True, 'reasons': [],
         'checks': {'metric_agreement': True}}))
    (run_dir / 'proof_log.txt').write_text('RESULT PASS reasons=[]\n')

    # Backward-compat run: finished, NO proof artifacts at all.
    rid_noproof = 'ft_rnasc30m_full_modification_random_s17_n1000_lr3e-5_ra_s0'
    run_dir_noproof = runs_root / 'S0' / rid_noproof
    run_dir_noproof.mkdir(parents=True)
    (run_dir_noproof / 'job.json').write_text(json.dumps(make_fixture_job(rid_noproof)))
    (run_dir_noproof / 'result.json').write_text(json.dumps(
        {'run_id': rid_noproof, 'status': 'CONVERGED', 'best_val': 0.69}))
    (run_dir_noproof / 'log.txt').write_text('=== END RC=0 ===\n')

    # FAIL-proof run: partial proof set, must import as rejected evidence.
    rid_fail = 'ft_rnasc100m_lora_mrl_family_s29_n2000_lr1e-4_ra_s0'
    run_dir_fail = runs_root / 'S0' / rid_fail
    run_dir_fail.mkdir(parents=True)
    (run_dir_fail / 'job.json').write_text(json.dumps(
        make_fixture_job(rid_fail, task='mrl', strategy='lora', model='RNA-Sc-100M')))
    (run_dir_fail / 'result.json').write_text(json.dumps(
        {'run_id': rid_fail, 'status': 'CONVERGED', 'best_val': 0.55}))
    (run_dir_fail / 'log.txt').write_text('=== END RC=0 ===\n')
    (run_dir_fail / 'evaluation_summary.json').write_text(json.dumps(
        {'schema': 'rra_proof_v1', 'run_id': rid_fail, 'pass': False, 'value': 0.55}))
    (run_dir_fail / 'proof.json').write_text(json.dumps(
        {'schema': 'rra_proof_v1', 'run_id': rid_fail, 'pass': False,
         'reasons': ['metric mismatch'], 'checks': {'metric_agreement': False}}))
    (run_dir_fail / 'proof_log.txt').write_text("RESULT FAIL reasons=['metric mismatch']\n")

    running = runs_root / 'S0' / 'ft_s0_running_ra_s0'
    running.mkdir(parents=True)
    (running / 'result.json').write_text(json.dumps({'run_id': 'ft_s0_running_ra_s0', 'status': 'RUNNING'}))
    (running / 'job.json').write_text(json.dumps(make_fixture_job('ft_s0_running_ra_s0')))

    foreign = runs_root / 'S0' / 'ft_old_project_cell'
    foreign.mkdir(parents=True)
    (foreign / 'result.json').write_text(json.dumps({'run_id': 'ft_old_project_cell', 'status': 'CONVERGED'}))
    (foreign / 'job.json').write_text(json.dumps(
        make_fixture_job('ft_old_project_cell', out_suffix='efg_s0_cal')))

    ledger = runs_root / 'ledger.jsonl'
    rows = [
        {'run_id': rid, 'status': 'running', 'updated_utc': '2026-12-07T00:00:00+00:00'},
        {'run_id': rid, 'status': 'done', 'updated_utc': '2026-12-07T01:00:00+00:00'},
        {'run_id': 'ft_old_project_cell', 'status': 'done', 'updated_utc': '2026-12-07T00:00:00+00:00'},
    ]
    ledger.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return {'root': root, 'runs_root': runs_root, 'ledger': ledger,
            'rid': rid, 'run_dir': run_dir, 'job': job,
            'rid_noproof': rid_noproof, 'run_dir_noproof': run_dir_noproof,
            'rid_fail': rid_fail, 'run_dir_fail': run_dir_fail}


def selftest():
    import tempfile
    checks = []
    with tempfile.TemporaryDirectory(prefix='rra_sync_selftest_') as td:
        fx = build_selftest_fixture(td)
        bridge = Path(td) / 'bridge'
        rid, run_dir = fx['rid'], fx['run_dir']

        assert is_forbidden_file('best.ckpt')
        assert is_forbidden_file('model.safetensors') and is_forbidden_file('pytorch_model.bin')
        assert not is_forbidden_file('head.pt') and not is_forbidden_file('result.json')
        checks.append('forbidden_file_guard')

        assert validate_job(fx['job']) == []
        real_queue_job = make_fixture_job('ft_rnasc100m_lora_mrl_family_s29_n2000_lr3e-5_ra_s0',
                                          task='mrl', strategy='lora', model='RNA-Sc-100M')
        assert validate_job(real_queue_job) == []
        checks.append('real_queue_ft_ra_job_accepted')
        bad = dict(fx['job'], module='rnafteval.finetune_mrl')
        assert validate_job(bad)
        bad2 = dict(fx['job'], run_id='rra_foreign')
        assert validate_job(bad2)
        bad3 = dict(fx['job'], args=['--lr', '0.0001'])
        assert any('--out-suffix' in e for e in validate_job(bad3))
        bad4 = {k: v for k, v in fx['job'].items() if k != 'overlap_of'}
        assert validate_job(bad4)
        foreign_ft = make_fixture_job('ft_old_project_cell', out_suffix='efg_s0_cal')
        errs = validate_job(foreign_ft)
        assert errs and any('_ra_' in e for e in errs)
        assert validate_job(dict(foreign_ft, out_suffix='')) 
        assert validate_job(dict(foreign_ft, out_suffix='ra_s0_cal'))  # missing leading underscore
        checks.append('foreign_ft_without_ra_suffix_rejected')
        checks.append('job_schema_validation')

        report = sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert not report['paused'] and report['n_errors'] == 0, report
        assert report['n_synced'] == 3
        assert {s['rid'] for s in report['synced']} == {rid, fx['rid_noproof'], fx['rid_fail']}
        assert len(report['skipped']) == 2  # RUNNING + foreign
        pkg = bridge / 'runs' / rid
        for name in SYNC_FILE_NAMES:
            assert (pkg / name).is_file(), name
        assert not (pkg / 'best.ckpt').exists()
        assert not list(bridge.rglob('best.ckpt'))
        assert not list(bridge.rglob('*.ckpt'))
        manifest = load_json(pkg / 'manifest.json')
        assert manifest['schema'] == MANIFEST_SCHEMA and manifest['rid'] == rid
        assert manifest['proof_verdict'] == 'PASS'
        for name, meta in manifest['files'].items():
            if meta.get('present'):
                assert sha256_file(pkg / name) == meta['sha256'], name
        slice_path = bridge / manifest['ledger_slice']['path']
        assert sha256_file(slice_path) == manifest['ledger_slice']['sha256']
        slice_rows = [json.loads(x) for x in slice_path.read_text().splitlines()]
        assert len(slice_rows) == 2 and all(r['run_id'] == rid for r in slice_rows)
        checks.append('export_payload_sha_and_ledger_slice')

        # Proof artifacts cross the bridge under the same SHA manifest; the
        # no-proof run stays backward compatible; FAIL verdict is recorded.
        m_np = load_json(bridge / 'runs' / fx['rid_noproof'] / 'manifest.json')
        assert m_np['proof_verdict'] is None
        assert all(not m_np['files'][n].get('present') for n in PROOF_FILE_NAMES)
        assert not m_np['ledger_slice']['present']
        m_fail = load_json(bridge / 'runs' / fx['rid_fail'] / 'manifest.json')
        assert m_fail['proof_verdict'] == 'FAIL'
        assert m_fail['files']['proof.json']['present']
        assert not m_fail['files']['per_sample_test_predictions.npz']['present']
        assert proof_verdict(pkg / 'proof.json') == 'PASS'
        assert proof_verdict(bridge / 'runs' / fx['rid_fail'] / 'proof.json') == 'FAIL'
        assert proof_verdict(pkg / 'missing.json') == 'UNREADABLE'
        checks.append('proof_artifacts_bridged_and_verdicts')

        # NPZ obeys the per-file size cap (cap between job.json and NPZ sizes).
        runs, _ = discover_runs(fx['runs_root'])
        main_run = next(r for r in runs if r['rid'] == rid)
        try:
            _package_payload(main_run, fx['ledger'], max_file_mb=0.005)
            raise AssertionError('size cap did not trigger')
        except RuntimeError as exc:
            assert 'per_sample_test_predictions.npz' in str(exc) and 'cap' in str(exc)
        checks.append('npz_size_cap_enforced')

        report2 = sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert report2['n_synced'] == 0 and report2['n_up_to_date'] == 3
        checks.append('idempotent_second_pass')

        result = json.loads((run_dir / 'result.json').read_text())
        result['best_val'] = 0.72
        (run_dir / 'result.json').write_text(json.dumps(result))
        report3 = sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert report3['n_synced'] == 1
        manifest3 = load_json(pkg / 'manifest.json')
        assert manifest3['attempt'] == 2
        assert manifest3['files']['result.json']['sha256'] == sha256_file(run_dir / 'result.json')
        checks.append('changed_run_republished_attempt_bump')

        # Required-file absence is an error, never a partial package.
        (run_dir / 'job.json').unlink()
        report4 = sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert report4['n_synced'] == 0
        assert any('job.json' in s.get('reason', '') for s in report4['skipped'])
        checks.append('missing_required_file_skipped')

        # First sync into a nested not-yet-existing bridge: the watermark must
        # statvfs the nearest existing ancestor, not fail closed on a missing
        # path; the bridge tree is created and the run exported normally.
        (run_dir / 'job.json').write_text(json.dumps(fx['job']))  # restore after skip test
        nested_bridge = Path(td) / 'deep' / 'nested' / 'bridge'
        assert not nested_bridge.parent.exists()
        assert nearest_existing_ancestor(nested_bridge) == Path(td).resolve()
        assert nearest_existing_ancestor(fx['runs_root']) == fx['runs_root'].resolve()
        seen = {}
        saved = globals()['disk_free_gb']
        try:
            def _spy(path):
                seen['path'] = Path(path)
                return 100.0
            globals()['disk_free_gb'] = _spy
            report6 = sync_pass(fx['runs_root'], nested_bridge, fx['ledger'])
            assert not report6['paused'] and report6['n_synced'] == 3, report6
            assert seen['path'].exists()
            assert (nested_bridge / 'runs' / rid / 'manifest.json').is_file()
        finally:
            globals()['disk_free_gb'] = saved
        assert disk_free_gb(nearest_existing_ancestor(Path(td) / 'a' / 'b' / 'c')) is not None
        checks.append('nested_missing_bridge_first_sync')

        # Disk watermark pauses the exporter (fail closed).
        saved = globals()['disk_free_gb']
        try:
            globals()['disk_free_gb'] = lambda path: 1.0
            report5 = sync_pass(fx['runs_root'], bridge, fx['ledger'])
            assert report5['paused']
            globals()['disk_free_gb'] = lambda path: None
            assert sync_pass(fx['runs_root'], bridge, fx['ledger'])['paused']
        finally:
            globals()['disk_free_gb'] = saved
        checks.append('disk_watermark_pause_fail_closed')

    print('rra_sync selftest PASS: ' + ', '.join(checks))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-root', default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument('--bridge', default=str(DEFAULT_BRIDGE))
    parser.add_argument('--ledger', default=None,
                        help='secondary ledger.jsonl (default <runs-root>/ledger.jsonl)')
    parser.add_argument('--rid-prefix', default=RID_PREFIX,
                        help='runner run_id prefix (default ft_); project isolation '
                             'additionally requires out_suffix starting with _ra_')
    parser.add_argument('--done-statuses', default=','.join(DONE_STATUSES))
    parser.add_argument('--max-file-mb', type=int, default=MAX_FILE_MB_DEFAULT)
    parser.add_argument('--min-free-gb', type=float, default=MIN_FREE_GB_DEFAULT)
    parser.add_argument('--watch', action='store_true', help='loop instead of one pass')
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    statuses = tuple(s.strip() for s in args.done_statuses.split(',') if s.strip())
    while True:
        report = sync_pass(args.runs_root, args.bridge, args.ledger, args.rid_prefix,
                           statuses, args.max_file_mb, args.min_free_gb, args.dry_run)
        print(json.dumps({k: report[k] for k in
                          ('updated_utc', 'paused', 'n_synced', 'n_up_to_date', 'n_errors')
                          if k in report}, sort_keys=True))
        for err in report['errors']:
            print(f'ERROR {err}', file=sys.stderr)
        if not args.watch:
            return 1 if report['errors'] else 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())