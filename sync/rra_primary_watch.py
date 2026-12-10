#!/usr/bin/env python3
"""Primary-node idempotent importer for RNA-LM resource-adaptation (project rra).

Watches the shared /teams bridge published by rra_sync.py and imports verified
run packages into the canonical root:

    <canonical>/results/<rid>/{result.json,plateau.json,split_evidence.json,
                               job.json,head.pt}
    plus audit copies of {proof.json,evaluation_summary.json,test_manifest.json,
                          proof_log.txt} when present
    <canonical>/proof/<rid>/{evaluation_summary.json,
                             per_sample_test_predictions.npz,test_manifest.json,
                             proof.json,proof_log.txt}   (when present)
    <canonical>/logs/<rid>/log.txt
    <canonical>/manifests/<rid>.manifest.json   (bridge manifest copy)
    <canonical>/manifests/_import_state.json    (idempotency state)
    <canonical>/manifests/_watch_report.json    (latest pass report)
    <canonical>/proof/<rid>.sync_import.json    (SHA-verified import receipt)
    <canonical>/ledger.jsonl                    (ledger slices, latest-wins merge)

Guarantees:
- only jobs owned by this project are imported: the real runner emits ``ft_``
  run_ids shared with other projects, so ownership = RID prefix ``ft_`` AND
  job.out_suffix starting with ``_ra_`` (full job-schema validation); foreign
  ``ft_`` jobs without the ``_ra_`` suffix are rejected;
- every payload file and the ledger slice is SHA-256 verified against the
  bridge manifest BEFORE anything is written; corrupt packages are rejected
  and leave the canonical tree untouched;
- idempotent: an unchanged manifest with intact destinations is a no-op;
- disk watermark: canonical free space below --min-free-gb (default 5GB) or an
  unreadable statvfs pauses the pass (fail closed);
- never overwrites unrelated files: writes are confined to the paths above,
  keyed by RID; best.ckpt never crosses the bridge and is never imported;
- acceptance: proof_status=accepted requires proof.json present and passing
  (rra_proof.py "pass": true, or legacy status/verdict PASS). canonical_accepted
  is true ONLY for an accepted proof from a formal stage (S0-S6); a PASS proof
  from a non-formal stage (e.g. dryrun/smoke) stays proof_status=accepted but
  canonical_accepted=false with acceptance_reason=nonformal_stage. A non-PASS
  proof is still imported as rejected evidence (proof_status=rejected_evidence,
  canonical_accepted=false); runs without proof keep the legacy behavior
  (proof_status=no_proof, canonical_accepted=null). The NPZ prediction file is
  SHA-verified and size-capped like every other payload file.

Usage:
    python rra_primary_watch.py --once
    python rra_primary_watch.py --watch --interval 300
    python rra_primary_watch.py --selftest
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rra_sync as base  # noqa: E402  (shared contract/helpers, same directory)

DEFAULT_CANONICAL = Path('/home/cunyuliu/rna-resource-adaptation')
IMPORT_RECEIPT_SCHEMA = 'rra_sync_import_v1'
FORMAL_STAGES = frozenset(f'S{i}' for i in range(7))  # S0-S6; anything else is non-formal
RESULT_FILES = ('result.json', 'plateau.json', 'split_evidence.json', 'job.json', 'head.pt')
PROOF_AUDIT_FILES = ('proof.json', 'evaluation_summary.json', 'test_manifest.json', 'proof_log.txt')
STATE_NAME = '_import_state.json'
REPORT_NAME = '_watch_report.json'
WATCH_LOCK_NAME = '_watch.lock'
LEDGER_LOCK_NAME = 'ledger.lock'


def _row_ts(row):
    try:
        return datetime.fromisoformat(row.get('updated_utc', '')).timestamp()
    except (ValueError, TypeError):
        pass
    try:
        return float(row.get('ts', 0))
    except (ValueError, TypeError):
        return 0.0


def _norm_row(row):
    return json.dumps(row, sort_keys=True, allow_nan=False)


def verify_package(bridge, rid, manifest, rid_prefix=base.RID_PREFIX):
    """Full pre-write verification. Returns (errors, job, result). Any error
    means the package must NOT be imported."""
    errors = []
    bridge = Path(bridge)
    pkg = bridge / 'runs' / rid
    if manifest.get('schema') != base.MANIFEST_SCHEMA:
        errors.append(f'unknown manifest schema: {manifest.get("schema")}')
    if manifest.get('project') != base.PROJECT:
        errors.append(f'foreign project: {manifest.get("project")}')
    if manifest.get('rid') != rid or manifest.get('run_id') != rid:
        errors.append('manifest rid/run_id mismatch')
    if not base.rid_owned(rid, rid_prefix):
        errors.append(f'foreign rid: {rid}')
    job = result = None
    try:
        job = base.load_json(pkg / 'job.json')
    except (OSError, ValueError):
        errors.append('unreadable bridge job.json')
    if job is not None:
        errors.extend(base.validate_job(job, rid_prefix))
        if job.get('run_id') != rid:
            errors.append('job.run_id != rid')
    try:
        result = base.load_json(pkg / 'result.json')
    except (OSError, ValueError):
        errors.append('unreadable bridge result.json')
    if result is not None and result.get('run_id') != rid:
        errors.append('result.run_id != rid')
    for name, meta in (manifest.get('files') or {}).items():
        if name not in base.SYNC_FILE_NAMES or base.is_forbidden_file(name):
            errors.append(f'forbidden/unknown file in manifest: {name}')
            continue
        if not meta.get('present'):
            if name in base.REQUIRED_SYNC_FILES:
                errors.append(f'required file absent: {name}')
            continue
        path = pkg / name
        if not path.is_file():
            errors.append(f'missing bridge file: {name}')
            continue
        try:
            if path.stat().st_size != meta.get('bytes'):
                errors.append(f'size mismatch: {name}')
                continue
            if base.sha256_file(path) != meta.get('sha256'):
                errors.append(f'sha256 mismatch: {name}')
        except OSError:
            # /teams fuse lag: file vanished between is_file and stat/read (TOCTOU)
            errors.append(f'file unreadable/vanished: {name}')
            continue
    slice_meta = manifest.get('ledger_slice') or {}
    if slice_meta.get('present'):
        slice_path = bridge / 'ledger' / f'{rid}.jsonl'
        if not slice_path.is_file():
            errors.append('missing ledger slice')
        elif base.sha256_file(slice_path) != slice_meta.get('sha256'):
            errors.append('sha256 mismatch: ledger slice')
        else:
            for line in slice_path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    errors.append('unreadable ledger slice row')
                    break
                if row.get('run_id') != rid or not base.rid_owned(row.get('run_id')):
                    errors.append('ledger slice contains foreign run_id')
                    break
    return errors, job, result


def _dest_map(canonical, rid, manifest):
    """Bridge file name -> canonical destination tuple for every present file.
    Proof artifacts land in proof/<rid>/; the four text proof files additionally
    get an audit copy in results/<rid>/ (the NPZ stays proof-only)."""
    canonical = Path(canonical)
    dest = {}
    for name, meta in (manifest.get('files') or {}).items():
        if not meta.get('present'):
            continue
        if name == 'log.txt':
            dest[name] = (canonical / 'logs' / rid / 'log.txt',)
        elif name in base.PROOF_FILE_NAMES:
            targets = [canonical / 'proof' / rid / name]
            if name in PROOF_AUDIT_FILES:
                targets.append(canonical / 'results' / rid / name)
            dest[name] = tuple(targets)
        elif name in RESULT_FILES:
            dest[name] = (canonical / 'results' / rid / name,)
    return dest


def _acceptance(bridge, rid, manifest, job):
    """Canonical acceptance is derived from the SHA-verified proof.json itself,
    never from the manifest's observability field. Non-PASS => rejected
    evidence (imported, but canonical_accepted=False). PASS => proof accepted,
    but canonical_accepted=True only for formal stages S0-S6; dryrun/smoke and
    any other non-formal stage are recorded with acceptance_reason=
    nonformal_stage (fail closed on unknown stages)."""
    meta = (manifest.get('files') or {}).get('proof.json') or {}
    if not meta.get('present'):
        return {'proof_status': 'no_proof', 'proof_verdict': None,
                'canonical_accepted': None, 'acceptance_reason': 'no_proof'}
    proof_path = Path(bridge) / 'runs' / rid / 'proof.json'
    verdict = base.proof_verdict(proof_path)
    try:
        doc = base.load_json(proof_path)
        proof_rid = doc.get('run_id') if isinstance(doc, dict) else None
    except (OSError, ValueError):
        proof_rid = None
    if proof_rid is not None and proof_rid != rid:
        verdict = 'RID_MISMATCH'
    accepted = verdict == 'PASS'
    if not accepted:
        return {'proof_status': 'rejected_evidence', 'proof_verdict': verdict,
                'canonical_accepted': False, 'acceptance_reason': 'proof_not_pass'}
    stage = (job or {}).get('stage')
    formal = isinstance(stage, str) and stage.strip().upper() in FORMAL_STAGES
    return {'proof_status': 'accepted', 'proof_verdict': verdict,
            'canonical_accepted': formal,
            'acceptance_reason': 'formal_stage' if formal else 'nonformal_stage'}


def _already_imported(canonical, rid, manifest, manifest_sha):
    state_path = Path(canonical) / 'manifests' / STATE_NAME
    try:
        state = base.load_json(state_path)
    except (OSError, ValueError):
        return False
    entry = state.get(rid)
    if not entry or entry.get('manifest_sha256') != manifest_sha:
        return False
    for name, dests in _dest_map(canonical, rid, manifest).items():
        meta = manifest['files'][name]
        for dest in dests:
            if not dest.is_file() or base.sha256_file(dest) != meta['sha256']:
                return False
    manifest_copy = Path(canonical) / 'manifests' / f'{rid}.manifest.json'
    if not manifest_copy.is_file() or base.sha256_file(manifest_copy) != manifest_sha:
        return False
    return True


def merge_ledger_slice(canonical, rid, slice_rows):
    """Append slice rows into the canonical ledger under flock (local /home
    disk: flock is atomic here, unlike cross-node /teams). Idempotent via
    normalized-row dedup; latest updated_utc wins per RID. Returns n_appended."""
    canonical = Path(canonical)
    ledger = canonical / 'ledger.jsonl'
    lock = canonical / LEDGER_LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    existing_norm, latest_ts = set(), {}
    if ledger.is_file():
        with ledger.open() as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                r = row.get('run_id')
                if not r:
                    continue
                existing_norm.add(_norm_row(row))
                latest_ts[r] = max(latest_ts.get(r, 0.0), _row_ts(row))
    appended = 0
    with open(lock, 'a') as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            # Re-read under the lock: another writer may have appended since.
            if ledger.is_file():
                existing_norm, latest_ts = set(), {}
                with ledger.open() as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        r = row.get('run_id')
                        if not r:
                            continue
                        existing_norm.add(_norm_row(row))
                        latest_ts[r] = max(latest_ts.get(r, 0.0), _row_ts(row))
            to_append = []
            for row in slice_rows:
                if row.get('run_id') != rid:
                    continue
                norm = _norm_row(row)
                if norm in existing_norm:
                    continue
                if rid in latest_ts and _row_ts(row) < latest_ts[rid]:
                    continue
                to_append.append(norm)
                existing_norm.add(norm)
                latest_ts[rid] = max(latest_ts.get(rid, 0.0), _row_ts(row))
            if to_append:
                with ledger.open('a') as f:
                    for norm in to_append:
                        f.write(norm + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                appended = len(to_append)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return appended


def import_package(canonical, bridge, rid, manifest, manifest_sha, job):
    """Write one verified package. Only RID-keyed paths are touched."""
    canonical, bridge = Path(canonical), Path(bridge)
    pkg = bridge / 'runs' / rid
    dest_map = _dest_map(canonical, rid, manifest)
    for name, dests in dest_map.items():
        data = (pkg / name).read_bytes()
        for dest in dests:
            base.atomic_write_bytes(dest, data)
    manifest_bytes = (pkg / 'manifest.json').read_bytes()
    base.atomic_write_bytes(canonical / 'manifests' / f'{rid}.manifest.json', manifest_bytes)
    n_appended = 0
    slice_meta = manifest.get('ledger_slice') or {}
    if slice_meta.get('present'):
        rows = [json.loads(x) for x in
                (bridge / 'ledger' / f'{rid}.jsonl').read_text().splitlines()]
        n_appended = merge_ledger_slice(canonical, rid, rows)
    acceptance = _acceptance(bridge, rid, manifest, job)
    receipt = {
        'schema': IMPORT_RECEIPT_SCHEMA,
        'project': base.PROJECT,
        'rid': rid,
        'job_id': job.get('job_id'),
        'stage': job.get('stage'),
        'manifest_sha256': manifest_sha,
        'files_verified': {name: meta['sha256'] for name, meta in manifest['files'].items()
                           if meta.get('present')},
        'ledger_slice_sha256': slice_meta.get('sha256'),
        'ledger_rows_appended': n_appended,
        'protocol_warnings': manifest.get('protocol_warnings', []),
        'imported_utc': base.utc(),
        'import_host': socket.gethostname(),
        **acceptance,
    }
    base.atomic_json(canonical / 'proof' / f'{rid}.sync_import.json', receipt)
    state_path = canonical / 'manifests' / STATE_NAME
    try:
        state = base.load_json(state_path)
    except (OSError, ValueError):
        state = {}
    state[rid] = {'manifest_sha256': manifest_sha, 'imported_utc': receipt['imported_utc'],
                  'files': {name: meta['sha256'] for name, meta in manifest['files'].items()
                            if meta.get('present')},
                  **acceptance}
    base.atomic_json(state_path, state)
    return {'rid': rid, 'action': 'imported',
            'files': sum(len(d) for d in dest_map.values()),
            'ledger_rows_appended': n_appended, **acceptance}


def watch_pass(bridge=base.DEFAULT_BRIDGE, canonical=DEFAULT_CANONICAL,
               rid_prefix=base.RID_PREFIX, min_free_gb=base.MIN_FREE_GB_DEFAULT):
    bridge, canonical = Path(bridge), Path(canonical)
    report = {'schema': 'rra_watch_report_v1', 'project': base.PROJECT,
              'host': socket.gethostname(), 'updated_utc': base.utc(),
              'bridge': str(bridge), 'canonical': str(canonical),
              'paused': False, 'imported': [], 'up_to_date': [], 'rejected': []}
    free = base.disk_free_gb(base.nearest_existing_ancestor(canonical))
    report['canonical_free_gb'] = free
    if free is None or free < min_free_gb:
        report['paused'] = True
        report['pause_reason'] = f'canonical free {free}GB < {min_free_gb}GB (or unreadable)'
        report['n_imported'] = report['n_up_to_date'] = report['n_rejected'] = 0
        report['n_accepted'] = report['n_rejected_evidence'] = 0
        report['n_canonical_accepted'] = report['n_nonformal'] = 0
        return report
    runs_dir = bridge / 'runs'
    packages = sorted(runs_dir.glob('*/manifest.json')) if runs_dir.is_dir() else []
    for manifest_path in packages:
        rid = manifest_path.parent.name
        if not base.rid_owned(rid, rid_prefix):
            report['rejected'].append({'rid': rid, 'reason': 'foreign_rid'})
            continue
        try:
            manifest = base.load_json(manifest_path)
        except (OSError, ValueError):
            report['rejected'].append({'rid': rid, 'reason': 'unreadable manifest'})
            continue
        try:
            errors, job, _result = verify_package(bridge, rid, manifest, rid_prefix)
        except OSError as exc:
            report['rejected'].append({'rid': rid, 'reason': f'verify OSError (fuse lag): {exc}'})
            continue
        if errors:
            report['rejected'].append({'rid': rid, 'reason': '; '.join(errors)})
            continue
        manifest_sha = base.sha256_file(manifest_path)
        if _already_imported(canonical, rid, manifest, manifest_sha):
            report['up_to_date'].append({'rid': rid})
            continue
        free = base.disk_free_gb(base.nearest_existing_ancestor(canonical))
        if free is None or free < min_free_gb:
            report['paused'] = True
            report['pause_reason'] = f'canonical free {free}GB < {min_free_gb}GB mid-pass'
            break
        try:
            outcome = import_package(canonical, bridge, rid, manifest, manifest_sha, job)
        except (OSError, RuntimeError, ValueError) as exc:
            report['rejected'].append({'rid': rid, 'reason': f'import error: {exc}'})
            continue
        report['imported'].append(outcome)
    report['n_imported'] = len(report['imported'])
    report['n_up_to_date'] = len(report['up_to_date'])
    report['n_rejected'] = len(report['rejected'])
    report['n_accepted'] = sum(1 for o in report['imported']
                               if o.get('proof_status') == 'accepted')
    report['n_rejected_evidence'] = sum(1 for o in report['imported']
                                        if o.get('proof_status') == 'rejected_evidence')
    report['n_canonical_accepted'] = sum(1 for o in report['imported']
                                         if o.get('canonical_accepted') is True)
    report['n_nonformal'] = sum(1 for o in report['imported']
                                if o.get('acceptance_reason') == 'nonformal_stage')
    for sub in ('results', 'logs', 'proof', 'manifests'):
        (canonical / sub).mkdir(parents=True, exist_ok=True)
    try:
        base.atomic_json(canonical / 'manifests' / REPORT_NAME, report, verify=False)
    except (OSError, RuntimeError):
        pass
    return report


def acquire_watch_lock(canonical):
    """Single-watcher guard on local /home disk (flock is safe here)."""
    lock_path = Path(canonical) / 'manifests' / WATCH_LOCK_NAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open('w')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.write(f'{os.getpid()} {base.utc()}\n')
    handle.flush()
    return handle


# --- selftest ---------------------------------------------------------------

def selftest():
    import tempfile
    checks = []
    with tempfile.TemporaryDirectory(prefix='rra_watch_selftest_') as td:
        fx = base.build_selftest_fixture(td)
        bridge = Path(td) / 'bridge'
        canonical = Path(td) / 'canonical'
        rid = fx['rid']
        report = base.sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert report['n_synced'] == 3 and report['n_errors'] == 0

        # Unrelated files that must survive every pass untouched.
        (canonical / 'results').mkdir(parents=True)
        unrelated = canonical / 'results' / 'unrelated.txt'
        unrelated.write_text('other-project-data')
        (canonical / 'proof').mkdir(parents=True)
        pred_proof = canonical / 'proof' / f'{rid}.prediction_proof.json'
        pred_proof.write_text('{"owned_by":"proof_worker"}')

        r1 = watch_pass(bridge, canonical)
        assert not r1['paused'] and r1['n_imported'] == 3 and r1['n_rejected'] == 0, r1
        assert r1['n_accepted'] == 1 and r1['n_rejected_evidence'] == 1
        assert r1['n_canonical_accepted'] == 1 and r1['n_nonformal'] == 0
        for name in ('result.json', 'plateau.json', 'split_evidence.json', 'job.json', 'head.pt'):
            dest = canonical / 'results' / rid / name
            assert dest.is_file(), name
            assert base.sha256_file(dest) == base.sha256_file(bridge / 'runs' / rid / name)
        assert (canonical / 'logs' / rid / 'log.txt').is_file()
        # Full PASS proof set: proof/<rid>/ holds all five; results/<rid>/ holds
        # the four text audit copies but NOT the NPZ.
        for name in base.PROOF_FILE_NAMES:
            dest = canonical / 'proof' / rid / name
            assert dest.is_file(), name
            assert base.sha256_file(dest) == base.sha256_file(bridge / 'runs' / rid / name)
        for name in PROOF_AUDIT_FILES:
            assert (canonical / 'results' / rid / name).is_file(), name
        assert not (canonical / 'results' / rid / 'per_sample_test_predictions.npz').exists()
        assert not list(canonical.rglob('best.ckpt')) and not list(canonical.rglob('*.ckpt'))
        assert unrelated.read_text() == 'other-project-data'
        assert pred_proof.read_text() == '{"owned_by":"proof_worker"}'
        receipt = base.load_json(canonical / 'proof' / f'{rid}.sync_import.json')
        assert receipt['schema'] == IMPORT_RECEIPT_SCHEMA and receipt['rid'] == rid
        assert receipt['proof_status'] == 'accepted' and receipt['canonical_accepted'] is True
        assert receipt['proof_verdict'] == 'PASS'
        assert receipt['acceptance_reason'] == 'formal_stage'
        ledger_lines = (canonical / 'ledger.jsonl').read_text().splitlines()
        rows = [json.loads(x) for x in ledger_lines]
        assert len(rows) == 2 and all(r['run_id'] == rid for r in rows)
        assert rid.startswith('ft_') and rid.endswith('_ra_s0')
        checks.append('real_queue_ft_ra_job_imported')
        checks.append('proof_package_imported_accepted')
        checks.append('import_sha_verified_no_overwrite')

        # Backward compat: no-proof run imports exactly like before, no
        # acceptance claim, no proof/<rid>/ directory created.
        rid_np = fx['rid_noproof']
        assert (canonical / 'results' / rid_np / 'result.json').is_file()
        assert not (canonical / 'proof' / rid_np).exists()
        r_np = base.load_json(canonical / 'proof' / f'{rid_np}.sync_import.json')
        assert r_np['proof_status'] == 'no_proof' and r_np['canonical_accepted'] is None
        assert r_np['acceptance_reason'] == 'no_proof'
        checks.append('no_proof_backward_compatible')

        # FAIL proof: imported as rejected evidence, never canonical accepted.
        rid_fail = fx['rid_fail']
        assert (canonical / 'proof' / rid_fail / 'proof.json').is_file()
        assert (canonical / 'results' / rid_fail / 'proof.json').is_file()
        assert not (canonical / 'proof' / rid_fail / 'per_sample_test_predictions.npz').exists()
        r_fail = base.load_json(canonical / 'proof' / f'{rid_fail}.sync_import.json')
        assert r_fail['proof_status'] == 'rejected_evidence'
        assert r_fail['canonical_accepted'] is False and r_fail['proof_verdict'] == 'FAIL'
        assert r_fail['acceptance_reason'] == 'proof_not_pass'
        state = base.load_json(canonical / 'manifests' / STATE_NAME)
        assert state[rid_fail]['canonical_accepted'] is False
        assert state[rid]['canonical_accepted'] is True
        checks.append('fail_proof_rejected_evidence_not_accepted')

        r2 = watch_pass(bridge, canonical)
        assert r2['n_imported'] == 0 and r2['n_up_to_date'] == 3
        assert (canonical / 'ledger.jsonl').read_text().splitlines() == ledger_lines
        checks.append('idempotent_second_pass_ledger_dedup')

        # Tampered bridge payload: rejected, canonical untouched.
        pkg_result = bridge / 'runs' / rid / 'result.json'
        original = pkg_result.read_bytes()
        canonical_result = canonical / 'results' / rid / 'result.json'
        before = canonical_result.read_bytes()
        pkg_result.write_bytes(original[:-1] + b'X')  # same length: exercises SHA path
        r3 = watch_pass(bridge, canonical)
        assert r3['n_imported'] == 0 and r3['n_rejected'] == 1
        assert 'sha256 mismatch' in r3['rejected'][0]['reason']
        assert canonical_result.read_bytes() == before
        pkg_result.write_bytes(original)
        checks.append('corrupt_package_rejected_canonical_intact')

        # Length-changing tamper is caught by the size gate before SHA.
        pkg_result.write_bytes(original + b'tampered')
        r3b = watch_pass(bridge, canonical)
        assert r3b['n_imported'] == 0
        assert 'size mismatch' in r3b['rejected'][0]['reason']
        assert canonical_result.read_bytes() == before
        pkg_result.write_bytes(original)
        checks.append('size_mismatch_rejected')

        # Same-length tamper of the NPZ and of proof.json: SHA gate rejects,
        # canonical copies stay intact.
        for name in ('per_sample_test_predictions.npz', 'proof.json'):
            src = bridge / 'runs' / rid / name
            blob = src.read_bytes()
            dest = canonical / 'proof' / rid / name
            kept = dest.read_bytes()
            src.write_bytes(blob[:-1] + bytes([blob[-1] ^ 0xFF]))
            rt = watch_pass(bridge, canonical)
            assert rt['n_imported'] == 0
            assert any('sha256 mismatch' in x['reason'] for x in rt['rejected'])
            assert dest.read_bytes() == kept
            src.write_bytes(blob)
        checks.append('proof_artifact_tamper_rejected')

        # Republished run (attempt 2) is re-imported; ledger stays deduped.
        result = json.loads((fx['run_dir'] / 'result.json').read_text())
        result['best_val'] = 0.72
        (fx['run_dir'] / 'result.json').write_text(json.dumps(result))
        rs = base.sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert rs['n_synced'] == 1
        r4 = watch_pass(bridge, canonical)
        assert r4['n_imported'] == 1
        assert json.loads(canonical_result.read_text())['best_val'] == 0.72
        assert (canonical / 'ledger.jsonl').read_text().splitlines() == ledger_lines
        checks.append('republished_run_reimported')

        # FAIL -> PASS proof upgrade: republished package is re-imported and
        # only then becomes canonical accepted.
        fail_proof_path = fx['run_dir_fail'] / 'proof.json'
        fp = json.loads(fail_proof_path.read_text())
        fp['pass'] = True
        fp['reasons'] = []
        fail_proof_path.write_text(json.dumps(fp))
        rs2 = base.sync_pass(fx['runs_root'], bridge, fx['ledger'])
        assert rs2['n_synced'] == 1
        r4b = watch_pass(bridge, canonical)
        assert r4b['n_imported'] == 1 and r4b['n_accepted'] == 1
        r_fail2 = base.load_json(canonical / 'proof' / f'{rid_fail}.sync_import.json')
        assert r_fail2['canonical_accepted'] is True and r_fail2['proof_verdict'] == 'PASS'
        assert r_fail2['acceptance_reason'] == 'formal_stage'
        checks.append('fail_to_pass_upgrade_reimport_accepted')

        # Non-formal stages (dryrun/smoke): a PASS proof is imported with
        # proof_status=accepted but NEVER canonical accepted; the receipt and
        # import state record acceptance_reason=nonformal_stage. Separate
        # bridge/canonical so the fixture counts above stay unchanged.
        dry_runs = Path(td) / 'dryruns'
        dry_bridge = Path(td) / 'dry_bridge'
        dry_canonical = Path(td) / 'dry_canonical'
        dry_rids = {}
        for stage, suffix in (('dryrun', '_ra_dryrun_mod'), ('smoke', '_ra_smoke_ssp')):
            rid_dry = f'ft_rnasc30m_full_modification_random_s17_n32_lr1e-5{suffix}'
            run_dry = dry_runs / stage / rid_dry
            run_dry.mkdir(parents=True)
            job_dry = base.make_fixture_job(rid_dry, stage=stage, out_suffix=suffix,
                                            out_root='/root/rna_resource_adaptation/dryrun')
            job_dry['args'] = ['--smoke', '--n-test', '32', '--out-suffix', suffix]
            (run_dry / 'job.json').write_text(json.dumps(job_dry))
            (run_dry / 'result.json').write_text(json.dumps(
                {'run_id': rid_dry, 'status': 'CONVERGED', 'best_val': 0.5}))
            (run_dry / 'proof.json').write_text(json.dumps(
                {'schema': 'rra_proof_v1', 'run_id': rid_dry, 'pass': True, 'reasons': []}))
            (run_dry / 'proof_log.txt').write_text('RESULT PASS reasons=[]\n')
            dry_rids[stage] = rid_dry
        rs_dry = base.sync_pass(dry_runs, dry_bridge)
        assert rs_dry['n_synced'] == 2 and rs_dry['n_errors'] == 0, rs_dry
        rd = watch_pass(dry_bridge, dry_canonical)
        assert rd['n_imported'] == 2 and rd['n_rejected'] == 0, rd
        assert rd['n_accepted'] == 2 and rd['n_rejected_evidence'] == 0
        assert rd['n_canonical_accepted'] == 0 and rd['n_nonformal'] == 2
        for stage, rid_dry in dry_rids.items():
            r_dry = base.load_json(dry_canonical / 'proof' / f'{rid_dry}.sync_import.json')
            assert r_dry['stage'] == stage
            assert r_dry['proof_status'] == 'accepted' and r_dry['proof_verdict'] == 'PASS'
            assert r_dry['canonical_accepted'] is False
            assert r_dry['acceptance_reason'] == 'nonformal_stage'
        dry_state = base.load_json(dry_canonical / 'manifests' / STATE_NAME)
        assert all(dry_state[r]['canonical_accepted'] is False for r in dry_rids.values())
        rd2 = watch_pass(dry_bridge, dry_canonical)
        assert rd2['n_imported'] == 0 and rd2['n_up_to_date'] == 2
        checks.append('dryrun_smoke_pass_nonformal_not_canonical')

        # Foreign ft_ job WITHOUT the _ra_ out_suffix: passes the prefix gate
        # but is refused by job-schema project isolation, even with a valid
        # manifest and correct SHAs.
        foreign_rid = 'ft_old_project_cell'
        fpkg = bridge / 'runs' / foreign_rid
        fpkg.mkdir(parents=True)
        fjob = base.make_fixture_job(foreign_rid, out_suffix='efg_s0_cal')
        (fpkg / 'job.json').write_text(json.dumps(fjob))
        (fpkg / 'result.json').write_text(json.dumps({'run_id': foreign_rid, 'status': 'CONVERGED'}))
        fmanifest = {'schema': base.MANIFEST_SCHEMA, 'project': base.PROJECT,
                     'rid': foreign_rid, 'run_id': foreign_rid,
                     'files': {'job.json': {'present': True, 'bytes': (fpkg / 'job.json').stat().st_size,
                                            'sha256': base.sha256_file(fpkg / 'job.json')},
                               'result.json': {'present': True, 'bytes': (fpkg / 'result.json').stat().st_size,
                                               'sha256': base.sha256_file(fpkg / 'result.json')}},
                     'ledger_slice': {'present': False, 'n_rows': 0}}
        base.atomic_json(fpkg / 'manifest.json', fmanifest)
        r5 = watch_pass(bridge, canonical)
        assert r5['n_imported'] == 0
        assert any(x['rid'] == foreign_rid and '_ra_' in x['reason']
                   for x in r5['rejected'])
        assert not (canonical / 'results' / foreign_rid).exists()
        checks.append('foreign_ft_without_ra_suffix_refused')

        # Non-ft_ prefix is refused at the RID gate before any file reads.
        other_prefix = bridge / 'runs' / 'efg_old_cell'
        other_prefix.mkdir(parents=True)
        base.atomic_json(other_prefix / 'manifest.json',
                         dict(fmanifest, rid='efg_old_cell', run_id='efg_old_cell'))
        r5b = watch_pass(bridge, canonical)
        assert r5b['n_imported'] == 0
        assert any(x['rid'] == 'efg_old_cell' and x['reason'] == 'foreign_rid'
                   for x in r5b['rejected'])
        assert not (canonical / 'results' / 'efg_old_cell').exists()
        checks.append('foreign_prefix_refused')

        # Incomplete package (no manifest yet) is invisible to the watcher.
        partial = bridge / 'runs' / 'ft_s0_partial_ra_s0'
        partial.mkdir(parents=True)
        (partial / 'result.json').write_text('{}')
        r6 = watch_pass(bridge, canonical)
        assert not any(x['rid'] == 'ft_s0_partial_ra_s0' for x in r6['rejected'])
        assert not (canonical / 'results' / 'ft_s0_partial_ra_s0').exists()
        checks.append('incomplete_package_ignored')

        # Disk watermark pauses the watcher, fail closed on unreadable statvfs.
        saved = base.disk_free_gb
        try:
            base.disk_free_gb = lambda path: 1.0
            r7 = watch_pass(bridge, canonical)
            assert r7['paused'] and r7['n_imported'] == 0
            base.disk_free_gb = lambda path: None
            assert watch_pass(bridge, canonical)['paused']
        finally:
            base.disk_free_gb = saved
        checks.append('disk_watermark_pause_fail_closed')

        # Single-watcher lock.
        lock = acquire_watch_lock(canonical)
        assert lock is not None
        assert acquire_watch_lock(canonical) is None
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        checks.append('single_watcher_lock')

        # First import into a nested not-yet-existing canonical: the watermark
        # must statvfs the nearest existing ancestor (shared helper), not fail
        # closed on a missing path; the canonical tree is created normally.
        nested_canonical = Path(td) / 'deepc' / 'nested' / 'canonical'
        assert not nested_canonical.parent.exists()
        assert base.nearest_existing_ancestor(nested_canonical) == Path(td).resolve()
        seen = {}
        saved = base.disk_free_gb
        try:
            def _spy(path):
                seen['path'] = Path(path)
                return 100.0
            base.disk_free_gb = _spy
            r8 = watch_pass(bridge, nested_canonical)
            assert not r8['paused'] and r8['n_imported'] == 3, r8
            assert seen['path'].exists()
            assert (nested_canonical / 'results' / rid / 'result.json').is_file()
            assert (nested_canonical / 'proof' / rid / 'proof.json').is_file()
            assert (nested_canonical / 'manifests' / STATE_NAME).is_file()
        finally:
            base.disk_free_gb = saved
        assert base.disk_free_gb(base.nearest_existing_ancestor(
            Path(td) / 'x' / 'y' / 'z')) is not None
        checks.append('nested_missing_canonical_first_import')

    print('rra_primary_watch selftest PASS: ' + ', '.join(checks))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--bridge', default=str(base.DEFAULT_BRIDGE))
    parser.add_argument('--canonical', default=str(DEFAULT_CANONICAL))
    parser.add_argument('--rid-prefix', default=base.RID_PREFIX,
                        help='runner run_id prefix (default ft_); project isolation '
                             'additionally requires out_suffix starting with _ra_')
    parser.add_argument('--min-free-gb', type=float, default=base.MIN_FREE_GB_DEFAULT)
    parser.add_argument('--watch', action='store_true', help='loop instead of one pass')
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    while True:
        lock = acquire_watch_lock(args.canonical)
        if lock is None:
            print('another watcher holds the lock; exiting', file=sys.stderr)
            return 1
        try:
            report = watch_pass(args.bridge, args.canonical, args.rid_prefix, args.min_free_gb)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        print(json.dumps({k: report[k] for k in
                          ('updated_utc', 'paused', 'n_imported', 'n_up_to_date', 'n_rejected')
                          if k in report}, sort_keys=True))
        for rej in report['rejected']:
            print(f'REJECTED {rej}', file=sys.stderr)
        if not args.watch:
            return 1 if report['rejected'] else 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())