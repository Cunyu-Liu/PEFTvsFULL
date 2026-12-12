#!/usr/bin/env python3
"""RRA single-node memory-gated training scheduler (independent project).

Project: RNA-LM resource-aware adaptation / model substitution (20261207).
Reads queue/jobs_20261207.json (common job schema), polls every 300 s, admits
one heavy job (gate_mb >= HEAVY_GATE_MB) at a time behind a fail-closed
nvidia-smi free-memory gate
(free >= gate_mb + margin, default 2048 MiB), with a 5 s double recheck
under a global admission flock before every launch. The optional per-job
gate_margin_mb field may lower the margin only for dryrun/smoke jobs;
formal S0-S6 stages always keep at least 2048 MiB. Small jobs (any
strategy whose gate is below HEAVY_GATE_MB) may share the GPU only when
free memory covers the sum of active gates plus the candidate gate plus
the margin. Never signals other projects' processes. A fresh proof_active.json
claim in the shared scheduler_state directory (heartbeat_utc within a 180 s
TTL) fail-closes every admission of this project, rechecked under the
admission lock during the 5 s double recheck; an expired claim is ignored,
a present-but-unreadable/malformed claim blocks (fail-closed).

State lives under /root/rna_resource_adaptation (root disk, >= 100 GB free
required); the project ledger is /root/rna_resource_adaptation/ledger.jsonl,
fully independent from the old rna-ft-eval project. A cell is skipped only
when a result.json bound to its run_id reports status CONVERGED. Per-RID
flock prevents double launch; three scientific failures quarantine a RID;
OOM / exit 124 / exit 75 are resource events with exponential cooldown and
never count as failures. rc=2 with CUDA_UNAVAILABLE_ABORT stops the worker
(exit 3) so the supervisor preserves evidence instead of restarting.

Subcommands: discover | worker | selftest. All paths are env-overridable
(RRA_BASE_DIR, RRA_QUEUE_PATH, RRA_STORAGE_ROOT, RRA_STATE_DIR,
RRA_LEDGER_PATH, RRA_ARTIFACT_ROOT, RRA_PYTHON) for local static testing.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

sys.dont_write_bytecode = True

BASE = Path(os.environ.get('RRA_BASE_DIR', '/home/cunyuliu/rna-resource-adaptation'))
QUEUE_PATH = Path(os.environ.get('RRA_QUEUE_PATH', str(BASE / 'queue/jobs_20261207.json')))
STORAGE_ROOT = Path(os.environ.get('RRA_STORAGE_ROOT', '/root/rna_resource_adaptation'))
LEDGER = Path(os.environ.get('RRA_LEDGER_PATH', str(STORAGE_ROOT / 'ledger.jsonl')))
ARTIFACT_ROOT = Path(os.environ.get('RRA_ARTIFACT_ROOT', str(STORAGE_ROOT / 'artifacts')))
STATE = Path(os.environ.get('RRA_STATE_DIR', str(STORAGE_ROOT / 'scheduler_state')))
PYTHON = os.environ.get('RRA_PYTHON', '/home/cunyuliu/llr_env/bin/python')

POLL_SECONDS = 300
MARGIN_MB = 2048
MIN_ROOT_FREE_GB = 100
HEAVY_GATE_MB = 12000
RID_FAILURE_CAP = 3
COOLDOWN_BASE_SECONDS = 300
COOLDOWN_MAX_SECONDS = 3600
CELL_TIMEOUT_SECONDS = 21600
SLOW_SSP_TIMEOUT_SECONDS = 86400
DOUBLE_RECHECK_SECONDS = 5
PROOF_TTL_SECONDS = 180
LAUNCH_SETTLE_SECONDS = 10
LEDGER_FLUSH_WAIT_SECONDS = 30

FORMAL_STAGES = ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6')
DRY_STAGES = ('dryrun', 'smoke')
TASK_MODULES = {
    'modification': 'rnafteval.finetune_base',
    'mrl': 'rnafteval.finetune_mrl',
    'secondary-structure': 'rnafteval.finetune_ssp',
    'crispr-off-target': 'rnafteval.finetune_clf',
}
REQUIRED_KEYS = (
    'job_id', 'stage', 'priority', 'model', 'strategy', 'task', 'split', 'seed',
    'n_train', 'requested_n', 'lr', 'rank', 'alpha', 'batch_size', 'epochs',
    'gate_mb', 'module', 'args', 'out_root', 'out_suffix', 'run_id', 'depends_on',
)
RUN_ENV = {
    'PYTHONPATH': '/home/cunyuliu/rna-resource-adaptation/code:/root/rnaft/pypath:/home/cunyuliu/rna-sc',
    'HF_HOME': '/root/hf_home',
    'HF_ENDPOINT': 'https://hf-mirror.com',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'RNAFT_ARTIFACT_ROOT': str(ARTIFACT_ROOT),
    'RNAFT_LEDGER_PATH': str(LEDGER),
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)
    if json.loads(path.read_text()) != payload:
        raise RuntimeError(f'atomic_json readback mismatch: {path}')


def acquire_nb_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('w')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.write(f'{os.getpid()} {utc()}\n')
    handle.flush()
    return handle


def release_lock(handle):
    if handle is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


# --- queue load and validation ---------------------------------------------

def load_queue(path=None):
    """Return (jobs, errors). Fail-closed: an unreadable/invalid queue yields
    no jobs, never a partial guess."""
    path = Path(path) if path is not None else QUEUE_PATH
    if not path.is_file():
        return [], [{'path': str(path), 'error': 'queue file missing'}]
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return [], [{'path': str(path), 'error': f'queue unreadable: {exc}'}]
    if isinstance(raw, dict):
        raw = raw.get('jobs')
    if not isinstance(raw, list):
        return [], [{'path': str(path), 'error': 'queue must be a list (or {"jobs": [...]})'}]
    jobs, errors, seen = [], [], set()
    all_stages = {j.get('stage') for j in raw if isinstance(j, dict)}
    for index, job in enumerate(raw):
        if not isinstance(job, dict):
            errors.append({'index': index, 'error': 'job must be an object'})
            continue
        try:
            problems = validate_job(job)
        except (KeyError, TypeError, ValueError) as exc:
            problems = [f'validation crashed: {exc}']
        rid = job.get('run_id') or f'<index {index}>'
        if problems:
            errors.append({'run_id': rid, 'job_id': job.get('job_id'),
                           'stage': job.get('stage'), 'errors': problems})
            continue
        if rid in seen:
            errors.append({'run_id': rid, 'stage': job.get('stage'),
                           'error': 'duplicate run_id in queue'})
            continue
        seen.add(rid)
        jobs.append(job)
    known = {j['run_id'] for j in jobs} | {j['job_id'] for j in jobs} | all_stages
    for job in jobs:
        unknown = [d for d in job['depends_on'] if d not in known]
        if unknown:
            errors.append({'run_id': job['run_id'], 'error': f'unknown depends_on: {unknown}'})
    jobs = [j for j in jobs if not any(d not in known for d in j['depends_on'])]
    jobs.sort(key=lambda j: (int(j['priority']), int(j['gate_mb']), j['run_id']))
    return jobs, errors


def _same_value(a, b):
    if str(a) == str(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def _parse_arg_tokens(args):
    """Split an args list into (pairs, flags); raise on malformed tokens."""
    pairs, flags = [], []
    index = 0
    while index < len(args):
        token = args[index]
        if not isinstance(token, str) or not token.startswith('--'):
            raise ValueError(f'args must be --flag [value] tokens, got {token!r}')
        if index + 1 < len(args) and not str(args[index + 1]).startswith('--'):
            pairs.append((token, str(args[index + 1])))
            index += 2
        else:
            flags.append(token)
            index += 1
    return pairs, flags


def is_formal(job):
    return job.get('stage') in FORMAL_STAGES


def is_heavy(job):
    """Heavy = large reservation (gate_mb >= HEAVY_GATE_MB), any strategy.
    Small-gate full cells share the GPU under the sum-of-gates rule."""
    return int(job.get('gate_mb', 0)) >= HEAVY_GATE_MB


def job_margin_mb(job):
    """Effective admission margin. Defaults to MARGIN_MB; only dryrun/smoke
    jobs may lower it via the optional gate_margin_mb field. Formal stages
    are clamped to >= MARGIN_MB and an invalid value fails closed to
    MARGIN_MB."""
    raw = job.get('gate_margin_mb', MARGIN_MB)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        return MARGIN_MB
    if job.get('stage') in DRY_STAGES:
        return raw
    return max(raw, MARGIN_MB)


def canonical_pairs_flags(job):
    pairs = [
        ('--model', str(job['model'])), ('--task', str(job['task'])),
        ('--strategy', str(job['strategy'])), ('--seed', str(job['seed'])),
        ('--split', str(job['split'])), ('--device', '0'),
        ('--epochs', str(job['epochs'])), ('--n-train', str(job['n_train'])),
        ('--lr', str(job['lr'])), ('--batch-size', str(job['batch_size'])),
    ]
    flags = []
    if job['strategy'] in ('lora', 'dora'):
        pairs.append(('--rank', str(job['rank'])))
    if is_formal(job):
        pairs += [('--convergence-mode', 'bestval'), ('--patience', '3'),
                  ('--min-delta', '0.02')]
        flags.append('--converge')
    return pairs, flags


def command_for(job):
    """Build the training argv. Protocol flags are injected by the scheduler
    for formal stages; args may repeat them only with identical values.
    Conflicting duplicates raise ValueError (validation rejects the job)."""
    pairs, flags = canonical_pairs_flags(job)
    cmd = [PYTHON, '-m', job['module']]
    for key, value in pairs:
        cmd += [key, value]
    cmd += flags
    extra_pairs, extra_flags = _parse_arg_tokens([str(x) for x in job['args']])
    for key, value in extra_pairs:
        existing = [v for k, v in pairs if k == key]
        if existing:
            if not _same_value(existing[0], value):
                raise ValueError(f'args conflict: {key} {value!r} != canonical {existing[0]!r}')
            continue
        pairs.append((key, value))
        cmd += [key, value]
    for token in extra_flags:
        if token in flags:
            continue
        if any(k == token for k, _ in pairs):
            raise ValueError(f'args conflict: {token} given as flag but canonical expects a value')
        flags.append(token)
        cmd.append(token)
    return cmd


def validate_job(job):
    problems = []
    for key in REQUIRED_KEYS:
        if key not in job:
            problems.append(f'missing key: {key}')
    if problems:
        return problems
    if job['stage'] not in FORMAL_STAGES + DRY_STAGES:
        problems.append(f'unknown stage: {job["stage"]!r}')
    if job['task'] not in TASK_MODULES:
        problems.append(f'unknown task: {job["task"]!r}')
    elif job['module'] != TASK_MODULES[job['task']]:
        problems.append(f'module {job["module"]!r} != {TASK_MODULES[job["task"]]} for task {job["task"]}')
    if job['strategy'] not in ('full', 'lora', 'dora', 'ia3'):
        problems.append(f'unsupported strategy: {job["strategy"]!r}')
    if job['strategy'] in ('dora', 'ia3') and job['stage'] != 'S5':
        problems.append('dora/ia3 are mechanism-only (S5)')
    if job['split'] not in ('random', 'family'):
        problems.append(f'unsupported split: {job["split"]!r}')
    for key in ('seed', 'n_train', 'batch_size', 'epochs', 'gate_mb', 'priority'):
        if not isinstance(job[key], int) or isinstance(job[key], bool):
            problems.append(f'{key} must be an int')
    if job['requested_n'] is not None and (not isinstance(job['requested_n'], int)
                                           or isinstance(job['requested_n'], bool)):
        problems.append('requested_n must be an int or null (null = full data)')
    if job['strategy'] in ('lora', 'dora'):
        for key in ('rank', 'alpha'):
            if not isinstance(job[key], int) or isinstance(job[key], bool):
                problems.append(f'{key} must be an int for {job["strategy"]}')
    else:
        for key in ('rank', 'alpha'):
            if job[key] is not None and (not isinstance(job[key], int)
                                         or isinstance(job[key], bool)):
                problems.append(f'{key} must be an int or null for {job["strategy"]}')
    if problems:
        return problems
    if int(job['gate_mb']) <= 0:
        problems.append('gate_mb must be positive')
    if 'gate_margin_mb' in job:
        margin = job['gate_margin_mb']
        if isinstance(margin, bool) or not isinstance(margin, int) or margin <= 0:
            problems.append('gate_margin_mb must be a positive int')
        elif is_formal(job) and margin < MARGIN_MB:
            problems.append(f'formal stages require gate_margin_mb >= {MARGIN_MB}')
    if int(job['n_train']) < 0:
        problems.append('n_train must be >= 0')
    if job['requested_n'] is not None and int(job['requested_n']) < 0:
        problems.append('requested_n must be >= 0 or null')
    if not isinstance(job['args'], list):
        problems.append('args must be a list')
        return problems
    if not isinstance(job['depends_on'], list):
        problems.append('depends_on must be a list')
    if job.get('overlap_of') is not None and not isinstance(job['overlap_of'], str):
        problems.append('overlap_of must be a string or null')
    if not isinstance(job['run_id'], str) or not job['run_id']:
        problems.append('run_id must be a non-empty string')
    if not isinstance(job['out_root'], str) or not job['out_root']:
        problems.append('out_root must be a non-empty string')
    try:
        float(job['lr'])
    except (TypeError, ValueError):
        problems.append('lr must be numeric')
    suffix = job['out_suffix']
    if not isinstance(suffix, str) or not suffix:
        problems.append('out_suffix must be a non-empty string')
    else:
        if '--out-suffix' not in job['args']:
            problems.append('args must contain --out-suffix')
        else:
            try:
                pairs, _ = _parse_arg_tokens([str(x) for x in job['args']])
                values = [v for k, v in pairs if k == '--out-suffix']
                if values != [suffix]:
                    problems.append('args --out-suffix must equal out_suffix exactly once')
            except ValueError as exc:
                problems.append(f'malformed args: {exc}')
        if is_formal(job) and job['stage'].lower() not in suffix.lower():
            problems.append(f'formal out_suffix {suffix!r} must contain stage tag {job["stage"]!r}')
    if is_formal(job):
        if job['batch_size'] != 8:
            problems.append('formal jobs require batch_size 8')
        if not 1 <= job['epochs'] <= 10:
            problems.append('formal epochs must be within 1..10 (preregistration max_epochs)')
        if job['strategy'] in ('lora', 'dora') and job['rank'] != 8:
            problems.append('formal LoRA/DoRA requires rank 8')
        if job['strategy'] in ('lora', 'dora') and job['alpha'] != 4:
            problems.append('formal LoRA/DoRA requires alpha 4 (library default; no CLI flag)')
    if '--alpha' in job['args']:
        problems.append('rnafteval has no --alpha flag; alpha=4 is the library default, keep it in the alpha field only')
    try:
        command_for(job)
    except (ValueError, KeyError, TypeError) as exc:
        problems.append(f'command build failed: {exc}')
    return problems


# --- runtime observation -----------------------------------------------------

def free_mb():
    """nvidia-smi free memory, fail-closed: any error/timeout returns 0 so a
    hung or missing nvidia-smi can never admit a job."""
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            text=True, timeout=10)
        return int(out.splitlines()[0].strip())
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError,
            ValueError, OSError, IndexError):
        return 0


_LAST_ROOT_GB = None


def root_free_gb():
    global _LAST_ROOT_GB
    result = {}

    def _query():
        try:
            result['v'] = shutil.disk_usage(STORAGE_ROOT).free // (1024 ** 3)
        except OSError:
            result['v'] = None

    worker = threading.Thread(target=_query, daemon=True)
    worker.start()
    worker.join(5)
    if result.get('v') is not None:
        _LAST_ROOT_GB = result['v']
        return result['v']
    return _LAST_ROOT_GB if _LAST_ROOT_GB is not None else 0


def process_table():
    table = {}
    try:
        names = os.listdir('/proc')
    except OSError:
        return table
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = Path(f'/proc/{name}/stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            raw = Path(f'/proc/{name}/cmdline').read_bytes()
            argv = [x.decode(errors='replace') for x in raw.split(b'\0') if x]
            table[int(name)] = {'ppid': int(fields[1]), 'start': fields[19],
                                'cmd': raw.replace(b'\0', b' ').decode(errors='replace'),
                                'argv': argv}
        except (OSError, IndexError, ValueError):
            pass
    return table


def training_signature(argv):
    if not argv:
        return None
    try:
        pairs, flags = _parse_arg_tokens(argv[1:])
    except ValueError:
        return None
    return argv[0], tuple(sorted(pairs)), tuple(sorted(flags))


def _finetune_argv(argv):
    for index, token in enumerate(argv[:-1]):
        if token == '-m' and argv[index + 1].startswith('rnafteval.finetune'):
            return argv[index + 1:]
    return None


def active_training(table, jobs):
    """Our jobs currently running, matched by order-invariant command signature."""
    signatures = {}
    for job in jobs:
        try:
            sig = training_signature(command_for(job)[2:])
        except (ValueError, KeyError, TypeError):
            continue
        if sig is not None:
            signatures[sig] = job['run_id']
    active = {}
    for pid, row in table.items():
        tail = _finetune_argv(row.get('argv', []))
        if tail is None:
            continue
        sig = training_signature(tail)
        rid = signatures.get(sig) if sig is not None else None
        if rid:
            active.setdefault(rid, []).append({'pid': pid, **row})
    return active


def external_finetune_active(table, jobs):
    """rnafteval.finetune processes that do NOT match any of our queue jobs
    (e.g. the old rna-ft-eval project). Observed only, never signalled; blocks
    our heavy admissions so a full-FT peak cannot collide with theirs."""
    signatures = set()
    for job in jobs:
        try:
            sig = training_signature(command_for(job)[2:])
        except (ValueError, KeyError, TypeError):
            continue
        if sig is not None:
            signatures.add(sig)
    found = {}
    for pid, row in table.items():
        tail = _finetune_argv(row.get('argv', []))
        if tail is None:
            continue
        sig = training_signature(tail)
        if sig is None or sig not in signatures:
            found[pid] = row
    return found


def ledger_latest(path=None):
    latest = {}
    path = Path(path) if path is not None else LEDGER
    try:
        with path.open() as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                rid = row.get('run_id')
                if rid:
                    latest[rid] = row
    except OSError:
        pass
    return latest


def resolve_result_path(job):
    """A result counts only when run_id matches and status is CONVERGED."""
    rid = job.get('run_id')
    candidates = [ARTIFACT_ROOT / rid / 'result.json']
    if job.get('out_root'):
        candidates.append(Path(job['out_root']) / rid / 'result.json')
    if job.get('result_path'):
        candidates.append(Path(job['result_path']))
    for path in candidates:
        if not path.is_file():
            continue
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if result.get('run_id') == rid and result.get('status') == 'CONVERGED':
            return path
    return None


def result_done(job):
    return resolve_result_path(job) is not None


def cell_done(job, latest=None):
    return result_done(job)


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run_metadata_dirs(job):
    """Every directory a completed run may live in: the canonical artifact
    root, the job's out_root, and an explicit result_path parent. The sync
    contract (sync/rra_sync.py) needs job.json + log.txt in the run directory
    whichever root the runner actually used."""
    dirs = [ARTIFACT_ROOT / job['run_id']]
    if job.get('out_root'):
        dirs.append(Path(job['out_root']) / job['run_id'])
    if job.get('result_path'):
        dirs.append(Path(job['result_path']).parent)
    unique = []
    for d in dirs:
        if d not in unique:
            unique.append(d)
    return unique


def write_job_json(job):
    paths = []
    for d in run_metadata_dirs(job):
        atomic_json(d / 'job.json', job)
        paths.append(str(d / 'job.json'))
    return paths


def write_run_log(job, log_path):
    """Copy the cell log atomically to log.txt in every run directory, and
    backfill job.json into the directory where a valid result was actually
    found (if it is not one of the pre-launch candidates)."""
    data = Path(log_path).read_bytes()
    dirs = run_metadata_dirs(job)
    resolved = resolve_result_path(job)
    if resolved is not None and resolved.parent not in dirs:
        dirs.append(resolved.parent)
    paths = []
    for d in dirs:
        if not (d / 'job.json').is_file():
            atomic_json(d / 'job.json', job)
        atomic_bytes(d / 'log.txt', data)
        paths.append(str(d / 'log.txt'))
    return paths


def pending_deps(job, jobs_by_ref, latest, jobs=(), invalid_stages=frozenset()):
    """Unmet dependencies. A ref may be a run_id, a job_id, or a stage name;
    a stage dep is satisfied only when every queue job of that stage is valid
    and CONVERGED (any invalid job in the stage keeps the dep unmet)."""
    out = []
    for ref in job.get('depends_on', []):
        if ref in invalid_stages:
            out.append(ref)
            continue
        dep = jobs_by_ref.get(ref)
        if dep is not None:
            if not cell_done(dep, latest):
                out.append(ref)
            continue
        stage_jobs = [j for j in jobs if j['stage'] == ref]
        if not stage_jobs or not all(cell_done(j, latest) for j in stage_jobs):
            out.append(ref)
    return out


def admission_reason(job, latest, free, active, external, disk_gb, deps=(), proof=None):
    rid = job['run_id']
    if cell_done(job, latest):
        return 'done'
    if proof:
        return 'proof_active'
    if active.get(rid):
        return 'active_process'
    if deps:
        return 'depends_on_unmet'
    if disk_gb is not None and disk_gb < MIN_ROOT_FREE_GB:
        return 'insufficient_disk'
    gate = int(job['gate_mb'])
    margin = job_margin_mb(job)
    if is_heavy(job):
        if active or external:
            return 'heavy_slot_busy'
        if free < gate + margin:
            return 'insufficient_free_memory'
        return 'admit'
    # Small job: may share only when free covers every active our-gate plus
    # this gate plus the margin (preregistration sum-of-gates rule).
    active_gate_sum = 0
    for other_rid, rows in active.items():
        if rows:
            active_gate_sum += int(rows[0].get('gate_mb', 0))
    if free < active_gate_sum + gate + margin:
        return 'insufficient_free_memory'
    return 'admit'


# --- failure isolation and resource cooldowns --------------------------------

RID_FAILURES_PATH = STATE / 'rid_failures.json'
RID_FAILURES_LOCK = STATE / 'locks/rid_failures.json.lock'
TRAIN_COOLDOWN_PATH = STATE / 'train_resource_cooldowns.json'
PROOF_ACTIVE_PATH = STATE / 'proof_active.json'


def proof_active_status(path=None, now=None):
    """Read the proof watcher's mutual-exclusion claim (shared contract:
    proof_active.json with pid/run_id/gate_mb/started_utc/heartbeat_utc,
    refreshed every 60 s, TTL 180 s). Returns None when the file is absent
    or its heartbeat is older than PROOF_TTL_SECONDS; otherwise a truthy
    row that blocks every admission. Fail-closed: a present but unreadable,
    malformed, or heartbeat-less claim counts as active. Future heartbeats
    count as fresh (clock skew must never open the gate)."""
    path = Path(path) if path is not None else PROOF_ACTIVE_PATH
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return {'fail_closed': True, 'reason': f'proof_active_unreadable: {exc}'}
    try:
        row = json.loads(text)
    except ValueError:
        return {'fail_closed': True, 'reason': 'proof_active_invalid_json'}
    if not isinstance(row, dict):
        return {'fail_closed': True, 'reason': 'proof_active_not_an_object'}
    stamp = row.get('heartbeat_utc') or row.get('started_utc')
    ts = None
    if isinstance(stamp, str):
        try:
            parsed = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            ts = parsed.timestamp()
        except ValueError:
            ts = None
    if ts is None:
        return {**row, 'fail_closed': True, 'reason': 'proof_active_heartbeat_unparseable'}
    now = time.time() if now is None else now
    age = now - ts
    if age > PROOF_TTL_SECONDS:
        return None
    return {**row, 'fresh': True, 'age_s': round(age, 3)}


def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def note_rid_failure(rid, reason):
    lock = acquire_nb_lock(RID_FAILURES_LOCK)
    if lock is None:
        time.sleep(1)
        lock = acquire_nb_lock(RID_FAILURES_LOCK)
    try:
        document = _read_json(RID_FAILURES_PATH, {})
        row = document.get(rid, {'failures': 0})
        row['failures'] = int(row['failures']) + 1
        row['last_reason'] = reason
        row['last_utc'] = utc()
        document[rid] = row
        atomic_json(RID_FAILURES_PATH, document)
        return row['failures']
    finally:
        release_lock(lock)


def quarantined_rids():
    return {rid for rid, row in _read_json(RID_FAILURES_PATH, {}).items()
            if int(row.get('failures', 0)) >= RID_FAILURE_CAP}


def is_oom(text):
    lowered = text.lower()
    return 'cuda out of memory' in lowered or 'torch.outofmemoryerror' in lowered


def cooldown_seconds(attempt):
    return min(COOLDOWN_BASE_SECONDS * (2 ** (attempt - 1)), COOLDOWN_MAX_SECONDS)


def load_train_cooldowns():
    now = time.time()
    return {rid: row for rid, row in _read_json(TRAIN_COOLDOWN_PATH, {}).items()
            if float(row.get('until', 0)) > now}


def note_train_cooldown(rid):
    document = _read_json(TRAIN_COOLDOWN_PATH, {})
    now = time.time()
    document = {r: v for r, v in document.items() if float(v.get('until', 0)) > now}
    attempt = int(document.get(rid, {}).get('attempt', 0)) + 1
    seconds = cooldown_seconds(attempt)
    document[rid] = {'attempt': attempt, 'seconds': seconds,
                     'until': now + seconds, 'updated_utc': utc()}
    atomic_json(TRAIN_COOLDOWN_PATH, document)
    return document[rid]


def classify_outcome(rc, log_text, ledger_done, result_ok):
    if rc == 0 and ledger_done and result_ok:
        return 'done'
    if rc == 2 and 'CUDA_UNAVAILABLE_ABORT' in log_text:
        return 'cuda_abort'
    if rc != 0 and is_oom(log_text):
        return 'oom_resource_cooldown'
    if rc == 124:
        return 'timeout_resource_cooldown'
    if rc == 75:
        return 'claim_blocked_cooldown'
    return 'failed'


def cell_timeout_seconds(job):
    # SSP pairalign cost is dominated by the fixed val/test candidate-pair
    # universe, not n_train: measured RNA-Sc-100M full ~1300-1400 s/epoch at
    # n_train=1000, and low-LR cells converge at 17+ epochs (>21600 s).
    # Full-data reference cells (S2) use n_train=0 sentinel (all data, ~20000)
    # and exceed 21600 s; grant them 86400 s (amendment 2026-12-13).
    n_train = int(job.get('n_train', 0))
    full_data = n_train >= 8000 or (n_train == 0 and job.get('stage') in FORMAL_STAGES)
    if job['module'] == 'rnafteval.finetune_ssp' or full_data:
        return SLOW_SSP_TIMEOUT_SECONDS
    return CELL_TIMEOUT_SECONDS


# --- daily summary ------------------------------------------------------------

def note_daily(kind, stage=None, snapshot=None):
    day = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    path = STATE / f'daily_summary_{day}.json'
    lock = acquire_nb_lock(STATE / 'locks/daily_summary.lock')
    try:
        document = _read_json(path, {'date': day, 'counts': {}, 'by_stage': {}})
        document['counts'][kind] = int(document['counts'].get(kind, 0)) + 1
        if stage:
            by_stage = document['by_stage'].setdefault(stage, {})
            by_stage[kind] = int(by_stage.get(kind, 0)) + 1
        if snapshot is not None:
            document['queue_snapshot'] = snapshot
        document['updated_utc'] = utc()
        atomic_json(path, document)
        return document
    finally:
        release_lock(lock)


# --- worker -------------------------------------------------------------------

class Worker:
    def __init__(self, worker_id=0, poll_seconds=POLL_SECONDS, max_cells=0,
                 reset_failures=False):
        self.worker_id = worker_id
        self.poll_seconds = poll_seconds
        self.max_cells = max_cells
        self.dir = STATE / f'worker_{worker_id}'
        self.logs = self.dir / 'cell_logs'
        self.logs.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.dir / 'progress.json'
        self.events_path = self.dir / 'events.jsonl'
        if reset_failures and RID_FAILURES_PATH.exists():
            RID_FAILURES_PATH.unlink()
        prior = _read_json(self.progress_path, {})
        self.completed = int(prior.get('completed_this_worker', 0))
        self.skipped = int(prior.get('skipped_done', 0))
        self.skipped_logged = set()
        self.invalid_logged = set()
        self.done_without_result_logged = set()
        self.last_wait_log = 0.0
        self.last_queue_sha = None
        self.last_summary_day = None

    def progress(self, state, rid=None, **extra):
        payload = {'worker_id': self.worker_id, 'pid': os.getpid(), 'state': state,
                   'run_id': rid, 'updated_utc': utc(),
                   'completed_this_worker': self.completed,
                   'skipped_done': self.skipped, **extra}
        atomic_json(self.progress_path, payload)
        with self.events_path.open('a') as events:
            events.write(json.dumps(payload, sort_keys=True, allow_nan=False) + '\n')
            events.flush()
            os.fsync(events.fileno())

    def queue_snapshot(self, jobs, latest):
        done = sum(1 for j in jobs if cell_done(j, latest))
        by_stage = {}
        for job in jobs:
            row = by_stage.setdefault(job['stage'], {'total': 0, 'done': 0})
            row['total'] += 1
            row['done'] += int(cell_done(job, latest))
        return {'total': len(jobs), 'done': done, 'remaining': len(jobs) - done,
                'quarantined': sorted(quarantined_rids()),
                'cooldowns': sorted(load_train_cooldowns()), 'by_stage': by_stage}

    def run_cell(self, job, env, admission):
        rid = job['run_id']
        log_path = self.logs / f'{rid}.log'
        cmd = command_for(job)
        timeout_s = cell_timeout_seconds(job)
        try:
            job_json_paths = write_job_json(job)
        except (OSError, RuntimeError) as exc:
            cooldown = note_train_cooldown(rid)
            self.progress('metadata_write_failed', rid, error=str(exc), cooldown=cooldown)
            note_daily('metadata_write_failed', job['stage'])
            return 'metadata_write_failed'
        with log_path.open('a') as log:
            log.write(f'=== START {utc()} RID={rid} free={free_mb()} gate={job["gate_mb"]} ===\n')
            log.write('COMMAND ' + json.dumps(cmd) + '\n')
            log.flush()
            proc = subprocess.Popen(['timeout', str(timeout_s)] + cmd, cwd=str(BASE),
                                    env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            self.progress('running', rid, pid=proc.pid, log=str(log_path), command=cmd,
                          free_mb=free_mb(), gate_mb=job['gate_mb'], stage=job['stage'],
                          timeout_seconds=timeout_s, overlap_of=job.get('overlap_of'),
                          job_json=job_json_paths)
            time.sleep(LAUNCH_SETTLE_SECONDS)
            release_lock(admission)
            started = time.monotonic()
            last_heartbeat = started
            while True:
                try:
                    rc = proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    if now - last_heartbeat >= 60:
                        last_heartbeat = now
                        self.progress('running_heartbeat', rid, pid=proc.pid,
                                      elapsed_s=int(now - started), free_mb=free_mb())
            log.write(f'=== END {utc()} RID={rid} RC={rc} ===\n')
        deadline = time.monotonic() + LEDGER_FLUSH_WAIT_SECONDS
        while (time.monotonic() < deadline
               and ledger_latest().get(rid, {}).get('status') != 'done'):
            time.sleep(1)
        latest = ledger_latest()
        ledger_done = latest.get(rid, {}).get('status') == 'done'
        result_ok = result_done(job)
        log_text = log_path.read_text(errors='replace')
        outcome = classify_outcome(rc, log_text, ledger_done, result_ok)
        if outcome == 'done':
            self.completed += 1
            self.progress('done', rid, rc=rc, result_and_ledger_done=True, log=str(log_path))
        elif outcome == 'cuda_abort':
            self.progress('cuda_unavailable_abort', rid, rc=rc, log=str(log_path))
        elif outcome.endswith('cooldown'):
            cooldown = note_train_cooldown(rid)
            self.progress(outcome, rid, rc=rc, cooldown=cooldown, log=str(log_path))
        else:
            strikes = note_rid_failure(rid, f'rc={rc}_result_or_ledger_not_done')
            self.progress('failed', rid, rc=rc, result_and_ledger_done=False,
                          log=str(log_path), rid_failures=strikes)
        try:
            metadata_paths = write_run_log(job, log_path)
            self.progress('run_metadata_written', rid, log_txt=metadata_paths)
        except (OSError, RuntimeError) as exc:
            self.progress('run_metadata_write_failed', rid, error=str(exc))
        note_daily(outcome, job['stage'])
        return outcome

    def run(self):
        singleton = acquire_nb_lock(STATE / 'locks' / f'worker_{self.worker_id}.lock')
        if singleton is None:
            print(json.dumps({'worker': self.worker_id, 'exit': 'another worker holds the lock'}))
            return 0
        env = os.environ.copy()
        env.update(RUN_ENV)
        self.progress('worker_started', poll_seconds=self.poll_seconds,
                      max_cells=self.max_cells)
        cells_run = 0
        try:
            while True:
                jobs, errors = load_queue()
                invalid_stages = frozenset(e.get('stage') for e in errors if e.get('stage'))
                if QUEUE_PATH.is_file():
                    queue_sha = sha256(QUEUE_PATH)
                    if queue_sha != self.last_queue_sha:
                        self.last_queue_sha = queue_sha
                        self.progress('queue_loaded', queue_sha256=queue_sha,
                                      n_jobs=len(jobs), n_invalid=len(errors), errors=errors)
                for err in errors:
                    key = json.dumps(err, sort_keys=True)
                    if key not in self.invalid_logged:
                        self.invalid_logged.add(key)
                        self.progress('invalid_job_payload', **{'error_detail': err})
                jobs_by_ref = {}
                for job in jobs:
                    jobs_by_ref[job['run_id']] = job
                    jobs_by_ref[job['job_id']] = job
                latest = ledger_latest()
                table = process_table()
                active = active_training(table, jobs)
                for rows in active.values():
                    for row in rows:
                        row.setdefault('gate_mb', 0)
                for job in jobs:
                    for row in active.get(job['run_id'], []):
                        row['gate_mb'] = int(job['gate_mb'])
                external = external_finetune_active(table, jobs)
                free = free_mb()
                disk = root_free_gb()
                quarantined = quarantined_rids()
                cooldowns = load_train_cooldowns()
                proof = proof_active_status()
                day = datetime.now(timezone.utc).strftime('%Y-%m-%d')
                if day != self.last_summary_day:
                    self.last_summary_day = day
                    note_daily('poll_day_open', snapshot=self.queue_snapshot(jobs, latest))
                ran = False
                first_block = None
                n_pending = 0
                for job in jobs:
                    rid = job['run_id']
                    if cell_done(job, latest):
                        if rid not in self.skipped_logged:
                            self.skipped_logged.add(rid)
                            self.skipped += 1
                            self.progress('skipped_done', rid)
                        continue
                    if latest.get(rid, {}).get('status') == 'done':
                        if rid not in self.done_without_result_logged:
                            self.done_without_result_logged.add(rid)
                            note_rid_failure(rid, 'ledger_done_without_valid_result')
                            self.progress('ledger_done_without_valid_result', rid)
                        continue
                    if rid in quarantined or rid in cooldowns or active.get(rid):
                        continue
                    deps = pending_deps(job, jobs_by_ref, latest, jobs, invalid_stages)
                    n_pending += 1
                    lock = acquire_nb_lock(STATE / 'locks' / 'rid' / f'{rid}.lock')
                    if lock is None:
                        first_block = first_block or {'reason': 'rid_lock_held', 'run_id': rid}
                        continue
                    admission = None
                    try:
                        reason = admission_reason(job, latest, free, active, external, disk, deps,
                                                  proof=proof)
                        if reason != 'admit':
                            first_block = first_block or {'reason': reason, 'run_id': rid,
                                                          'free_mb': free, 'gate_mb': job['gate_mb'],
                                                          'pending_deps': deps}
                            continue
                        admission = acquire_nb_lock(STATE / 'locks' / 'admission.lock')
                        if admission is None:
                            first_block = first_block or {'reason': 'admission_lock_busy', 'run_id': rid}
                            continue
                        time.sleep(DOUBLE_RECHECK_SECONDS)
                        latest2 = ledger_latest()
                        table2 = process_table()
                        active2 = active_training(table2, jobs)
                        for j2 in jobs:
                            for row in active2.get(j2['run_id'], []):
                                row['gate_mb'] = int(j2['gate_mb'])
                        external2 = external_finetune_active(table2, jobs)
                        free2 = free_mb()
                        disk2 = root_free_gb()
                        deps2 = pending_deps(job, jobs_by_ref, latest2, jobs, invalid_stages)
                        proof2 = proof_active_status()
                        if cell_done(job, latest2):
                            self.skipped += 1
                            self.progress('skipped_done', rid, post_wait_recheck=True)
                            continue
                        reason2 = admission_reason(job, latest2, free2, active2, external2,
                                                   disk2, deps2, proof=proof2)
                        if reason2 != 'admit':
                            first_block = first_block or {'reason': 'post_wait_' + reason2,
                                                          'run_id': rid, 'free_mb': free2}
                            continue
                        self.progress('admitted', rid, free_mb=free2, gate_mb=job['gate_mb'],
                                      disk_free_gb=disk2, stage=job['stage'],
                                      post_wait_recheck=True)
                        outcome = self.run_cell(job, env, admission)
                        admission = None
                        if outcome == 'cuda_abort':
                            self.progress('worker_stopped_cuda_abort', rid)
                            return 3
                        cells_run += 1
                        ran = True
                    finally:
                        release_lock(admission)
                        release_lock(lock)
                    if self.max_cells and cells_run >= self.max_cells:
                        self.progress('max_cells_reached', cells_run=cells_run)
                        return 0
                    if ran:
                        break
                if not ran:
                    now = time.monotonic()
                    if now - self.last_wait_log >= self.poll_seconds or not self.last_wait_log:
                        self.last_wait_log = now
                        self.progress('waiting',
                                      reason=(first_block or {}).get('reason', 'no_pending'),
                                      blocked_cell=first_block, free_mb=free, disk_free_gb=disk,
                                      pending=n_pending, n_jobs=len(jobs),
                                      external_finetune_pids=sorted(external),
                                      proof_active=proof,
                                      queue_snapshot=self.queue_snapshot(jobs, latest))
                    time.sleep(self.poll_seconds)
        finally:
            release_lock(singleton)


def discover_action():
    jobs, errors = load_queue()
    latest = ledger_latest()
    done = [j['run_id'] for j in jobs if cell_done(j, latest)]
    remaining = [j['run_id'] for j in jobs if j['run_id'] not in set(done)]
    by_stage = {}
    for job in jobs:
        row = by_stage.setdefault(job['stage'], {'total': 0, 'done': 0})
        row['total'] += 1
        row['done'] += int(job['run_id'] in set(done))
    print(json.dumps({
        'utc': utc(), 'queue_path': str(QUEUE_PATH),
        'queue_sha256': sha256(QUEUE_PATH) if QUEUE_PATH.is_file() else None,
        'n_jobs': len(jobs), 'n_invalid': len(errors), 'errors': errors,
        'by_stage': by_stage, 'done': len(done), 'remaining': len(remaining),
        'first_remaining': remaining[:10],
        'quarantined': sorted(quarantined_rids()),
        'cooldowns': load_train_cooldowns(),
        'gpu_free_mb': free_mb(), 'root_free_gb': root_free_gb(),
        'proof_active': proof_active_status(),
        'proof_ttl_seconds': PROOF_TTL_SECONDS,
        'ledger_path': str(LEDGER), 'artifact_root': str(ARTIFACT_ROOT),
    }, indent=2))
    return 0


# --- selftest (runs on any POSIX host, no GPU / no /proc needed) ---------------

def selftest():
    import tempfile
    checks = []

    def mk(rid='rra_test_s0', **kw):
        job = {
            'job_id': rid, 'stage': 'S0', 'priority': 0, 'model': 'RNA-Sc-100M',
            'strategy': 'lora', 'task': 'modification', 'split': 'random', 'seed': 17,
            'n_train': 1000, 'requested_n': 1000, 'lr': '3e-4', 'rank': 8, 'alpha': 4,
            'batch_size': 8, 'epochs': 10, 'gate_mb': 12000,
            'module': 'rnafteval.finetune_base',
            'args': ['--out-suffix', '_s0_lrcal'], 'out_root': str(ARTIFACT_ROOT),
            'out_suffix': '_s0_lrcal', 'run_id': rid, 'depends_on': [], 'overlap_of': None,
        }
        job.update(kw)
        return job

    assert TASK_MODULES == {'modification': 'rnafteval.finetune_base',
                            'mrl': 'rnafteval.finetune_mrl',
                            'secondary-structure': 'rnafteval.finetune_ssp',
                            'crispr-off-target': 'rnafteval.finetune_clf'}
    checks.append('task_module_mapping')
    assert validate_job(mk()) == []
    for task, module in TASK_MODULES.items():
        assert validate_job(mk(task=task, module=module)) == []
    checks.append('valid_s0_job_all_four_tasks')
    bad = mk(); del bad['run_id']
    assert any('missing key' in p for p in validate_job(bad))
    assert validate_job(mk(module='rnafteval.finetune_mrl'))
    assert validate_job(mk(rank=16))
    assert validate_job(mk(alpha=8))
    assert validate_job(mk(batch_size=16))
    assert validate_job(mk(out_suffix='_lrcal'))
    assert validate_job(mk(args=[]))
    assert validate_job(mk(args=['--out-suffix', '_other_s0']))
    assert validate_job(mk(args=['--out-suffix', '_s0_lrcal', '--alpha', '4']))
    assert validate_job(mk(args=['--out-suffix', '_s0_lrcal', '--lr', '1e-4']))
    assert validate_job(mk(args=['--out-suffix', '_s0_lrcal', '--device', '1']))
    assert validate_job(mk(args=['--out-suffix', '_s0_lrcal', '--patience', '5']))
    assert validate_job(mk(strategy='dora'))
    assert validate_job(mk(stage='S9'))
    checks += ['schema_required_keys', 'module_task_binding', 'lora_rank8_alpha4_batch8',
               'out_suffix_required_and_stage_isolated', 'alpha_flag_rejected',
               'conflicting_args_rejected', 'device0_enforced', 'patience3_enforced',
               'dora_s5_only', 'unknown_stage_rejected']
    job = mk()
    cmd = command_for(job)
    assert cmd[:3] == [PYTHON, '-m', 'rnafteval.finetune_base']
    for flag, value in (('--device', '0'), ('--convergence-mode', 'bestval'),
                        ('--patience', '3'), ('--min-delta', '0.02'),
                        ('--rank', '8'), ('--batch-size', '8'), ('--n-train', '1000'),
                        ('--out-suffix', '_s0_lrcal')):
        assert cmd[cmd.index(flag) + 1] == value
    assert '--converge' in cmd and '--alpha' not in cmd
    assert not any(x in cmd for x in ('--select-test', '--test-selection'))
    checks += ['formal_protocol_flags_injected', 'no_test_selection_flags']
    dup = mk(args=['--out-suffix', '_s0_lrcal', '--converge', '--convergence-mode', 'bestval',
                   '--patience', '3', '--min-delta', '0.02', '--device', '0',
                   '--lr', '0.0003', '--rank', '8'])
    assert validate_job(dup) == []
    assert command_for(dup).count('--converge') == 1
    assert command_for(dup).count('--lr') == 1
    checks.append('identical_duplicate_args_dedup_numeric_equality')
    full = mk(strategy='full', gate_mb=8000, rank=None, alpha=None,
              run_id='rra_full_s0', job_id='rra_full_s0')
    assert validate_job(full) == []
    assert validate_job(mk(rank=None))
    assert '--rank' not in command_for(full)
    assert not is_heavy(full) and is_heavy(mk()) and not is_heavy(mk(gate_mb=8000))
    assert is_heavy(mk(strategy='full', gate_mb=20000, rank=None, alpha=None))
    checks.append('gate_based_heavy_classification')
    dry = mk(stage='dryrun', out_suffix='_dryrun_v1',
             args=['--out-suffix', '_dryrun_v1', '--smoke'], batch_size=4)
    assert validate_job(dry) == []
    assert '--converge' not in command_for(dry) and '--smoke' in command_for(dry)
    checks.append('dryrun_exempt_from_formal_protocol_but_validated')
    sig = training_signature(command_for(job)[2:])
    reordered = ['rnafteval.finetune_base', '--lr', '3e-4'] + [
        x for x in command_for(job)[3:] if x not in ('--lr', '3e-4')]
    assert training_signature(reordered) == sig
    fake = {11: {'argv': command_for(job), 'ppid': 1, 'start': '1', 'cmd': ''}}
    assert list(active_training(fake, [job])) == [job['run_id']]
    other_cmd = command_for(mk(run_id='other_project', out_suffix='_efg_v1',
                               args=['--out-suffix', '_efg_v1']))
    fake2 = {12: {'argv': other_cmd, 'ppid': 1, 'start': '1', 'cmd': ''}}
    assert active_training(fake2, [job]) == {}
    assert list(external_finetune_active(fake2, [job])) == [12]
    assert external_finetune_active(fake, [job]) == {}
    checks += ['signature_order_invariance', 'active_training_match',
               'external_project_detection_read_only']
    small = mk(gate_mb=8000, run_id='rra_small', job_id='rra_small')
    heavy = mk(gate_mb=20000, run_id='rra_heavy', job_id='rra_heavy')
    assert admission_reason(heavy, {}, 20000 + MARGIN_MB - 1, {}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(heavy, {}, 20000 + MARGIN_MB, {}, {}, 200) == 'admit'
    assert admission_reason(heavy, {}, 40000, {'rra_small': [{'pid': 1, 'gate_mb': 8000}]},
                            {}, 200) == 'heavy_slot_busy'
    assert admission_reason(heavy, {}, 40000, {}, {99: {'argv': []}}, 200) == 'heavy_slot_busy'
    assert admission_reason(small, {}, 40000, {}, {99: {'argv': []}}, 200) == 'admit'
    assert admission_reason(small, {}, 8000 + MARGIN_MB, {}, {}, 200) == 'admit'
    assert admission_reason(small, {}, 8000 + 8000 + MARGIN_MB - 1,
                            {'rra_small2': [{'pid': 2, 'gate_mb': 8000}]}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(small, {}, 8000 + 8000 + MARGIN_MB,
                            {'rra_small2': [{'pid': 2, 'gate_mb': 8000}]}, {}, 200) == 'admit'
    assert admission_reason(heavy, {}, 40000, {}, {}, MIN_ROOT_FREE_GB - 1) == 'insufficient_disk'
    assert admission_reason(heavy, {}, 40000, {}, {}, MIN_ROOT_FREE_GB) == 'admit'
    assert admission_reason(heavy, {}, 40000, {}, {}, 200, deps=['dep1']) == 'depends_on_unmet'
    assert admission_reason(heavy, {}, 40000, {heavy['run_id']: [{'pid': 3}]}, {}, 200) == 'active_process'
    checks += ['memory_gate_plus_2048', 'single_heavy_job', 'external_blocks_heavy_only',
               'small_sum_of_gates', 'root_disk_100gb_guard', 'depends_on_gate',
               'active_process_recheck']
    small_full = mk(strategy='full', gate_mb=4000, rank=None, alpha=None,
                    run_id='rra_small_full', job_id='rra_small_full')
    assert validate_job(small_full) == [] and not is_heavy(small_full)
    assert admission_reason(small_full, {}, 4000 + 4000 + MARGIN_MB - 1,
                            {'rra_other': [{'pid': 5, 'gate_mb': 4000}]}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(small_full, {}, 4000 + 4000 + MARGIN_MB,
                            {'rra_other': [{'pid': 5, 'gate_mb': 4000}]}, {}, 200) == 'admit'
    assert admission_reason(small_full, {}, 40000, {}, {99: {'argv': []}}, 200) == 'admit'
    checks.append('small_gate_full_shares_sum_of_gates')
    assert job_margin_mb(mk()) == MARGIN_MB
    assert job_margin_mb(heavy) == MARGIN_MB and job_margin_mb(small) == MARGIN_MB
    formal_low = mk(gate_margin_mb=512)
    assert job_margin_mb(formal_low) == MARGIN_MB
    assert admission_reason(formal_low, {}, 12000 + 512, {}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(formal_low, {}, 12000 + MARGIN_MB, {}, {}, 200) == 'admit'
    assert any('gate_margin_mb' in p for p in validate_job(formal_low))
    assert validate_job(mk(gate_margin_mb=MARGIN_MB)) == []
    assert job_margin_mb(mk(gate_margin_mb=4096)) == 4096
    for stage in FORMAL_STAGES:
        j = mk(stage=stage, out_suffix=f'_{stage.lower()}_x',
               args=['--out-suffix', f'_{stage.lower()}_x'], gate_margin_mb=512)
        assert any('gate_margin_mb' in p for p in validate_job(j))
        assert job_margin_mb(j) == MARGIN_MB

    def mkdry(rid='rra_dry_micro', **kw):
        base = dict(stage='dryrun', run_id=rid, job_id=rid, gate_mb=1500,
                    out_suffix='_dryrun_micro', args=['--out-suffix', '_dryrun_micro'])
        base.update(kw)
        return mk(**base)

    dry_micro = mkdry(gate_margin_mb=256)
    assert validate_job(dry_micro) == []
    assert job_margin_mb(dry_micro) == 256
    assert admission_reason(dry_micro, {}, 1500 + 256 - 1, {}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(dry_micro, {}, 1500 + 256, {}, {}, 200) == 'admit'
    assert admission_reason(dry_micro, {}, 1500 + 1500 + 256 - 1,
                            {'rra_other': [{'pid': 9, 'gate_mb': 1500}]}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(dry_micro, {}, 1500 + 1500 + 256,
                            {'rra_other': [{'pid': 9, 'gate_mb': 1500}]}, {}, 200) == 'admit'
    dry_default = mkdry()
    assert job_margin_mb(dry_default) == MARGIN_MB
    assert admission_reason(dry_default, {}, 1500 + MARGIN_MB - 1, {}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(dry_default, {}, 1500 + MARGIN_MB, {}, {}, 200) == 'admit'
    smoke_micro = mkdry(rid='rra_smoke_micro', stage='smoke', gate_margin_mb=128)
    assert validate_job(smoke_micro) == [] and job_margin_mb(smoke_micro) == 128
    assert admission_reason(smoke_micro, {}, 1500 + 128, {}, {}, 200) == 'admit'
    dry_heavy = mkdry(rid='rra_dry_heavy', strategy='full', rank=None, alpha=None,
                      gate_mb=2500, gate_margin_mb=256)
    assert validate_job(dry_heavy) == [] and not is_heavy(dry_heavy)
    assert admission_reason(dry_heavy, {}, 2500 + 256 - 1, {}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(dry_heavy, {}, 2500 + 256, {}, {}, 200) == 'admit'
    assert admission_reason(dry_heavy, {}, 40000, {}, {99: {'argv': []}}, 200) == 'admit'
    dry_big = mkdry(rid='rra_dry_big', strategy='full', rank=None, alpha=None,
                    gate_mb=13000, gate_margin_mb=256)
    assert validate_job(dry_big) == [] and is_heavy(dry_big)
    assert admission_reason(dry_big, {}, 13000 + 256 - 1, {}, {}, 200) == 'insufficient_free_memory'
    assert admission_reason(dry_big, {}, 13000 + 256, {}, {}, 200) == 'admit'
    assert admission_reason(dry_big, {}, 40000, {}, {99: {'argv': []}}, 200) == 'heavy_slot_busy'
    assert admission_reason(dry_big, {}, 40000, {'rra_small': [{'pid': 1, 'gate_mb': 4000}]},
                            {}, 200) == 'heavy_slot_busy'
    for bad_margin in (0, -256, True, '256', None, 1.5):
        assert job_margin_mb(mkdry(gate_margin_mb=bad_margin)) == MARGIN_MB
        assert any('gate_margin_mb' in p for p in validate_job(mkdry(gate_margin_mb=bad_margin)))
    checks += ['gate_margin_default_2048', 'dryrun_smoke_custom_margin',
               'formal_margin_never_below_2048', 'invalid_margin_fail_closed',
               'small_sum_of_gates_uses_job_margin', 'dry_heavy_mutex_unchanged']
    proof_row = {'pid': 4242, 'run_id': 'proof_x', 'gate_mb': 16000,
                 'started_utc': utc(), 'heartbeat_utc': utc()}
    assert admission_reason(heavy, {}, 40000, {}, {}, 200, proof=proof_row) == 'proof_active'
    assert admission_reason(small, {}, 40000, {}, {}, 200, proof=proof_row) == 'proof_active'
    assert admission_reason(heavy, {}, 40000, {}, {}, 200,
                            proof={'fail_closed': True}) == 'proof_active'
    assert admission_reason(heavy, {}, 40000, {}, {}, 200, proof=None) == 'admit'
    checks.append('proof_active_blocks_heavy_and_small_fail_closed')
    with tempfile.TemporaryDirectory() as td:
        saved_proof = PROOF_ACTIVE_PATH
        try:
            globals()['PROOF_ACTIVE_PATH'] = Path(td) / 'proof_active.json'
            pp = PROOF_ACTIVE_PATH
            now = time.time()

            def stamp(age):
                return datetime.fromtimestamp(now - age, timezone.utc).isoformat()

            assert proof_active_status() is None
            atomic_json(pp, {**proof_row, 'heartbeat_utc': stamp(0)})
            row = proof_active_status()
            assert row and row.get('fresh') and row['pid'] == 4242
            assert admission_reason(heavy, {}, 40000, {}, {}, 200, proof=row) == 'proof_active'
            atomic_json(pp, {**proof_row, 'heartbeat_utc': stamp(PROOF_TTL_SECONDS - 1)})
            assert proof_active_status() is not None
            atomic_json(pp, {**proof_row, 'heartbeat_utc': stamp(PROOF_TTL_SECONDS + 1)})
            assert proof_active_status() is None
            assert admission_reason(heavy, {}, 40000, {}, {}, 200,
                                    proof=proof_active_status()) == 'admit'
            checks.append('proof_ttl_180s_fresh_blocks_expired_admits')
            atomic_json(pp, {'pid': 1, 'run_id': 'p', 'gate_mb': 100, 'started_utc': stamp(0)})
            assert proof_active_status() is not None
            atomic_json(pp, {'pid': 1, 'run_id': 'p', 'gate_mb': 100,
                             'started_utc': stamp(PROOF_TTL_SECONDS + 5)})
            assert proof_active_status() is None
            pp.write_text('{broken')
            assert proof_active_status().get('fail_closed')
            pp.write_text('[]')
            assert proof_active_status().get('fail_closed')
            atomic_json(pp, {'pid': 1, 'heartbeat_utc': 'not-a-time'})
            assert proof_active_status().get('fail_closed')
            atomic_json(pp, {'pid': 1})
            assert proof_active_status().get('fail_closed')
            atomic_json(pp, {**proof_row, 'heartbeat_utc': stamp(-30)})
            assert proof_active_status().get('fresh')
            naive = datetime.fromtimestamp(now, timezone.utc).replace(tzinfo=None).isoformat()
            atomic_json(pp, {**proof_row, 'heartbeat_utc': naive})
            assert proof_active_status() is not None
            zulu = datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            atomic_json(pp, {**proof_row, 'heartbeat_utc': zulu})
            assert proof_active_status() is not None
            checks.append('proof_corrupt_missing_heartbeat_fail_closed_future_and_naive_fresh')
            rid_lock = acquire_nb_lock(Path(td) / 'rid.lock')
            adm_lock = acquire_nb_lock(Path(td) / 'admission.lock')
            assert rid_lock is not None and adm_lock is not None
            try:
                atomic_json(pp, {**proof_row, 'heartbeat_utc': stamp(0)})
                assert admission_reason(heavy, {}, 40000, {}, {}, 200,
                                        proof=proof_active_status()) == 'proof_active'
                atomic_json(pp, {**proof_row, 'heartbeat_utc': stamp(PROOF_TTL_SECONDS + 1)})
                assert admission_reason(heavy, {}, 40000, {}, {}, 200,
                                        proof=proof_active_status()) == 'admit'
            finally:
                release_lock(adm_lock)
                release_lock(rid_lock)
            checks.append('proof_recheck_under_held_rid_and_admission_locks')
        finally:
            globals()['PROOF_ACTIVE_PATH'] = saved_proof
    saved_co = subprocess.check_output
    try:
        def _timeout(*a, **k):
            raise subprocess.TimeoutExpired('nvidia-smi', 10)
        subprocess.check_output = _timeout
        assert free_mb() == 0
        def _oserror(*a, **k):
            raise OSError('no nvidia-smi')
        subprocess.check_output = _oserror
        assert free_mb() == 0
        checks.append('nvidia_smi_fail_closed')
    finally:
        subprocess.check_output = saved_co
    saved_du, saved_last = shutil.disk_usage, _LAST_ROOT_GB
    try:
        globals()['_LAST_ROOT_GB'] = 150
        def _stall(*a, **k):
            raise OSError('stall')
        shutil.disk_usage = _stall
        assert root_free_gb() == 150
        globals()['_LAST_ROOT_GB'] = None
        assert root_free_gb() == 0
        checks.append('root_free_gb_stall_fallback_fail_closed')
    finally:
        shutil.disk_usage = saved_du
        globals()['_LAST_ROOT_GB'] = saved_last
    with tempfile.TemporaryDirectory() as td:
        saved_art = ARTIFACT_ROOT
        try:
            globals()['ARTIFACT_ROOT'] = Path(td)
            rj = Path(td) / job['run_id'] / 'result.json'
            rj.parent.mkdir(parents=True)
            rj.write_text(json.dumps({'run_id': job['run_id'], 'status': 'CONVERGED'}))
            assert result_done(job)
            rj.write_text(json.dumps({'run_id': job['run_id'], 'status': 'RUNNING'}))
            assert not result_done(job)
            rj.write_text(json.dumps({'run_id': 'other', 'status': 'CONVERGED'}))
            assert not result_done(job)
            rj.unlink()
            alt = Path(td) / 'alt'
            (alt / job['run_id']).mkdir(parents=True)
            (alt / job['run_id'] / 'result.json').write_text(
                json.dumps({'run_id': job['run_id'], 'status': 'CONVERGED'}))
            assert result_done(mk(out_root=str(alt)))
            assert not result_done(mk(out_root=str(Path(td) / 'absent')))
            checks.append('result_run_id_converged_binding_and_out_root_fallback')
        finally:
            globals()['ARTIFACT_ROOT'] = saved_art
    with tempfile.TemporaryDirectory() as td:
        saved_art = ARTIFACT_ROOT
        try:
            globals()['ARTIFACT_ROOT'] = Path(td) / 'artifacts'
            alt = Path(td) / 'S0'
            j = mk(out_root=str(alt))
            paths = write_job_json(j)
            art_dir = Path(td) / 'artifacts' / j['run_id']
            alt_dir = alt / j['run_id']
            assert len(paths) == 2
            assert json.loads((art_dir / 'job.json').read_text()) == j
            assert json.loads((alt_dir / 'job.json').read_text()) == j
            lp = Path(td) / 'cell.log'
            lp.write_text('=== START ===\nhello\n=== END ===\n')
            (alt_dir / 'result.json').write_text(
                json.dumps({'run_id': j['run_id'], 'status': 'CONVERGED'}))
            write_run_log(j, lp)
            for d in (art_dir, alt_dir):
                assert (d / 'log.txt').read_bytes() == lp.read_bytes()
                assert json.loads((d / 'job.json').read_text()) == j
            assert not list(Path(td).rglob('*.tmp.*'))
            checks.append('run_dir_job_json_and_log_txt_in_both_roots')
            third = Path(td) / 'third'
            third.mkdir()
            (third / 'result.json').write_text(
                json.dumps({'run_id': j['run_id'], 'status': 'CONVERGED'}))
            j2 = mk(out_root=str(alt), result_path=str(third / 'result.json'))
            write_job_json(j2)
            write_run_log(j2, lp)
            assert (third / 'log.txt').is_file() and (third / 'job.json').is_file()
            checks.append('metadata_follows_result_path_directory')
            saved_atomic = atomic_json

            def _disk_fail(*a, **k):
                raise OSError('disk full')
            globals()['atomic_json'] = _disk_fail
            try:
                write_job_json(j)
                raise AssertionError('expected OSError from write_job_json')
            except OSError:
                pass
            finally:
                globals()['atomic_json'] = saved_atomic
            checks.append('metadata_write_failure_propagates_fail_closed')
        finally:
            globals()['ARTIFACT_ROOT'] = saved_art
        ledger_path = Path(td) / 'ledger.jsonl'
        ledger_path.write_text(
            json.dumps({'run_id': 'r1', 'status': 'running'}) + '\n'
            + 'not-json\n'
            + json.dumps({'run_id': 'r1', 'status': 'done'}) + '\n'
            + json.dumps({'run_id': 'r2', 'status': 'failed'}) + '\n')
        latest = ledger_latest(ledger_path)
        assert latest['r1']['status'] == 'done' and latest['r2']['status'] == 'failed'
        assert ledger_latest(Path(td) / 'absent.jsonl') == {}
        checks.append('ledger_latest_wins_and_tolerates_corruption')
        path = Path(td) / 'atomic.json'
        atomic_json(path, {'ok': True})
        assert json.loads(path.read_text()) == {'ok': True}
        lock = acquire_nb_lock(Path(td) / 'rid.lock')
        assert lock is not None and acquire_nb_lock(Path(td) / 'rid.lock') is None
        release_lock(lock)
        assert acquire_nb_lock(Path(td) / 'rid.lock') is not None
        checks += ['atomic_readback', 'rid_flock_contention']
        saved = (RID_FAILURES_PATH, RID_FAILURES_LOCK, TRAIN_COOLDOWN_PATH, STATE)
        try:
            globals()['STATE'] = Path(td)
            globals()['RID_FAILURES_PATH'] = Path(td) / 'rid_failures.json'
            globals()['RID_FAILURES_LOCK'] = Path(td) / 'locks/rid_failures.lock'
            globals()['TRAIN_COOLDOWN_PATH'] = Path(td) / 'cooldowns.json'
            assert quarantined_rids() == set()
            for _ in range(RID_FAILURE_CAP):
                note_rid_failure('bad_rid', 'test')
            assert quarantined_rids() == {'bad_rid'}
            note_rid_failure('ok_rid', 'test')
            assert 'ok_rid' not in quarantined_rids()
            checks.append('three_strike_quarantine')
            r1 = note_train_cooldown('oom_rid')
            r2 = note_train_cooldown('oom_rid')
            r3 = note_train_cooldown('oom_rid')
            r4 = note_train_cooldown('oom_rid')
            assert [r['seconds'] for r in (r1, r2, r3, r4)] == [300, 600, 1200, 2400]
            assert cooldown_seconds(99) == COOLDOWN_MAX_SECONDS
            assert 'oom_rid' in load_train_cooldowns()
            doc = json.loads(TRAIN_COOLDOWN_PATH.read_text())
            doc['oom_rid']['until'] = time.time() - 1
            TRAIN_COOLDOWN_PATH.write_text(json.dumps(doc))
            assert 'oom_rid' not in load_train_cooldowns()
            checks.append('exponential_cooldown_backoff_cap_and_expiry')
            note_daily('done', 'S0', {'total': 120})
            doc = note_daily('done', 'S0')
            assert doc['counts']['done'] == 2 and doc['by_stage']['S0']['done'] == 2
            assert doc['queue_snapshot'] == {'total': 120}
            checks.append('daily_summary_counters')
        finally:
            (globals()['RID_FAILURES_PATH'], globals()['RID_FAILURES_LOCK'],
             globals()['TRAIN_COOLDOWN_PATH'], globals()['STATE']) = saved
    assert classify_outcome(0, '', True, True) == 'done'
    assert classify_outcome(0, '', False, False) == 'failed'
    assert classify_outcome(1, 'torch.OutOfMemoryError: CUDA out of memory', False, False) == 'oom_resource_cooldown'
    assert classify_outcome(124, '', False, False) == 'timeout_resource_cooldown'
    assert classify_outcome(75, 'skip (already running)', False, False) == 'claim_blocked_cooldown'
    assert classify_outcome(2, '{"event": "CUDA_UNAVAILABLE_ABORT"}', False, False) == 'cuda_abort'
    assert classify_outcome(1, 'FloatingPointError: non-finite primary metric', False, False) == 'failed'
    assert not is_oom('FloatingPointError: non-finite primary metric')
    checks += ['outcome_classification', 'oom_is_resource_not_scientific', 'cuda_abort_evidence_stop']
    assert cell_timeout_seconds(mk(task='secondary-structure', module='rnafteval.finetune_ssp',
                                   n_train=20000)) == SLOW_SSP_TIMEOUT_SECONDS
    assert cell_timeout_seconds(mk(task='secondary-structure', module='rnafteval.finetune_ssp',
                                   n_train=1000)) == SLOW_SSP_TIMEOUT_SECONDS
    assert cell_timeout_seconds(mk(task='modification', module='rnafteval.finetune_base',
                                   n_train=20000)) == SLOW_SSP_TIMEOUT_SECONDS
    assert cell_timeout_seconds(mk(task='modification', module='rnafteval.finetune_base',
                                   n_train=0, stage='S2')) == SLOW_SSP_TIMEOUT_SECONDS
    assert cell_timeout_seconds(mk()) == CELL_TIMEOUT_SECONDS
    checks.append('slow_ssp_timeout_extension')
    checks.append('full_data_reference_timeout_extension')
    src_defaults = Path(__file__).read_text()
    expected_env = {
        'PYTHONPATH': '/home/cunyuliu/rna-resource-adaptation/code:/root/rnaft/pypath:/home/cunyuliu/rna-sc',
        'HF_HOME': '/root/hf_home', 'HF_ENDPOINT': 'https://hf-mirror.com',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'RNAFT_ARTIFACT_ROOT': str(ARTIFACT_ROOT),
        'RNAFT_LEDGER_PATH': str(LEDGER),
    }
    assert RUN_ENV == expected_env
    assert "'RRA_STORAGE_ROOT', '/root/rna_resource_adaptation'" in src_defaults
    assert "'RRA_LEDGER_PATH', str(STORAGE_ROOT / 'ledger.jsonl')" in src_defaults
    checks.append('subprocess_env_contract_and_independent_ledger')
    with tempfile.TemporaryDirectory() as td:
        qpath = Path(td) / 'jobs.json'
        a = mk(run_id='rra_a', job_id='rra_a', priority=1)
        b = mk(run_id='rra_b', job_id='rra_b', priority=0, gate_mb=8000)
        c = mk(run_id='rra_c', job_id='rra_c', depends_on=['rra_a'])
        qpath.write_text(json.dumps([a, b, c]))
        jobs, errors = load_queue(qpath)
        assert not errors and [j['run_id'] for j in jobs] == ['rra_b', 'rra_c', 'rra_a']
        assert pending_deps(c, {j['run_id']: j for j in jobs}, {}) == ['rra_a']
        s1 = mk(run_id='rra_s1', job_id='rra_s1', stage='S1', out_suffix='_ra_s1',
                args=['--out-suffix', '_ra_s1'], depends_on=['S0'])
        qpath.write_text(json.dumps([a, b, c, s1]))
        jobs, errors = load_queue(qpath)
        assert not errors
        by_ref = {}
        for j in jobs:
            by_ref[j['run_id']] = j
            by_ref[j['job_id']] = j
        assert pending_deps(s1, by_ref, {}, jobs) == ['S0']
        assert pending_deps(s1, by_ref, {}, jobs, invalid_stages={'S0'}) == ['S0']
        assert pending_deps(s1, by_ref, {}, [j for j in jobs if j['stage'] != 'S0']) == ['S0']
        checks.append('stage_level_depends_on_fail_closed')
        assert validate_job(mk(requested_n=None)) == []
        checks.append('requested_n_null_full_data_allowed')
        qpath.write_text(json.dumps([a, mk(run_id='rra_d', job_id='rra_d', depends_on=['ghost'])]))
        jobs, errors = load_queue(qpath)
        assert [j['run_id'] for j in jobs] == ['rra_a'] and errors
        qpath.write_text(json.dumps([a, a]))
        jobs, errors = load_queue(qpath)
        assert len(jobs) == 1 and errors
        qpath.write_text('{broken')
        jobs, errors = load_queue(qpath)
        assert jobs == [] and errors
        jobs, errors = load_queue(Path(td) / 'missing.json')
        assert jobs == [] and errors
        checks += ['queue_priority_gate_order', 'depends_on_resolution',
                   'unknown_dependency_fail_closed', 'duplicate_rid_rejected',
                   'corrupt_or_missing_queue_fail_closed']
    src = Path(__file__).read_text()
    run_cell_src = src.split('def run_cell')[1].split('\n    def run(')[0]
    assert run_cell_src.index('release_lock(admission)') < run_cell_src.index('rc = proc.wait(timeout=30)')
    checks.append('admission_lock_released_before_cell_wait')
    assert run_cell_src.index('job_json_paths = write_job_json(job)') < run_cell_src.index('subprocess.Popen')
    assert run_cell_src.index('write_run_log(job, log_path)') > run_cell_src.index('=== END')
    pre_launch = run_cell_src.split('job_json_paths = write_job_json(job)')[1].split('with log_path.open')[0]
    assert 'note_train_cooldown' in pre_launch and 'note_rid_failure' not in pre_launch
    checks += ['job_json_atomic_before_launch', 'log_txt_after_run_end',
               'metadata_failure_cooldown_not_strike']
    assert 'time.sleep(DOUBLE_RECHECK_SECONDS)' in src and 'DOUBLE_RECHECK_SECONDS = 5' in src
    assert 'post_wait_' in src
    checks.append('five_second_double_recheck_wired')
    assert 'PROOF_TTL_SECONDS = 180' in src and "PROOF_ACTIVE_PATH = STATE / 'proof_active.json'" in src
    run_src = src.split('\n    def run(')[1].split('\ndef discover_action')[0]
    assert run_src.index("acquire_nb_lock(STATE / 'locks' / 'rid'") < run_src.index(
        "acquire_nb_lock(STATE / 'locks' / 'admission.lock')")
    assert run_src.index('time.sleep(DOUBLE_RECHECK_SECONDS)') < run_src.index(
        'proof2 = proof_active_status()')
    assert run_src.index('proof2 = proof_active_status()') < run_src.index('reason2 = admission_reason')
    assert run_src.index('reason2 = admission_reason') < run_src.index('outcome = self.run_cell')
    assert 'proof=proof2' in run_src and 'proof=proof' in run_src
    assert 'last_heartbeat >= 60' in run_cell_src and 60 * 2 < PROOF_TTL_SECONDS
    checks += ['proof_ttl_and_shared_state_path_constants',
               'proof_recheck_inside_admission_lock_after_5s_wait',
               'rid_lock_before_admission_lock_order',
               'worker_heartbeat_60s_well_within_proof_ttl']
    oom_branch = src.split("if rc != 0 and is_oom(log_text):")[1].split('if rc == 124')[0]
    assert 'note_rid_failure' not in oom_branch
    impl_src = src.split('def selftest')[0]
    assert 'os.kill' not in impl_src and 'pkill' not in impl_src and '.terminate()' not in impl_src
    checks += ['cooldown_never_counts_failure', 'no_signals_to_any_process_from_scheduler']
    assert "POLL_SECONDS = 300" in src and 'MARGIN_MB = 2048' in src and 'MIN_ROOT_FREE_GB = 100' in src
    checks.append('poll_300s_margin_2048_disk_100gb_constants')
    assert "job.get('gate_margin_mb', MARGIN_MB)" in impl_src
    adm_src = impl_src.split('def admission_reason')[1].split('\n\n\n')[0]
    assert 'margin = job_margin_mb(job)' in adm_src
    assert 'gate + MARGIN_MB' not in adm_src
    checks.append('gate_margin_wired_in_admission_and_5s_recheck')
    print(json.dumps({'selftest': 'pass', 'n_checks': len(checks), 'checks': checks}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    w = sub.add_parser('worker')
    w.add_argument('--worker-id', type=int, default=0)
    w.add_argument('--poll-seconds', type=int, default=POLL_SECONDS)
    w.add_argument('--max-cells', type=int, default=0,
                   help='stop after N launched cells (0 = unlimited); for dry-run blocks')
    w.add_argument('--reset-failures', action='store_true')
    sub.add_parser('discover')
    sub.add_parser('selftest')
    args = parser.parse_args()
    if args.action == 'selftest':
        return selftest()
    if args.action == 'discover':
        return discover_action()
    return Worker(args.worker_id, args.poll_seconds, args.max_cells,
                  args.reset_failures).run()


if __name__ == '__main__':
    raise SystemExit(main())