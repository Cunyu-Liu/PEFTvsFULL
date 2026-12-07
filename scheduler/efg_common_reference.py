#!/usr/bin/env python3
"""Shared helpers for the EFG dynamic-manifest training scheduler and proof worker.

Adapted from the remote current E1 parallel/proof pipeline
(scripts/e1_20261124/parallel_20261125/, e1_parallel.py sha256 d7fb3649...,
e1_proof_worker_20261126.py sha256 2f5c309b...). E1 closed artifacts are only
read, never modified. g_pilot is excluded: its 18 cells are already closed and
its proofs are owned by the G agent.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone

BASE = Path('/home/cunyuliu/rna-ft-eval')
EFG_ROOT = Path(os.environ.get('EFG_ROOT_DIR', str(BASE / 'scripts/efg_20261129')))
SCHED = Path(os.environ.get('EFG_SCHED_DIR', str(EFG_ROOT / 'scheduler')))
PROOF_ROOT = BASE / 'proofs/efg_20261129'
E1_STATE = BASE / 'scripts/e1_20261124/parallel_20261125'
LEDGER = Path('/root/rna-ft-eval/ledger.jsonl')
PYTHON = '/home/cunyuliu/llr_env/bin/python'
EVALUATOR = BASE / 'scripts/evaluate_main_checkpoint.py'
STRICT = E1_STATE / 'e1_proof_canonical_20261125.py'
STRICT_SHA256 = 'ed0aa5b50b03a190edda9677ee50f2c80f8d3d18fae54ebfddbc12be03e8a539'
NCRNA_ADAPTER = E1_STATE / 'e1_ncrna_proof_adapter_20261207.py'
NCRNA_ADAPTER_SHA256 = '5b796bfaadbe2cb309e0467dd12329c937990c9c710c6813d02dadeb54459153'
TEAMS_ROOT = Path('/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts')
# Shared cross-node coordination dir (both nodes see the same fuse storage).
COORD = Path('/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/efg_coord')
SERVER2_RIDS_PATH = COORD / 'server2_rids.json'
S2_LEDGER_PATH = COORD / 'ledger_s2.jsonl'
COORD_MANIFESTS = COORD / 'manifests'
PARTITION_LOCK = COORD / 'partition.lock'
# lr_grid stays on primary (critical path for the lr watcher); g_pilot is closed.
PARTITION_SCOPE = ['g_expansion', 'e_f', 'g_mrl', 'e_f_mrl_family']
MIN_TEAMS_FREE_GB = 12
HIGH_GATE_MB = 12000
MANIFEST_PRIORITY = ['lr_grid', 'g_expansion', 'g_mrl', 'e_f', 'e_f_mrl_family']
EXCLUDED_DIRS = {'g_pilot', 'scheduler'}
RUN_ENV = {'PYTHONPATH': '/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval',
           'HF_HOME': '/root/hf_home', 'HF_ENDPOINT': 'https://hf-mirror.com',
           'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
           'RNAFT_ARTIFACT_ROOT': str(TEAMS_ROOT)}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload, verify=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n'
    tmp.write_text(data)
    os.replace(tmp, path)
    if not verify:
        # Single-writer telemetry on fuse /teams: the replace has landed;
        # a lagging readback is not corruption and must not kill the worker.
        return
    # fuse /teams can lag read-after-write; retry instead of crashing.
    for attempt in range(6):
        try:
            if json.loads(path.read_text()) == payload:
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.1 * (attempt + 1))
    raise RuntimeError(f'atomic_json readback mismatch after retries: {path}')


def ledger_latest():
    latest = {}
    with LEDGER.open() as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = row.get('run_id')
            if rid:
                latest[rid] = row
    return latest


def process_table():
    table = {}
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            stat = Path(f'/proc/{name}/stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            raw = Path(f'/proc/{name}/cmdline').read_bytes()
            argv = [x.decode(errors='replace') for x in raw.split(b'\0') if x]
            cmd = raw.replace(b'\0', b' ').decode(errors='replace')
            table[int(name)] = {'ppid': int(fields[1]), 'start': fields[19], 'cmd': cmd, 'argv': argv}
        except (OSError, IndexError, ValueError):
            pass
    return table


def training_signature(argv):
    if not argv:
        return None
    pairs, flags = [], []
    index = 1
    while index < len(argv):
        token = argv[index]
        if not token.startswith('--'):
            return None
        if index + 1 < len(argv) and not argv[index + 1].startswith('--'):
            pairs.append((token, argv[index + 1])); index += 2
        else:
            flags.append(token); index += 1
    return argv[0], tuple(sorted(pairs)), tuple(sorted(flags))


def command_for(job):
    cmd = [PYTHON, '-m', job['module'], '--model', job['model'], '--task', job['task'],
           '--strategy', job['strategy'], '--seed', str(job['seed']), '--split', job['split'],
           '--device', '0', '--epochs', str(job['epochs'])]
    cmd.extend(str(x) for x in job.get('args', []))
    return cmd


def active_training(table=None, jobs=None):
    table = process_table() if table is None else table
    if jobs is None:
        raise ValueError('EFG active_training requires the discovered job list')
    signatures = {training_signature(command_for(job)[2:]): job['rid'] for job in jobs}
    active = {}
    for pid, row in table.items():
        argv = row.get('argv', [])
        for index, token in enumerate(argv[:-1]):
            if token == '-m' and argv[index + 1].startswith('rnafteval.finetune'):
                rid = signatures.get(training_signature(argv[index + 1:]))
                if rid:
                    active.setdefault(rid, []).append({'pid': pid, **row})
                break
    return active


def descendants(root, table):
    result = set()
    todo = [root]
    while todo:
        parent = todo.pop()
        for pid, row in table.items():
            if row['ppid'] == parent and pid not in result:
                result.add(pid)
                todo.append(pid)
    return result


def free_mb():
    # Bounded: a hung nvidia-smi must never wedge a worker holding the global
    # admission lock. Fail-closed (0) on timeout/error blocks admission safely.
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                       '--format=csv,noheader,nounits'], text=True, timeout=10)
        return int(out.splitlines()[0].strip())
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError, OSError):
        return 0


_ACHIEVABLE_CACHE = (0.0, None)


def gpu_memory_snapshot():
    total, free = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.total,memory.free',
         '--format=csv,noheader,nounits'], text=True, timeout=10).strip().split(',')
    apps = {}
    out = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid,used_memory',
         '--format=csv,noheader,nounits'], text=True, timeout=10)
    for line in out.splitlines():
        if line.strip():
            pid, used = line.split(',')
            apps[int(pid)] = int(used)
    return int(total), int(free), apps


def achievable_max_free_mb():
    """Max free memory achievable if OUR training jobs stop (other projects keep
    their allocations). = current free + our running training used. Used to bound
    drain reachability: a beneficiary gate above this can never be satisfied, so
    draining for it would idle the GPU for nothing. Cached 5s; fail-open (total)
    on nvidia-smi error so a transient failure never blocks drain permanently."""
    global _ACHIEVABLE_CACHE
    now = time.monotonic()
    if _ACHIEVABLE_CACHE[1] is not None and now - _ACHIEVABLE_CACHE[0] < 5:
        return _ACHIEVABLE_CACHE[1]
    try:
        total, free, apps = gpu_memory_snapshot()
        table = process_table()
        our_used = 0
        for pid, used in apps.items():
            argv = table.get(pid, {}).get('argv', [])
            if any('rnafteval.finetune' in token for token in argv):
                our_used += used
        value = free + our_used
    except (subprocess.SubprocessError, ValueError, OSError):
        value = 32607
    _ACHIEVABLE_CACHE = (now, value)
    return value


NODE_CAPACITY_PATH = COORD / 'node_capacity.json'
CLAIMS_DIR = COORD / 'claims'
NODE_CAPACITY_TTL = 120


def node_capacity_registry_path(node, worker_id):
    return COORD / f'node_capacity_{node}_w{worker_id}.json'


def publish_node_capacity(node, worker_id=0):
    """Single-writer per-worker capacity file, same pattern as the running
    registry. The old shared node_capacity.json read-modify-write raced
    across nodes (/teams flock is NOT atomic cross-node, verified
    2026-12-02), so the readback verify kept killing workers (P23).
    Each worker writes only its own file; readers take the max over
    fresh workers."""
    cap = achievable_max_free_mb()
    doc = {'node': node, 'worker': worker_id, 'achievable_max_free_mb': cap,
           'ts': time.time(), 'updated_utc': utc()}
    atomic_json(node_capacity_registry_path(node, worker_id), doc, verify=False)
    return cap


def read_node_capacity(node):
    best = 0
    found = False
    for p in COORD.glob(f'node_capacity_{node}_w*.json'):
        try:
            row = json.loads(p.read_text())
            if time.time() - float(row.get('ts', 0)) > NODE_CAPACITY_TTL:
                continue
            best = max(best, int(row.get('achievable_max_free_mb', 0)))
            found = True
        except (OSError, ValueError, TypeError):
            continue
    if found:
        return best
    # Legacy shared file fallback (rollout transition only; no longer written).
    try:
        doc = json.loads(NODE_CAPACITY_PATH.read_text())
        row = doc.get(node, {})
        if time.time() - float(row.get('ts', 0)) > NODE_CAPACITY_TTL:
            return 0
        return int(row.get('achievable_max_free_mb', 0))
    except (OSError, ValueError, TypeError):
        return 0


RUNNING_TTL = 180


def running_registry_path(node, worker_id):
    return COORD / f'running_{node}_w{worker_id}.json'


def publish_running(node, worker_id, rids):
    """Single-writer per-worker running registry (cross-node read-after-write
    consistent on /teams, unlike flock/O_EXCL). rids: {rid: phase}."""
    now = time.time()
    doc = {'node': node, 'worker': worker_id, 'ts': now, 'updated_utc': utc(),
           'rids': {r: {'phase': p, 'ts': now} for r, p in rids.items()}}
    atomic_json(running_registry_path(node, worker_id), doc, verify=False)


def read_other_running(other_node):
    """Union of fresh running/intent rids published by the other node's workers."""
    out = {}
    for p in COORD.glob(f'running_{other_node}_w*.json'):
        try:
            doc = json.loads(p.read_text())
            if time.time() - float(doc.get('ts', 0)) > RUNNING_TTL:
                continue
            for r, v in doc.get('rids', {}).items():
                out[r] = v.get('phase', 'running')
        except (OSError, ValueError, TypeError):
            continue
    return out


def routing_allow(job, my_node, s2_set, my_cap, other_cap):
    """Cross-node routing. High-gate cells: static partition, steal only when the
    assigned node cannot fit them (gate>other_cap). Low-gate cells: static
    partition by default; with EFG_WORK_CONSERVING=1 a node may steal the other
    node's low-gate cells, guarded by the running-registry intent protocol in the
    scheduler (cross-node flock/O_EXCL on /teams are NOT atomic, verified
    2026-12-02, so the registry + tie-break is the double-run guard)."""
    rid = job.get('rid')
    gate = int(job.get('gate_mb', 0))
    assigned = 'server2' if rid in s2_set else 'primary'
    if gate <= HIGH_GATE_MB:
        if assigned == my_node:
            return True
        return os.environ.get('EFG_WORK_CONSERVING') == '1'
    if assigned == my_node:
        return gate <= my_cap
    return gate > other_cap and gate <= my_cap


def claim_cell(rid, node):
    """Cross-node claim via flock on shared /teams (auto-releases on process
    death). Returns an open handle held for the cell's run, or None if another
    node holds the claim. Used for high-gate cells to forbid double-run."""
    CLAIMS_DIR.mkdir(parents=True, exist_ok=True)
    handle = (CLAIMS_DIR / f'{rid}.lock').open('w')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.write(json.dumps({'node': node, 'rid': rid, 'ts': time.time()}) + '\n')
    handle.flush()
    return handle


_LAST_TEAMS_GB = None


def teams_free_gb():
    # statvfs on the network /teams mount can stall; bound it with a worker
    # thread and fall back to the last good reading (0 fail-closed initially).
    global _LAST_TEAMS_GB
    result = {}

    def _query():
        try:
            result['v'] = shutil.disk_usage(TEAMS_ROOT).free // (1024 ** 3)
        except OSError:
            result['v'] = None

    worker = threading.Thread(target=_query, daemon=True)
    worker.start()
    worker.join(5)
    if result.get('v') is not None:
        _LAST_TEAMS_GB = result['v']
        return result['v']
    return _LAST_TEAMS_GB if _LAST_TEAMS_GB is not None else 0


def resolve_result_path(job):
    """Resolve a valid CONVERGED result.json, robust to stale result_dir.

    E1 reuse cells may carry a manifest/ledger result_dir pointing at a released
    volatile path (/dev/shm/e1_rolling_archive/...). Prefer the canonical
    persistent ARTIFACT_ROOT/<rid>/result.json; fall back to the manifest
    result_path/result_dir. Returns the first valid path (run_id match +
    CONVERGED) or None. Read-side only: never rewrites the ledger.
    """
    rid = job.get('rid')
    candidates = []
    if rid:
        candidates.append(TEAMS_ROOT / rid / 'result.json')
    if job.get('result_path'):
        candidates.append(Path(job['result_path']))
    if job.get('result_dir'):
        candidates.append(Path(job['result_dir']) / 'result.json')
    for path in candidates:
        if not path.is_file():
            continue
        try:
            result = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if result.get('run_id') == rid and result.get('status') == 'CONVERGED':
            return path
    return None


def result_done(job):
    return resolve_result_path(job) is not None


DONE_REGISTRY_PATH = COORD / 'done_registry.json'


def shared_done_rids():
    """Cross-node done registry (shared /teams), maintained by the merge daemon
    from primary ledger ∪ server2 ledger. Lets each node skip cells already done
    on the OTHER node even if the merge lagged or the local ledger lacks the row."""
    try:
        document = json.loads(DONE_REGISTRY_PATH.read_text())
        return set(document.get('done', []))
    except (OSError, ValueError):
        return set()


def cell_globally_done(job, latest, shared_done):
    rid = job.get('rid')
    return (latest.get(rid, {}).get('status') == 'done'
            or rid in shared_done
            or result_done(job))


def publish_done_registry():
    """Maintain the shared cross-node done registry (primary ledger ∪ server2)."""
    done = set()
    for path in (LEDGER, S2_LEDGER_PATH):
        for rid, row in _ledger_latest_map(path).items():
            if row.get('status') == 'done':
                done.add(rid)
    atomic_json(DONE_REGISTRY_PATH, {'schema': 'efg_done_registry_v1', 'updated_utc': utc(),
                                     'n_done': len(done), 'done': sorted(done)})
    return len(done)


def evaluator_processes(table=None):
    """Any evaluate_main_checkpoint.py process, including via the ncRNA adapter."""
    table = process_table() if table is None else table
    found = {}
    for pid, row in table.items():
        if any(token.endswith('evaluate_main_checkpoint.py') for token in row.get('argv', [])):
            found[pid] = row
    return found


def proof_evaluator_active(table=None):
    return bool(evaluator_processes(table))


def manifest_priority(name):
    return MANIFEST_PRIORITY.index(name) if name in MANIFEST_PRIORITY else len(MANIFEST_PRIORITY)


def discover_manifests(root=None):
    """Dynamically discover scripts/efg_20261129/*/jobs.json, excluding g_pilot.

    Returns (entries, errors); entries sorted by (priority, name). Unknown
    directories sort after the five known waves, alphabetically.
    """
    root = Path(root) if root is not None else EFG_ROOT
    entries, errors = [], []
    if not root.is_dir():
        return entries, errors
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in EXCLUDED_DIRS:
            continue
        jobs_path = child / 'jobs.json'
        if not jobs_path.is_file():
            continue
        try:
            jobs = json.loads(jobs_path.read_text())
            if not isinstance(jobs, list):
                raise ValueError('jobs manifest must be a list')
            for job in jobs:
                if not isinstance(job, dict) or not job.get('rid'):
                    raise ValueError('every job needs a rid')
        except (OSError, ValueError) as exc:
            errors.append({'manifest': child.name, 'path': str(jobs_path), 'error': str(exc)})
            continue
        entries.append({'name': child.name, 'path': str(jobs_path),
                        'sha256': sha256(jobs_path), 'priority': manifest_priority(child.name),
                        'n_jobs': len(jobs), 'jobs': jobs})
    entries.sort(key=lambda e: (e['priority'], e['name']))
    return entries, errors


def dedup_jobs(entries):
    """Global RID dedup across manifests: same RID = same run, run once.

    Highest-priority manifest wins. Identical duplicates are merged silently;
    conflicting payloads for one RID are reported and the first copy is kept.
    """
    seen, ordered, conflicts = {}, [], []
    n_merged = 0
    for entry in sorted(entries, key=lambda e: (e['priority'], e['name'])):
        for job in entry['jobs']:
            rid = job['rid']
            if rid in seen:
                first = seen[rid]
                same = (training_signature(command_for(job)[2:]) ==
                        training_signature(command_for(first['job'])[2:])
                        and job.get('module') == first['job'].get('module')
                        and str(job.get('epochs')) == str(first['job'].get('epochs'))
                        and int(job.get('gate_mb', -1)) == int(first['job'].get('gate_mb', -1)))
                if same:
                    n_merged += 1
                else:
                    conflicts.append({'rid': rid, 'kept_manifest': first['manifest'],
                                      'conflicting_manifest': entry['name']})
                continue
            item = dict(job)
            item['_manifest'] = entry['name']
            item['_priority'] = entry['priority']
            seen[rid] = {'job': item, 'manifest': entry['name']}
            ordered.append(item)
    ordered.sort(key=lambda j: (j['_priority'], int(j.get('gate_mb', 10 ** 9)), j['rid']))
    stats = {'manifests': len(entries), 'unique_rids': len(ordered),
             'merged_duplicates': n_merged, 'conflicts': conflicts}
    return ordered, stats


def g_pilot_rids():
    path = EFG_ROOT / 'g_pilot' / 'jobs.json'
    if not path.is_file():
        return set()
    try:
        return {j['rid'] for j in json.loads(path.read_text())}
    except (OSError, ValueError, KeyError):
        return set()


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


RID_FAILURES_PATH = SCHED / 'rid_failures.json'
RID_FAILURES_LOCK = SCHED / 'locks' / 'rid_failures.lock'
RID_FAILURE_CAP = 3


def _read_rid_failures():
    if not RID_FAILURES_PATH.exists():
        return {}
    try:
        return json.loads(RID_FAILURES_PATH.read_text())
    except (OSError, ValueError):
        return {}


def note_rid_failure(rid, reason):
    lock = acquire_nb_lock(RID_FAILURES_LOCK)
    if lock is None:
        time.sleep(1)
        lock = acquire_nb_lock(RID_FAILURES_LOCK)
    try:
        document = _read_rid_failures()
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
    return {rid for rid, row in _read_rid_failures().items()
            if int(row.get('failures', 0)) >= RID_FAILURE_CAP}


def is_oom(text):
    lowered = text.lower()
    return 'cuda out of memory' in lowered or 'torch.outofmemoryerror' in lowered


TRAIN_COOLDOWN_PATH = SCHED / 'train_resource_cooldowns.json'
TRAIN_COOLDOWN_BASE = 300
TRAIN_COOLDOWN_MAX = 1800
CONCURRENCY_MARGIN_MB = 3000


def train_cooldown_seconds(attempt):
    return min(TRAIN_COOLDOWN_BASE * (2 ** (attempt - 1)), TRAIN_COOLDOWN_MAX)


def load_train_cooldowns():
    try:
        doc = json.loads(TRAIN_COOLDOWN_PATH.read_text())
    except (OSError, ValueError):
        return {}
    now = time.time()
    return {rid: row for rid, row in doc.items() if float(row.get('until', 0)) > now}


def note_train_cooldown(rid):
    try:
        doc = json.loads(TRAIN_COOLDOWN_PATH.read_text())
    except (OSError, ValueError):
        doc = {}
    now = time.time()
    doc = {r: v for r, v in doc.items() if float(v.get('until', 0)) > now}
    attempt = int(doc.get(rid, {}).get('attempt', 0)) + 1
    seconds = train_cooldown_seconds(attempt)
    doc[rid] = {'attempt': attempt, 'seconds': seconds, 'until': now + seconds, 'updated_utc': utc()}
    atomic_json(TRAIN_COOLDOWN_PATH, doc)
    return doc[rid]


def admission_reason(job, latest, free, active, proof_active=False, disk_free_gb=None,
                     proof_demand=None):
    rid = job['rid']
    if latest.get(rid, {}).get('status') == 'done':
        return 'done'
    if active.get(rid):
        return 'active_process'
    if proof_active:
        return 'active_proof_evaluator'
    if proof_demand is not None and free >= int(job['gate_mb']):
        return 'yield_to_proof_window'
    if disk_free_gb is not None and disk_free_gb < MIN_TEAMS_FREE_GB:
        return 'insufficient_disk'
    gate = int(job['gate_mb'])
    # High-gate cells need extra headroom when other our-cells are active, so a
    # concurrent low-gate cell growing into its peak doesn't cause collective OOM.
    effective_gate = gate + CONCURRENCY_MARGIN_MB if (gate >= HIGH_GATE_MB and active) else gate
    if free < effective_gate:
        return 'insufficient_free_memory'
    return 'admit'


PROOF_DEMAND_PATH = SCHED / 'proof_window_demand.json'
PROOF_DEMAND_TTL_SECONDS = 10


def publish_proof_demand(gate_mb, rid, yield_gate_mb=0):
    atomic_json(PROOF_DEMAND_PATH, {'gate_mb': int(gate_mb), 'yield_gate_mb': int(yield_gate_mb),
                                    'rid': rid, 'updated_utc': utc(), 'pid': os.getpid()})


def clear_proof_demand():
    try:
        PROOF_DEMAND_PATH.unlink()
    except OSError:
        pass


def fresh_proof_demand(free):
    """Proof's window demand.

    Training yields once free covers the reserve (yield_gate_mb) so free can
    accumulate to the proof admit gate (gate_mb) instead of being refilled; a
    reachability bound (admit gate within 8GiB) prevents idle when the proof
    gate is unreachable. Stale (>10s) or unreachable demand never blocks training.
    """
    try:
        row = json.loads(PROOF_DEMAND_PATH.read_text())
        age = time.time() - datetime.fromisoformat(row['updated_utc']).timestamp()
        if age > PROOF_DEMAND_TTL_SECONDS or not row.get('gate_mb'):
            return None
        # Only yield to protect an ACTIVE-training reserve (yield_gate>0). With no
        # active training there is nothing to protect: proof admits at its own gate
        # and training runs freely (the evaluator-active rule still serializes them),
        # so a reserve-0 demand must not monopolize the GPU and starve training.
        if int(row.get('yield_gate_mb', 0)) <= 0:
            return None
        if free >= int(row['yield_gate_mb']) and int(row['gate_mb']) - free <= 8192:
            return row
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None# --- Bounded-drain window guarantee -----------------------------------------
# When a window-needing task (a priority-0 high-gate training cell such as the
# lr_grid 13000MB MRL cells, or a proof evaluation) has waited beyond
# DRAIN_WAIT_TRIGGER while the GPU stays full of small cells, a drain mode pauses
# NEW training refill so free memory builds to the needed gate as running cells
# finish. Running cells are never preempted (GPU stays full); the beneficiary
# admits as soon as free >= its gate, then drain exits and refill resumes. A
# safety cap (DRAIN_MAX_SECONDS) makes it self-cleaning so the GPU never idles
# indefinitely. lr_grid (priority 0) drains ahead of proof (priority 1); proof
# still admits opportunistically whenever free >= its (lower) gate.
DRAIN_PATH = SCHED / 'drain_mode.json'
DRAIN_WAIT_TRIGGER = 180
DRAIN_MAX_SECONDS = 3600
PROOF_DRAIN_MAX_SECONDS = 300
PROOF_DRAIN_COOLDOWN = 600


def _read_drain_raw():
    try:
        return json.loads(DRAIN_PATH.read_text())
    except (OSError, ValueError):
        return None


def read_drain():
    document = _read_drain_raw()
    if not document or not document.get('active'):
        return None
    if time.time() > float(document.get('deadline_ts', 0)):
        return None
    return document


def request_drain(kind, target_gate_mb, rid, priority, wait_seconds):
    if int(target_gate_mb) > achievable_max_free_mb():
        return None
    now = time.time()
    raw = _read_drain_raw()
    current = read_drain()
    if current is not None:
        if current.get('rid') == rid and current.get('kind') == kind:
            return current
        if priority >= int(current.get('priority', 99)):
            return current
    # A proof drain (priority 1) must never idle training for hours. Cap it short
    # (PROOF_DRAIN_MAX_SECONDS); after it expires, enforce a cooldown before a new
    # proof drain may be created so training resumes full and proof waits for an
    # opportunistic window. Without this the proof worker re-requests every pass
    # and perpetually renews the drain (the 3h-idle bug).
    if raw and raw.get('kind') == 'proof':
        deadline = float(raw.get('deadline_ts', 0))
        if now > deadline and now - deadline < PROOF_DRAIN_COOLDOWN:
            return None
    max_seconds = PROOF_DRAIN_MAX_SECONDS if kind == 'proof' else DRAIN_MAX_SECONDS
    document = {'active': True, 'kind': kind, 'rid': rid,
                'target_gate_mb': int(target_gate_mb), 'priority': int(priority),
                'started_utc': utc(), 'started_ts': now,
                'deadline_ts': now + max_seconds,
                'wait_seconds': int(wait_seconds)}
    atomic_json(DRAIN_PATH, document)
    return document


def clear_drain(rid=None, kind=None):
    document = _read_drain_raw()
    if not document or not document.get('active'):
        return
    if rid is not None and not (document.get('rid') == rid and document.get('kind') == kind):
        return
    document['active'] = False
    document['ended_utc'] = utc()
    atomic_json(DRAIN_PATH, document)


def high_memory_train_lock_held():
    path = SCHED / 'locks' / 'high_memory_train.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('w')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return True
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()
    return False


def drain_pause_training(job_rid):
    """True if a drain mode requires pausing this training cell's admission.

    training-drain: pause every cell except the beneficiary (so free builds to
    its gate). proof-drain: pause all training refill (so free builds to proof).
    The beneficiary itself is never paused; running cells are unaffected.

    High-gate beneficiary exception: if the beneficiary needs the high-memory
    lock (gate >= HIGH_GATE_MB) and that lock is currently held by another
    running cell, the beneficiary is LOCK-blocked, not memory-blocked — pausing
    small-cell refill would idle the GPU for nothing. Let small cells run freely
    (GPU full); only pause refill once the high-memory lock is FREE, so free can
    build to the beneficiary's gate and it can admit.
    """
    document = read_drain()
    if document is None:
        return False
    if int(document.get('target_gate_mb', 0)) > achievable_max_free_mb():
        clear_drain()
        return False
    if document.get('kind') == 'training':
        if job_rid == document.get('rid'):
            return False
        if (int(document.get('target_gate_mb', 0)) >= HIGH_GATE_MB
                and high_memory_train_lock_held()):
            return False
        return True
    if document.get('kind') == 'proof':
        return True
    return False# --- Two-node disjoint RID partition + ledger merge -------------------------
def rid_is_server2(rid):
    """Stable disjoint assignment: sha256(rid) mod 2 == 1 -> server2."""
    return int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 2 == 1


def server2_rids():
    try:
        document = json.loads(SERVER2_RIDS_PATH.read_text())
        return set(document.get('rids', []))
    except (OSError, ValueError):
        return set()


def partition_server2_rids(entries):
    """Server2 assignment from partition-scope manifests (append-only stable)."""
    rids = set()
    for entry in entries:
        if entry['name'] not in PARTITION_SCOPE:
            continue
        for job in entry['jobs']:
            rid = job.get('rid')
            if rid and rid_is_server2(rid):
                rids.add(rid)
    return rids


def _ledger_latest_map(path):
    latest = {}
    try:
        with open(path) as handle:
            for line in handle:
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


def _row_ts(row):
    try:
        return datetime.fromisoformat(row.get('updated_utc', '')).timestamp()
    except (ValueError, TypeError):
        return 0.0


def merge_s2_ledger(primary_ledger=None, primary_lock=None, s2_path=None):
    """Merge server2 ledger rows into the primary ledger, latest updated_utc wins.

    Idempotent (a row already present at the same timestamp is not re-appended)
    and race-safe (holds the primary ledger flock used by the training runners).
    Returns the number of rows appended.
    """
    primary_ledger = Path(primary_ledger or LEDGER)
    primary_lock = Path(primary_lock or (primary_ledger.parent / 'ledger.lock'))
    s2_path = Path(s2_path or S2_LEDGER_PATH)
    s2_rows = _ledger_latest_map(s2_path)
    if not s2_rows:
        return 0
    primary_lock.parent.mkdir(parents=True, exist_ok=True)
    appended = 0
    with open(primary_lock, 'a') as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            primary_latest = _ledger_latest_map(primary_ledger)
            newer = [row for rid, row in s2_rows.items()
                     if rid not in primary_latest
                     or _row_ts(row) > _row_ts(primary_latest[rid])]
            if newer:
                with open(primary_ledger, 'a') as handle:
                    for row in newer:
                        handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                appended = len(newer)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return appended