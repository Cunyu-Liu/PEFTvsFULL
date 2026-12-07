#!/usr/bin/env python3
"""Parallel E1 independent-proof generator (training already 426/426 complete).

Reuses the verified evaluator (evaluate_main_checkpoint.py) and the strict
proof validator. Runs K concurrent evaluators on disjoint pending RIDs with
GPU-memory admission (launch lock + free-memory check) to honour the GPU
parallelism requirement now that training no longer reserves the card.

Each RID writes its own PROOF_ROOT/<rid> dir (no cross-RID conflict). A proof
is counted accepted only when strict.validate_proof passes; failures are
recorded, never silently accepted. Idempotent: already-accepted RIDs skipped.
"""
import importlib.util
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path('/home/cunyuliu/rna-ft-eval')
STATE = BASE / 'scripts/e1_20261124/parallel_20261125'
JOBS = BASE / 'scripts/e1_20261124/jobs.json'
LEDGER = Path('/root/rna-ft-eval/ledger.jsonl')
PROOF_ROOT = BASE / 'proofs/e1_20261125'
EVALUATOR = BASE / 'scripts/evaluate_main_checkpoint.py'
PY = '/home/cunyuliu/llr_env/bin/python'
STRICT_PATH = STATE / 'e1_proof_canonical_20261125.py'
NCRNA_ADAPTER = STATE / 'e1_ncrna_proof_adapter_20261126.py'
NCRNA_ADAPTER_SHA256 = 'de8b526c799fb2e987c3accec9c5234880a4bc94627dda43d6addb1d4018c41b'
LOG = STATE / 'parallel_proof_20261128.log'
K = 3
MARGIN_MB = 2048

spec = importlib.util.spec_from_file_location('strict', STRICT_PATH)
strict = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strict)

import hashlib


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


_aspec = importlib.util.spec_from_file_location('ncrna_adapter', NCRNA_ADAPTER)
ncrna_adapter = importlib.util.module_from_spec(_aspec)
_aspec.loader.exec_module(ncrna_adapter)


def build_cmd(job, job_path):
    result = json.loads((Path(job['result_dir']) / 'result.json').read_text())
    command = ['--job-json', str(job_path), '--out-root', str(PROOF_ROOT), '--device', 'cuda:0']
    if ncrna_adapter.requires_adapter(job, result):
        if _sha(NCRNA_ADAPTER) != NCRNA_ADAPTER_SHA256:
            raise RuntimeError('ncRNA proof adapter hash mismatch')
        return [PY, str(NCRNA_ADAPTER), '--production-evaluator', str(EVALUATOR)] + command
    return [PY, str(EVALUATOR)] + command

_launch_lock = threading.Lock()
_log_lock = threading.Lock()
_stats = {'accepted': 0, 'rejected': 0, 'done': 0}
_reserved_mb = [0]


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    with _log_lock:
        print(line, flush=True)
        with open(LOG, 'a') as f:
            f.write(line + '\n')


def gpu_free_mb():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().splitlines()[0]
    return int(out)


def atomic_json(path, doc):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(tmp, path)


def pending_rids():
    plan = json.loads((STATE / 'proof_plan.json').read_text())
    gate = {r['run_id']: r.get('gate_mb', 8000) for r in plan['rows']}
    cells = strict.load_cells(JOBS, LEDGER)
    cmap = {c['rid']: c for c in cells}
    accepted = set()
    pend = []
    for c in cells:
        if not strict.ready(c):
            continue
        ok, status, _ = strict.validate_proof(c, PROOF_ROOT)
        if ok:
            accepted.add(c['rid'])
        else:
            pend.append(c['rid'])
    return cmap, gate, pend, len(accepted)


def run_one(rid, cmap, gate):
    cell = cmap[rid]
    job = cell['job']
    proof_dir = PROOF_ROOT / rid
    proof_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(job)
    payload['_ledger_done'] = True
    job_path = proof_dir / 'job.json'
    if job_path.exists() and json.loads(job_path.read_text()) != payload:
        log(f"SKIP {rid}: existing job.json differs")
        return
    atomic_json(job_path, payload)
    g = int(gate.get(rid, 8000))
    while True:
        with _launch_lock:
            free = gpu_free_mb()
            if free - _reserved_mb[0] >= g + MARGIN_MB:
                _reserved_mb[0] += g
                break
        time.sleep(15)
    try:
        env = os.environ.copy()
        env.update({'PYTHONPATH': '/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval',
                    'HF_HOME': '/root/hf_home', 'HF_ENDPOINT': 'https://hf-mirror.com',
                    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
                    'RNAFT_ARTIFACT_ROOT': '/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts'})
        cmd = build_cmd(job, job_path)
        log_path = STATE / 'proof_worker' / 'cell_logs' / f'{rid}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, 'a') as lf:
            lf.write(f'=== PARALLEL START {time.strftime("%Y-%m-%dT%H:%M:%S")} RID={rid} ===\n')
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=BASE, env=env, stdin=subprocess.DEVNULL,
                                    stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            rc = proc.wait()
        ok, status, detail = strict.validate_proof(cell, PROOF_ROOT)
        with _launch_lock:
            _stats['done'] += 1
            if ok:
                _stats['accepted'] += 1
            else:
                _stats['rejected'] += 1
        log(f"{'ACCEPTED' if ok else 'REJECTED'} {rid} rc={rc} status={status} "
            f"progress={_stats['done']} acc={_stats['accepted']} rej={_stats['rejected']}")
    except Exception as e:
        with _launch_lock:
            _stats['done'] += 1
            _stats['rejected'] += 1
        log(f"ERROR {rid}: {e} progress={_stats['done']} rej={_stats['rejected']}")
    finally:
        with _launch_lock:
            _reserved_mb[0] -= g


def main():
    cmap, gate, pend, already = pending_rids()
    log(f"parallel proof start K={K} already_accepted={already} pending={len(pend)}")
    with ThreadPoolExecutor(max_workers=K) as ex:
        list(ex.map(lambda r: run_one(r, cmap, gate), pend))
    log(f"parallel proof complete done={_stats['done']} accepted={_stats['accepted']} rejected={_stats['rejected']}")


if __name__ == '__main__':
    main()