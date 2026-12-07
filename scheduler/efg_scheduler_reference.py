#!/usr/bin/env python3
"""EFG dynamic-manifest, memory-gated training scheduler (3 shard workers).

Adapted from the remote current E1 worker (e1_parallel.py, sha256 d7fb3649...).
Differences from E1: manifests are discovered dynamically each pass instead of a
frozen 426-job plan; RIDs are deduplicated globally across manifests; workers
pick the first admissible unlocked cell in (manifest priority, gate) order so
the shared GPU stays full; a global admission lock serializes the 5s double
recheck + launch window across workers and the proof worker.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import efg_common as c


class Worker:
    def __init__(self, worker_id, max_failures=3, poll_seconds=30, reset_failures=False):
        self.worker_id = worker_id
        self.max_failures = max_failures
        self.poll_seconds = poll_seconds
        self.dir = c.SCHED / f'worker_{worker_id}'
        self.logs = self.dir / 'cell_logs'
        self.logs.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.dir / 'progress.json'
        self.events_path = self.dir / 'events.jsonl'
        prior = {} if reset_failures else (
            json.loads(self.progress_path.read_text()) if self.progress_path.exists() else {})
        self.failures = int(prior.get('failures', 0))
        self.completed = int(prior.get('completed_this_worker', 0))
        self.skipped = int(prior.get('skipped_done', 0))
        self.resumed_from = prior
        self.last_discovery = None
        self.last_wait_log = 0.0
        self.last_cap_warn = 0.0
        self.skipped_logged = set()
        self.invalid_logged = set()
        self.drain_wait = {}

    def progress(self, state, rid=None, **extra):
        payload = {'worker_id': self.worker_id, 'pid': os.getpid(), 'state': state, 'rid': rid,
                   'updated_utc': c.utc(), 'failures': self.failures,
                   'completed_this_worker': self.completed, 'skipped_done': self.skipped, **extra}
        c.atomic_json(self.progress_path, payload)
        with self.events_path.open('a') as events:
            events.write(json.dumps(payload, sort_keys=True, allow_nan=False) + '\n')
            events.flush()
            os.fsync(events.fileno())

    def note_discovery(self, entries, errors, stats):
        signature = tuple((e['name'], e['sha256']) for e in entries)
        if signature != self.last_discovery:
            self.last_discovery = signature
            self.progress('manifests_discovered',
                          manifests=[{'name': e['name'], 'sha256': e['sha256'],
                                      'n_jobs': e['n_jobs'], 'priority': e['priority']}
                                     for e in entries],
                          errors=errors, dedup=stats)
            c.atomic_json(self.dir / 'discovery.json',
                          {'updated_utc': c.utc(), 'entries': [
                              {k: e[k] for k in ('name', 'path', 'sha256', 'priority', 'n_jobs')}
                              for e in entries], 'errors': errors, 'dedup': stats})

    def run_cell(self, job, env, admission):
        rid = job['rid']
        log_path = self.logs / f'{rid}.log'
        cmd = c.command_for(job)
        with log_path.open('a') as log:
            log.write(f'=== START {c.utc()} RID={rid} free={c.free_mb()} gate={job["gate_mb"]} ===\n')
            log.write('COMMAND ' + json.dumps(cmd) + '\n')
            log.flush()
            n_train = int(cmd[cmd.index('--n-train') + 1]) if '--n-train' in cmd else 0
            slow_ssp = n_train >= 8000 and any('finetune_ssp' in str(x) for x in cmd)
            cell_timeout = 86400 if slow_ssp else 21600
            proc = subprocess.Popen(['timeout', str(cell_timeout)] + cmd, cwd=c.BASE, env=env,
                                    stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            self.progress('running', rid, pid=proc.pid, log=str(log_path), command=cmd,
                          free_mb=c.free_mb(), gate_mb=job['gate_mb'], manifest=job['_manifest'])
            time.sleep(10)
            c.release_lock(admission)
            c.clear_drain(rid, 'training')
            wc = os.environ.get('EFG_WORK_CONSERVING') == '1'
            my_node = 'server2' if os.environ.get('EFG_ONLY_SERVER2') == '1' else 'primary'
            while True:
                try:
                    rc = proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    if wc:
                        try:
                            c.publish_running(my_node, self.worker_id, {rid: 'running'})
                        except (RuntimeError, OSError):
                            pass
            log.write(f'=== END {c.utc()} RID={rid} RC={rc} ===\n')
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and c.ledger_latest().get(rid, {}).get('status') != 'done':
            time.sleep(1)
        ok = rc == 0 and c.ledger_latest().get(rid, {}).get('status') == 'done' and c.result_done(job)
        if ok:
            self.completed += 1
            self.progress('done', rid, rc=rc, result_and_ledger_done=True, log=str(log_path))
        else:
            log_text = log_path.read_text(errors='replace')
            if rc != 0 and (c.is_oom(log_text) or rc in (75, 124)):
                cooldown = c.note_train_cooldown(rid)
                kind = ('oom_resource_cooldown' if c.is_oom(log_text) else
                        ('claim_blocked_cooldown' if rc == 75 else 'timeout_resource_cooldown'))
                self.progress(kind, rid, rc=rc, cooldown=cooldown,
                              log=str(log_path))
            else:
                self.failures += 1
                strikes = c.note_rid_failure(rid, f'rc={rc}_result_or_ledger_not_done')
                self.progress('failed', rid, rc=rc, result_and_ledger_done=False,
                              log=str(log_path), rid_failures=strikes)
        return ok

    def run(self):
        env = os.environ.copy()
        env.update(c.RUN_ENV)
        self.progress('worker_started', resumed=bool(self.resumed_from),
                      resume_prior_state=self.resumed_from.get('state'),
                      max_failures=self.max_failures)
        while True:
            if self.failures >= self.max_failures:
                self.progress('failure_cap_reached')
                return 2
            entries, errors = c.discover_manifests()
            jobs, stats = c.dedup_jobs(entries)
            self.note_discovery(entries, errors, stats)
            latest = c.ledger_latest()
            table = c.process_table()
            active = c.active_training(table, jobs)
            proof_active = c.proof_evaluator_active(table)
            free = c.free_mb()
            disk = c.teams_free_gb()
            demand = c.fresh_proof_demand(free)
            quarantined = c.quarantined_rids()
            train_cooldowns = c.load_train_cooldowns()
            s2_set = c.server2_rids()
            shared_done = c.shared_done_rids()
            exclude_s2 = os.environ.get('EFG_EXCLUDE_SERVER2') == '1'
            only_s2 = os.environ.get('EFG_ONLY_SERVER2') == '1'
            my_node = 'server2' if only_s2 else 'primary'
            other_node = 'primary' if only_s2 else 'server2'
            try:
                my_cap = c.publish_node_capacity(my_node, self.worker_id)
            except (RuntimeError, OSError):
                my_cap = c.achievable_max_free_mb()
                now = time.monotonic()
                if now - self.last_cap_warn >= 300:
                    self.last_cap_warn = now
                    self.progress('capacity_publish_deferred', free_mb=my_cap)
            other_cap = c.read_node_capacity(other_node)
            wc = os.environ.get('EFG_WORK_CONSERVING') == '1'
            registry_ok = True
            if wc:
                try:
                    c.publish_running(my_node, self.worker_id, {r: 'running' for r in active})
                except (RuntimeError, OSError):
                    registry_ok = False
                other_running = c.read_other_running(other_node)
            else:
                other_running = {}
            ran = False
            first_block = None
            n_pending = 0
            for job in jobs:
                rid = job['rid']
                if c.cell_globally_done(job, latest, shared_done):
                    if rid not in self.skipped_logged:
                        self.skipped_logged.add(rid)
                        self.skipped += 1
                        self.progress('skipped_done', rid)
                    continue
                if rid in quarantined:
                    continue
                if rid in train_cooldowns:
                    continue
                if not c.routing_allow(job, my_node, s2_set, my_cap, other_cap):
                    continue
                n_pending += 1
                if active.get(rid):
                    continue
                assigned = 'server2' if rid in s2_set else 'primary'
                if wc and not registry_ok and assigned != my_node:
                    first_block = first_block or {'reason': 'registry_publish_deferred', 'rid': rid}
                    continue
                if wc and rid in other_running:
                    # P20 registry guard, extended to high-gate cells (P23):
                    # a fresh running/intent entry on the other node blocks
                    # the cell even when its capacity read looks stale.
                    if assigned != my_node or int(job.get('gate_mb', 0)) >= c.HIGH_GATE_MB:
                        first_block = first_block or {'reason': 'cross_node_running', 'rid': rid}
                        continue
                if not all(job.get(k) is not None for k in ('module', 'epochs', 'gate_mb')):
                    if rid not in self.invalid_logged:
                        self.invalid_logged.add(rid)
                        self.progress('invalid_job_payload', rid, manifest=job['_manifest'])
                    continue
                gate = int(job['gate_mb'])
                if job['_priority'] == 0 and gate >= c.HIGH_GATE_MB and free < gate:
                    first = self.drain_wait.setdefault(rid, time.monotonic())
                    waited = time.monotonic() - first
                    if waited > c.DRAIN_WAIT_TRIGGER:
                        c.request_drain('training', gate, rid, 0, int(waited))
                else:
                    self.drain_wait.pop(rid, None)
                if c.drain_pause_training(rid):
                    first_block = first_block or {'reason': 'drain_mode', 'rid': rid}
                    continue
                lock = c.acquire_nb_lock(c.SCHED / 'locks' / f'{rid}.lock')
                if lock is None:
                    continue
                high = None
                admission = None
                claim = None
                try:
                    if int(job['gate_mb']) >= c.HIGH_GATE_MB:
                        high = c.acquire_nb_lock(c.SCHED / 'locks' / 'high_memory_train.lock')
                        if high is None:
                            first_block = first_block or {'reason': 'high_memory_lock_held', 'rid': rid}
                            continue
                        claim = c.claim_cell(rid, my_node)
                        if claim is None:
                            first_block = first_block or {'reason': 'cross_node_claim_held', 'rid': rid}
                            continue
                    reason = c.admission_reason(job, latest, free, active, proof_active, disk,
                                                proof_demand=demand)
                    if reason != 'admit':
                        first_block = first_block or {'reason': reason, 'rid': rid,
                                                      'free_mb': free, 'gate_mb': job['gate_mb']}
                        continue
                    admission = c.acquire_nb_lock(c.SCHED / 'locks' / 'admission.lock')
                    if admission is None:
                        first_block = first_block or {'reason': 'admission_lock_busy', 'rid': rid}
                        continue
                    time.sleep(5)
                    latest2 = c.ledger_latest()
                    table2 = c.process_table()
                    active2 = c.active_training(table2, jobs)
                    free2 = c.free_mb()
                    reason2 = c.admission_reason(job, latest2, free2, active2,
                                                 c.proof_evaluator_active(table2), c.teams_free_gb(),
                                                 proof_demand=c.fresh_proof_demand(free2))
                    if reason2 == 'done':
                        if c.result_done(job):
                            self.skipped += 1
                            self.progress('skipped_done', rid, post_wait_recheck=True)
                        else:
                            c.note_rid_failure(rid, 'ledger_done_without_valid_result')
                            self.progress('ledger_done_without_valid_result', rid)
                        continue
                    if reason2 != 'admit':
                        first_block = first_block or {'reason': 'post_wait_' + reason2, 'rid': rid}
                        continue
                    if wc:
                        gate_mb = int(job.get('gate_mb', 0))
                        if assigned != my_node or gate_mb >= c.HIGH_GATE_MB:
                            pub = {r: 'running' for r in active}
                            pub[rid] = 'intent'
                            try:
                                c.publish_running(my_node, self.worker_id, pub)
                            except (RuntimeError, OSError):
                                first_block = first_block or {'reason': 'intent_publish_deferred', 'rid': rid}
                                continue
                            time.sleep(3)
                            other2 = c.read_other_running(other_node)
                            if rid in other2 and my_node > other_node:
                                try:
                                    c.publish_running(my_node, self.worker_id,
                                                      {r: 'running' for r in active})
                                except (RuntimeError, OSError):
                                    pass
                                first_block = first_block or {'reason': 'cross_node_tiebreak_backoff', 'rid': rid}
                                continue
                    self.progress('admitted', rid, free_mb=c.free_mb(), gate_mb=job['gate_mb'],
                                  disk_free_gb=c.teams_free_gb(), post_wait_recheck=True,
                                  manifest=job['_manifest'])
                    self.run_cell(job, env, admission)
                    admission = None
                    ran = True
                finally:
                    c.release_lock(admission)
                    c.release_lock(high)
                    c.release_lock(claim)
                    c.release_lock(lock)
                if ran:
                    break
            if not ran:
                now = time.monotonic()
                if now - self.last_wait_log >= 300 or not self.last_wait_log:
                    self.progress('waiting', reason=(first_block or {}).get('reason', 'no_pending'),
                                  blocked_cell=first_block, free_mb=free, disk_free_gb=disk,
                                  pending=n_pending, unique_rids=len(jobs),
                                  proof_evaluator_active=proof_active)
                    self.last_wait_log = now
                time.sleep(self.poll_seconds)


def discover_action():
    entries, errors = c.discover_manifests()
    jobs, stats = c.dedup_jobs(entries)
    latest = c.ledger_latest()
    done = [j['rid'] for j in jobs if latest.get(j['rid'], {}).get('status') == 'done']
    print(json.dumps({'utc': c.utc(),
                      'manifests': [{k: e[k] for k in ('name', 'path', 'sha256', 'priority', 'n_jobs')}
                                    for e in entries],
                      'errors': errors, 'dedup': stats, 'ledger_done': len(done),
                      'remaining': len(jobs) - len(done),
                      'first_remaining': [j['rid'] for j in jobs
                                          if latest.get(j['rid'], {}).get('status') != 'done'][:10],
                      'teams_free_gb': c.teams_free_gb(), 'gpu_free_mb': c.free_mb()}, indent=2))
    return 0


def selftest():
    import fcntl
    checks = []
    assert c.MANIFEST_PRIORITY[0] == 'lr_grid'
    assert c.manifest_priority('lr_grid') < c.manifest_priority('g_expansion') < c.manifest_priority('g_mrl') < c.manifest_priority('e_f') < c.manifest_priority('e_f_mrl_family')
    checks.append('lr_grid_reprioritized_above_g_expansion')
    mk = lambda rid, gate, pri, name, **kw: dict(
        {'rid': rid, 'gate_mb': gate, '_priority': pri, '_manifest': name,
         'module': 'rnafteval.finetune_clf', 'epochs': 10, 'model': 'RiNALMo-mega',
         'task': 'crispr-off-target', 'strategy': 'lora', 'seed': 17, 'split': 'random',
         'args': ['--converge', '--convergence-mode', 'bestval', '--n-train', '1000',
                  '--lr', '3e-4', '--rank', '8', '--batch-size', '8']}, **kw)
    e_hi = {'name': 'e_f', 'priority': 3, 'jobs': [mk('shared_rid', 4000, 3, 'e_f'),
                                                   mk('ef_only', 4000, 3, 'e_f')]}
    e_lo = {'name': 'g_expansion', 'priority': 0, 'jobs': [mk('shared_rid', 4000, 0, 'g_expansion'),
                                                          mk('g_only', 9500, 0, 'g_expansion')]}
    jobs, stats = c.dedup_jobs([e_hi, e_lo])
    assert [j['rid'] for j in jobs] == ['shared_rid', 'g_only', 'ef_only']
    assert jobs[0]['_manifest'] == 'g_expansion'
    assert stats['merged_duplicates'] == 1 and stats['conflicts'] == []
    checks += ['global_rid_dedup_priority_order', 'gate_ascending_within_priority']
    conflict = {'name': 'lr_grid', 'priority': 1,
                'jobs': [mk('shared_rid', 4000, 1, 'lr_grid', args=['--lr', '1e-5'])]}
    jobs2, stats2 = c.dedup_jobs([e_lo, conflict])
    assert len(jobs2) == 2 and stats2['conflicts'] and stats2['conflicts'][0]['kept_manifest'] == 'g_expansion'
    checks.append('conflicting_duplicate_reported_first_kept')
    job = mk('ft_x', 4000, 0, 'g_expansion')
    assert c.admission_reason(job, {}, 3999, {}) == 'insufficient_free_memory'
    assert c.admission_reason(job, {}, 4000, {'ft_x': [{'pid': 1}]}) == 'active_process'
    assert c.admission_reason(job, {'ft_x': {'status': 'done'}}, 4000, {}) == 'done'
    assert c.admission_reason(job, {}, 4000, {}) == 'admit'
    assert c.admission_reason(job, {}, 4000, {}, proof_active=True) == 'active_proof_evaluator'
    assert c.admission_reason(job, {}, 4000, {}, disk_free_gb=11) == 'insufficient_disk'
    assert c.admission_reason(job, {}, 4000, {}, disk_free_gb=12) == 'admit'
    assert c.admission_reason(job, {}, 7085, {}, proof_demand={'gate_mb': 6024}) == 'yield_to_proof_window'
    assert c.admission_reason(job, {}, 7085, {}) == 'admit'
    assert c.admission_reason(job, {}, 4000, {}, proof_demand={'gate_mb': 6024}) == 'yield_to_proof_window'
    assert c.admission_reason(job, {}, 3999, {}, proof_demand={'gate_mb': 6024}) == 'insufficient_free_memory'
    checks += ['memory_gate', 'active_process_recheck', 'proof_evaluator_start_race_block',
               'disk_guard_12gb', 'yield_to_proof_window', 'unreachable_demand_does_not_block']
    with tempfile.TemporaryDirectory() as td:
        from datetime import datetime, timezone, timedelta
        saved_demand = c.PROOF_DEMAND_PATH
        try:
            c.PROOF_DEMAND_PATH = Path(td) / 'demand.json'
            c.publish_proof_demand(7896, 'proof_rid', yield_gate_mb=6024)
            assert c.fresh_proof_demand(7271)['rid'] == 'proof_rid'
            assert c.fresh_proof_demand(7896)['rid'] == 'proof_rid'
            assert c.fresh_proof_demand(3425) is None
            c.publish_proof_demand(20000, 'far_rid', yield_gate_mb=6024)
            assert c.fresh_proof_demand(7271) is None
            c.publish_proof_demand(4833, 'no_reserve_rid', yield_gate_mb=0)
            assert c.fresh_proof_demand(14983) is None
            checks.append('proof_demand_zero_reserve_does_not_monopolize')
            c.publish_proof_demand(7896, 'proof_rid', yield_gate_mb=6024)
            row = json.loads(c.PROOF_DEMAND_PATH.read_text())
            row['updated_utc'] = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
            c.PROOF_DEMAND_PATH.write_text(json.dumps(row))
            assert c.fresh_proof_demand(7896) is None
            c.clear_proof_demand()
            assert c.fresh_proof_demand(7896) is None
            checks.append('proof_demand_ttl_and_clear')
            checks.append('proof_demand_yield_gate_buildup_and_reachability')
        finally:
            c.PROOF_DEMAND_PATH = saved_demand
    fake_eval = {11: {'argv': [c.PYTHON, str(c.EVALUATOR)]},
                 12: {'argv': [c.PYTHON, str(c.NCRNA_ADAPTER), '--production-evaluator', str(c.EVALUATOR)]}}
    assert c.proof_evaluator_active(fake_eval) and len(c.evaluator_processes(fake_eval)) == 2
    assert not c.proof_evaluator_active({13: {'argv': [c.PYTHON, '-m', 'rnafteval.finetune_clf']}})
    checks.append('adapter_evaluator_also_blocks_training')
    real = json.loads((c.EFG_ROOT / 'g_pilot' / 'jobs.json').read_text())[0]
    cmd = c.command_for(real)
    sig_proc = {9: {'cmd': ' '.join(cmd), 'argv': cmd, 'ppid': 1, 'start': '1'}}
    assert list(c.active_training(sig_proc, [real])) == [real['rid']]
    reordered = cmd[:2] + [cmd[2], '--lr', '3e-4'] + [x for x in cmd[3:] if x not in ('--lr', '3e-4')]
    re_proc = {10: {'cmd': ' '.join(reordered), 'argv': reordered, 'ppid': 1, 'start': '1'}}
    assert list(c.active_training(re_proc, [real])) == [real['rid']]
    assert cmd[:2] == [c.PYTHON, '-m'] and '--converge' in cmd and '--n-train' in cmd
    assert not any(x in cmd for x in ('--select-test', '--test-selection'))
    checks += ['production_command_shape', 'training_parameter_signature_match',
               'argument_order_invariance']
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / 'atomic.json'
        c.atomic_json(path, {'ok': True})
        assert json.loads(path.read_text()) == {'ok': True}
        lock = Path(td) / 'rid.lock'
        a = c.acquire_nb_lock(lock)
        assert a is not None and c.acquire_nb_lock(lock) is None
        c.release_lock(a)
        assert c.acquire_nb_lock(lock) is not None
        high_path = Path(td) / 'high_memory_train.lock'
        high = c.acquire_nb_lock(high_path)
        assert high is not None and c.acquire_nb_lock(high_path) is None
        c.release_lock(high)
        checks += ['atomic_readback', 'rid_lock_contention', 'high_memory_global_serialization']
        saved = (c.RID_FAILURES_PATH, c.RID_FAILURES_LOCK)
        try:
            c.RID_FAILURES_PATH = Path(td) / 'rid_failures.json'
            c.RID_FAILURES_LOCK = Path(td) / 'locks' / 'rid_failures.lock'
            assert c.quarantined_rids() == set()
            for _ in range(3):
                c.note_rid_failure('bad_rid', 'test')
            assert c.quarantined_rids() == {'bad_rid'}
            c.note_rid_failure('ok_rid', 'test')
            assert 'ok_rid' not in c.quarantined_rids()
            checks.append('rid_three_strike_quarantine')
        finally:
            c.RID_FAILURES_PATH, c.RID_FAILURES_LOCK = saved
    saved_co = c.subprocess.check_output
    try:
        def _timeout(*a, **k):
            raise subprocess.TimeoutExpired('nvidia-smi', 10)
        c.subprocess.check_output = _timeout
        assert c.free_mb() == 0
        checks.append('free_mb_timeout_fail_closed')
    finally:
        c.subprocess.check_output = saved_co
    saved_du, saved_last = c.shutil.disk_usage, c._LAST_TEAMS_GB
    try:
        c._LAST_TEAMS_GB = 99
        def _oserror(*a, **k):
            raise OSError('stall')
        c.shutil.disk_usage = _oserror
        assert c.teams_free_gb() == 99
        checks.append('teams_free_gb_stall_fallback')
    finally:
        c.shutil.disk_usage, c._LAST_TEAMS_GB = saved_du, saved_last
    saved_drain, saved_sched, saved_ach = c.DRAIN_PATH, c.SCHED, c.achievable_max_free_mb
    try:
        c.achievable_max_free_mb = lambda: 25000
        with tempfile.TemporaryDirectory() as td:
            c.DRAIN_PATH = Path(td) / 'drain.json'
            c.SCHED = Path(td)
            (Path(td) / 'locks').mkdir()
            assert c.read_drain() is None and c.drain_pause_training('small') is False
            lr = {'rid': 'lr13000', 'gate_mb': 13000, '_priority': 0}
            c.request_drain('training', 13000, 'lr13000', 0, 200)
            d = c.read_drain()
            assert d and d['kind'] == 'training' and d['rid'] == 'lr13000'
            assert c.drain_pause_training('small_cell') is True
            assert c.drain_pause_training('lr13000') is False
            c.request_drain('proof', 9896, 'proof_rid', 1, 200)
            assert c.read_drain()['rid'] == 'lr13000'
            assert c.admission_reason(lr, {}, 3000, {}) == 'insufficient_free_memory'
            assert c.admission_reason(lr, {}, 13000, {}) == 'admit'
            c.clear_drain('lr13000', 'training')
            assert c.read_drain() is None and c.drain_pause_training('small_cell') is False
            c.request_drain('proof', 9896, 'proof_rid', 1, 200)
            assert c.drain_pause_training('any_training') is True
            c.clear_drain(kind='proof')
            assert c.read_drain() is None
            c.request_drain('training', 13000, 'lr13000', 0, 200)
            doc = c._read_drain_raw(); doc['deadline_ts'] = time.time() - 1
            c.DRAIN_PATH.write_text(json.dumps(doc))
            assert c.read_drain() is None and c.drain_pause_training('small') is False
            checks += ['drain_pauses_refill_except_beneficiary', 'drain_lr_priority_over_proof',
                       'drain_window_admitted_then_refill_resumes', 'drain_proof_pauses_training',
                       'drain_deadline_self_clean']
    finally:
        c.DRAIN_PATH, c.SCHED, c.achievable_max_free_mb = saved_drain, saved_sched, saved_ach
    saved_sched, saved_drain, saved_ach2 = c.SCHED, c.DRAIN_PATH, c.achievable_max_free_mb
    try:
        c.achievable_max_free_mb = lambda: 25000
        with tempfile.TemporaryDirectory() as td:
            c.SCHED = Path(td)
            c.DRAIN_PATH = Path(td) / 'drain.json'
            (Path(td) / 'locks').mkdir()
            lock_path = Path(td) / 'locks' / 'high_memory_train.lock'
            c.request_drain('training', 13000, 'B_high', 0, 200)
            holder = lock_path.open('w')
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert c.high_memory_train_lock_held() is True
            assert c.drain_pause_training('small_cell') is False
            assert c.drain_pause_training('B_high') is False
            small = {'rid': 'small_cell', 'gate_mb': 5000}
            assert c.admission_reason(small, {}, 6000, {}) == 'admit'
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
            holder.close()
            assert c.high_memory_train_lock_held() is False
            assert c.drain_pause_training('small_cell') is True
            assert c.drain_pause_training('B_high') is False
            assert c.admission_reason({'rid': 'B_high', 'gate_mb': 13000}, {}, 13000, {}) == 'admit'
            c.clear_drain('B_high', 'training')
            assert c.drain_pause_training('small_cell') is False
            c.request_drain('training', 7000, 'C_low', 0, 200)
            holder2 = lock_path.open('w')
            fcntl.flock(holder2.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert c.drain_pause_training('small_cell') is True
            fcntl.flock(holder2.fileno(), fcntl.LOCK_UN)
            holder2.close()
            checks += ['drain_high_gate_lock_blocked_no_idle', 'drain_high_gate_lock_free_then_build',
                       'drain_low_gate_still_pauses']
    finally:
        c.SCHED, c.DRAIN_PATH, c.achievable_max_free_mb = saved_sched, saved_drain, saved_ach2
    entries, errors = c.discover_manifests()
    assert all(e['name'] != 'g_pilot' for e in entries) and not errors
    assert len(c.g_pilot_rids()) == 18
    checks += ['dynamic_discovery_excludes_g_pilot', 'g_pilot_rid_exclusion_set']
    assert c.teams_free_gb() >= 0
    with tempfile.TemporaryDirectory() as td:
        rj = Path(td) / 'result.json'
        rj.write_text(json.dumps({'run_id': 'ft_x', 'status': 'CONVERGED'}))
        assert c.result_done({'rid': 'ft_x', 'result_path': str(rj)})
        rj.write_text(json.dumps({'run_id': 'ft_x', 'status': 'RUNNING'}))
        assert not c.result_done({'rid': 'ft_x', 'result_path': str(rj)})
        rj.write_text(json.dumps({'run_id': 'other', 'status': 'CONVERGED'}))
        assert not c.result_done({'rid': 'ft_x', 'result_path': str(rj)})
    checks.append('result_converged_rid_binding')
    src = Path(__file__).read_text()
    run_cell_src = src.split('def run_cell')[1].split('\n    def run')[0]
    assert run_cell_src.index('c.release_lock(admission)') < run_cell_src.index('rc = proc.wait(timeout=30)')
    checks.append('admission_lock_released_before_cell_wait')
    assert 'EFG_EXCLUDE_SERVER2' in src and 'EFG_ONLY_SERVER2' in src
    rids = [f'ft_rinalmo650m_mrl_full_s{s}_random_bestval_v1' for s in (17, 29, 43, 101)]
    s2 = {r for r in rids if c.rid_is_server2(r)}
    assert s2 & (set(rids) - s2) == set()
    checks += ['server2_partition_exclusion_wired', 'server2_rid_assignment_disjoint']
    saved_teams = c.TEAMS_ROOT
    try:
        with tempfile.TemporaryDirectory() as td:
            c.TEAMS_ROOT = Path(td)
            (Path(td) / 'ft_reuse').mkdir()
            (Path(td) / 'ft_reuse' / 'result.json').write_text(
                json.dumps({'run_id': 'ft_reuse', 'status': 'CONVERGED', 'value': 0.7}))
            stale_job = {'rid': 'ft_reuse', 'result_dir': '/dev/shm/e1_rolling_archive/ft_reuse'}
            assert c.resolve_result_path(stale_job) == Path(td) / 'ft_reuse' / 'result.json'
            assert c.result_done(stale_job) is True
            assert c.result_done({'rid': 'ft_absent', 'result_dir': '/dev/shm/x/ft_absent'}) is False
            checks += ['result_fallback_stale_shm_to_artifacts', 'result_fallback_missing_returns_false']
    finally:
        c.TEAMS_ROOT = saved_teams
    assert 'time.monotonic() + 30' in src
    checks.append('post_rc_ledger_flush_wait_30s')
    assert "self.failures += 1\n                        strikes = c.note_rid_failure(rid, 'ledger_done_without_valid_result')" not in src
    checks.append('reuse_invalid_result_no_worker_failure')
    assert 'c.cell_globally_done(job, latest, shared_done)' in src
    assert 'c.shared_done_rids()' in src
    shared = {'ft_shared_done'}
    latest_d = {'ft_local_done': {'status': 'done'}}
    assert c.cell_globally_done({'rid': 'ft_local_done'}, latest_d, shared) is True
    assert c.cell_globally_done({'rid': 'ft_shared_done'}, latest_d, shared) is True
    assert c.cell_globally_done({'rid': 'ft_new'}, latest_d, shared) is False
    checks += ['cross_node_done_check_wired', 'cross_node_shared_done_check']
    saved_snap, saved_table, saved_cache = c.gpu_memory_snapshot, c.process_table, c._ACHIEVABLE_CACHE
    saved_drain_path = c.DRAIN_PATH
    try:
        with tempfile.TemporaryDirectory() as td:
            c.DRAIN_PATH = Path(td) / 'drain.json'
            c.gpu_memory_snapshot = lambda: (32607, 1706, {999: 9424, 111: 13406})
            c.process_table = lambda: {999: {'argv': ['python', 'rareseq_train']},
                                       111: {'argv': ['python', '-m', 'rnafteval.finetune_ssp']}}
            c._ACHIEVABLE_CACHE = (0.0, None)
            assert c.achievable_max_free_mb() == 1706 + 13406
            assert c.request_drain('training', 23000, 'ncRNA', 0, 200) is None
            assert c.read_drain() is None
            doc = c.request_drain('proof', 9896, 'proof_rid', 1, 200)
            assert doc is not None and c.read_drain() is not None
            assert c.drain_pause_training('small_cell') is True
            c._ACHIEVABLE_CACHE = (0.0, None)
            c.gpu_memory_snapshot = lambda: (32607, 1706, {999: 20000, 111: 1000})
            assert c.achievable_max_free_mb() == 1706 + 1000
            assert c.drain_pause_training('small_cell') is False
            assert c.read_drain() is None
            checks += ['drain_reachability_bound_rejects_unreachable',
                       'drain_reachability_allows_reachable_proof',
                       'drain_self_cleans_when_gate_becomes_unreachable']
    finally:
        c.gpu_memory_snapshot, c.process_table, c._ACHIEVABLE_CACHE = saved_snap, saved_table, saved_cache
        c.DRAIN_PATH = saved_drain_path
    s2r = {'nc_s2'}
    job_low_p = {'rid': 'low_p', 'gate_mb': 5000}
    assert c.routing_allow(job_low_p, 'primary', s2r, 16000, 12000) is True
    assert c.routing_allow(job_low_p, 'server2', s2r, 12000, 16000) is False
    job_nc_p = {'rid': 'nc_p', 'gate_mb': 23000}
    assert c.routing_allow(job_nc_p, 'primary', s2r, 16000, 24000) is False
    assert c.routing_allow(job_nc_p, 'server2', s2r, 24000, 16000) is True
    assert c.routing_allow(job_nc_p, 'primary', s2r, 25000, 24000) is True
    assert c.routing_allow(job_nc_p, 'server2', s2r, 24000, 25000) is False
    job_nc_s2 = {'rid': 'nc_s2', 'gate_mb': 23000}
    assert c.routing_allow(job_nc_s2, 'server2', s2r, 12000, 25000) is False
    assert c.routing_allow(job_nc_s2, 'primary', s2r, 25000, 12000) is True
    checks += ['routing_reachable_stays_static', 'routing_unreachable_primary_stolen_by_server2',
               'routing_unreachable_server2_stolen_by_primary', 'routing_no_steal_when_reachable']
    saved_claims = c.CLAIMS_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            c.CLAIMS_DIR = Path(td)
            h1 = c.claim_cell('r1', 'primary')
            assert h1 is not None
            assert c.claim_cell('r1', 'server2') is None
            c.release_lock(h1)
            h2 = c.claim_cell('r1', 'server2')
            assert h2 is not None
            c.release_lock(h2)
            checks.append('cross_node_claim_prevents_double_run')
    finally:
        c.CLAIMS_DIR = saved_claims
    saved_coord = c.COORD
    try:
        with tempfile.TemporaryDirectory() as td:
            c.COORD = Path(td)
            c.publish_running('primary', 0, {'rA': 'running'})
            c.publish_running('server2', 0, {'rB': 'intent'})
            other = c.read_other_running('server2')
            assert other.get('rB') == 'intent' and 'rA' not in other
            both = c.read_other_running('primary')
            assert both.get('rA') == 'running'
            # tie-break: primary < server2, so server2 backs off on conflict
            assert ('server2' > 'primary') is True
            assert ('primary' > 'server2') is False
            # stale registry ignored
            import time as _t
            p = c.running_registry_path('server2', 0)
            doc = json.loads(p.read_text()); doc['ts'] = _t.time() - 9999
            p.write_text(json.dumps(doc))
            assert 'rB' not in c.read_other_running('server2')
            checks += ['running_registry_cross_node_read', 'running_registry_stale_ignored',
                       'work_conserving_tiebreak_order']
    finally:
        c.COORD = saved_coord
    saved_coord2, saved_cap_path = c.COORD, c.NODE_CAPACITY_PATH
    saved_snap3, saved_table3, saved_cache3 = c.gpu_memory_snapshot, c.process_table, c._ACHIEVABLE_CACHE
    try:
        with tempfile.TemporaryDirectory() as td:
            c.COORD = Path(td)
            c.NODE_CAPACITY_PATH = Path(td) / 'node_capacity.json'
            c.gpu_memory_snapshot = lambda: (32607, 20000, {})
            c.process_table = lambda: {}
            c._ACHIEVABLE_CACHE = (0.0, None)
            assert c.publish_node_capacity('server2', 0) == 20000
            assert c.read_node_capacity('server2') == 20000
            assert not c.NODE_CAPACITY_PATH.exists()
            c.gpu_memory_snapshot = lambda: (32607, 24000, {})
            c._ACHIEVABLE_CACHE = (0.0, None)
            c.publish_node_capacity('server2', 1)
            assert c.read_node_capacity('server2') == 24000
            p = c.node_capacity_registry_path('server2', 1)
            doc = json.loads(p.read_text()); doc['ts'] = time.time() - 9999
            p.write_text(json.dumps(doc))
            assert c.read_node_capacity('server2') == 20000
            p0 = c.node_capacity_registry_path('server2', 0)
            doc = json.loads(p0.read_text()); doc['ts'] = time.time() - 9999
            p0.write_text(json.dumps(doc))
            c.NODE_CAPACITY_PATH.write_text(json.dumps(
                {'server2': {'achievable_max_free_mb': 15000, 'ts': time.time()}}))
            assert c.read_node_capacity('server2') == 15000
            c.NODE_CAPACITY_PATH.write_text(json.dumps(
                {'server2': {'achievable_max_free_mb': 15000, 'ts': time.time() - 9999}}))
            assert c.read_node_capacity('server2') == 0
            checks += ['capacity_per_worker_single_writer', 'capacity_max_of_fresh_workers',
                       'capacity_stale_ignored', 'capacity_legacy_fallback',
                       'capacity_missing_returns_zero']
    finally:
        c.COORD, c.NODE_CAPACITY_PATH = saved_coord2, saved_cap_path
        c.gpu_memory_snapshot, c.process_table, c._ACHIEVABLE_CACHE = saved_snap3, saved_table3, saved_cache3
    assert 'node_capacity.lock' not in Path(c.__file__).read_text()
    checks.append('capacity_shared_rmw_removed')
    assert 'if wc and rid in other_running:' in src
    assert 'assigned != my_node or gate_mb >= c.HIGH_GATE_MB' in src
    checks += ['high_gate_registry_precheck_wired', 'high_gate_intent_tiebreak_wired']
    saved_drain2, saved_snap2, saved_cache2 = c.DRAIN_PATH, c.gpu_memory_snapshot, c._ACHIEVABLE_CACHE
    try:
        with tempfile.TemporaryDirectory() as td:
            c.DRAIN_PATH = Path(td) / 'drain.json'
            c.gpu_memory_snapshot = lambda: (32607, 20000, {})
            c._ACHIEVABLE_CACHE = (0.0, None)
            assert c.request_drain('proof', 40000, 'big', 1, 200) is None
            d = c.request_drain('proof', 5000, 'p', 1, 200)
            assert d is not None and d['deadline_ts'] - d['started_ts'] == c.PROOF_DRAIN_MAX_SECONDS == 300
            raw = c._read_drain_raw(); raw['deadline_ts'] = time.time() - 10
            c.DRAIN_PATH.write_text(json.dumps(raw))
            assert c.read_drain() is None
            assert c.request_drain('proof', 5000, 'p', 1, 200) is None
            raw['deadline_ts'] = time.time() - (c.PROOF_DRAIN_COOLDOWN + 10)
            c.DRAIN_PATH.write_text(json.dumps(raw))
            assert c.request_drain('proof', 5000, 'p', 1, 200) is not None
            c.DRAIN_PATH.write_text(json.dumps({'active': False}))
            dt = c.request_drain('training', 5000, 't', 0, 200)
            assert dt['deadline_ts'] - dt['started_ts'] == c.DRAIN_MAX_SECONDS == 3600
            checks += ['expired_drain_auto_clears', 'proof_drain_caps_300s',
                       'proof_drain_cooldown_blocks_perpetual_renewal', 'unreachable_proof_gate_never_drains']
    finally:
        c.DRAIN_PATH, c.gpu_memory_snapshot, c._ACHIEVABLE_CACHE = saved_drain2, saved_snap2, saved_cache2
    assert c.is_oom('torch.OutOfMemoryError: CUDA out of memory')
    assert not c.is_oom('FloatingPointError: non-finite primary metric')
    saved_tc = c.TRAIN_COOLDOWN_PATH
    try:
        with tempfile.TemporaryDirectory() as td:
            c.TRAIN_COOLDOWN_PATH = Path(td) / 'tc.json'
            r1 = c.note_train_cooldown('oom_rid')
            r2 = c.note_train_cooldown('oom_rid')
            assert r1['seconds'] == 300 and r2['seconds'] == 600
            assert 'oom_rid' in c.load_train_cooldowns()
            doc = json.loads(c.TRAIN_COOLDOWN_PATH.read_text())
            doc['oom_rid']['until'] = time.time() - 1
            c.TRAIN_COOLDOWN_PATH.write_text(json.dumps(doc))
            assert 'oom_rid' not in c.load_train_cooldowns()
            checks += ['oom_is_resource_not_scientific', 'train_cooldown_backoff_and_expiry']
    finally:
        c.TRAIN_COOLDOWN_PATH = saved_tc
    hg = {'rid': 'hg', 'gate_mb': 14000}
    assert c.admission_reason(hg, {}, 14000, {}) == 'admit'
    assert c.admission_reason(hg, {}, 14000, {'other': [{}]}) == 'insufficient_free_memory'
    assert c.admission_reason(hg, {}, 17000, {'other': [{}]}) == 'admit'
    checks.append('high_gate_concurrency_margin')
    rc_src = src.split('def run_cell')[1].split('\n    def run')[0]
    assert 'c.is_oom(log_text)' in rc_src and 'note_train_cooldown' in rc_src
    oom_branch = rc_src.split('c.is_oom(log_text)')[1].split('else:')[0]
    assert 'self.failures += 1' not in oom_branch
    checks.append('oom_no_failure_cap_increment')
    print(json.dumps({'selftest': 'pass', 'checks': checks}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    w = sub.add_parser('worker')
    w.add_argument('--worker-id', type=int, required=True)
    w.add_argument('--max-failures', type=int, default=3)
    w.add_argument('--poll-seconds', type=int, default=30)
    w.add_argument('--reset-failures', action='store_true')
    sub.add_parser('discover')
    sub.add_parser('selftest')
    args = parser.parse_args()
    if args.action == 'selftest':
        return selftest()
    if args.action == 'discover':
        return discover_action()
    return Worker(args.worker_id, args.max_failures, args.poll_seconds,
                  args.reset_failures).run()


if __name__ == '__main__':
    raise SystemExit(main())