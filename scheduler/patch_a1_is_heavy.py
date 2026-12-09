#!/usr/bin/env python3
"""RRA scheduler amendment A1 (2026-12-09): gate-based heavy classification.

Root cause of low S0 throughput: is_heavy() treated EVERY full-strategy cell
as heavy (strictly serialized), even RNA-Sc-30M/100M full cells whose measured
peak_mem_mb is 650/1766 MiB (gate 4000). Heavy serialization is only needed
for large memory reservations (gate >= HEAVY_GATE_MB = 12000, e.g. RNA-Sc-300M
gate 20000). Small-gate full cells now join the pre-registered sum-of-gates
sharing rule, identical to LoRA cells. Memory safety is unchanged:
fail-closed nvidia-smi gate + 2048 MiB formal margin + 5 s double recheck
under the admission flock + per-RID flock.

This patch: backup -> exact replacements (assert each found once) ->
py_compile -> selftest. No queue, ledger, result or protocol change.
"""
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

SCHED = Path('/home/cunyuliu/rna-resource-adaptation/scheduler/rra_scheduler.py')
PY = '/home/cunyuliu/llr_env/bin/python'

src = SCHED.read_text()
backup = SCHED.with_name('rra_scheduler.py.bak_a1_20261209')
assert not backup.exists(), 'backup already exists; inspect before re-running'
shutil.copy2(SCHED, backup)

REPLACEMENTS = [
    # 1. is_heavy: gate-based only
    (
        "def is_heavy(job):\n"
        "    return job.get('strategy') != 'lora' or int(job.get('gate_mb', 0)) >= HEAVY_GATE_MB\n",
        "def is_heavy(job):\n"
        "    \"\"\"Heavy = large reservation (gate_mb >= HEAVY_GATE_MB), any strategy.\n"
        "    Small-gate full cells share the GPU under the sum-of-gates rule.\"\"\"\n"
        "    return int(job.get('gate_mb', 0)) >= HEAVY_GATE_MB\n",
    ),
    # 2. header docstring
    (
        "one heavy job at a time behind a fail-closed nvidia-smi free-memory gate",
        "one heavy job (gate_mb >= HEAVY_GATE_MB) at a time behind a fail-closed\n"
        "nvidia-smi free-memory gate",
    ),
    (
        "formal S0-S6 stages always keep at least 2048 MiB. Small jobs may share\n"
        "the GPU only when free memory covers the sum of active gates plus the\n"
        "candidate gate plus the margin.",
        "formal S0-S6 stages always keep at least 2048 MiB. Small jobs (any\n"
        "strategy whose gate is below HEAVY_GATE_MB) may share the GPU only when\n"
        "free memory covers the sum of active gates plus the candidate gate plus\n"
        "the margin.",
    ),
    # 3. selftest: heavy classification
    (
        "    assert is_heavy(full) and is_heavy(mk()) and not is_heavy(mk(gate_mb=8000))\n"
        "    checks.append('full_and_large_lora_are_heavy')\n",
        "    assert not is_heavy(full) and is_heavy(mk()) and not is_heavy(mk(gate_mb=8000))\n"
        "    assert is_heavy(mk(strategy='full', gate_mb=20000, rank=None, alpha=None))\n"
        "    checks.append('gate_based_heavy_classification')\n",
    ),
    # 4. selftest: small-gate full sharing (insert after small_sum_of_gates block)
    (
        "    checks += ['memory_gate_plus_2048', 'single_heavy_job', 'external_blocks_heavy_only',\n"
        "               'small_sum_of_gates', 'root_disk_100gb_guard', 'depends_on_gate',\n"
        "               'active_process_recheck']\n",
        "    checks += ['memory_gate_plus_2048', 'single_heavy_job', 'external_blocks_heavy_only',\n"
        "               'small_sum_of_gates', 'root_disk_100gb_guard', 'depends_on_gate',\n"
        "               'active_process_recheck']\n"
        "    small_full = mk(strategy='full', gate_mb=4000, rank=None, alpha=None,\n"
        "                    run_id='rra_small_full', job_id='rra_small_full')\n"
        "    assert validate_job(small_full) == [] and not is_heavy(small_full)\n"
        "    assert admission_reason(small_full, {}, 4000 + 4000 + MARGIN_MB - 1,\n"
        "                            {'rra_other': [{'pid': 5, 'gate_mb': 4000}]}, {}, 200) == 'insufficient_free_memory'\n"
        "    assert admission_reason(small_full, {}, 4000 + 4000 + MARGIN_MB,\n"
        "                            {'rra_other': [{'pid': 5, 'gate_mb': 4000}]}, {}, 200) == 'admit'\n"
        "    assert admission_reason(small_full, {}, 40000, {}, {99: {'argv': []}}, 200) == 'admit'\n"
        "    checks.append('small_gate_full_shares_sum_of_gates')\n",
    ),
    # 5. selftest: dry_heavy is now small; add a genuinely heavy dryrun for mutex coverage
    (
        "    assert validate_job(dry_heavy) == [] and is_heavy(dry_heavy)\n"
        "    assert admission_reason(dry_heavy, {}, 2500 + 256 - 1, {}, {}, 200) == 'insufficient_free_memory'\n"
        "    assert admission_reason(dry_heavy, {}, 2500 + 256, {}, {}, 200) == 'admit'\n"
        "    assert admission_reason(dry_heavy, {}, 40000, {}, {99: {'argv': []}}, 200) == 'heavy_slot_busy'\n",
        "    assert validate_job(dry_heavy) == [] and not is_heavy(dry_heavy)\n"
        "    assert admission_reason(dry_heavy, {}, 2500 + 256 - 1, {}, {}, 200) == 'insufficient_free_memory'\n"
        "    assert admission_reason(dry_heavy, {}, 2500 + 256, {}, {}, 200) == 'admit'\n"
        "    assert admission_reason(dry_heavy, {}, 40000, {}, {99: {'argv': []}}, 200) == 'admit'\n"
        "    dry_big = mkdry(rid='rra_dry_big', strategy='full', rank=None, alpha=None,\n"
        "                    gate_mb=13000, gate_margin_mb=256)\n"
        "    assert validate_job(dry_big) == [] and is_heavy(dry_big)\n"
        "    assert admission_reason(dry_big, {}, 13000 + 256 - 1, {}, {}, 200) == 'insufficient_free_memory'\n"
        "    assert admission_reason(dry_big, {}, 13000 + 256, {}, {}, 200) == 'admit'\n"
        "    assert admission_reason(dry_big, {}, 40000, {}, {99: {'argv': []}}, 200) == 'heavy_slot_busy'\n"
        "    assert admission_reason(dry_big, {}, 40000, {'rra_small': [{'pid': 1, 'gate_mb': 4000}]},\n"
        "                            {}, 200) == 'heavy_slot_busy'\n",
    ),
]

for old, new in REPLACEMENTS:
    n = src.count(old)
    assert n == 1, f'expected exactly 1 occurrence, found {n}: {old[:80]!r}'
    src = src.replace(old, new)

SCHED.write_text(src)
py_compile.compile(str(SCHED), doraise=True)
print('patch applied; backup at', backup)

r = subprocess.run([PY, str(SCHED), 'selftest'], capture_output=True, text=True, timeout=300)
print('selftest rc =', r.returncode)
print(r.stdout[-3000:])
if r.returncode != 0:
    print('SELFTEST FAILED — restoring backup')
    print(r.stderr[-3000:])
    shutil.copy2(backup, SCHED)
    sys.exit(1)
print('A1 PATCH OK')
