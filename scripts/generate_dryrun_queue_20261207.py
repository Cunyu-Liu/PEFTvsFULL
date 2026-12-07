#!/usr/bin/env python3
"""Generate the 2-job dryrun queue for RNA-LM resource-aware substitution.

Cells (S0 model/lr, mechanism tasks, random split):
  RNA-Sc-30M Full modification/random        lr=1e-5
  RNA-Sc-30M Full secondary-structure/random lr=1e-5

Dryrun contract (why the previous --smoke queue was wrong):
  * finetune_base has no --n-test flag; passing it aborts argparse. Only
    finetune_ssp accepts --n-test (here 32, tagged _nt32 in its run_id).
  * --smoke sets acceptance_eligible=False and proof/rra_proof.py rejects
    smoke results outright; smoke also skips the converge tracker, so no
    CONVERGED status / best.ckpt is produced. The dryrun must therefore run
    the real bestval protocol: --converge --convergence-mode bestval
    --patience 1 --min-delta 0.02 (patience 1 keeps the cell short; with
    --converge the runner uses an unbounded epoch stream, so epochs=1 is a
    declarative schema field, not a training cap).
  * stage=dryrun is exempt from the scheduler's formal-protocol injection,
    so the protocol flags live in args; --device 0 duplicates the canonical
    value identically (argparse-safe dedup in scheduler.command_for).

run_id is recomputed with the REAL runner code, not a replica: the runner's
argparse parser and _run_extra are extracted from runner/rnafteval source via
ast (no torch CUDA / model / data access), fed the exact argv that
scheduler.command_for builds, and combined with rnafteval.ledger.run_id.
The written queue is then re-loaded through scheduler.load_queue and a
subprocess `rra_scheduler.py discover` (env-overridden to local paths, no
GPU / no SSH) must report n_jobs=2 / n_invalid=0.

With --micro, a second 2-job profile is generated instead for the ~3 GB
shared-GPU D0 micro dry-run: n_train=8, batch_size=1, gate_mb=1800,
gate_margin_mb=512 (declarative job field; the scheduler's own MARGIN_MB
constant is untouched), SSP --n-test 8, distinct _ra_dryrun_micro_* suffixes
and job_ids so the micro run_ids never collide with the standard dry-run.
Model/strategy/split/seed/lr and the bestval patience-1 protocol are identical.

Output:
  queue/dryrun_jobs_20261207.json        JSON array of 2 job objects (default)
  queue/dryrun_micro_jobs_20261207.json  JSON array of 2 job objects (--micro)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = PROJECT_ROOT / "runner"
SCHEDULER_PATH = PROJECT_ROOT / "scheduler" / "rra_scheduler.py"

JOB_SCHEMA_FIELDS = [
    "job_id", "stage", "priority", "model", "strategy", "task", "split",
    "seed", "n_train", "requested_n", "lr", "rank", "alpha", "batch_size",
    "epochs", "gate_mb", "module", "args", "out_root", "out_suffix",
    "run_id", "depends_on", "overlap_of",
]
MODEL = "RNA-Sc-30M"
STRATEGY = "full"
SPLIT = "random"
SEED = 17
N_TRAIN = 32
LR = 1e-5
BATCH_SIZE = 4
EPOCHS = 1
GATE_MB = 8000
PATIENCE = "1"
MIN_DELTA = "0.02"
SSP_N_TEST = 32
OUT_ROOT = "/root/rna_resource_adaptation/dryrun"
TASK_MODULE = {
    "modification": "rnafteval.finetune_base",
    "secondary-structure": "rnafteval.finetune_ssp",
}
DRYRUN_PROTOCOL_ARGS = ["--converge", "--convergence-mode", "bestval",
                        "--patience", PATIENCE, "--min-delta", MIN_DELTA,
                        "--device", "0"]
CELLS = [
    {"job_id": "DRYRUN-modification", "task": "modification",
     "out_suffix": "_ra_dryrun_mod"},
    {"job_id": "DRYRUN-secondary-structure", "task": "secondary-structure",
     "out_suffix": "_ra_dryrun_ssp"},
]
MICRO_N_TRAIN = 8
MICRO_BATCH_SIZE = 1
MICRO_GATE_MB = 1800
MICRO_GATE_MARGIN_MB = 512
MICRO_SSP_N_TEST = 8
MICRO_CELLS = [
    {"job_id": "DRYRUN-MICRO-modification", "task": "modification",
     "out_suffix": "_ra_dryrun_micro_mod"},
    {"job_id": "DRYRUN-MICRO-secondary-structure", "task": "secondary-structure",
     "out_suffix": "_ra_dryrun_micro_ssp"},
]
MICRO_JOB_SCHEMA_FIELDS = (
    JOB_SCHEMA_FIELDS[:JOB_SCHEMA_FIELDS.index("gate_mb") + 1]
    + ["gate_margin_mb"]
    + JOB_SCHEMA_FIELDS[JOB_SCHEMA_FIELDS.index("gate_mb") + 1:])
DRYRUN_PROFILE = {
    "queue_name": "dryrun_jobs_20261207.json",
    "cells": CELLS,
    "schema_fields": JOB_SCHEMA_FIELDS,
    "n_train": N_TRAIN,
    "batch_size": BATCH_SIZE,
    "gate_mb": GATE_MB,
    "gate_margin_mb": None,
    "ssp_n_test": SSP_N_TEST,
}
MICRO_PROFILE = {
    "queue_name": "dryrun_micro_jobs_20261207.json",
    "cells": MICRO_CELLS,
    "schema_fields": MICRO_JOB_SCHEMA_FIELDS,
    "n_train": MICRO_N_TRAIN,
    "batch_size": MICRO_BATCH_SIZE,
    "gate_mb": MICRO_GATE_MB,
    "gate_margin_mb": MICRO_GATE_MARGIN_MB,
    "ssp_n_test": MICRO_SSP_N_TEST,
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runner_symbols():
    sys.path.insert(0, str(RUNNER_DIR))
    from rnafteval import ledger, valplateau as vp
    return ledger, vp


def runner_source(task: str) -> Path:
    return RUNNER_DIR / "rnafteval" / (TASK_MODULE[task].split(".")[1] + ".py")


def real_parser_and_run_extra(task: str, vp):
    """Extract the runner's own argparse construction and _run_extra via ast.

    Executing only these statements needs argparse + valplateau; no CUDA,
    model weights, datasets or training code paths are touched.
    """
    tree = ast.parse(runner_source(task).read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "_run_extra" in functions and "main" in functions, task

    parser_stmts = []
    for stmt in functions["main"].body:
        if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "args" for t in stmt.targets):
            break  # args = ap.parse_args(): construction ends here
        parser_stmts.append(stmt)
    assert parser_stmts, task
    ns = {"argparse": argparse, "vp": vp}
    exec(compile(ast.Module(body=parser_stmts, type_ignores=[]),
                 str(runner_source(task)), "exec"), ns)
    extra_ns = {"vp": vp}
    exec(compile(ast.Module(body=[functions["_run_extra"]], type_ignores=[]),
                 str(runner_source(task)), "exec"), extra_ns)
    return ns["ap"], extra_ns["_run_extra"]


def build_job(cell: dict, profile: dict) -> dict:
    args = list(DRYRUN_PROTOCOL_ARGS)
    if cell["task"] == "secondary-structure":
        args += ["--n-test", str(profile["ssp_n_test"])]
    args += ["--out-suffix", cell["out_suffix"]]
    job = {
        "job_id": cell["job_id"],
        "stage": "dryrun",
        "priority": 0,
        "model": MODEL,
        "strategy": STRATEGY,
        "task": cell["task"],
        "split": SPLIT,
        "seed": SEED,
        "n_train": profile["n_train"],
        "requested_n": profile["n_train"],
        "lr": LR,
        "rank": None,
        "alpha": None,
        "batch_size": profile["batch_size"],
        "epochs": EPOCHS,
        "gate_mb": profile["gate_mb"],
        "module": TASK_MODULE[cell["task"]],
        "args": args,
        "out_root": OUT_ROOT,
        "out_suffix": cell["out_suffix"],
        "run_id": "",  # filled from the real runner contract below
        "depends_on": [],
        "overlap_of": None,
    }
    if profile["gate_margin_mb"] is not None:
        ordered = {}
        for key, value in job.items():
            ordered[key] = value
            if key == "gate_mb":
                ordered["gate_margin_mb"] = profile["gate_margin_mb"]
        job = ordered
    return job


def assign_real_run_id(job: dict, scheduler, ledger, vp, profile: dict) -> dict:
    """Parse the scheduler-built argv with the runner's real parser and
    recompute run_id with the runner's real _run_extra + ledger.run_id."""
    cmd = scheduler.command_for(job)
    assert cmd[1:3] == ["-m", job["module"]]
    parser, run_extra = real_parser_and_run_extra(job["task"], vp)
    ns = parser.parse_args(cmd[3:])  # argparse failure here = contract breach
    vp.validate_convergence_args(ns)
    assert ns.smoke is False, job["job_id"]
    assert ns.converge is True and ns.convergence_mode == "bestval"
    assert ns.patience == int(PATIENCE) and ns.min_delta == float(MIN_DELTA)
    assert ns.device == 0 and ns.batch_size == profile["batch_size"]
    assert ns.n_train == profile["n_train"] and ns.epochs == EPOCHS and ns.lr == LR
    assert ns.out_suffix == job["out_suffix"]
    if job["task"] == "secondary-structure":
        assert ns.n_test == profile["ssp_n_test"]
    else:
        assert not hasattr(ns, "n_test"), "finetune_base must not receive --n-test"
    extra = run_extra(ns)
    job["run_id"] = ledger.run_id(ns.model, ns.task, ns.strategy, ns.seed,
                                  ns.split, extra)
    assert job["out_suffix"] in job["run_id"]
    assert "_smoke" not in job["run_id"]
    assert "_bestval_v1" in job["run_id"]
    return {"run_id": job["run_id"], "run_extra": extra,
            "command": cmd}


def validate(jobs, scheduler, queue_path: Path, profile: dict):
    assert len(jobs) == 2
    assert len({j["run_id"] for j in jobs}) == 2, "run_id collision"
    assert len({j["job_id"] for j in jobs}) == 2, "job_id collision"
    for job in jobs:
        assert list(job.keys()) == profile["schema_fields"], job["job_id"]
        assert job["module"] == TASK_MODULE[job["task"]]
        assert job["gate_mb"] == profile["gate_mb"]
        if profile["gate_margin_mb"] is None:
            assert "gate_margin_mb" not in job
        else:
            assert job["gate_margin_mb"] == profile["gate_margin_mb"]
        assert "--smoke" not in job["args"]
        assert "--alpha" not in job["args"]
        assert ("--n-test" in job["args"]) == (job["task"] == "secondary-structure")
        for flag in DRYRUN_PROTOCOL_ARGS:
            assert flag in job["args"], (job["job_id"], flag)
        assert job["args"][job["args"].index("--out-suffix") + 1] == job["out_suffix"]
        problems = scheduler.validate_job(job)
        assert problems == [], (job["job_id"], problems)
    loaded, errors = scheduler.load_queue(queue_path)
    assert errors == [], errors
    assert len(loaded) == 2, len(loaded)
    assert {j["run_id"] for j in loaded} == {j["run_id"] for j in jobs}
    return loaded


def discover_check(queue_path: Path) -> dict:
    """Static discover on local paths: no GPU use (nvidia-smi absence is
    fail-closed to 0), no SSH, no writes outside a temp state root."""
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ,
                   RRA_QUEUE_PATH=str(queue_path),
                   RRA_STORAGE_ROOT=td,
                   RRA_BASE_DIR=str(PROJECT_ROOT))
        out = subprocess.check_output(
            [sys.executable, str(SCHEDULER_PATH), "discover"],
            env=env, text=True, timeout=120)
    report = json.loads(out)
    assert report["n_jobs"] == 2, report
    assert report["n_invalid"] == 0, report
    assert report["errors"] == [], report
    assert report["by_stage"] == {"dryrun": {"total": 2, "done": 0}}, report
    return report


def atomic_write_json(path: Path, payload) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "queue")
    ap.add_argument("--verify-only", action="store_true",
                    help="run all assertions without writing the queue")
    ap.add_argument("--micro", action="store_true",
                    help="generate the ~3 GB micro dry-run profile "
                         "(n_train=8, batch_size=1, gate_mb=1800, "
                         "gate_margin_mb=512, SSP n_test=8) into "
                         "dryrun_micro_jobs_20261207.json")
    args = ap.parse_args()

    profile = MICRO_PROFILE if args.micro else DRYRUN_PROFILE
    scheduler = load_module("rra_scheduler", SCHEDULER_PATH)
    ledger, vp = load_runner_symbols()

    jobs = [build_job(cell, profile) for cell in profile["cells"]]
    evidence = [assign_real_run_id(job, scheduler, ledger, vp, profile)
                for job in jobs]

    queue_path = args.out_dir / profile["queue_name"]
    result = {"mode": "micro" if args.micro else "dryrun",
              "jobs": [{"job_id": j["job_id"], "run_id": j["run_id"],
                        "run_extra": e["run_extra"]}
                       for j, e in zip(jobs, evidence)],
              "verify_only": args.verify_only}
    if args.verify_only:
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / queue_path.name
            atomic_write_json(probe, jobs)
            validate(jobs, scheduler, probe, profile)
            report = discover_check(probe)
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        queue_sha = atomic_write_json(queue_path, jobs)
        validate(jobs, scheduler, queue_path, profile)
        report = discover_check(queue_path)
        result["output"] = str(queue_path)
        result["queue_sha256"] = queue_sha
    result["scheduler_discover"] = {
        "n_jobs": report["n_jobs"], "n_invalid": report["n_invalid"],
        "by_stage": report["by_stage"],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())