#!/usr/bin/env python3
"""Generate the frozen 808-job execution queue for RNA-LM resource-aware substitution.

Inputs (read-only):
  preregistration_20261207.json   frozen protocol (stage job counts, grids, gates)
  queue_plan_20261207.csv         per-stage priority / depends_on / output_root
  data/reference_targets_tuned_20261125.csv
                                  validation-tuned LR for existing models
                                  (SHA-256 pinned by the preregistration)

Outputs:
  queue/jobs_20261207.json        JSON array of 808 job objects (common schema)
  queue/queue_summary_20261207.json
                                  stage counts, overlap isolation, LR status,
                                  runner contract, input/output SHA-256

RNA-Sc formal-stage LR is selected by S0 (validation only). Until the S0
selection table exists, those jobs carry lr="PENDING_S0" (also inside args and
run_id); the scheduler must not dispatch them. After S0 closes, re-run with
--s0-lr-table queue/rnasc_lr_selection_20261207.json (the evidence document
written by scripts/select_rnasc_lr_20261207.py; every key must be status
"selected") or a flat JSON map "model|task|split|strategy" -> lr, to finalize
every RNA-Sc lr/args/run_id.

Executable command per job (identity flags come from the schema fields,
mirroring scheduler/efg_common_reference.py command_for):
  python -m <module> --model <model> --task <task> --strategy <strategy>
         --seed <seed> --split <split> --epochs <epochs> <args...>
args already carry --device 0 (duplicate identical --device is argparse-safe).
LoRA alpha=4 is enforced by rnafteval.strategies.apply_strategy's default
(lora_alpha=4); the runners expose no --alpha flag, so alpha is a declarative
schema field only and args carry --rank 8.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PENDING_LR = "PENDING_S0"
JOB_SCHEMA_FIELDS = [
    "job_id", "stage", "priority", "model", "strategy", "task", "split",
    "seed", "n_train", "requested_n", "lr", "rank", "alpha", "batch_size",
    "epochs", "gate_mb", "module", "args", "out_root", "out_suffix",
    "run_id", "depends_on", "overlap_of",
]
EXPECTED_STAGE_COUNTS = {"S0": 120, "S1": 288, "S2": 80, "S3": 128,
                         "S4": 72, "S5": 96, "S6": 24}
EXPECTED_TOTAL = 808
TASK_MODULE = {
    "modification": "rnafteval.finetune_base",
    "mrl": "rnafteval.finetune_mrl",
    "secondary-structure": "rnafteval.finetune_ssp",
    "crispr-off-target": "rnafteval.finetune_clf",
}
MECH_TASKS = ["modification", "secondary-structure"]
S5_MODELS = ["RiNALMo-mega", "RiNALMo-650M", "RNA-Sc-100M", "RNA-Sc-300M"]
S6_COMPARISONS = ["C1", "C3"]
EXPECTED_OVERLAPS = {"S3": 16, "S5": 48, "S6": 24}
GATE_GROUPS = {
    "small_30M_100M_micro": ["RNA-Sc-30M", "RNA-Sc-100M", "RiNALMo-micro"],
    "medium_mega_RNA-FM_ERNIE": ["RiNALMo-mega", "RNA-FM", "ERNIE-RNA"],
    "large_300M_650M": ["RNA-Sc-300M", "RiNALMo-650M"],
}
CALIBRATED_GATES_MB = {
    "small_30M_100M_micro": 3000,
    "medium_mega_RNA-FM_ERNIE": 12000,
    "large_300M_650M": 20000,
}
# Per-(model, strategy, task) overrides (empty: uniform model+strategy gates
# below cover all tasks; RNA-Sc-300M Full SSP measured peak 5838 MiB, same as
# non-SSP, so no separate SSP gate needed).
GATE_OVERRIDES_MB = {}
# Model+strategy gates ~= measured max peak x 1.1 (amendment 2026-12-10
# GPU-fill). The 2048 MiB admission margin guarantees headroom because
# gate >= peak. Measured peaks: 30M Full 1547, 100M Full 2359 / LoRA 1401,
# 300M Full 5838 / LoRA 2543, mega LoRA 1916, 650M LoRA 5062, RNA-FM LoRA 1044.
# mega Full / 650M Full / micro / ERNIE estimated from scaling; 650M Full
# stays heavy (15000 >= HEAVY_GATE_MB, ~13.8 GB peak, exclusive).
GATE_MODEL_STRATEGY_MB = {
    ("RNA-Sc-30M", "full"): 1700, ("RNA-Sc-30M", "lora"): 1200,
    ("RNA-Sc-100M", "full"): 2600, ("RNA-Sc-100M", "lora"): 1600,
    ("RNA-Sc-300M", "full"): 6400, ("RNA-Sc-300M", "lora"): 2800,
    ("RiNALMo-micro", "full"): 2000, ("RiNALMo-micro", "lora"): 1200,
    ("RiNALMo-mega", "full"): 3800, ("RiNALMo-mega", "lora"): 2100,
    ("RiNALMo-650M", "full"): 15000, ("RiNALMo-650M", "lora"): 5600,
    ("RNA-FM", "full"): 12000, ("RNA-FM", "lora"): 1200,
    ("ERNIE-RNA", "full"): 12000, ("ERNIE-RNA", "lora"): 6000,
}
PROTOCOL_ARGS = ["--converge", "--convergence-mode", "bestval",
                 "--patience", "3", "--min-delta", "0.02", "--device", "0"]
BATCH_SIZE = 8
EPOCHS = 10
LORA_RANK = 8
LORA_ALPHA = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_lr(lr) -> str:
    return PENDING_LR if lr == PENDING_LR else "%g" % lr


def lr_tag(lr) -> str:
    if lr == PENDING_LR:
        return "_lr" + PENDING_LR
    return "" if abs(lr - 3e-4) < 1e-12 else "_lr%g" % lr


def run_extra(module: str, lr, n_train: int, out_suffix: str) -> str:
    """Replicate the runner _run_extra rules for this queue's fixed protocol.

    All jobs: converge=True, mode=bestval, rank=8, no smoke; ssp n_test=400
    (default, no tag); clf epochs=10 with converge (no epoch tag).
    Sources: old-project rnafteval finetune_base/mrl/spp/clf _run_extra;
    finetune_ssp is assumed patched to append out_suffix like the others
    (deployment prerequisite, see summary runner_contract).
    """
    tag = lr_tag(lr)  # rank 8 -> no rank tag; no smoke tag
    if module == "rnafteval.finetune_base":
        e3 = ("_e3%d" % n_train) if n_train != 20000 else ""
        return e3 + tag + "_bestval_v1" + out_suffix
    if module == "rnafteval.finetune_mrl":
        e3 = ("_e3%d" % n_train) if n_train != 20000 else ""
        return e3 + tag + "_bestval_v1" + out_suffix
    if module == "rnafteval.finetune_ssp":
        n_tag = "" if n_train == 2000 else "_e3%d" % n_train
        return tag + "_pairalign" + n_tag + "_bestval_v1" + out_suffix
    if module == "rnafteval.finetune_clf":
        n_tag = "" if n_train == 0 else "_e3%d" % n_train
        return n_tag + tag + "_bestval_v1" + out_suffix
    raise ValueError("unknown module %r" % module)


def make_run_id(model: str, task: str, strategy: str, seed: int, split: str,
                extra: str) -> str:
    """rnafteval.ledger.run_id rule (verbatim)."""
    return "ft_%s_%s_%s_s%d_%s%s" % (
        model.replace("-", "").replace(".", "").lower(),
        task.replace("_", "").replace("-", "").lower(),
        strategy.replace("-", "").lower(), seed, split, extra)


def load_plan(path: Path) -> dict:
    plan = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            stage = row["stage"]
            if stage not in EXPECTED_STAGE_COUNTS:
                continue  # P0 canonical lane is not a training stage
            deps = row["depends_on"].strip()
            plan[stage] = {
                "priority": int(row["priority"]),
                "depends_on": [] if deps == "none" else deps.split("+"),
                "out_root": row["output_root"],
                "job_count": int(row["job_count"]),
            }
    assert set(plan) == set(EXPECTED_STAGE_COUNTS), "queue_plan stage coverage"
    for stage, cfg in plan.items():
        assert cfg["job_count"] == EXPECTED_STAGE_COUNTS[stage], stage
    return plan


def load_s0_lr_table(path: Path) -> dict:
    """Accept the selector evidence doc ({"keys": {key_id: record}}) or a flat map."""
    doc = json.loads(path.read_text())
    assert isinstance(doc, dict), "S0 LR table must be a JSON object"
    if "keys" in doc:
        flat, not_selected = {}, []
        for key, rec in doc["keys"].items():
            if rec.get("status") != "selected":
                not_selected.append((key, rec.get("status")))
            else:
                flat[key] = float(rec["selected_lr"])
        assert not not_selected, (
            "S0 selection incomplete/blocked keys: %s" % not_selected)
        return flat
    return {k: float(v) for k, v in doc.items()}


def load_tuned_lrs(path: Path, prereg: dict) -> dict:
    expected_sha = prereg["lr_policy"]["existing_models"]["source_sha256"]
    actual_sha = sha256_file(path)
    assert actual_sha == expected_sha, (
        "tuned LR table SHA mismatch: %s != %s" % (actual_sha, expected_sha))
    table = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["model"], row["task"], row["split"], row["strategy"])
            lr = float(row["lr"])
            assert key not in table or table[key] == lr, (
                "non-unique tuned LR for %s" % (key,))
            table[key] = lr
    return table


def gate_for(model: str, prereg: dict, strategy: str = None, task: str = None) -> int:
    override = GATE_OVERRIDES_MB.get((model, strategy, task))
    if override is not None:
        return int(override)
    ms = GATE_MODEL_STRATEGY_MB.get((model, strategy))
    if ms is not None:
        return int(ms)
    for group, members in GATE_GROUPS.items():
        if model in members:
            return int(CALIBRATED_GATES_MB[group])
    raise ValueError("no memory gate group for model %r" % model)


class QueueBuilder:
    def __init__(self, prereg, plan, tuned_lrs, s0_lrs):
        self.prereg = prereg
        self.plan = plan
        self.tuned_lrs = tuned_lrs
        self.s0_lrs = s0_lrs or {}
        self.jobs = []
        self.by_id = {}
        self.cell_index = {}
        self.tasks = [t["id"] for t in prereg["tasks"]]
        self.splits = list(prereg["splits"])
        self.main_seeds = list(prereg["seeds"]["main"])
        self.conf_seeds = list(prereg["seeds"]["confirmation"])
        self.all_seeds = list(prereg["seeds"]["all"])
        self.budgets = list(prereg["label_budgets"])
        self.core = [c for c in prereg["comparisons"] if c["tier"] == "core"]
        self.external = [c for c in prereg["comparisons"]
                         if c["tier"] == "external"]
        self.rna_sc_models = [m["id"] for f in prereg["model_ladder"]["core_families"]
                              if f["family_id"] == "rna-sc-controlled"
                              for m in f["models"]]
        self.existing_models = set(prereg["lr_policy"]["existing_models"]["models"])
        self.full_grid = list(prereg["lr_policy"]["rna_sc_tuning"]["full_lr_grid"])
        self.lora_grid = list(prereg["lr_policy"]["rna_sc_tuning"]["lora_lr_grid"])

    def formal_lr(self, model, task, split, strategy):
        if model in self.existing_models:
            key = (model, task, split, strategy)
            assert key in self.tuned_lrs, "missing tuned LR for %s" % (key,)
            return self.tuned_lrs[key]
        assert model in self.rna_sc_models, model
        key = "%s|%s|%s|%s" % (model, task, split, strategy)
        if key in self.s0_lrs:
            lr = float(self.s0_lrs[key])
            grid = self.full_grid if strategy == "full" else self.lora_grid
            assert lr in grid, "S0-selected LR %g outside frozen grid for %s" % (lr, key)
            return lr
        return PENDING_LR

    def add(self, stage, model, strategy, task, split, seed, n_train, lr,
            requested_n, job_id_extra="", overlap_of=None):
        cfg = self.plan[stage]
        module = TASK_MODULE[task]
        suffix = "_ra_%s" % stage.lower()
        job_id = "%s-%s-%s-%s-%s-s%d-n%d%s" % (
            stage, model, task, strategy, split, seed, n_train, job_id_extra)
        args = list(PROTOCOL_ARGS) + ["--batch-size", str(BATCH_SIZE),
                                      "--n-train", str(n_train),
                                      "--lr", fmt_lr(lr)]
        if strategy == "lora":
            args += ["--rank", str(LORA_RANK)]
        args += ["--out-suffix", suffix]
        extra = run_extra(module, lr, n_train, suffix)
        job = {
            "job_id": job_id,
            "stage": stage,
            "priority": cfg["priority"],
            "model": model,
            "strategy": strategy,
            "task": task,
            "split": split,
            "seed": seed,
            "n_train": n_train,
            "requested_n": requested_n,
            "lr": lr,
            "rank": LORA_RANK if strategy == "lora" else None,
            "alpha": LORA_ALPHA if strategy == "lora" else None,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "gate_mb": gate_for(model, self.prereg, strategy, task),
            "module": module,
            "args": args,
            "out_root": cfg["out_root"],
            "out_suffix": suffix,
            "run_id": make_run_id(model, task, strategy, seed, split, extra),
            "depends_on": list(cfg["depends_on"]),
            "overlap_of": overlap_of,
        }
        assert job_id not in self.by_id, "duplicate job_id %s" % job_id
        self.jobs.append(job)
        self.by_id[job_id] = job
        self.cell_index.setdefault(stage, {})[
            (model, task, strategy, split, seed, n_train)] = job_id
        return job

    def prior_cell(self, stages, model, task, strategy, split, seed, n_train):
        key = (model, task, strategy, split, seed, n_train)
        for stage in stages:
            hit = self.cell_index.get(stage, {}).get(key)
            if hit:
                return hit
        raise AssertionError("overlap target missing: %s %s" % (stages, key))

    def build_s0(self):
        tuning = self.prereg["lr_policy"]["rna_sc_tuning"]
        seed, n = int(tuning["seed"]), int(tuning["n_train"])
        combos = [(m, "full") for m in self.rna_sc_models] + [
            (m, "lora") for m in self.rna_sc_models if m != "RNA-Sc-30M"]
        for model, strategy in combos:
            grid = self.full_grid if strategy == "full" else self.lora_grid
            for task in self.tasks:
                for split in self.splits:
                    for lr in grid:
                        self.add("S0", model, strategy, task, split, seed,
                                 n, float(lr), n, job_id_extra="-lr%g" % lr)

    def build_s1(self):
        for comp in self.core:
            for task in self.tasks:
                for split in self.splits:
                    for seed in self.main_seeds:
                        for n in self.budgets:
                            lr = self.formal_lr(comp["candidate"], task, split,
                                                comp["candidate_strategy"])
                            self.add("S1", comp["candidate"],
                                     comp["candidate_strategy"], task, split,
                                     seed, n, lr, n)

    def build_s2(self):
        ref_models = sorted({c["reference"] for c in self.core
                             if c["family"] == "rna-sc-controlled"})
        assert ref_models == ["RNA-Sc-100M", "RNA-Sc-30M"], ref_models
        for model in ref_models:
            for task in self.tasks:
                for split in self.splits:
                    for seed in self.all_seeds:
                        lr = self.formal_lr(model, task, split, "full")
                        self.add("S2", model, "full", task, split, seed,
                                 0, lr, None)

    def build_s3(self):
        for comp in self.core:
            for task in MECH_TASKS:
                for split in self.splits:
                    for seed in self.conf_seeds:
                        for n in self.budgets:
                            lr = self.formal_lr(comp["candidate"], task, split,
                                                comp["candidate_strategy"])
                            self.add("S3", comp["candidate"],
                                     comp["candidate_strategy"], task, split,
                                     seed, n, lr, n)
        for comp in self.core:
            model, strategy = comp["reference"], comp["reference_strategy"]
            for task in MECH_TASKS:
                for split in self.splits:
                    for seed in self.conf_seeds:
                        lr = self.formal_lr(model, task, split, strategy)
                        overlap = None
                        if model in self.rna_sc_models:
                            # S2 already runs this full-data reference cell
                            # (all five seeds); re-executed under the S3 suffix.
                            overlap = self.prior_cell(
                                ["S2"], model, task, strategy, split, seed, 0)
                        self.add("S3", model, strategy, task, split, seed,
                                 0, lr, None, overlap_of=overlap)

    def build_s4(self):
        for comp in self.external:
            for task in MECH_TASKS:
                for split in self.splits:
                    for seed in self.main_seeds:
                        for n in self.budgets:
                            lr = self.formal_lr(comp["candidate"], task, split,
                                                comp["candidate_strategy"])
                            self.add("S4", comp["candidate"],
                                     comp["candidate_strategy"], task, split,
                                     seed, n, lr, n)

    def build_s5(self):
        for model in S5_MODELS:
            for strategy in ["full", "lora"]:
                for task in MECH_TASKS:
                    for split in self.splits:
                        for seed in self.main_seeds:
                            lr = self.formal_lr(model, task, split, strategy)
                            overlap = None
                            if strategy == "lora":
                                # identical S1 candidate cell at n=3000
                                overlap = self.prior_cell(
                                    ["S1"], model, task, strategy, split,
                                    seed, 3000)
                            self.add("S5", model, strategy, task, split,
                                     seed, 3000, lr, 3000, overlap_of=overlap)

    def build_s6(self):
        comps = {c["id"]: c for c in self.prereg["comparisons"]}
        for cid in S6_COMPARISONS:
            comp = comps[cid]
            for task in MECH_TASKS:
                for split in self.splits:
                    for seed in self.main_seeds:
                        lr = self.formal_lr(comp["candidate"], task, split,
                                            comp["candidate_strategy"])
                        overlap = self.prior_cell(
                            ["S1"], comp["candidate"], task,
                            comp["candidate_strategy"], split, seed, 3000)
                        self.add("S6", comp["candidate"],
                                 comp["candidate_strategy"], task, split,
                                 seed, 3000, lr, 3000, overlap_of=overlap)

    def build(self):
        self.build_s0()
        self.build_s1()
        self.build_s2()
        self.build_s3()
        self.build_s4()
        self.build_s5()
        self.build_s6()
        return self.jobs


def validate(jobs, prereg, s0_lrs):
    counts = {s: sum(1 for j in jobs if j["stage"] == s)
              for s in EXPECTED_STAGE_COUNTS}
    assert counts == EXPECTED_STAGE_COUNTS, counts
    assert len(jobs) == EXPECTED_TOTAL, len(jobs)
    declared = {s["id"]: s["jobs"] for s in prereg["experiment_stages"]}
    assert declared == EXPECTED_STAGE_COUNTS, declared
    assert sum(declared.values()) == EXPECTED_TOTAL
    assert int(prereg["compute_budget"]["estimated_total_jobs"]) == EXPECTED_TOTAL

    # S0 exact composition: 5 combos x 4 tasks x 2 splits x 3 grid LRs.
    s0 = [j for j in jobs if j["stage"] == "S0"]
    assert len(s0) == 120
    assert {(j["model"], j["strategy"]) for j in s0} == {
        ("RNA-Sc-30M", "full"), ("RNA-Sc-100M", "full"), ("RNA-Sc-300M", "full"),
        ("RNA-Sc-100M", "lora"), ("RNA-Sc-300M", "lora")}
    assert all(j["seed"] == 17 and j["n_train"] == 1000 for j in s0)
    tuning = prereg["lr_policy"]["rna_sc_tuning"]
    for j in s0:
        grid = tuning["full_lr_grid"] if j["strategy"] == "full" else tuning["lora_lr_grid"]
        assert j["lr"] in grid
    s0_keys = {(j["model"], j["strategy"], j["task"], j["split"], j["lr"])
               for j in s0}
    assert len(s0_keys) == 120

    # Global uniqueness.
    run_ids = [j["run_id"] for j in jobs]
    assert len(set(run_ids)) == EXPECTED_TOTAL, "run_id collision"
    job_ids = [j["job_id"] for j in jobs]
    assert len(set(job_ids)) == EXPECTED_TOTAL, "job_id collision"

    by_id = {j["job_id"]: j for j in jobs}
    stage_order = list(EXPECTED_STAGE_COUNTS)
    overlaps = {s: [] for s in EXPECTED_OVERLAPS}
    for j in jobs:
        assert list(j.keys()) == JOB_SCHEMA_FIELDS, j["job_id"]
        assert j["module"] == TASK_MODULE[j["task"]]
        args = j["args"]
        for flag in PROTOCOL_ARGS:
            assert flag in args, (j["job_id"], flag)
        assert args[args.index("--convergence-mode") + 1] == "bestval"
        assert args[args.index("--patience") + 1] == "3"
        assert args[args.index("--min-delta") + 1] == "0.02"
        assert args[args.index("--device") + 1] == "0"
        assert args[args.index("--batch-size") + 1] == str(BATCH_SIZE)
        assert args[args.index("--n-train") + 1] == str(j["n_train"])
        assert args[args.index("--lr") + 1] == fmt_lr(j["lr"])
        assert args[args.index("--out-suffix") + 1] == j["out_suffix"]
        assert j["out_suffix"] == "_ra_%s" % j["stage"].lower()
        assert j["out_suffix"] in j["run_id"]
        assert j["batch_size"] == BATCH_SIZE and j["epochs"] == EPOCHS
        assert j["gate_mb"] == gate_for(j["model"], prereg, j["strategy"], j["task"])
        assert j["depends_on"] == {
            "S0": [], "S1": ["S0"], "S2": ["S0"], "S3": ["S1", "S2"],
            "S4": ["S0"], "S5": ["S1"], "S6": ["S1"]}[j["stage"]]
        if j["strategy"] == "lora":
            assert j["rank"] == LORA_RANK and j["alpha"] == LORA_ALPHA
            assert args[args.index("--rank") + 1] == str(LORA_RANK)
        else:
            assert j["rank"] is None and j["alpha"] is None
            assert "--rank" not in args
        assert "--alpha" not in args  # runners have no --alpha flag
        assert "--smoke" not in args
        if j["overlap_of"] is not None:
            assert j["stage"] in EXPECTED_OVERLAPS
            src = by_id[j["overlap_of"]]
            assert stage_order.index(src["stage"]) < stage_order.index(j["stage"])
            for field in ("model", "task", "strategy", "split", "seed", "n_train"):
                assert src[field] == j[field], (j["job_id"], field)
            assert src["out_suffix"] != j["out_suffix"]
            assert src["run_id"] != j["run_id"]
            overlaps[j["stage"]].append(
                {"job_id": j["job_id"], "overlap_of": j["overlap_of"]})
    overlap_counts = {s: len(v) for s, v in overlaps.items()}
    assert overlap_counts == EXPECTED_OVERLAPS, overlap_counts
    assert sum(overlap_counts.values()) == 88

    # S5/S6 fixed dimensions.
    s5 = [j for j in jobs if j["stage"] == "S5"]
    assert {j["task"] for j in s5} == set(MECH_TASKS)
    assert {j["model"] for j in s5} == set(S5_MODELS)
    assert {j["strategy"] for j in s5} == {"full", "lora"}
    assert all(j["n_train"] == 3000 for j in s5)
    s6 = [j for j in jobs if j["stage"] == "S6"]
    assert {j["task"] for j in s6} == set(MECH_TASKS)
    assert {(j["model"], j["strategy"]) for j in s6} == {
        ("RiNALMo-650M", "lora"), ("RNA-Sc-300M", "lora")}
    assert {j["split"] for j in s6} == {"random", "family"}
    assert {j["seed"] for j in s6} == {17, 29, 43}
    assert all(j["n_train"] == 3000 and j["requested_n"] == 3000 for j in s6)
    assert all(j["overlap_of"] for j in s6)

    # Full-data references use the runner's n_train<=0 full-data semantics.
    for j in jobs:
        if j["stage"] == "S2" or (j["stage"] == "S3" and j["strategy"] == "full"):
            assert j["n_train"] == 0 and j["requested_n"] is None
        else:
            assert j["requested_n"] == j["n_train"] and j["n_train"] > 0

    pending = [j["job_id"] for j in jobs if j["lr"] == PENDING_LR]
    if s0_lrs:
        assert not pending, pending
    else:
        assert all(by_id[p]["model"].startswith("RNA-Sc") and
                   by_id[p]["stage"] != "S0" for p in pending)
    return counts, overlaps, pending


def build_summary(jobs, counts, overlaps, pending, prereg, prereg_path,
                  plan, tuned_path, s0_table_path, jobs_path, jobs_sha):
    by_stage = {}
    for j in jobs:
        st = by_stage.setdefault(j["stage"], {
            "jobs": 0, "models": {}, "tasks": {}, "splits": {},
            "seeds": {}, "n_train": {}, "pending_lr_jobs": 0,
            "overlap_repeats": 0, "priority": j["priority"],
            "depends_on": j["depends_on"], "out_root": j["out_root"],
            "out_suffix": j["out_suffix"],
        })
        st["jobs"] += 1
        for field, bucket in (("model", "models"), ("task", "tasks"),
                              ("split", "splits"), ("seed", "seeds"),
                              ("n_train", "n_train")):
            key = str(j[field])
            st[bucket][key] = st[bucket].get(key, 0) + 1
        st["pending_lr_jobs"] += j["lr"] == PENDING_LR
        st["overlap_repeats"] += j["overlap_of"] is not None
    by_stage["S6"]["timing_repeat"] = True
    by_stage["S6"]["timing_repeat_note"] = (
        "Controlled low-contention timing block: all 24 cells re-execute S1 "
        "C1/C3 candidate cells (modification/secondary-structure x random/family "
        "x seeds 17/29/43, n_train=3000) under the _ra_s6 suffix; only S6 wall "
        "times may back controlled GPU-hours-to-target claims.")
    by_stage["S5"]["mechanism_subset_note"] = (
        "Same-scale Full vs LoRA at n=3000 on modification/secondary-structure; "
        "48 LoRA cells re-execute S1 n=3000 candidate cells under _ra_s5.")
    by_stage["S3"]["overlap_note"] = (
        "16 RNA-Sc full-data confirmation-seed reference cells re-execute S2 "
        "cells under _ra_s3; RiNALMo confirmation references (16) are new.")
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/generate_queue_20261207.py",
        "job_schema": JOB_SCHEMA_FIELDS,
        "preregistration_id": prereg["preregistration_id"],
        "preregistration_version": prereg["version"],
        "preregistration_status": prereg["status"],
        "preregistration_sha256": sha256_file(prereg_path),
        "tuned_lr_table_sha256": sha256_file(tuned_path),
        "gate_calibration": {
            "date": "2026-12-08",
            "gates_mb": CALIBRATED_GATES_MB,
            "margin_mb": 2048,
            "evidence": "RNA-Sc-100M Full modification peak 1942.5MB; Full crispr 1766.5MB; LoRA 729.9MB. Small-model gate calibrated from 8000 to 4000MB; medium/large unchanged.",
        },
        "jobs_file": jobs_path.name,
        "jobs_file_sha256": jobs_sha,
        "total_jobs": len(jobs),
        "expected_total_jobs": EXPECTED_TOTAL,
        "stage_counts": counts,
        "stage_counts_match_preregistration": True,
        "s0_exact_120_composition_verified": True,
        "run_id_global_unique": True,
        "job_id_global_unique": True,
        "overlap_repeats": {
            "total": sum(len(v) for v in overlaps.values()),
            "expected_total": 88,
            "by_stage": {s: len(v) for s, v in overlaps.items()},
            "isolation": "stage out_suffix (_ra_s3/_ra_s5/_ra_s6) keeps run_id, "
                         "artifact dir and ledger claim distinct from the source cell",
            "pairs": overlaps,
        },
        "lr_resolution": {
            "existing_models_source": "data/reference_targets_tuned_20261125.csv",
            "rna_sc_formal_policy": "S0 validation-only selection; depends_on S0",
            "s0_lr_table": str(s0_table_path) if s0_table_path else None,
            "pending_lr_jobs": len(pending),
            "pending_lr_job_ids": pending,
            "dispatch_contract": "jobs with lr=PENDING_S0 must not be dispatched; "
                                 "after S0 closes, regenerate with --s0-lr-table "
                                 "queue/rnasc_lr_selection_20261207.json (selector "
                                 "evidence doc, all keys status=selected) or a flat "
                                 "map model|task|split|strategy -> lr to finalize "
                                 "lr, args and run_id",
        },
        "runner_contract": {
            "command_template": "python -m {module} --model {model} --task {task} "
                                "--strategy {strategy} --seed {seed} --split {split} "
                                "--epochs {epochs} " + " ".join(["<args...>"]),
            "identity_flags_from_schema_fields": True,
            "epochs_source": "job.epochs (scheduler appends --epochs; not in args)",
            "device": "args carry --device 0; identical duplicate is argparse-safe",
            "lora_alpha": "alpha=4 enforced by strategies.apply_strategy default; "
                          "no --alpha CLI flag exists, schema field is declarative",
            "full_data_semantics": "converge mode seeded_sample: n_train<=0 uses "
                                   "full training data (S2/S3 references, requested_n=null)",
            "out_suffix_prerequisite": "deployed rnafteval must accept --out-suffix "
                                       "and append it to _run_extra in all four "
                                       "runners; finetune_base/clf and the 20261116 "
                                       "production finetune_mrl already do; local "
                                       "finetune_ssp copies (and the github-copy "
                                       "finetune_mrl) need the one-line patch before "
                                       "S1 dispatch",
            "task_module_map": TASK_MODULE,
        },
        "training_protocol": {
            "converge": True, "convergence_mode": "bestval", "patience": 3,
            "min_delta": 0.02, "device": 0, "batch_size": BATCH_SIZE,
            "epochs": EPOCHS, "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
        },
        "memory_gates_mb": prereg["execution"]["memory_gates_mb"],
        "stages": by_stage,
    }


def atomic_write_json(path: Path, payload) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preregistration", type=Path,
                    default=PROJECT_ROOT / "preregistration_20261207.json")
    ap.add_argument("--queue-plan", type=Path,
                    default=PROJECT_ROOT / "queue_plan_20261207.csv")
    ap.add_argument("--tuned-lr-table", type=Path,
                    default=PROJECT_ROOT / "data" / "reference_targets_tuned_20261125.csv")
    ap.add_argument("--s0-lr-table", type=Path, default=None,
                    help="S0 selection JSON: selector evidence doc "
                         "(queue/rnasc_lr_selection_20261207.json) or flat map "
                         "model|task|split|strategy -> lr; omit for the "
                         "initial pre-S0 queue")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "queue")
    ap.add_argument("--verify-only", action="store_true",
                    help="run all assertions without writing outputs")
    args = ap.parse_args()

    prereg = json.loads(args.preregistration.read_text())
    assert prereg["status"] == "frozen", "preregistration is not frozen"
    plan = load_plan(args.queue_plan)
    tuned = load_tuned_lrs(args.tuned_lr_table, prereg)
    s0_lrs = load_s0_lr_table(args.s0_lr_table) if args.s0_lr_table else None

    builder = QueueBuilder(prereg, plan, tuned, s0_lrs)
    jobs = builder.build()
    counts, overlaps, pending = validate(jobs, prereg, s0_lrs)

    result = {"stage_counts": counts, "total_jobs": len(jobs),
              "overlap_repeats": {s: len(v) for s, v in overlaps.items()},
              "pending_lr_jobs": len(pending), "verify_only": args.verify_only}
    if not args.verify_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        jobs_path = args.out_dir / "jobs_20261207.json"
        jobs_sha = atomic_write_json(jobs_path, jobs)
        summary = build_summary(jobs, counts, overlaps, pending, prereg,
                                args.preregistration, plan, args.tuned_lr_table,
                                args.s0_lr_table, jobs_path, jobs_sha)
        summary_path = args.out_dir / "queue_summary_20261207.json"
        atomic_write_json(summary_path, summary)
        result["outputs"] = [str(jobs_path), str(summary_path)]
        result["jobs_sha256"] = jobs_sha
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())