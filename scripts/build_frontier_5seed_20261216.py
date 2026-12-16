"""Corrected frontier: denominator = actual reference full-data N (task-specific).

Preregistration estimand: actual_n_ratio = actual_n_candidate_to_reference /
actual_n_reference_full_data. The reference full-data N is the ACTUAL dataset size
per (task,split), recorded in S2 actual_n (e.g. modification random 304117,
secondary-structure random 10794), NOT a hardcoded 20000. The full-data N is a
dataset property shared across model families, so it applies to C1-C4 alike.

Fixes vs build_frontier_20261212.py:
  - s2ref matched by (model,task,split,seed) without requested_n==20000 filter
    (S2 full rows carry the true full-data N in actual_n).
  - denominator = task_full_n[(task,split)] from S2 actual_n, for all comparisons.
Outputs to analysis_canonical_5seed/ (diagnostic; does not overwrite verified).
"""
from __future__ import annotations
import csv, statistics
from pathlib import Path
from collections import defaultdict

ROOT = Path("/home/cunyuliu/rna-resource-adaptation")
OUT = ROOT / "analysis_canonical_5seed"
LABEL_CURVES = ROOT / "analysis_canonical" / "label_curves_5seed.csv"
TUNED_REF = ROOT / "data" / "reference_targets_tuned_20261125.csv"
NEAR_MATCH = 0.02
BUDGETS = [1000, 2000, 3000]
TASK_FLOORS = {"modification": 0.55, "mrl": 0.1, "secondary-structure": 0.2, "crispr-off-target": 0.2}
COMPARISONS = [
    ("C1", "RiNALMo-650M", "lora", "RiNALMo-mega", "full"),
    ("C2", "RiNALMo-mega", "lora", "RiNALMo-micro", "full"),
    ("C3", "RNA-Sc-300M", "lora", "RNA-Sc-100M", "full"),
    ("C4", "RNA-Sc-100M", "lora", "RNA-Sc-30M", "full"),
]
TASKS = ["modification", "mrl", "secondary-structure", "crispr-off-target"]
SPLITS = ["random", "family"]
SEEDS = [17, 29, 43, 101, 127]


def load_curves():
    rows = list(csv.DictReader(open(LABEL_CURVES)))
    idx = defaultdict(dict)
    for r in rows:
        if r["status"] != "CONVERGED":
            continue
        key = (r["model"], r["strategy"], r["task"], r["split"], int(r["seed"]))
        n = int(float(r["requested_n"]))
        idx[key][n] = float(r["test_value"])
    return rows, idx


def tuned_reference():
    ref = {}
    if not TUNED_REF.exists():
        return ref
    for r in csv.DictReader(open(TUNED_REF)):
        if r["strategy"] != "full":
            continue
        for s in SEEDS:
            v = r.get(f"seed{s}")
            if v:
                ref[(r["model"], r["task"], r["split"], s)] = float(v)
    return ref


def crossing_n(curve, target):
    ns = sorted(curve)
    thr = target - NEAR_MATCH
    prev_n = prev_v = None
    for n in ns:
        v = curve[n]
        if v >= thr:
            if prev_n is None or prev_v >= thr:
                return float(n)
            frac = (thr - prev_v) / (v - prev_v) if v != prev_v else 0.0
            return prev_n + frac * (n - prev_n)
        prev_n, prev_v = n, v
    return None


def crossing_n_envelope(curve, target):
    ns = sorted(curve)
    env = {}
    run = -1e9
    for n in ns:
        run = max(run, curve[n])
        env[n] = run
    return crossing_n(env, target)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, idx = load_curves()
    tref = tuned_reference()
    # S2 full-data reference: (model,task,split,seed) -> (test_value, actual_n)
    s2ref = {}
    task_full_n = {}
    for r in rows:
        if r["stage"] == "S2" and r["strategy"] == "full":
            key = (r["model"], r["task"], r["split"], int(r["seed"]))
            an = int(float(r["actual_n"]))
            s2ref[key] = (float(r["test_value"]), an)
            task_full_n[(r["task"], r["split"])] = an
    # S3 confirmation references (RiNALMo mega/micro + RNA-Sc; seeds 101/127; mod/SSP)
    s3ref = {}
    for r in rows:
        if r["stage"] == "S3" and r["strategy"] == "full":
            s3ref[(r["model"], r["task"], r["split"], int(r["seed"]))] = float(r["test_value"])
    events = []
    for cid, cand, cstrat, refm, rstrat in COMPARISONS:
        for task in TASKS:
            for split in SPLITS:
                full_n = task_full_n.get((task, split))
                for seed in SEEDS:
                    rkey = (refm, task, split, seed)
                    if refm.startswith("RNA-Sc"):
                        tv = s2ref.get(rkey)
                        target = tv[0] if tv else None
                        ref_n = tv[1] if tv else full_n
                    else:
                        target = tref.get(rkey)
                        if target is None:
                            target = s3ref.get(rkey)
                        ref_n = full_n
                    ckey = (cand, cstrat, task, split, seed)
                    curve = idx.get(ckey, {})
                    base = dict(comparison=cid, task=task, split=split, seed=seed,
                                candidate=cand, reference=refm, reference_full_n=ref_n or "")
                    if target is None:
                        events.append({**base, "status": "PENDING_REFERENCE", "crossing_n": "",
                                       "actual_n_ratio": "", "envelope_ratio": "", "reached": "", "low_signal": ""})
                        continue
                    if not curve:
                        events.append({**base, "status": "PENDING_CANDIDATE", "crossing_n": "",
                                       "actual_n_ratio": "", "envelope_ratio": "", "reached": "", "low_signal": ""})
                        continue
                    cn = crossing_n(curve, target)
                    low_sig = "1" if target <= TASK_FLOORS.get(task, 0.0) else "0"
                    if cn is None:
                        events.append({**base, "status": "RIGHT_CENSORED", "crossing_n": "",
                                       "actual_n_ratio": "", "envelope_ratio": "", "reached": "0", "low_signal": low_sig})
                    else:
                        cn_env = crossing_n_envelope(curve, target)
                        events.append({**base, "status": "REACHED", "crossing_n": round(cn, 1),
                                       "actual_n_ratio": round(cn / ref_n, 6),
                                       "envelope_ratio": round(cn_env / ref_n, 6) if cn_env else "",
                                       "reached": "1", "low_signal": low_sig})
    ev_fields = ["comparison", "task", "split", "seed", "candidate", "reference", "reference_full_n",
                 "status", "crossing_n", "actual_n_ratio", "envelope_ratio", "reached", "low_signal"]
    with open(OUT / "substitution_events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ev_fields); w.writeheader(); w.writerows(events)
    frontier = []
    groups = defaultdict(list)
    for e in events:
        groups[(e["comparison"], e["task"], e["split"])].append(e)
    for (cid, task, split), es in sorted(groups.items()):
        reached = [float(e["actual_n_ratio"]) for e in es if e["status"] == "REACHED"]
        conf = [float(e["actual_n_ratio"]) for e in es if e["status"] == "REACHED" and e.get("low_signal") == "0"]
        n_cens = sum(1 for e in es if e["status"] == "RIGHT_CENSORED")
        n_pending = sum(1 for e in es if e["status"].startswith("PENDING"))
        n_low = sum(1 for e in es if e.get("low_signal") == "1")
        frontier.append(dict(comparison=cid, task=task, split=split, n_seeds=len(es),
                             n_reached=len(reached), n_right_censored=n_cens, n_pending=n_pending,
                             n_low_signal=n_low, reference_full_n=task_full_n.get((task, split), ""),
                             median_actual_n_ratio=round(statistics.median(reached), 6) if reached else "",
                             confirmatory_median_ratio=round(statistics.median(conf), 6) if conf else "",
                             frac_reached=round(len(reached) / len(es), 3) if es else ""))
    fr_fields = ["comparison", "task", "split", "n_seeds", "n_reached", "n_right_censored", "n_pending",
                 "n_low_signal", "reference_full_n", "median_actual_n_ratio", "confirmatory_median_ratio", "frac_reached"]
    with open(OUT / "frontier.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fr_fields); w.writeheader(); w.writerows(frontier)
    import collections
    print("task_full_n:", task_full_n)
    print("substitution_events:", len(events), dict(collections.Counter(e["status"] for e in events)))
    print("frontier rows:", len(frontier))
    print("outputs:", OUT)


if __name__ == "__main__":
    main()
