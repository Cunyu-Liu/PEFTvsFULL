"""Stage-6 canonical analysis: substitution events + frontier from label_curves.

Estimand (preregistration_20261207.json):
  actual_n_ratio = actual_n_candidate_to_reference / actual_n_reference_full_data
  substitution_event: candidate reaches matching per-seed Full-FT reference test
    metric within near_match_margin_abs=0.02 at a lower actual_n.
  right_censoring: candidate not reaching reference by n=3000 -> right-censored
    (retain, never impute 0/inf). low_signal: reference at/below task floor -> flag.

Comparisons C1-C4 (candidate large LoRA vs reference small Full):
  C1 RiNALMo-650M lora vs RiNALMo-mega full
  C2 RiNALMo-mega lora vs RiNALMo-micro full
  C3 RNA-Sc-300M lora vs RNA-Sc-100M full
  C4 RNA-Sc-100M lora vs RNA-Sc-30M full

Reference per-seed full-data test metric:
  RNA-Sc references from S2 label_curves (n=20000); RiNALMo references from
  reference_targets_tuned_20261125.csv (per-seed columns). References not yet
  closed are marked PENDING (comparison excluded until reference available).

Outputs: analysis_canonical/substitution_events.csv, frontier.csv
Run on primary: python build_frontier_20261212.py
"""
from __future__ import annotations
import csv, json, glob, statistics
from pathlib import Path
from collections import defaultdict

ROOT = Path("/home/cunyuliu/rna-resource-adaptation")
CANON = ROOT / "results"
OUT = ROOT / "analysis_canonical"
LABEL_CURVES = OUT / "label_curves.csv"
TUNED_REF = Path(__file__).resolve().parent.parent / "data" / "reference_targets_tuned_20261125.csv"
NEAR_MATCH = 0.02
FULL_N = 20000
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
SEEDS = [17, 29, 43]


def load_curves():
    rows = list(csv.DictReader(open(LABEL_CURVES)))
    idx = defaultdict(dict)  # (model,strategy,task,split,seed) -> {n: test_value}
    for r in rows:
        if r["status"] != "CONVERGED":
            continue
        key = (r["model"], r["strategy"], r["task"], r["split"], int(r["seed"]))
        n = int(float(r["requested_n"]))
        idx[key][n] = float(r["test_value"])
    return rows, idx


def tuned_reference():
    # (model, task, split, seed) -> full-data tuned test metric (RiNALMo)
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
    """Smallest budget n where candidate >= target-NEAR_MATCH; linear interp
    between bracketing budgets. None if not reached by max budget (right-censor)."""
    ns = sorted(curve)
    thr = target - NEAR_MATCH
    prev_n = prev_v = None
    for n in ns:
        v = curve[n]
        if v >= thr:
            if prev_n is None:
                return float(n)
            if prev_v >= thr:
                return float(n)
            # interpolate between prev_n and n
            frac = (thr - prev_v) / (v - prev_v) if v != prev_v else 0.0
            return prev_n + frac * (n - prev_n)
        prev_n, prev_v = n, v
    return None


def crossing_n_envelope(curve, target):
    """Sensitivity: monotone cumulative-max envelope (handles non-monotonic
    label curves from early-stop/seed variance), then first-reach interp."""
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
    # RNA-Sc full-data reference from S2 curves (n=FULL_N)
    s2ref = {}
    for r in rows:
        if r["stage"] == "S2" and r["strategy"] == "full" and int(float(r["requested_n"])) == FULL_N:
            s2ref[(r["model"], r["task"], r["split"], int(r["seed"]))] = float(r["test_value"])

    events = []
    for cid, cand, cstrat, refm, rstrat in COMPARISONS:
        for task in TASKS:
            for split in SPLITS:
                for seed in SEEDS:
                    rkey = (refm, task, split, seed)
                    target = s2ref.get(rkey) if refm.startswith("RNA-Sc") else tref.get(rkey)
                    ckey = (cand, cstrat, task, split, seed)
                    curve = idx.get(ckey, {})
                    if target is None:
                        events.append(dict(comparison=cid, task=task, split=split, seed=seed,
                                           candidate=cand, reference=refm, status="PENDING_REFERENCE",
                                           crossing_n="", actual_n_ratio="", envelope_ratio="", reached="", low_signal=""))
                        continue
                    if not curve:
                        events.append(dict(comparison=cid, task=task, split=split, seed=seed,
                                           candidate=cand, reference=refm, status="PENDING_CANDIDATE",
                                           crossing_n="", actual_n_ratio="", envelope_ratio="", reached="", low_signal=""))
                        continue
                    cn = crossing_n(curve, target)
                    low_sig = "1" if target <= TASK_FLOORS.get(task, 0.0) else "0"
                    if cn is None:
                        events.append(dict(comparison=cid, task=task, split=split, seed=seed,
                                           candidate=cand, reference=refm, status="RIGHT_CENSORED",
                                           crossing_n="", actual_n_ratio="", envelope_ratio="", reached="0", low_signal=low_sig))
                    else:
                        cn_env = crossing_n_envelope(curve, target)
                        events.append(dict(comparison=cid, task=task, split=split, seed=seed,
                                           candidate=cand, reference=refm, status="REACHED",
                                           crossing_n=round(cn, 1), actual_n_ratio=round(cn / FULL_N, 4),
                                           envelope_ratio=round(cn_env / FULL_N, 4) if cn_env else "",
                                           reached="1", low_signal=low_sig))
    ev_fields = ["comparison", "task", "split", "seed", "candidate", "reference",
                 "status", "crossing_n", "actual_n_ratio", "envelope_ratio", "reached", "low_signal"]
    with open(OUT / "substitution_events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ev_fields); w.writeheader(); w.writerows(events)

    # frontier aggregate per comparison x task x split (median ratio over reached seeds)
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
        frontier.append(dict(comparison=cid, task=task, split=split,
                             n_seeds=len(es), n_reached=len(reached), n_right_censored=n_cens,
                             n_pending=n_pending, n_low_signal=n_low,
                             median_actual_n_ratio=round(statistics.median(reached), 4) if reached else "",
                             confirmatory_median_ratio=round(statistics.median(conf), 4) if conf else "",
                             frac_reached=round(len(reached) / len(es), 3) if es else ""))
    fr_fields = ["comparison", "task", "split", "n_seeds", "n_reached", "n_right_censored",
                 "n_pending", "n_low_signal", "median_actual_n_ratio", "confirmatory_median_ratio", "frac_reached"]
    with open(OUT / "frontier.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fr_fields); w.writeheader(); w.writerows(frontier)
    import collections
    print("substitution_events:", len(events), dict(collections.Counter(e["status"] for e in events)))
    print("frontier rows:", len(frontier))
    print("outputs:", OUT / "substitution_events.csv", OUT / "frontier.csv")


if __name__ == "__main__":
    main()