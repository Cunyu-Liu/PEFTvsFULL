"""Stage-6 statistics: paired-seed bootstrap CI + Holm correction for frontier.

Preregistration: paired-seed bootstrap 20000; Holm over 32 main units
(C1-C4 x 4 tasks x 2 splits). Substitution test: actual_n_ratio < 1 (label saving).
Right-censored seeds contribute ratio=inf-equivalent (not reached) -> handled as
censored (excluded from reached-median bootstrap, counted in frac_reached).
Low-signal units descriptive only (excluded from confirmatory Holm).

Works with 3 main seeds now; extends to 5 when S3 confirmation closes.
Reads substitution_events.csv; emits frontier_stats.csv + verification.
Run: python build_frontier_stats_20261212.py
"""
from __future__ import annotations
import csv, json, random, statistics
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

FIG = Path(__file__).resolve().parent.parent / "论文主线与汇报_20261210" / "figures"
EVENTS = FIG / "substitution_events.csv"
OUT = FIG / "frontier_stats.csv"
N_BOOT = 20000
random.seed(20261212)


def boot_median_ci(vals, n_boot=N_BOOT, alpha=0.05):
    if not vals:
        return None, None, None
    meds = []
    n = len(vals)
    for _ in range(n_boot):
        sample = [vals[random.randrange(n)] for _ in range(n)]
        meds.append(statistics.median(sample))
    meds.sort()
    lo = meds[int(alpha / 2 * n_boot)]
    hi = meds[int((1 - alpha / 2) * n_boot) - 1]
    return statistics.median(vals), lo, hi


def main():
    ev = list(csv.DictReader(open(EVENTS)))
    units = defaultdict(list)
    for e in ev:
        units[(e["comparison"], e["task"], e["split"])].append(e)
    rows = []
    pvals = []
    for (cid, task, split), es in sorted(units.items()):
        reached = [float(e["actual_n_ratio"]) for e in es if e["status"] == "REACHED"]
        conf = [float(e["actual_n_ratio"]) for e in es if e["status"] == "REACHED" and e["low_signal"] == "0"]
        n_cens = sum(1 for e in es if e["status"] == "RIGHT_CENSORED")
        n_low = sum(1 for e in es if e["low_signal"] == "1")
        n_seed = len(es)
        med, lo, hi = boot_median_ci(conf) if conf else (None, None, None)
        # one-sided bootstrap p for ratio>=1 (null: no saving): fraction of boot medians >=1
        p = None
        if conf:
            cnt = 0
            n = len(conf)
            for _ in range(2000):
                sample = [conf[random.randrange(n)] for _ in range(n)]
                if statistics.median(sample) >= 1.0:
                    cnt += 1
            p = cnt / 2000
        rows.append(dict(comparison=cid, task=task, split=split, n_seeds=n_seed,
                         n_reached=len(reached), n_censored=n_cens, n_low_signal=n_low,
                         confirmatory_median=round(med, 4) if med else "",
                         ci95_low=round(lo, 4) if lo else "", ci95_high=round(hi, 4) if hi else "",
                         boot_p_no_saving=round(p, 4) if p is not None else "",
                         descriptive_only="1" if (n_low == n_seed or not conf) else "0"))
        if p is not None and n_low < n_seed:
            pvals.append((len(rows) - 1, p))
    # Holm correction over confirmatory units
    pvals.sort(key=lambda x: x[1])
    m = len(pvals)
    holm = {}
    prev = 0.0
    for rank, (idx, p) in enumerate(pvals):
        adj = min(1.0, max(prev, (m - rank) * p))
        prev = adj
        holm[idx] = adj
    for i, r in enumerate(rows):
        r["holm_p"] = round(holm[i], 4) if i in holm else ""
        r["significant_saving_holm05"] = "1" if (i in holm and holm[i] < 0.05 and r["confirmatory_median"] and float(r["confirmatory_median"]) < 1) else "0"
    fields = ["comparison", "task", "split", "n_seeds", "n_reached", "n_censored", "n_low_signal",
              "confirmatory_median", "ci95_low", "ci95_high", "boot_p_no_saving", "holm_p",
              "significant_saving_holm05", "descriptive_only"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    sig = [r for r in rows if r["significant_saving_holm05"] == "1"]
    print(f"frontier_stats: {len(rows)} units, {m} confirmatory Holm-tested, {len(sig)} significant saving (Holm<0.05)")
    for r in sig:
        print("  SIG:", r["comparison"], r["task"], r["split"], "median", r["confirmatory_median"], "CI", r["ci95_low"], r["ci95_high"], "holm", r["holm_p"])
    print("out:", OUT)
    print("NOTE: 3 main seeds (preliminary CI); S3 adds 2 seeds -> 5-seed robustness.")


if __name__ == "__main__":
    main()