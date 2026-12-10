import json, sys, hashlib, shutil
# Disjoint partition of S1-S6 by run_id parity to eliminate cross-node duplicate
# training. primary keeps parity 0, secondary parity 1. S0 kept intact (closed).
p = sys.argv[1]; parity = int(sys.argv[2])
q = json.load(open(p)); il = isinstance(q, list); jobs = q if il else q.get("jobs", [])
shutil.copy2(p, p + ".bak_pre_parity_partition")
keep = []
for j in jobs:
    st = j.get("stage")
    if st in ("S1","S2","S3","S4","S5","S6"):
        h = int(hashlib.sha256(j["run_id"].encode()).hexdigest(), 16) % 2
        if h != parity:
            continue
    keep.append(j)
if il: json.dump(keep, open(p,"w"), ensure_ascii=False, indent=1)
else: q["jobs"]=keep; json.dump(q, open(p,"w"), ensure_ascii=False, indent=1)
import collections
print(f"parity {parity}: kept {len(keep)}/{len(jobs)}", dict(collections.Counter(j.get('stage') for j in keep)))
