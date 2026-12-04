import argparse, csv, sys
from collections import defaultdict
import numpy as np

PAIRS = [("Version_Aware_RAG_B2", "Change_Aware_Router_B3", "B2 - B3"),
         ("Change_Aware_Router_B3", "Static_Retrieval_B1", "B3 - B1"),
         ("Version_Aware_RAG_B2", "Static_Retrieval_B1", "B2 - B1")]

def boot(diffs, clusters, n=1000, seed=0):
    g = defaultdict(list)
    for d, c in zip(diffs, clusters):
        g[c].append(d)
    keys = list(g)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        means.append(float(np.mean([x for i in pick for x in g[keys[int(i)]]])))
    return np.percentile(means, 2.5), np.percentile(means, 97.5), float(np.mean(np.array(means) <= 0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.details, encoding="utf-8-sig")))
    runs = sorted({r["result_file"] for r in rows})
    for run in runs:
        sub = [r for r in rows if r["result_file"] == run and r["split"] == "test"]
        by = defaultdict(dict)
        cl = {}
        for r in sub:
            by[r["system"]][r["query_id"]] = float(r["corrected_token_f1_pct"])
            cl[r["query_id"]] = r["clause_id"]
        print(f"\n=== {run} ===")
        for A, B, label in PAIRS:
            if A not in by or B not in by:
                print(f"{label}: system missing"); continue
            qs = sorted(set(by[A]) & set(by[B]))
            d = [by[A][q] - by[B][q] for q in qs]
            c = [cl[q] for q in qs]
            lo, hi, p0 = boot(d, c, a.n_boot, a.seed)
            print(f"{label}: n={len(qs)} clusters={len(set(c))}  mean diff={np.mean(d):+.2f} pp  paired 95% cluster CI [{lo:+.2f}, {hi:+.2f}]  share of draws <= 0: {p0:.3f}")
            for q, x in zip(qs, d):
                print(f"    {q:28s} {x:+7.2f}")
    print("\nExploratory only: 8 clusters, percentile bootstrap, generations were not cached across systems.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
