"""generate_paper_tables.py - every table number is READ from the JSON files, nothing is typed by hand.

  python generate_paper_tables.py --data pilot_handbook_dataset.json --diff diff_log.json \
         --results results.json --out paper_tables.md
"""
import argparse
import json


def pct(x):
    return f"{x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="paper_tables.md")
    a = ap.parse_args()
    recs = json.load(open(a.data, encoding="utf-8"))
    diff = json.load(open(a.diff, encoding="utf-8"))
    res = json.load(open(a.results, encoding="utf-8"))
    L = []

    # ---------------- Table I ----------------
    def part(split):
        allr = [r for r in recs if r["split"] == split]
        ev = [r for r in allr if r["evaluable"]]
        cl = {r["clause_id"] for r in ev}   # clauses that contribute at least one SCORED query
        return allr, ev, cl

    cols = {s: part(s) for s in ("val", "test")}
    # consistency checks (script stops if the data contradict themselves)
    assert not (cols["val"][2] & cols["test"][2]), "clause appears in both splits (leakage)"
    assert {r["clause_id"] for r in recs} == set(diff), "diff_log clauses != dataset clauses"
    for r in recs:
        assert r["clause_changed"] == diff[r["clause_id"]]["is_modified"], r["query_id"]

    def row(label, f):
        v, t = f("val"), f("test")
        return f"| {label} | {v} | {t} | {v + t} |"

    L += ["**Table I. Dataset breakdown (generated from the JSON files)**", "",
          "| Metric | Validation | Test | Total |", "|---|---|---|---|",
          row("Clauses", lambda s: len(cols[s][2])),
          row("Changed clauses (modified / new / removed)", lambda s: sum(diff[c]["is_modified"] for c in cols[s][2])),
          row("Unchanged clauses", lambda s: sum(not diff[c]["is_modified"] for c in cols[s][2])),
          row("Query records", lambda s: len(cols[s][0])),
          row("Evaluable queries", lambda s: len(cols[s][1])),
          row("Excluded queries", lambda s: len(cols[s][0]) - len(cols[s][1])),
          row("v0-era queries", lambda s: sum(r["target_version"] == "v0" for r in cols[s][1])),
          row("v1-era queries, unchanged clause", lambda s: sum(r["target_version"] == "v1" and not r["clause_changed"] for r in cols[s][1])),
          row("v1-era queries, changed clause", lambda s: sum(r["target_version"] == "v1" and r["clause_changed"] for r in cols[s][1])),
          ""]
    excl = [(r["query_id"], r.get("exclusion_reason", "")) for r in recs if not r["evaluable"]]
    nonscored = sorted({r["clause_id"] for r in recs} - cols["val"][2] - cols["test"][2])
    L += [f"Clauses counted above are those with at least one scored query; clauses with no scored query: {', '.join(nonscored) or 'none'}.", ""]
    L += [f"Excluded: {', '.join(f'{q} ({w})' for q, w in excl)}", ""]

    # ---------------- Table II ----------------
    m = res["meta"]
    L += [f"**Table II. Test split, pilot (retriever={m['retriever']}, generator={m['generator']}, top-k={m['top_k']}, "
          f"tau={m['tau_selected_on_validation']} chosen on validation)**", "",
          "Columns marked [S] are structural: under oracle clause linking they follow from the test-split composition "
          "and need no retrieval run. Columns marked [E] are empirical.", "",
          "| System | n (clusters) | EM % [E] | Token F1 % [95% CI] [E] | Stale-version service % (n) [S] | Fresh lookup % [S] | Unnecessary fresh % (n) [S] | p95 ms [E, noisy] |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["reports"]:
        rc, ci = r["raw_counts"], r["ci95"]["token_f1_pct"]
        L.append(f"| {r['system']} | {r['n_evaluable']} ({r['n_clusters']}) | {pct(r['exact_match_pct'])} | "
                 f"{pct(r['token_f1_pct'])} [{pct(ci[0])}, {pct(ci[1])}] | {pct(r['stale_answer_rate_pct'])} ({rc['stale']}) | "
                 f"{pct(r['fresh_lookup_rate_pct'])} | {pct(r['unnecessary_fresh_lookup_rate_pct'])} ({rc['unnec_fresh']}) | "
                 f"{r['latency_e2e_p95_ms']:.2f} |")
    L += ["", "All systems perform a lookup (lookup rate 100%); B2/B3 may use v1 rather than v0. The stale-version service rate flags a changed v1-era query served from v0; it does not directly verify answer semantics. p95 over n=12 is close to the maximum and varies "
              "run to run, so it supports no latency claim. B3 clause linking is oracle.", ""]

    # ---------------- Table III ----------------
    L += ["**Table III. Validation tau sweep for B3**", "", "| tau | Val. token F1 % | Val. fresh lookup % |", "|---|---|---|"]
    for t in res["tau_table"]:
        L.append(f"| {t['tau']} | {pct(t['token_f1_pct'])} | {pct(t['fresh_lookup_rate_pct'])} |")
    L.append("")
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
