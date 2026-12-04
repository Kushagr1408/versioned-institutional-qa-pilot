**Table I. Dataset breakdown (generated from the JSON files)**

| Metric | Validation | Test | Total |
|---|---|---|---|
| Clauses | 5 | 8 | 13 |
| Changed clauses (modified / new / removed) | 2 | 4 | 6 |
| Unchanged clauses | 3 | 4 | 7 |
| Query records | 10 | 13 | 23 |
| Evaluable queries | 8 | 12 | 20 |
| Excluded queries | 2 | 1 | 3 |
| v0-era queries | 3 | 5 | 8 |
| v1-era queries, unchanged clause | 3 | 4 | 7 |
| v1-era queries, changed clause | 2 | 3 | 5 |

Clauses counted above are those with at least one scored query; clauses with no scored query: GU_LOAD_01.

Excluded: Q_GU_LOAD_01_V0 (intra-clause ambiguity between subclauses (a) and (c)), Q_GU_LOAD_01_V1 (intra-clause ambiguity between subclauses (a) and (c)), Q_GU_FEEDBACK_01_V1 (target clause absent from searchable v1 text)

**Table II. Test split, pilot (retriever=bm25, generator=api:openai/gpt-oss-120b, top-k=3, tau=0.0 chosen on validation)**

Columns marked [S] are structural: under oracle clause linking they follow from the test-split composition and need no retrieval run. Columns marked [E] are empirical.

| System | n (clusters) | EM % [E] | Token F1 % [95% CI] [E] | Stale-version service % (n) [S] | Fresh lookup % [S] | Unnecessary fresh % (n) [S] | p95 ms [E, noisy] |
|---|---|---|---|---|---|---|---|
| Static_Retrieval_B1 | 12 (8) | 0.0 | 35.2 [19.0, 49.9] | 25.0 (3) | 0.0 | 0.0 (0) | 4741.02 |
| Version_Aware_RAG_B2 | 12 (8) | 8.3 | 57.8 [43.9, 71.4] | 0.0 (0) | 58.3 | 33.3 (4) | 6153.01 |
| Change_Aware_Router_B3 | 12 (8) | 0.0 | 49.7 [42.2, 61.4] | 0.0 (0) | 25.0 | 0.0 (0) | 4905.84 |

All systems perform a lookup (lookup rate 100%); B2/B3 may use v1 rather than v0. The stale-version service rate flags a changed v1-era query served from v0; it does not directly verify answer semantics. p95 over n=12 is close to the maximum and varies run to run, so it supports no latency claim. B3 clause linking is oracle.

**Table III. Validation tau sweep for B3**

| tau | Val. token F1 % | Val. fresh lookup % |
|---|---|---|
| 0.0 | 58.1 | 25.0 |
| 1.0 | 55.3 | 25.0 |
| inf | 49.0 | 0.0 |
