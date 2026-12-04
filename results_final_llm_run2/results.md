# Baseline results (pilot, test split)

Retriever: bm25 | Generator: api:openai/gpt-oss-120b | top_k: 3 | tau (chosen on validation): 0.0

Static answerer: v0_proxy_rag (PROXY, retrieves configured top-k passages). B3 clause linking: oracle (clause_id taken from the dataset).
Retriever gold coverage (test): {'overall': 1.0, 'v0': 1.0, 'v1': 1.0, 'n': 12}

WARNING: only 12 evaluable test queries; CIs are wide, treat as pilot.

| System | n | clusters | EM % | F1 % [95% CI] | Stale (n) | Hist. err (n) | Lookup % | Fresh lookup % | Unnec. fresh (n) | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Static_Retrieval_B1 | 12 | 8 | 0.0 | 34.7 [15.9, 52.7] | 25.0 (3) | 0.0 (0) | 100.0 | 0.0 | 0.0 (0) | 5278.79 |
| Version_Aware_RAG_B2 | 12 | 8 | 0.0 | 56.3 [43.9, 68.9] | 0.0 (0) | 0.0 (0) | 100.0 | 58.3 | 33.3 (4) | 5345.59 |
| Change_Aware_Router_B3 | 12 | 8 | 0.0 | 49.3 [41.7, 61.4] | 0.0 (0) | 0.0 (0) | 100.0 | 25.0 | 0.0 (0) | 5331.17 |

Excluded from test scoring: 1 records

## tau table (validation)

| tau | F1 % | fresh lookup % |
|---|---|---|
| 0.0 | 57.5 | 25.0 |
| 1.0 | 54.8 | 25.0 |
| inf | 51.2 | 0.0 |
