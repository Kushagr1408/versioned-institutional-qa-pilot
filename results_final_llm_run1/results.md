# Baseline results (pilot, test split)

Retriever: bm25 | Generator: api:openai/gpt-oss-120b | top_k: 3 | tau (chosen on validation): 0.0

Static answerer: v0_proxy_rag (PROXY, retrieves configured top-k passages). B3 clause linking: oracle (clause_id taken from the dataset).
Retriever gold coverage (test): {'overall': 1.0, 'v0': 1.0, 'v1': 1.0, 'n': 12}

WARNING: only 12 evaluable test queries; CIs are wide, treat as pilot.

| System | n | clusters | EM % | F1 % [95% CI] | Stale (n) | Hist. err (n) | Lookup % | Fresh lookup % | Unnec. fresh (n) | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Static_Retrieval_B1 | 12 | 8 | 0.0 | 35.2 [19.0, 49.9] | 25.0 (3) | 0.0 (0) | 100.0 | 0.0 | 0.0 (0) | 4741.02 |
| Version_Aware_RAG_B2 | 12 | 8 | 8.3 | 57.8 [43.9, 71.4] | 0.0 (0) | 0.0 (0) | 100.0 | 58.3 | 33.3 (4) | 6153.01 |
| Change_Aware_Router_B3 | 12 | 8 | 0.0 | 49.7 [42.2, 61.4] | 0.0 (0) | 0.0 (0) | 100.0 | 25.0 | 0.0 (0) | 4905.84 |

Excluded from test scoring: 1 records

## tau table (validation)

| tau | F1 % | fresh lookup % |
|---|---|---|
| 0.0 | 58.1 | 25.0 |
| 1.0 | 55.3 | 25.0 |
| inf | 49.0 | 0.0 |
