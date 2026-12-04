
"""evaluate_baselines.py - B1/B2/B3 baselines, tau tuning, metrics, cluster bootstrap."""

import re
import time
from collections import Counter

import numpy as np

REQUIRED = (
    "query_id",
    "clause_id",
    "query_text",
    "query_year",
    "target_version",
    "clause_changed",
    "needs_retrieval",
    "gold_answer",
    "split",
)


def validate_dataset(records):
    if not isinstance(records, list) or not records:
        raise ValueError("dataset must be a non-empty list")

    for r in records:
        if not r.get("evaluable", True):
            if not r.get("exclusion_reason"):
                raise ValueError(
                    f"{r.get('query_id')}: non-evaluable record needs exclusion_reason"
                )
            continue

        for field in REQUIRED:
            if field not in r:
                raise ValueError(
                    f"{r.get('query_id')}: missing field {field}"
                )

        if not r["gold_answer"]:
            raise ValueError(
                f"{r['query_id']}: evaluable record has empty gold_answer"
            )

    return True


def validate_diff_log(diff_log):
    if not isinstance(diff_log, dict) or not diff_log:
        raise ValueError("diff_log must be a non-empty dict")

    for cid, entry in diff_log.items():
        if "is_modified" not in entry or "change_magnitude" not in entry:
            raise ValueError(f"diff_log entry '{cid}' malformed")

    return True


class StaticB1:
    name = "Static_Retrieval_B1"

    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator

    def predict(self, query_text, query_year, clause_id=None):
        passages = self.retriever.retrieve(query_text, "v0")
        return {
            "prediction": self.generator.generate(query_text, passages),
            "version_served": "v0",
            "retrieved": True,
            "fresh_lookup": False,
            "router_ms": 0.0,
        }


class VersionAwareRAGB2:
    name = "Version_Aware_RAG_B2"

    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator

    def predict(self, query_text, query_year, clause_id=None):
        version = "v1" if query_year >= 2026 else "v0"
        passages = self.retriever.retrieve(query_text, version)

        return {
            "prediction": self.generator.generate(query_text, passages),
            "version_served": version,
            "retrieved": True,
            "fresh_lookup": version == "v1",
            "router_ms": 0.0,
        }


class ChangeAwareRouterB3:
    """Use v1 for a modified clause when change_magnitude >= tau.

    NOTE: clause_id comes from the dataset (oracle linking).
    """

    name = "Change_Aware_Router_B3"

    def __init__(self, retriever, generator, static_answerer, diff_log, tau):
        self.retriever = retriever
        self.generator = generator
        self.static_answerer = static_answerer
        self.diff_log = diff_log
        self.tau = tau

    def predict(self, query_text, query_year, clause_id=None):
        start = time.perf_counter()
        entry = self.diff_log.get(clause_id) if clause_id else None

        fresh = (
            query_year >= 2026
            and entry is not None
            and entry["is_modified"]
            and entry["change_magnitude"] >= self.tau
        )

        router_ms = (time.perf_counter() - start) * 1000

        if fresh:
            passages = self.retriever.retrieve(query_text, "v1")
            return {
                "prediction": self.generator.generate(query_text, passages),
                "version_served": "v1",
                "retrieved": True,
                "fresh_lookup": True,
                "router_ms": router_ms,
            }

        result = self.static_answerer.answer_with_status(query_text)

        return {
            "prediction": result["prediction"],
            "version_served": "v0",
            "retrieved": result["retrieved"],
            "fresh_lookup": False,
            "router_ms": router_ms,
        }


def _normalize(text):
    text = (text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w.%]+", " ", text)
    return " ".join(text.split())


def _token_f1(prediction, gold):
    pred_tokens = _normalize(prediction).split()
    gold_tokens = _normalize(gold).split()

    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = sum(
        (Counter(pred_tokens) & Counter(gold_tokens)).values()
    )

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


def _flags(record, result):
    version = result["version_served"]
    prediction = result.get("prediction", "")
    gold_answer = record["gold_answer"]

    return {
        "em": (
            1.0
            if _normalize(prediction) == _normalize(gold_answer)
            else 0.0
        ),
        "f1": _token_f1(prediction, gold_answer),
        "stale": 1.0 if (
            record["target_version"] == "v1"
            and record["clause_changed"]
            and version == "v0"
        ) else 0.0,
        "hist": 1.0 if (
            record["target_version"] == "v0"
            and record["clause_changed"]
            and version == "v1"
        ) else 0.0,
        "lookup": 1.0 if result["retrieved"] else 0.0,
        "fresh": 1.0 if result["fresh_lookup"] else 0.0,
        "unnec_fresh": 1.0 if (
            result["fresh_lookup"]
            and not record["needs_retrieval"]
        ) else 0.0,
    }


def tune_tau(router_factory, val_records, diff_log):
    """Tune tau on validation only: maximise F1, then minimise fresh lookups."""

    if any(record.get("split") != "val" for record in val_records):
        raise ValueError("tune_tau got non-validation records")

    records = [
        record for record in val_records
        if record.get("evaluable", True)
    ]

    val_ids = {record["clause_id"] for record in records}

    magnitudes = sorted({
        entry["change_magnitude"]
        for cid, entry in diff_log.items()
        if cid in val_ids and entry["is_modified"]
    })

    best_tau = None
    best_score = None
    table = []

    for tau in [0.0] + magnitudes + [float("inf")]:
        router = router_factory(tau)

        flags = [
            _flags(
                record,
                router.predict(
                    record["query_text"],
                    record["query_year"],
                    clause_id=record["clause_id"],
                ),
            )
            for record in records
        ]

        f1 = (
            float(np.mean([item["f1"] for item in flags]))
            if flags else 0.0
        )
        fresh_rate = (
            float(np.mean([item["fresh"] for item in flags]))
            if flags else 0.0
        )

        table.append({
            "tau": tau,
            "token_f1_pct": f1 * 100,
            "fresh_lookup_rate_pct": fresh_rate * 100,
        })

        score = (f1, -fresh_rate)

        if best_score is None or score > best_score:
            best_score = score
            best_tau = tau

    return best_tau, table


def cluster_bootstrap_ci(values, clusters, n_boot=1000, seed=0):
    """Resample clauses, not individual queries; return a 95% CI in percent."""

    if not values:
        return [0.0, 0.0]

    groups = {}

    for value, cluster in zip(values, clusters):
        groups.setdefault(cluster, []).append(value)

    keys = list(groups)
    rng = np.random.default_rng(seed)
    means = []

    for _ in range(n_boot):
        picked = rng.integers(0, len(keys), len(keys))
        sampled_values = [
            value
            for index in picked
            for value in groups[keys[index]]
        ]
        means.append(np.mean(sampled_values) * 100)

    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def run_evaluation(system, records, split, n_bootstrap=1000, seed=0):
    evaluable = [
        record for record in records
        if record.get("evaluable", True)
        and record.get("split") == split
    ]

    excluded = [
        record for record in records
        if not record.get("evaluable", True)
        and record.get("split") == split
    ]

    rows = []
    latencies = []
    router_times = []
    per_query = []

    for record in evaluable:
        start = time.perf_counter()

        result = system.predict(
            record["query_text"],
            record["query_year"],
            clause_id=record["clause_id"],
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        router_ms = result.get("router_ms", 0.0)

        # Calculate each query's metrics once and reuse them.
        flags = _flags(record, result)

        rows.append(flags)
        latencies.append(elapsed_ms)
        router_times.append(router_ms)

        # Per-query diagnostics: scores, prediction, gold answer and routing.
        # Does not store API keys or full prompts.
        per_query.append({
            "query_id": record["query_id"],
            "clause_id": record["clause_id"],
            "system": system.name,
            "split": split,
            "prediction": result.get("prediction", ""),
            "gold_answer": record["gold_answer"],
            "exact_match": flags["em"],
            "token_f1": round(flags["f1"], 4),
            "stale": flags["stale"],
            "historical_error": flags["hist"],
            "lookup": flags["lookup"],
            "fresh_lookup_metric": flags["fresh"],
            "unnecessary_fresh_lookup": flags["unnec_fresh"],
            "latency_e2e_ms": round(elapsed_ms, 3),
            "router_ms": round(router_ms, 3),
            "version_served": result.get("version_served"),
            "retrieved": result.get("retrieved"),
            "fresh_lookup": result.get("fresh_lookup"),
            "status": "ok",
        })

    n = len(evaluable)

    def column(key):
        return [row[key] for row in rows]

    def percentage(key):
        return float(np.mean(column(key)) * 100) if n else 0.0

    clusters = [record["clause_id"] for record in evaluable]

    metric_names = {
        "em": "exact_match_pct",
        "f1": "token_f1_pct",
        "stale": "stale_answer_rate_pct",
        "hist": "historical_error_rate_pct",
        "lookup": "lookup_rate_pct",
        "fresh": "fresh_lookup_rate_pct",
        "unnec_fresh": "unnecessary_fresh_lookup_rate_pct",
    }

    output = {
        "system": system.name,
        "split": split,
        "n_evaluable": n,
        "n_clusters": len(set(clusters)),
        "excluded_count": len(excluded),
        "excluded": [
            {
                "query_id": record["query_id"],
                "reason": record["exclusion_reason"],
            }
            for record in excluded
        ],
        "raw_counts": {
            key: int(sum(column(key)))
            for key in metric_names
        },
        "latency_e2e_median_ms": (
            float(np.median(latencies)) if latencies else 0.0
        ),
        "latency_e2e_p95_ms": (
            float(np.percentile(latencies, 95)) if latencies else 0.0
        ),
        "router_overhead_mean_ms": (
            float(np.mean(router_times)) if router_times else 0.0
        ),
        "ci95": {},
        "per_query": per_query,
    }

    for key, metric_name in metric_names.items():
        output[metric_name] = percentage(key)
        output["ci95"][metric_name] = cluster_bootstrap_ci(
            column(key),
            clusters,
            n_bootstrap,
            seed,
        )

    return output
