"""run_baselines.py - evaluate B1/B2/B3 and write results.json + results.md"""
import argparse
import json
import os
import sys

from build_corpus import load_corpora
from build_diff_log import tokenize, check_dataset_vs_diff_log
from components import (BM25Retriever, DenseRetriever, ExtractiveGenerator,
                        OpenAICompatibleGenerator, HFGenerator, V0ProxyAnswerer)
from evaluate_baselines import (StaticB1, VersionAwareRAGB2, ChangeAwareRouterB3, tune_tau,
                                run_evaluation, validate_dataset, validate_diff_log)

COVERAGE_THRESHOLD = 0.9


def retriever_gold_coverage(retriever, records):
    """Share of test queries whose gold tokens (>=90%) appear in the retrieved top-k."""
    hits = {"v0": [], "v1": []}
    for r in records:
        if not r.get("evaluable", True):
            continue
        have = set()
        for p in retriever.retrieve(r["query_text"], r["target_version"]):
            have.update(tokenize(p))
        gold = set(tokenize(r["gold_answer"]))
        if gold:
            hits[r["target_version"]].append(len(gold & have) / len(gold) >= COVERAGE_THRESHOLD)
    rate = lambda h: (sum(h) / len(h)) if h else None
    allh = hits["v0"] + hits["v1"]
    return {"overall": rate(allh), "v0": rate(hits["v0"]), "v1": rate(hits["v1"]), "n": len(allh)}


def render_markdown(res):
    m, cov = res["meta"], res["retriever_gold_coverage_test"]
    n_test = res["reports"][0]["n_evaluable"]
    lines = ["# Baseline results (pilot, test split)", "",
             f"Retriever: {m.get('retriever')} | Generator: {m.get('generator')} | top_k: {m.get('top_k')} | "
             f"tau (chosen on validation): {m['tau_selected_on_validation']}", "",
             f"Static answerer: {m['static_answerer']}. B3 clause linking: {m['b3_clause_linking']}.",
             f"Retriever gold coverage (test): {cov}", "",
             f"WARNING: only {n_test} evaluable test queries; CIs are wide, treat as pilot.", "",
             "| System | n | clusters | EM % | F1 % [95% CI] | Stale (n) | Hist. err (n) | "
             "Lookup % | Fresh lookup % | Unnec. fresh (n) | p95 ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["reports"]:
        c, ci = r["raw_counts"], r["ci95"]["token_f1_pct"]
        lines.append(
            f"| {r['system']} | {r['n_evaluable']} | {r['n_clusters']} | {r['exact_match_pct']:.1f} | "
            f"{r['token_f1_pct']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | {r['stale_answer_rate_pct']:.1f} ({c['stale']}) | "
            f"{r['historical_error_rate_pct']:.1f} ({c['hist']}) | {r['lookup_rate_pct']:.1f} | "
            f"{r['fresh_lookup_rate_pct']:.1f} | {r['unnecessary_fresh_lookup_rate_pct']:.1f} "
            f"({c['unnec_fresh']}) | {r['latency_e2e_p95_ms']:.2f} |")
    lines += ["", f"Excluded from test scoring: {res['reports'][0]['excluded_count']} records", "",
              "## tau table (validation)", "", "| tau | F1 % | fresh lookup % |", "|---|---|---|"]
    lines += [f"| {t['tau']} | {t['token_f1_pct']:.1f} | {t['fresh_lookup_rate_pct']:.1f} |" for t in res["tau_table"]]
    return "\n".join(lines) + "\n"


def run(data_dir, retriever, generator, out_dir, n_bootstrap=1000, seed=0, meta=None):
    with open(os.path.join(data_dir, "pilot_handbook_dataset.json"), encoding="utf-8") as fh:
        records = json.load(fh)
    with open(os.path.join(data_dir, "diff_log.json"), encoding="utf-8") as fh:
        diff_log = json.load(fh)
    validate_dataset(records)
    validate_diff_log(diff_log)
    check_dataset_vs_diff_log(records, diff_log)

    static = V0ProxyAnswerer(retriever, generator)
    make_router = lambda tau: ChangeAwareRouterB3(retriever, generator, static, diff_log, tau)
    val = [r for r in records if r.get("split") == "val"]
    tau, tau_table = tune_tau(make_router, val, diff_log)

    systems = [StaticB1(retriever, generator), VersionAwareRAGB2(retriever, generator), make_router(tau)]
    reports = [run_evaluation(s, records, "test", n_bootstrap, seed) for s in systems]
    result = {
        "meta": dict(meta or {}, tau_selected_on_validation=tau, seed=seed, n_bootstrap=n_bootstrap,
                     static_answerer="v0_proxy_rag (PROXY, retrieves configured top-k passages)",
                     b3_clause_linking="oracle (clause_id taken from the dataset)"),
        "tau_table": tau_table,
        "retriever_gold_coverage_test": retriever_gold_coverage(
            retriever, [r for r in records if r.get("split") == "test"]),
        "reports": reports,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=str)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(render_markdown(result))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    ap.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--generator", choices=["extractive", "api", "hf"], default="extractive")
    ap.add_argument("--model")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.generator in ("api", "hf") and not a.model:
        ap.error("--model is required for --generator api/hf")

    corpora = load_corpora(a.corpus_dir)
    retriever = (BM25Retriever(corpora, top_k=a.top_k) if a.retriever == "bm25"
                 else DenseRetriever(corpora, top_k=a.top_k, model_name=a.dense_model))
    if a.generator == "extractive":
        generator = ExtractiveGenerator()
    elif a.generator == "api":
        generator = OpenAICompatibleGenerator(a.model, base_url=a.base_url)
    else:
        generator = HFGenerator(a.model)
    meta = {"retriever": retriever.name, "generator": generator.name, "top_k": a.top_k,
            "corpus_chunks": {v: len(d) for v, d in corpora.items()}}
    res = run(a.data_dir, retriever, generator, a.out_dir, a.n_bootstrap, a.seed, meta)
    print(render_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())


