#!/usr/bin/env python3
r"""Validation-only tau sweep with CACHED generations (read-only on project/result files).

Why: tune_tau regenerates every answer at every tau. tau=0 and tau=1 route identically on
validation, so their different saved F1 can only come from generator variation. Here every
unique (query, retrieved passages) prompt is generated once per repeat and reused for all tau,
and the sweep is scored with BOTH the historical and the corrected normalizer.

It uses the project's own ChangeAwareRouterB3, V0ProxyAnswerer and tune_tau unchanged. The
normalizer is swapped in memory only; no project file is modified. Test records are never touched.

DEFAULT = DRY RUN (no API calls): prints routing per tau and how many API calls a live run needs.
Add --live to really call the API (needs the same API key/env you used for the benchmark).

Example (PowerShell, from the project folder):
  python .\validation_cache_sweep.py --data-dir <data> --corpus-dir <corpus> `
      --out-dir .\validation_cache_audit --model openai/gpt-oss-120b --base-url <same as before>
"""
import argparse, csv, hashlib, json, os, re, sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.getcwd())

import evaluate_baselines as eb
from build_corpus import load_corpora
from build_diff_log import check_dataset_vs_diff_log
from components import BM25Retriever, OpenAICompatibleGenerator, V0ProxyAnswerer


def corrected_normalize(text):
    text = (text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"(?<!\d)\.|(?<=\d)\.(?!\d)", " ", text)  # keep periods only between digits
    text = re.sub(r"[^\w.%]+", " ", text)
    return " ".join(text.split())


ORIG_NORMALIZE = eb._normalize


@contextmanager
def use_normalizer(fn):
    eb._normalize = fn
    try:
        yield
    finally:
        eb._normalize = ORIG_NORMALIZE


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CachingGenerator:
    """Same prompt (query + passages) -> same answer within a repeat."""

    def __init__(self, inner, dry):
        self.inner, self.dry = inner, dry
        self.samples, self.meta, self.idx = {}, {}, 0

    @staticmethod
    def key(query_text, passages):
        blob = json.dumps([query_text, passages], ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def generate(self, query_text, passages):
        k = self.key(query_text, passages)
        s = self.samples.setdefault(k, [])
        self.meta.setdefault(k, {"query_text": query_text, "n_passages": len(passages)})
        while len(s) <= self.idx:
            s.append("[DRY RUN]" if self.dry else self.inner.generate(query_text, passages))
        return s[self.idx]


def sweep(records_val, diff_log, retriever, gen, idx):
    """Run the project's tune_tau under old and corrected normalizers; collect per-query rows."""
    gen.idx = idx
    static = V0ProxyAnswerer(retriever, gen)
    make_router = lambda tau: eb.ChangeAwareRouterB3(retriever, gen, static, diff_log, tau)
    evaluable = [r for r in records_val if r.get("evaluable", True)]
    out = {}
    for label, fn in (("old", ORIG_NORMALIZE), ("corrected", corrected_normalize)):
        with use_normalizer(fn):
            best, table = eb.tune_tau(make_router, records_val, diff_log)
            rows = []
            for t in table:
                router = make_router(t["tau"])
                for r in evaluable:
                    res = router.predict(r["query_text"], r["query_year"], clause_id=r["clause_id"])
                    fl = eb._flags(r, res)
                    rows.append({"repeat": idx, "normalizer": label, "tau": t["tau"],
                                 "query_id": r["query_id"], "clause_id": r["clause_id"],
                                 "version_served": res["version_served"], "fresh": fl["fresh"],
                                 "f1_pct": fl["f1"] * 100, "em": fl["em"], "stale": fl["stale"],
                                 "prediction": res["prediction"], "gold_answer": r["gold_answer"]})
        out[label] = {"selected_tau": best, "table": table, "rows": rows}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3, help="independent generation repeats (live only)")
    ap.add_argument("--live", action="store_true", help="really call the API (default: dry run)")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"ERROR: {out_dir} exists and is not empty; choose a new folder.", file=sys.stderr)
        return 2
    ds_path = Path(a.data_dir) / "pilot_handbook_dataset.json"
    dl_path = Path(a.data_dir) / "diff_log.json"
    records = json.loads(ds_path.read_text(encoding="utf-8"))
    diff_log = json.loads(dl_path.read_text(encoding="utf-8"))
    eb.validate_dataset(records); eb.validate_diff_log(diff_log)
    check_dataset_vs_diff_log(records, diff_log)
    val = [r for r in records if r.get("split") == "val"]
    evaluable = [r for r in val if r.get("evaluable", True)]
    retriever = BM25Retriever(load_corpora(a.corpus_dir), top_k=a.top_k)

    # ---- dry planning pass (no API) ----
    plan_gen = CachingGenerator(None, dry=True)
    plan = sweep(val, diff_log, retriever, plan_gen, 0)
    n_unique = len(plan_gen.samples)
    print("VALIDATION-ONLY tau SWEEP (cached generations)")
    print(f"validation records={len(val)}  evaluable={len(evaluable)}  test records touched=0")
    print(f"tau grid: {[t['tau'] for t in plan['corrected']['table']]}")
    print("routing per tau (version served per evaluable query):")
    for t in plan["corrected"]["table"]:
        routes = [r["version_served"] for r in plan["corrected"]["rows"] if r["tau"] == t["tau"]]
        print(f"  tau={t['tau']}: {routes}  fresh%={t['fresh_lookup_rate_pct']:.1f}")
    print(f"unique prompts per repeat = {n_unique}; live API calls = {n_unique} x repeats({a.repeats}) = {n_unique * a.repeats}")
    if not a.live:
        print("\nDRY RUN ONLY: no API calls, nothing written. Re-run with --live to generate.")
        return 0

    # ---- live ----
    gen = CachingGenerator(OpenAICompatibleGenerator(a.model, base_url=a.base_url), dry=False)
    results = []
    for rep in range(a.repeats):
        print(f"\n=== repeat {rep} ===")
        res = sweep(val, diff_log, retriever, gen, rep)
        results.append(res)
        for label in ("old", "corrected"):
            print(f" [{label} normalizer] selected tau = {res[label]['selected_tau']}")
            for t in res[label]["table"]:
                print(f"   tau={t['tau']}: F1={t['token_f1_pct']:.2f}  fresh%={t['fresh_lookup_rate_pct']:.1f}")

    # sanity: identical routing must give identical F1 within a repeat
    for rep, res in enumerate(results):
        tb = {t["tau"]: t for t in res["corrected"]["table"]}
        if 0.0 in tb and 1.0 in tb and abs(tb[0.0]["token_f1_pct"] - tb[1.0]["token_f1_pct"]) > 1e-9:
            print(f"WARNING repeat {rep}: tau=0 and tau=1 differ although routing should match; inspect rows.")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for res in results for lab in ("old", "corrected") for r in res[lab]["rows"]]
    with (out_dir / "val_predictions.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (out_dir / "val_tau_sweep.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["repeat", "normalizer", "tau", "token_f1_pct", "fresh_lookup_rate_pct", "selected"])
        for rep, res in enumerate(results):
            for lab in ("old", "corrected"):
                for t in res[lab]["table"]:
                    w.writerow([rep, lab, t["tau"], t["token_f1_pct"], t["fresh_lookup_rate_pct"],
                                t["tau"] == res[lab]["selected_tau"]])
    (out_dir / "val_cache.json").write_text(json.dumps(
        {k: {"meta": gen.meta[k], "samples": v} for k, v in gen.samples.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    prov = {"model": a.model, "base_url": a.base_url, "top_k": a.top_k, "repeats": a.repeats,
            "temperature": getattr(gen.inner, "temperature", None),
            "sha256": {p.name: sha256(p) for p in [ds_path, dl_path, Path(eb.__file__)]},
            "selected_tau": [{"repeat": i, "old": r["old"]["selected_tau"], "corrected": r["corrected"]["selected_tau"]}
                             for i, r in enumerate(results)]}
    (out_dir / "val_provenance.json").write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote val_predictions.csv, val_tau_sweep.csv, val_cache.json, val_provenance.json to {out_dir.resolve()}")
    print("DECISION: if corrected selected tau == 0.0 in every repeat, existing test predictions stay valid (rescore only).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
