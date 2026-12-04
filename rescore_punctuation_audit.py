#!/usr/bin/env python3
r"""Read-only rescoring audit for punctuation normalization in saved result JSONs.

It re-scores saved per-query prediction/gold pairs with the historical normalizer
and a corrected normalizer that strips non-decimal periods while preserving
periods between digits (e.g., 7.5 and 40.25%). It never modifies input JSONs.

Example (PowerShell):
  python .\rescore_punctuation_audit.py `
      --results .\results_final_llm_run1\results.json .\results_final_llm_run2\results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from collections import Counter
from typing import Any

try:
    import numpy as np
except ImportError:
    print("ERROR: numpy is required (pip install numpy).", file=sys.stderr)
    raise


def old_normalize(text: str | None) -> str:
    """Reproduce the historical normalization in evaluate_baselines.py."""
    text = (text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w.%]+", " ", text)
    return " ".join(text.split())


def corrected_normalize(text: str | None) -> str:
    """Strip sentence/word periods while preserving decimal points between digits."""
    text = (text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Remove periods unless they are directly between digits. This also removes
    # a terminal period after a number (e.g. "score 7.5.") while preserving 7.5.
    text = re.sub(r"(?<!\d)\.|(?<=\d)\.(?!\d)", " ", text)
    # Keep the same treatment of word characters and percent signs as before.
    text = re.sub(r"[^\w.%]+", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str | None, gold: str | None, normalizer) -> float:
    pred_tokens = normalizer(prediction).split()
    gold_tokens = normalizer(gold).split()
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str | None, gold: str | None, normalizer) -> float:
    return 1.0 if normalizer(prediction) == normalizer(gold) else 0.0


def cluster_bootstrap_ci(values: list[float], clusters: list[str], n_boot: int, seed: int) -> list[float]:
    """Mirror the project's recorded cluster bootstrap implementation."""
    if not values:
        return [0.0, 0.0]
    groups: dict[str, list[float]] = {}
    for value, cluster in zip(values, clusters):
        groups.setdefault(str(cluster), []).append(float(value))
    keys = list(groups)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sampled_values = [x for i in pick for x in groups[keys[int(i)]]]
        means.append(float(np.mean(sampled_values)) * 100)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def close(a: float | None, b: float | None, tol: float = 1e-6) -> bool | None:
    if a is None or b is None:
        return None
    return abs(a - b) <= tol


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", required=True, help="One or more saved results.json files")
    parser.add_argument("--out-dir", default=".", help="Folder for new CSV audit outputs; default is current folder")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    total_reports = 0

    print("PUNCTUATION NORMALIZATION AUDIT (READ-ONLY)")
    print("Input result JSONs are read only; only two new CSV files are written.")
    print("Corrected rule preserves periods between digits, including a trailing sentence period after a decimal.")
    print("=" * 92)

    for input_name in args.results:
        path = Path(input_name).resolve()
        if not path.exists():
            print(f"\nERROR: file not found: {path}", file=sys.stderr)
            return 2
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"\nERROR: cannot parse {path}: {exc}", file=sys.stderr)
            return 2

        reports = data.get("reports")
        if not isinstance(reports, list):
            print(f"\nWARNING: no 'reports' list in {path}; skipping.")
            continue

        meta = data.get("meta") or {}
        n_boot = int(meta.get("n_bootstrap", 1000))
        seed = int(meta.get("seed", 0))
        print(f"\nFILE: {path}")
        print(f"Model/config: {meta.get('generator')} | top_k={meta.get('top_k')} | bootstrap={n_boot} | seed={seed}")

        for report in reports:
            per_query = report.get("per_query")
            if not isinstance(per_query, list) or not per_query:
                print(f"  {report.get('system', 'unknown')}: no saved per_query predictions; cannot rescore from this file.")
                continue
            # Ensure saved data contains raw prediction/reference pairs.
            if not all("prediction" in q and "gold_answer" in q for q in per_query):
                print(f"  {report.get('system', 'unknown')}: per_query lacks prediction/gold_answer; cannot rescore.")
                continue

            total_reports += 1
            system = str(report.get("system", "unknown"))
            split = str(report.get("split", "unknown"))
            old_em = [exact_match(q.get("prediction"), q.get("gold_answer"), old_normalize) for q in per_query]
            new_em = [exact_match(q.get("prediction"), q.get("gold_answer"), corrected_normalize) for q in per_query]
            old_f1 = [token_f1(q.get("prediction"), q.get("gold_answer"), old_normalize) for q in per_query]
            new_f1 = [token_f1(q.get("prediction"), q.get("gold_answer"), corrected_normalize) for q in per_query]
            clusters = [str(q.get("clause_id", q.get("query_id", i))) for i, q in enumerate(per_query)]

            old_em_pct = float(np.mean(old_em) * 100)
            new_em_pct = float(np.mean(new_em) * 100)
            old_f1_pct = float(np.mean(old_f1) * 100)
            new_f1_pct = float(np.mean(new_f1) * 100)
            old_ci = cluster_bootstrap_ci(old_f1, clusters, n_boot, seed)
            new_ci = cluster_bootstrap_ci(new_f1, clusters, n_boot, seed)

            saved_em = num(report.get("exact_match_pct"))
            saved_f1 = num(report.get("token_f1_pct"))
            saved_ci_obj = report.get("ci95") or {}
            saved_ci = saved_ci_obj.get("token_f1_pct") if isinstance(saved_ci_obj, dict) else None
            saved_ci_ok = None
            if isinstance(saved_ci, list) and len(saved_ci) >= 2:
                saved_ci_ok = close(num(saved_ci[0]), old_ci[0], tol=0.02) and close(num(saved_ci[1]), old_ci[1], tol=0.02)

            norm_changed = 0
            metric_changed = 0
            saved_row_mismatches = 0
            affected_ids: list[str] = []
            for i, q in enumerate(per_query):
                pred_old = old_normalize(q.get("prediction"))
                gold_old = old_normalize(q.get("gold_answer"))
                pred_new = corrected_normalize(q.get("prediction"))
                gold_new = corrected_normalize(q.get("gold_answer"))
                normalization_changed = (pred_old != pred_new) or (gold_old != gold_new)
                score_changed = (old_em[i] != new_em[i]) or (abs(old_f1[i] - new_f1[i]) > 1e-12)
                if normalization_changed:
                    norm_changed += 1
                if score_changed:
                    metric_changed += 1
                if normalization_changed or score_changed:
                    affected_ids.append(str(q.get("query_id", f"row_{i+1}")))
                saved_q_em = num(q.get("exact_match"))
                saved_q_f1 = num(q.get("token_f1"))
                if saved_q_em is not None and saved_q_em != old_em[i]:
                    saved_row_mismatches += 1
                if saved_q_f1 is not None and round(old_f1[i], 4) != round(saved_q_f1, 4):
                    saved_row_mismatches += 1
                detail_rows.append({
                    "result_file": str(path), "system": system, "split": split,
                    "query_id": q.get("query_id", ""), "clause_id": q.get("clause_id", ""),
                    "old_em": old_em[i], "corrected_em": new_em[i],
                    "old_token_f1_pct": old_f1[i] * 100, "corrected_token_f1_pct": new_f1[i] * 100,
                    "prediction_normalization_changed": normalization_changed,
                    "score_changed": score_changed,
                    "old_normalized_prediction": pred_old,
                    "corrected_normalized_prediction": pred_new,
                    "old_normalized_gold": gold_old,
                    "corrected_normalized_gold": gold_new,
                })

            print(f"\n  {system} | split={split} | n={len(per_query)} | clusters={len(set(clusters))}")
            print(f"    Saved aggregate: EM={saved_em if saved_em is not None else 'N/A'}%; F1={saved_f1 if saved_f1 is not None else 'N/A'}%")
            print(f"    Recomputed with OLD normalizer: EM={old_em_pct:.4f}%; F1={old_f1_pct:.4f}%; F1 CI=[{old_ci[0]:.4f}, {old_ci[1]:.4f}]")
            print(f"    Re-scored with CORRECTED normalizer: EM={new_em_pct:.4f}%; F1={new_f1_pct:.4f}%; F1 CI=[{new_ci[0]:.4f}, {new_ci[1]:.4f}]")
            print(f"    Queries where normalized text changed={norm_changed}/{len(per_query)}; queries where EM/F1 changed={metric_changed}/{len(per_query)}")
            print(f"    Saved per-query score mismatches versus OLD normalizer={saved_row_mismatches}")
            if saved_em is not None and saved_f1 is not None:
                print(f"    Aggregate matches saved old metrics: EM={close(saved_em, old_em_pct, tol=0.02)}; F1={close(saved_f1, old_f1_pct, tol=0.02)}; saved F1 CI matches old recompute (±0.02 pp)={saved_ci_ok}")
            if affected_ids:
                print("    Affected query IDs: " + ", ".join(affected_ids))

            summary_rows.append({
                "result_file": str(path), "system": system, "split": split, "n_queries": len(per_query),
                "n_clusters": len(set(clusters)), "saved_em_pct": saved_em, "old_recomputed_em_pct": old_em_pct,
                "corrected_em_pct": new_em_pct, "saved_f1_pct": saved_f1, "old_recomputed_f1_pct": old_f1_pct,
                "corrected_f1_pct": new_f1_pct, "old_f1_ci95_low": old_ci[0], "old_f1_ci95_high": old_ci[1],
                "corrected_f1_ci95_low": new_ci[0], "corrected_f1_ci95_high": new_ci[1],
                "saved_old_metrics_match": (close(saved_em, old_em_pct, tol=0.02) is True and close(saved_f1, old_f1_pct, tol=0.02) is True),
                "saved_old_ci_match": saved_ci_ok, "normalization_changed_queries": norm_changed,
                "score_changed_queries": metric_changed, "saved_per_query_score_mismatches": saved_row_mismatches,
            })

    if total_reports == 0:
        print("\nNo reports with saved per-query prediction/gold pairs were found. Inspect the result JSON structure first.")
        return 3

    summary_path = out_dir / "normalizer_rescore_summary.csv"
    detail_path = out_dir / "normalizer_rescore_details.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    print("\n" + "=" * 92)
    print("DONE. Original JSON result files were not changed.")
    print(f"Summary CSV: {summary_path}")
    print(f"Per-query details CSV: {detail_path}")
    print("NOTE: this rescoring audits saved TEST predictions. It does not recompute tau_table because per-threshold validation predictions are not saved in tau_table.")
    print("If OLD recomputed metrics do not match the saved metrics, do not label the corrected values final until the mismatch is investigated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
