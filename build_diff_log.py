"""build_diff_log.py - tokenizer and dataset/diff-log consistency checks."""
import re


def tokenize(text):
    # numbers like 2.5 or 75 stay whole tokens, words are lowercased
    if not text:
        return []
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower())


def check_dataset_vs_diff_log(records, diff_log):
    """Every evaluable record must point to a known clause, and its
    clause_changed flag must agree with the diff log."""
    for r in records:
        if not r.get("evaluable", True):
            continue
        cid = r["clause_id"]
        if cid not in diff_log:
            raise ValueError(f"{r['query_id']}: clause '{cid}' missing from diff_log")
        if bool(r["clause_changed"]) != bool(diff_log[cid]["is_modified"]):
            raise ValueError(f"{r['query_id']}: clause_changed disagrees with diff_log for '{cid}'")
    return True
