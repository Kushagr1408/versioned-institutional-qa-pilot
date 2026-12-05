# Edition selection for versioned institutional question answering (pilot study)

Code, dataset annotations and saved outputs for the paper
**"Comparing Edition-Selection Rules for Versioned Institutional Question Answering: A Pilot Study"**
(Shubham Kumar Bhagat, Kushagr Singh, Nitish Chandok - Galgotias University, 2026).

> **Read this first.** This is a *small pilot*: 20 scored questions, 8 test clauses, one university, one
> language model, two runs of the same setup. It shows how the three rules behave on this data. It does **not**
> show that one rule is better in general.

## What the study is about

A university handbook changes from one edition to the next. When a student asks a question, which edition
should the retrieval system search? Three simple rules are compared (same BM25 retrieval, same top-3 passages,
same generator for all three):

| Rule | How it picks the edition |
|---|---|
| **B1** | Always the old edition (v0, 2024-25). |
| **B2** | By the year of the question: v0 up to 2025, v1 (2026-27) from 2026. |
| **B3** | Oracle-assisted: for questions from 2026 on, v1 only if the dataset marks the clause as modified; otherwise v0. The clause ID and the "modified" label come from the dataset, so B3 does **not** detect changes by itself. |

## Main result (test split, 12 questions in 8 clause clusters, tau = 0)

Corrected Token F1 (%) with 95% cluster-bootstrap intervals. These are the numbers in the paper's Tables III and IV.

| System | Run 1 F1 [95% CI] | Run 2 F1 [95% CI] | Chose v1 | Stale | Unnecessary v1 |
|---|---|---|---|---|---|
| B1 always v0 | 38.8 [20.8, 56.8] | 38.2 [17.6, 61.0] | 0/12 | 3 | 0 |
| B2 by year | 63.4 [46.8, 80.5] | 61.8 [46.6, 77.1] | 7/12 | 0 | 4 |
| B3 oracle-assisted | 55.4 [45.3, 70.7] | 55.1 [44.7, 70.7] | 3/12 | 0 | 0 |

Exact match is 0.0-8.3% everywhere, so Token F1 is the more useful number. Paired differences in F1, in
percentage points, with exploratory paired cluster-bootstrap intervals (8 clusters, 1,000 resamples, seed 0):

| Difference | Run 1 | Run 2 |
|---|---|---|
| B2 - B3 | +7.92 [-4.07, +16.76] | +6.67 [-4.67, +15.07] |
| B3 - B1 | +16.62 [+3.65, +36.70] | +16.89 [+0.58, +39.78] |
| B2 - B1 | +24.54 [+10.18, +42.82] | +23.57 [+6.09, +46.64] |

B2 versus B3 is unresolved (both intervals contain zero). The two intervals against B1 lie above zero, but with
only eight clusters they are exploratory, not a significance test. P95 latency (4.7-6.2 s) is noisy and supports
no speed claim.

## What is NOT in this repository

* **The handbook PDFs and any text extracted from them** (`corpus/corpus_v0.jsonl`, `corpus/corpus_v1.jsonl`).
  The handbooks belong to Galgotias University. Their SHA-256 hashes are kept in `MANIFEST.txt` so you can check
  a rebuilt corpus (see below).
* **API keys.** The scripts read `OPENAI_API_KEY` from the environment. Never put a key in a file.

`pilot_data/` does contain short verbatim handbook excerpts (gold answers and clause texts) so that the
reported results can be checked. They remain the university's property.

## Folder layout

```
README.md  LICENSE  requirements.txt  MANIFEST.txt  README.txt (original release notes)
.gitignore  .gitattributes  manifest_tool.py

pilot_data/                  pilot_handbook_dataset.json (23 query records), diff_log.json (clause change log),
                             dataset_evidence.json (clause texts + gold spans)
corpus/                      extraction_report.json only (handbook text is not distributed)
results_final_llm_run1/      results.json, results.md, paper_tables.md   <- saved outputs of Run 1
results_final_llm_run2/      same for Run 2
normalizer_audit/            rescoring of the saved predictions with the corrected normalizer
validation_cache_audit/      cached validation tau sweep (val_tau_sweep.csv, val_predictions.csv, ...)
corrected_test_metrics.csv   corrected test F1/EM per run and system
fig1_all_metrics.*  fig2_validation_tau_sweep.pdf  fig3_test_f1_ci.pdf

build_corpus.py  build_diff_log.py  components.py  evaluate_baselines.py  run_baselines.py
validation_cache_sweep.py  rescore_punctuation_audit.py  paired_bootstrap.py
generate_paper_tables.py  generate_graphs.py  check_api.py  RUN_LLM_FINAL_SCRUBBED.ps1
```

## Quick checks (no API key, no handbook PDFs needed)

Do these in a scratch copy of the repository: `generate_graphs.py` overwrites `fig1_all_metrics.*`, and
`generate_paper_tables.py` writes a new file.

```
pip install -r requirements.txt

# 1. Are all files exactly as released? (corpus files show as NOT DISTRIBUTED - that is expected)
python manifest_tool.py verify

# 2. Regenerate the tables from the saved JSON (identical to paper_tables.md apart from line endings)
python generate_paper_tables.py --data pilot_data/pilot_handbook_dataset.json --diff pilot_data/diff_log.json --results results_final_llm_run1/results.json --out check_tables_run1.md

# 3. Rescore the saved predictions with the corrected normalizer, then the paired bootstrap
python rescore_punctuation_audit.py --results results_final_llm_run1/results.json results_final_llm_run2/results.json --out-dir normalizer_audit_check
python paired_bootstrap.py --details normalizer_audit_check/normalizer_rescore_details.csv
```

## Rebuilding the corpus and re-running the LLM (needs PDFs and an API key)

1. Download the two handbooks from the university website. Links as recorded during data collection (the
   university may move or replace these files):
   * 2024-25: `https://www.galgotiasuniversity.edu.in/public/pdfs/Hand-Book-2024-25%2813th-September-2024%29Updated.pdf`
   * 2026-27: `https://www.galgotiasuniversity.edu.in/public/uploads/media/NurqOlFSCg6EZdah90R9vyYUlAy0ghsHgjx2wltc.pdf`

   The authors' local copies have 89 pages (v0) and 86 pages (v1), as in the paper, and these SHA-256 hashes:
   * v0: `7d83796e1698a4bd95b954ef7b446e7345233065239fd14cc11acdfbcf89cde3`
   * v1: `7a9b57359c70a4f5632881838fd53c49cdccec548bad87673c94408c5ea7012a`

   If your download hashes differently, text extraction may differ slightly.
2. `python build_corpus.py <pdf_v0> <pdf_v1> corpus`. The paper reports 634 v0 and 597 v1 chunks. Compare your
   corpus hashes with `MANIFEST.txt`; a different PDF-library version can change the bytes.
3. Set your own key and run `RUN_LLM_FINAL_SCRUBBED.ps1` (Windows PowerShell), or run the equivalent commands:
   `python run_baselines.py --data-dir pilot_data --corpus-dir corpus --out-dir <new folder> --retriever bm25 --generator api --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-120b --top-k 3`.
   The PowerShell script refuses to overwrite existing result folders.

A fresh run will not reproduce the saved numbers exactly: temperature is 0, but the hosted model still varies
between calls (about 2.6-2.9 percentage points in F1 on identical routing in our validation repeats), and a hosted
model can be changed or retired by the provider. The saved `results.json` files are the record of what was
reported.

## Which numbers are which

Two scorings exist on purpose. After the runs, a punctuation problem was found in the answer normalizer (a
sentence-final period was kept, so "75%." did not match "75%"). The saved predictions were rescored with the
corrected normalizer. Exact match, routing counts and latency did not change; Token F1 did.

| Quantity | `results.json` / `paper_tables.md` (original scoring) | Paper (corrected scoring) |
|---|---|---|
| Run 1 test F1, B1 / B2 / B3 | 35.2 / 57.8 / 49.7 | 38.8 / 63.4 / 55.4 |
| Run 2 test F1, B1 / B2 / B3 | 34.7 / 56.3 / 49.3 | 38.2 / 61.8 / 55.1 |
| Validation tau = 0 / 1 / inf, F1 | Run 1: 58.1 / 55.3 / 49.0 and Run 2: 57.5 / 54.8 / 51.2 (`tau_table`, live runs) | tau = 0: 59.6, 62.5, 62.5 (mean 61.5); tau = inf: 53.0, 55.9, 55.9 (mean 54.9); from the cached 3-repeat sweep |

* In the live runs, tau = 0 and tau = 1 route identically, yet their F1 differs by about 2.7-2.8 points. That is
  generator noise, and it is why the **cached** validation sweep was added: with the same prompt and passages the
  cached answer is reused, so tau = 0 and tau = 1 tie exactly and the tie-break picks tau = 0.
* The corrected values are in `normalizer_audit/` and `corrected_test_metrics.csv`. The original
  `results.json` files are kept untouched; their SHA-256 hashes are in `MANIFEST.txt`.
* With tau = 0 the modified flag alone decides, because the change magnitude is never negative.

## Known limitations and caveats

* B3 uses oracle clause IDs and modified labels; this is not an end-to-end change detector.
* Eight test clusters, so intervals are wide. The validation set has only two scored modified clauses, both with
  change magnitude 1.0, so tau = 0 and tau = 1 cannot be told apart.
* Run 1 and Run 2 are repeats of one setup, not independent replicates.
* Figure 1 values in `generate_graphs.py` are typed in from the locked result tables (not parsed from
  `results.json`). They were compared with the saved per-query results in Dec 2026 and match.
* `GU_LOAD_01` is marked non-evaluable and excluded from threshold selection. See `README.txt` for the
  exclusion-history note.
* The Python environment of the original runs was not recorded. `requirements.txt` lists version *ranges*; the
  exact versions installed at packaging time are in its last lines and are not a record of the original runs.
* A few text files begin with a UTF-8 byte-order mark (written by Windows PowerShell). That is harmless and is
  kept so the hashes match. `.gitattributes` switches off Git's line-ending conversion for the same reason.

## Release notes

* `check_api.py`, `generate_paper_tables.py` (both called by `RUN_LLM_FINAL_SCRUBBED.ps1`) and
  `rescore_punctuation_audit.py` existed in the project but were not in the first `MANIFEST.txt`. They were added
  to this repository and the manifest was extended. All earlier manifest lines are unchanged.
* `rescore_punctuation_audit.py`: only a personal path in its usage text and one error message were removed;
  the code is unchanged.
* `corpus/extraction_report.json` records the paths of the PDFs on the machine where the corpus was built;
  these paths are not meaningful elsewhere.

## AI assistance

Parts of the code, analysis scripts and the manuscript were developed with assistance from AI tools (Claude, by
Anthropic).
The authors checked the results and take responsibility for the work.

## Citation

The manuscript is under preparation. Until it is published, please cite the repository:

```
@misc{bhagat2026edition,
  title  = {Comparing Edition-Selection Rules for Versioned Institutional Question Answering: A Pilot Study},
  author = {Bhagat, Shubham Kumar and Singh, Kushagr and Chandok, Nitish},
  year   = {2026},
  note   = {Code and data: https://github.com/Kushagr1408/versioned-institutional-qa-pilot}
}
```

## License

Code: MIT (see `LICENSE`). Handbook excerpts: property of Galgotias University.
