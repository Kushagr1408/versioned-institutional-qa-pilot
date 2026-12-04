# Usage (PowerShell, inside the extracted project folder):
#   python -m pip install -r requirements.txt
if (-not $env:OPENAI_API_KEY) { throw "Set $env:OPENAI_API_KEY before running." }
#   .\RUN_LLM.ps1
# Runs the SAME config twice into separate folders. Refuses to overwrite an existing run.
$BASE_URL = "https://api.groq.com/openai/v1"
$MODEL    = "openai/gpt-oss-120b"     # llama-3.3-70b-versatile was SHUT DOWN 2026-08-16 (console.groq.com/docs/deprecations). Re-check this page before running.

if (-not $env:OPENAI_API_KEY) { Write-Error "OPENAI_API_KEY is not set"; exit 1 }
# Preflight ALL output folders and log files before starting either run.
# This prevents run1 from starting if run2 already exists, and prevents log overwrite.
foreach ($path in "results_final_llm_run1", "results_final_llm_run2", "results_final_llm_run1.log", "results_final_llm_run2.log") {
  if (Test-Path $path) { Write-Error "$path already exists - not overwriting. Move/rename it first."; exit 1 }
}
python check_api.py --base-url $BASE_URL --model $MODEL
if ($LASTEXITCODE -ne 0) { Write-Error "API/model check failed - not starting the benchmark"; exit 1 }
foreach ($run in "results_final_llm_run1", "results_final_llm_run2") {
  python run_baselines.py --data-dir pilot_data --corpus-dir corpus --out-dir $run `
    --retriever bm25 --generator api --base-url $BASE_URL --model $MODEL --top-k 3 2>&1 | Tee-Object -FilePath "$run.log"
  if ($LASTEXITCODE -ne 0) { Write-Error "$run failed - see $run.log"; exit 1 }
  python generate_paper_tables.py --data pilot_data\pilot_handbook_dataset.json --diff pilot_data\diff_log.json `
    --results "$run\results.json" --out "$run\paper_tables.md"
  if ($LASTEXITCODE -ne 0) { Write-Error "Table generation for $run failed - results must be reviewed"; exit 1 }
}


