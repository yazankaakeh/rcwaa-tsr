# Waits for the Phase 1-6 queue, then runs the single Phase 7 test evaluation.
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Select-String -Path logs\run_all_96.out -Pattern 'ALL DONE' -Quiet)) { Start-Sleep 30 }
$env:RCWAA_FINAL_EVAL = "1"
& .venv\Scripts\python.exe -u scripts\final_eval.py --data-root data --runs runs --out results\phase7_test
"PHASE7 DONE"
