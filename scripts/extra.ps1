# Post-Phase-7 extra experiments (validation only, test untouched).
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".venv\Scripts\python.exe"
& $py -u scripts\eval_unseen.py --data-root data --runs runs --out results\extra_unseen_val
"=== UNSEEN DONE"
# Safeguard stress test: high corruption budget (rho = 0.9), equal for fixed and RC-WAA.
foreach ($c in "x_fixed_rho09", "x_rcwaa_rho09", "x_rcwaa_rho09_nosafe") {
  foreach ($s in 0, 1, 2) {
    "=== $c seed $s $(Get-Date -Format s)"
    & $py -u scripts\train.py --config "configs\$c.yaml" --seed $s --output-dir runs_extra --overwrite
  }
}
& $py scripts\aggregate_runs.py runs_extra\x_fixed_rho09 runs_extra\x_rcwaa_rho09 runs_extra\x_rcwaa_rho09_nosafe --out results\extra_safeguard_rho09
"EXTRA DONE"
