# Full Phase 1-6 queue on the local GPU (val only; test stays locked until Phase 7).
# Resumable: completed runs are skipped, incomplete ones are resumed.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".venv\Scripts\python.exe"
$seeds = 0, 1, 2

function Run($cfg, $seed) {
  $exp = (Select-String -Path "configs\$cfg.yaml" -Pattern '^experiment:\s*(\S+)').Matches[0].Groups[1].Value
  $done = Get-ChildItem "runs\$exp\seed${seed}__*\summary.json" -ErrorAction SilentlyContinue
  if ($done) { "skip $cfg seed $seed"; return }
  $part = Get-ChildItem "runs\$exp\seed${seed}__*\last.pt" -ErrorAction SilentlyContinue
  "=== $cfg seed $seed  $(Get-Date -Format s)"
  if ($part) { & $py -u scripts\train.py --resume $part[0].DirectoryName }
  else {
    $old = Get-ChildItem "runs\$exp\seed${seed}__*" -Directory -ErrorAction SilentlyContinue
    if ($old) { & $py -u scripts\train.py --config "configs\$cfg.yaml" --seed $seed --overwrite }
    else { & $py -u scripts\train.py --config "configs\$cfg.yaml" --seed $seed }
  }
}

# Phase 1
foreach ($s in $seeds) { Run baseline $s }
# Phase 2 (safeguard reference + fixed-allocation init come from here)
if (-not (Test-Path results\phase2_diagnosis\probe_clean_curve.json)) {
  & $py -u scripts\diagnose.py runs\baseline_noaug --data-root data --out results\phase2_diagnosis
}
# Phase 5 comparison, then Phase 6 ablations
foreach ($c in "fixed", "rcwaa", "augmix") { foreach ($s in $seeds) { Run $c $s } }
foreach ($c in "abl_no_class", "abl_no_adapt", "abl_no_safeguard") { foreach ($s in $seeds) { Run $c $s } }

& $py scripts\aggregate_runs.py runs\baseline_noaug runs\fixed_prob runs\augmix runs\rcwaa --out results\phase5_comparison
& $py scripts\aggregate_runs.py runs\rcwaa runs\abl_no_class runs\abl_no_adapt runs\abl_no_safeguard --out results\phase6_ablations
"ALL DONE $(Get-Date -Format s)"
