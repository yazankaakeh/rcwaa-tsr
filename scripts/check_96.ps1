# Pre-registered sensitivity check (D-006): baseline at 96x96, 3 seeds, val only.
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".venv\Scripts\python.exe"
foreach ($s in 0, 1, 2) {
  & $py -u scripts\train.py --config configs\baseline.yaml --seed $s --output-dir runs_96 --overwrite --set data.img_size=96
}
& $py scripts\aggregate_runs.py runs\baseline_noaug runs_96\baseline_noaug --out results\check_96px
"CHECK96 DONE"
