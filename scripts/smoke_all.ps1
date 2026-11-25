# 2-epoch smoke test of every method before the real queue. Outputs go to runs_smoke/ and results_smoke/.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".venv\Scripts\python.exe"
& $py -c "import sys; sys.path.insert(0,'src'); from rcwaa.data.gtsrb import index_training_set as i; from rcwaa.data.datasets import decoded_cache as d; import time; t=time.time(); d(__import__('pathlib').Path('data'), i('data')); print('cache ready', time.time()-t)"
& $py -u scripts\diagnose.py runs_smoke\baseline_noaug --data-root data --out results_smoke\phase2
$ref = "augment.safeguard.reference_file=results_smoke/phase2/probe_clean_curve.json"
$ini = "augment.controller.init_error_file=results_smoke/phase2/cell_error_probe_seen.npy"
foreach ($c in "fixed", "augmix", "rcwaa", "abl_no_class", "abl_no_safeguard") {
  & $py -u scripts\train.py --config "configs\$c.yaml" --seed 0 --output-dir runs_smoke --overwrite --set train.epochs=2 $ref
  if ($LASTEXITCODE -ne 0) { throw "smoke $c failed" }
}
& $py -u scripts\train.py --config configs\abl_no_adapt.yaml --seed 0 --output-dir runs_smoke --overwrite --set train.epochs=2 $ref $ini
if ($LASTEXITCODE -ne 0) { throw "smoke abl_no_adapt failed" }
"SMOKE OK"
