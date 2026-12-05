# Seeds a clearly-labelled SYNTHETIC demo dataset (if none) and trains price, demand and spike models.
#   .\scripts\windows\train.ps1                       -> demo dataset + models
#   .\scripts\windows\train.ps1 -DatasetId 3 -Task price -Horizons 24,48,168
param([int]$DatasetId = 0, [string]$Task = "price", [int[]]$Horizons = @(24), [string[]]$Algorithms = @("random_forest","xgboost","lightgbm"), [int]$NIter = 4)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "backend")
$py = "..\.venv\Scripts\python.exe"
if ($DatasetId -eq 0) { & $py -m scripts.seed --days 730 --train }
else { & $py -m scripts.train --dataset-id $DatasetId --task $Task --horizons $Horizons --algorithms $Algorithms --n-iter $NIter }
