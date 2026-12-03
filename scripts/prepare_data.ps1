param()
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "==> Building unified dataset from data/raw/<language>/*.jsonl"
python -m codecoach.data.build_dataset --config configs/data.yaml

Write-Host "==> Tokenizing + packing dataset"
python -m codecoach.data.tokenize_dataset --model-config configs/model.yaml --processed-dir data/processed

Write-Host "==> Done. Tokenized dataset at data/processed/tokenized"
