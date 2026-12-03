param()
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "==> Starting QLoRA fine-tuning (requires NVIDIA GPU + bitsandbytes on Linux/WSL)"
python -m codecoach.training.train `
    --model-config configs/model.yaml `
    --lora-config configs/lora.yaml `
    --training-config configs/training.yaml `
    --dataset-dir data/processed/tokenized
