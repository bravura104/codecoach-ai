param(
    [string]$BaseModel = "bigcode/starcoder2-7b",
    [string]$AdapterDir = "outputs/starcoder2-codecoach",
    [string]$OutputDir = "outputs/starcoder2-codecoach-merged"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python -m codecoach.training.merge_adapter `
    --base-model $BaseModel `
    --adapter-dir $AdapterDir `
    --output-dir $OutputDir
