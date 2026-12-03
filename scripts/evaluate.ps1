param(
    [string]$ModelDir = "outputs/starcoder2-codecoach-merged",
    [string]$ValFile = "data/processed/val.jsonl"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python -m codecoach.eval.harness --model-dir $ModelDir --val-file $ValFile --mode heuristic
