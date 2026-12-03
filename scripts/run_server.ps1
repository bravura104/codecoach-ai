param(
    [string]$ModelPath = "outputs/starcoder2-codecoach-merged",
    [string]$AdapterPath = "",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$env:CODECOACH_MODEL_PATH = $ModelPath
$env:CODECOACH_ADAPTER_PATH = $AdapterPath

uvicorn codecoach.inference.serve:app --host 0.0.0.0 --port $Port
