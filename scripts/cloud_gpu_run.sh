#!/usr/bin/env bash
# End-to-end StarCoder2-7B QLoRA run for a Linux CUDA GPU (>=16 GB VRAM, e.g. T4/A10/L4/A100).
# Usage: upload the codecoach-ai folder, then:  bash scripts/cloud_gpu_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi
python -m pip install -U pip
pip install -r requirements.txt bitsandbytes
export PYTHONPATH=src

# 1. Data (regenerate from real Vietnam admin data, then build + tokenize)
python scripts/generate_vietnamese_data.py
python scripts/generate_geo_data.py
python -m codecoach.data.build_dataset --config configs/data.yaml
python -m codecoach.data.tokenize_dataset --model-config configs/model.yaml --processed-dir data/processed

# 2. Train QLoRA adapter (StarCoder2-7B, 4-bit)
python -m codecoach.training.train \
  --model-config configs/model.yaml --lora-config configs/lora.yaml --training-config configs/training.yaml

# 3. Merge adapter into full weights
python -m codecoach.training.merge_adapter \
  --base-model bigcode/starcoder2-7b \
  --adapter-dir outputs/starcoder2-codecoach \
  --output-dir outputs/starcoder2-codecoach-merged

# 4. Serve
CODECOACH_MODEL_PATH=outputs/starcoder2-codecoach-merged \
  uvicorn codecoach.inference.serve:app --host 0.0.0.0 --port 8000
