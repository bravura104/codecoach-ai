"""Merge a trained LoRA adapter into the base model weights, producing a
standalone checkpoint that can be deployed without PEFT at inference time.

Run:
    python -m codecoach.training.merge_adapter \
        --base-model bigcode/starcoder2-7b \
        --adapter-dir outputs/starcoder2-codecoach \
        --output-dir outputs/starcoder2-codecoach-merged
"""
from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_adapter(base_model: str, adapter_dir: str, output_dir: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, adapter_dir)
    merged = merged.merge_and_unload()

    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Merged model saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    merge_adapter(args.base_model, args.adapter_dir, args.output_dir)


if __name__ == "__main__":
    main()
