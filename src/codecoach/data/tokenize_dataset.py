"""Tokenize the unified train/val JSONL files and pack them into an Arrow dataset
ready for `Trainer`. Prompt tokens are masked out of the loss (label = -100) so the
model is only trained to predict the response, not to reproduce the instruction.

Run:
    python -m codecoach.data.tokenize_dataset --model-config configs/model.yaml \
        --processed-dir data/processed
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer


def _tokenize_example(example: dict, tokenizer, max_seq_len: int) -> dict:
    prompt_ids = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(example["text"], add_special_tokens=False)["input_ids"]
    full_ids = full_ids[:max_seq_len]

    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
        if len(full_ids) < max_seq_len:
            full_ids = full_ids + [eos_id]

    labels = list(full_ids)
    prompt_len = min(len(prompt_ids), len(labels))
    for i in range(prompt_len):
        labels[i] = -100

    attention_mask = [1] * len(full_ids)
    return {"input_ids": full_ids, "attention_mask": attention_mask, "labels": labels}


def tokenize_dataset(model_config_path: str, processed_dir: str) -> DatasetDict:
    model_config = yaml.safe_load(Path(model_config_path).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["tokenizer"], trust_remote_code=model_config.get("trust_remote_code", False)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_seq_len = int(model_config.get("max_seq_len", 2048))
    processed_dir_path = Path(processed_dir)

    raw = load_dataset(
        "json",
        data_files={
            "train": str(processed_dir_path / "train.jsonl"),
            "validation": str(processed_dir_path / "val.jsonl"),
        },
    )

    tokenized = raw.map(
        lambda ex: _tokenize_example(ex, tokenizer, max_seq_len),
        remove_columns=raw["train"].column_names,
        desc="Tokenizing",
    )

    out_dir = processed_dir_path / "tokenized"
    tokenized.save_to_disk(str(out_dir))
    print(f"Saved tokenized dataset to {out_dir}")
    return tokenized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()
    tokenize_dataset(args.model_config, args.processed_dir)


if __name__ == "__main__":
    main()
