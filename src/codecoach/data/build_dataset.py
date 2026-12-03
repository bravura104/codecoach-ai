"""Merge per-language raw JSONL instruction data into a unified train/val dataset.

Input:  data/raw/<language>/*.jsonl  with records {"instruction", "input"?, "output"}
Output: data/processed/{train,val}.jsonl with unified prompt/response records.

Run:
    python -m codecoach.data.build_dataset --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

from codecoach.data.prompt_template import format_training_example


def load_language_records(lang_dir: Path) -> list[dict]:
    records = []
    if not lang_dir.exists():
        return records
    for jsonl_path in sorted(lang_dir.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {jsonl_path}:{line_no}: {exc}") from exc
                if "instruction" not in obj or "output" not in obj:
                    raise ValueError(
                        f"{jsonl_path}:{line_no} missing required 'instruction'/'output' fields"
                    )
                records.append(obj)
    return records


def build_dataset(config_path: str) -> tuple[list[dict], list[dict]]:
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    rng = random.Random(config.get("seed", 42))
    val_split = float(config.get("val_split", 0.05))

    all_examples: list[dict] = []
    per_language_counts: dict[str, int] = {}

    for language, lang_cfg in config["languages"].items():
        lang_dir = Path(lang_cfg["dir"])
        raw_records = load_language_records(lang_dir)
        per_language_counts[language] = len(raw_records)
        for rec in raw_records:
            example = format_training_example(
                language=language,
                instruction=rec["instruction"],
                output=rec["output"],
                context=rec.get("input", ""),
            )
            all_examples.append(example)

    if config.get("stratified_split", False):
        if not 0 < val_split < 1:
            raise ValueError("A stratified split requires 0 < val_split < 1")
        train_examples, val_examples = [], []
        for language in config["languages"]:
            group = [example for example in all_examples if example["language"] == language]
            if len(group) < 2:
                raise ValueError(f"{language} needs at least two examples for a stratified split")
            rng.shuffle(group)
            n_val = min(len(group) - 1, max(1, int(len(group) * val_split)))
            val_examples.extend(group[:n_val])
            train_examples.extend(group[n_val:])
        rng.shuffle(train_examples)
        rng.shuffle(val_examples)
    else:
        rng.shuffle(all_examples)
        n_val = max(1, int(len(all_examples) * val_split)) if all_examples else 0
        val_examples = all_examples[:n_val]
        train_examples = all_examples[n_val:]

    print("Per-language raw example counts:")
    for lang, count in per_language_counts.items():
        print(f"  {lang}: {count}")
    print(f"Total: {len(all_examples)} (train={len(train_examples)}, val={len(val_examples)})")

    out_dir = Path(config.get("processed_dir", "data/processed"))
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", train_examples)
    _write_jsonl(out_dir / "val.jsonl", val_examples)

    return train_examples, val_examples


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    build_dataset(args.config)


if __name__ == "__main__":
    main()
