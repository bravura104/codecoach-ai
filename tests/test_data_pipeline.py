"""Tests for the data pipeline. These are intentionally dependency-light
(only pyyaml, no torch/transformers) so they run fast in CI as a sanity check
of the prompt formatting and JSONL merge logic.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from codecoach.data.build_dataset import build_dataset, load_language_records  # noqa: E402
from codecoach.data.prompt_template import format_prompt, format_training_example  # noqa: E402


def test_format_prompt_includes_language_tag_and_context():
    prompt = format_prompt("csharp", "Write a hello world program", context="target: .NET 8")
    assert "### Language: C#" in prompt
    assert "Write a hello world program" in prompt
    assert "target: .NET 8" in prompt
    assert prompt.endswith("### Response:\n")


def test_format_prompt_omits_empty_context():
    prompt = format_prompt("python", "Do something", context="")
    assert "### Context:" not in prompt


def test_format_training_example_concatenates_prompt_and_response():
    example = format_training_example("java", "Write foo", "System.out.println(\"foo\");")
    assert example["text"] == example["prompt"] + example["response"]
    assert example["language"] == "java"


def test_load_language_records_reads_jsonl(tmp_path: Path):
    lang_dir = tmp_path / "python"
    lang_dir.mkdir()
    (lang_dir / "a.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"instruction": "i1", "output": "o1"}),
                "",  # blank lines should be skipped
                json.dumps({"instruction": "i2", "output": "o2", "input": "ctx"}),
            ]
        ),
        encoding="utf-8",
    )
    records = load_language_records(lang_dir)
    assert len(records) == 2
    assert records[0]["instruction"] == "i1"
    assert records[1]["input"] == "ctx"


def test_load_language_records_missing_dir_returns_empty(tmp_path: Path):
    assert load_language_records(tmp_path / "nonexistent") == []


def test_load_language_records_raises_on_missing_fields(tmp_path: Path):
    lang_dir = tmp_path / "sql"
    lang_dir.mkdir()
    (lang_dir / "bad.jsonl").write_text(json.dumps({"instruction": "only instruction"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_language_records(lang_dir)


def test_build_dataset_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    languages = ["python", "javascript"]
    for lang in languages:
        lang_dir = raw_dir / lang
        lang_dir.mkdir(parents=True)
        records = [
            {"instruction": f"{lang} instruction {i}", "output": f"{lang} output {i}"} for i in range(10)
        ]
        with (lang_dir / "seed.jsonl").open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    config = {
        "languages": {lang: {"dir": str(raw_dir / lang), "weight": 1.0} for lang in languages},
        "val_split": 0.2,
        "seed": 1,
        "processed_dir": str(processed_dir),
    }
    config_path = tmp_path / "data.yaml"
    import yaml

    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    train_examples, val_examples = build_dataset(str(config_path))

    assert len(train_examples) + len(val_examples) == 20
    assert (processed_dir / "train.jsonl").exists()
    assert (processed_dir / "val.jsonl").exists()

    # every example must have the full prompt/response/text/language fields
    for ex in train_examples + val_examples:
        assert set(["language", "prompt", "response", "text"]).issubset(ex.keys())
        assert ex["language"] in languages
