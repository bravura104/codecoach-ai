"""Lightweight per-language evaluation harness.

Two modes:
1. `heuristic` (default, no external deps beyond transformers): generates a
   completion for each held-out validation example and reports simple
   overlap/exact-match style scores per language. Useful as a fast smoke test
   during development.
2. `multipl-e`: prints setup instructions for plugging this model into
   MultiPL-E / HumanEval-X for real functional-correctness pass@k across
   Python, Java, JavaScript, C# etc. (https://github.com/nuprl/MultiPL-E)

Run:
    python -m codecoach.eval.harness --model-dir outputs/starcoder2-codecoach-merged \
        --val-file data/processed/val.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _load_val_examples(val_file: str) -> list[dict]:
    examples = []
    with Path(val_file).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def _exact_or_contains_score(generated: str, expected: str) -> float:
    generated_norm = generated.strip()
    expected_norm = expected.strip()
    if not expected_norm:
        return 0.0
    if generated_norm == expected_norm:
        return 1.0
    # Partial credit: does the generation contain a meaningful chunk of the
    # expected response? This is a coarse proxy, not a substitute for
    # functional-correctness evaluation (use MultiPL-E for that).
    expected_tokens = set(expected_norm.split())
    generated_tokens = set(generated_norm.split())
    if not expected_tokens:
        return 0.0
    overlap = len(expected_tokens & generated_tokens) / len(expected_tokens)
    return overlap


def run_heuristic_eval(model_dir: str, val_file: str, max_new_tokens: int = 256, limit: int | None = None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    model.eval()

    examples = _load_val_examples(val_file)
    if limit:
        examples = examples[:limit]

    scores_by_language: dict[str, list[float]] = defaultdict(list)

    with torch.no_grad():
        for ex in examples:
            inputs = tokenizer(ex["prompt"], return_tensors="pt")
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated_text = tokenizer.decode(
                output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            score = _exact_or_contains_score(generated_text, ex["response"])
            scores_by_language[ex["language"]].append(score)

    print("Per-language heuristic score (0-1, higher is better; NOT functional correctness):")
    for lang, scores in sorted(scores_by_language.items()):
        avg = sum(scores) / len(scores) if scores else 0.0
        print(f"  {lang}: {avg:.3f} (n={len(scores)})")


def print_multipl_e_instructions() -> None:
    print(
        """
For real functional-correctness pass@k across languages, evaluate the merged
checkpoint with MultiPL-E (https://github.com/nuprl/MultiPL-E), which covers
Python, JavaScript, Java, C#, and many more:

  git clone https://github.com/nuprl/MultiPL-E
  cd MultiPL-E
  python3 automodel.py --name <path-to-merged-model> \\
      --output-dir results --use-local --root-dataset humaneval \\
      --lang <py|js|java|cs> --temperature 0.2 --completion-limit 20
  python3 evaluation/src/main.py --dir results --output-dir results-eval

HTML/CSS/SQL are not covered by MultiPL-E (they are not general-purpose
execution languages); keep using the heuristic harness or write targeted
functional tests (e.g. run generated SQL against a scratch SQLite DB and
assert on the returned rows) for those.
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Path to a merged (non-PEFT) model checkpoint")
    parser.add_argument("--val-file", default="data/processed/val.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N examples")
    parser.add_argument(
        "--mode", choices=["heuristic", "multipl-e"], default="heuristic"
    )
    args = parser.parse_args()

    if args.mode == "multipl-e":
        print_multipl_e_instructions()
        return

    if not args.model_dir:
        parser.error("--model-dir is required for heuristic mode")
    run_heuristic_eval(args.model_dir, args.val_file, args.max_new_tokens, args.limit)


if __name__ == "__main__":
    main()
