"""Shared prompt template used across data building, training, eval, and inference.

Keeping this in one place guarantees train/serve consistency: the model always
sees the same format it was fine-tuned on.
"""
from __future__ import annotations

SUPPORTED_LANGUAGES = [
    "javascript",
    "html",
    "css",
    "sql",
    "python",
    "csharp",
    "java",
]

# Human-friendly display names used inside the prompt tag.
LANGUAGE_DISPLAY_NAMES = {
    "javascript": "JavaScript",
    "html": "HTML",
    "css": "CSS",
    "sql": "SQL",
    "python": "Python",
    "csharp": "C#",
    "java": "Java",
    "han_viet": "Hán Việt",
    "tho_luc_bat": "Thơ lục bát",
    "tho_duong_luat": "Thơ thất ngôn bát cú",
}


def format_prompt(language: str, instruction: str, context: str = "") -> str:
    """Build the instruction-side prompt (everything before the model's response).

    This is what is sent to the model at inference time, and what training
    examples are constructed from (response is appended separately so we can
    mask the prompt tokens out of the loss).
    """
    display_name = LANGUAGE_DISPLAY_NAMES.get(language, language)
    prompt = f"### Language: {display_name}\n### Instruction:\n{instruction.strip()}\n"
    if context and context.strip():
        prompt += f"\n### Context:\n{context.strip()}\n"
    prompt += "\n### Response:\n"
    return prompt


def format_training_example(language: str, instruction: str, output: str, context: str = "") -> dict:
    """Build a full (prompt, response) pair for supervised fine-tuning."""
    prompt = format_prompt(language, instruction, context)
    response = output.rstrip() + "\n"
    return {"language": language, "prompt": prompt, "response": response, "text": prompt + response}
