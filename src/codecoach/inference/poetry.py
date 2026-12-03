"""Conservative checks for standard Vietnamese verse tone patterns."""
from __future__ import annotations

import re
import unicodedata
from typing import Literal

PoetryForm = Literal["luc_bat", "that_ngon_bat_cu"]
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
_TONE_MARKS = {"\u0300": "B", "\u0301": "T", "\u0309": "T",
               "\u0303": "T", "\u0323": "T"}
_VOWELS = set("aeiouy")


def tone(word: str) -> str | None:
    word = unicodedata.normalize("NFC", word.lower())
    decomposed = unicodedata.normalize("NFD", word)
    if not any(char in _VOWELS for char in decomposed):
        return None
    marks = {_TONE_MARKS[c] for c in decomposed if c in _TONE_MARKS}
    if len(marks) > 1:
        return None
    return next(iter(marks), "B")


def check_poem(text: str, form: PoetryForm) -> dict:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = []
    if form == "luc_bat":
        if not lines or len(lines) % 2:
            errors.append("Lục bát cần ít nhất một cặp câu 6 và 8 tiếng.")
    elif form == "that_ngon_bat_cu":
        if len(lines) != 8:
            errors.append("Thất ngôn bát cú cần đúng 8 câu.")
    else:
        raise ValueError(f"Unknown poetry form: {form}")

    for index, line in enumerate(lines):
        if any(char.isdigit() or char == "_" for char in line):
            errors.append(f"Câu {index + 1}: chứa ký tự không được xem là tiếng thơ.")
        words = _WORDS.findall(unicodedata.normalize("NFC", line))
        expected = 6 + 2 * (index % 2) if form == "luc_bat" else 7
        if len(words) != expected:
            errors.append(f"Câu {index + 1}: cần {expected} tiếng, có {len(words)}.")
            continue
        if form == "luc_bat":
            pattern = {2: "B", 4: "T", 6: "B"}
            if expected == 8:
                pattern[8] = "B"
        else:
            # Standard vần bằng patterns; line 1 establishes luật bằng/trắc.
            first = _WORDS.findall(unicodedata.normalize("NFC", lines[0]))
            first_tone = tone(first[1]) if len(first) == 7 else None
            if first_tone is None:
                errors.append("Không xác định được luật từ tiếng thứ hai câu đầu.")
                break
            second = first_tone if index in (0, 3, 4, 7) else ("T" if first_tone == "B" else "B")
            pattern = {2: second, 4: "T" if second == "B" else "B", 6: second}
        for position, expected_tone in pattern.items():
            actual = tone(words[position - 1])
            if actual != expected_tone:
                actual_label = actual or "không xác định"
                errors.append(
                    f"Câu {index + 1}, tiếng {position} ({words[position - 1]}): "
                    f"cần {expected_tone}, nhận {actual_label}."
                )
    return {
        "tone_and_length_pass": not errors,
        "errors": errors,
        "limitations": (
            "Chỉ kiểm tra số tiếng và thanh bằng/trắc ở các vị trí chính theo luật chuẩn; "
            "chưa kiểm tra vần, đối, nghĩa, ngoại lệ hoặc chất lượng thơ. Cần người đọc thẩm định."
        ),
    }
