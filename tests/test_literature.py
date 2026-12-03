import json
import unicodedata
from pathlib import Path

import pytest
import yaml

from codecoach.data.build_dataset import build_dataset
from codecoach.data.prompt_template import format_prompt
from codecoach.inference.poetry import check_poem, tone


@pytest.mark.parametrize(
    ("word", "expected"),
    [("ba", "B"), ("bà", "B"), ("bá", "T"), ("bả", "T"),
     ("bã", "T"), ("bạ", "T"), ("về", "B"), ("ngát", "T"), ("bcd", None)],
)
def test_tones(word, expected):
    assert tone(word) == expected
    assert tone(unicodedata.normalize("NFD", word)) == expected


def test_poetry_examples_check_and_disclose_limitations():
    root = Path(__file__).resolve().parents[1]
    for folder, form in [("tho_luc_bat", "luc_bat"), ("tho_duong_luat", "that_ngon_bat_cu")]:
        record = json.loads((root / "data" / "raw" / folder / "seed.jsonl").read_text(encoding="utf-8"))
        result = check_poem(record["output"], form)
        assert result["tone_and_length_pass"], result["errors"]
        assert "vần" in result["limitations"]
    assert not check_poem("một câu ngắn", "luc_bat")["tone_and_length_pass"]
    assert not check_poem("Trăng vé soi sáng hiên nhà\nGió đưa hương ngát la đà ngoài sân", "luc_bat")["tone_and_length_pass"]
    assert not check_poem("1 Trăng về soi sáng hiên nhà\nGió đưa hương ngát la đà ngoài sân", "luc_bat")["tone_and_length_pass"]
    assert not check_poem("", "that_ngon_bat_cu")["tone_and_length_pass"]


def test_unknown_poetry_form_rejected():
    with pytest.raises(ValueError):
        check_poem("abc", "unknown")


def test_stratified_training_split(tmp_path):
    languages = {}
    for lang in ("han_viet", "tho_luc_bat", "tho_duong_luat"):
        folder = tmp_path / lang
        folder.mkdir()
        (folder / "seed.jsonl").write_text(
            "\n".join(json.dumps({"instruction": "i", "input": str(i), "output": "o"}) for i in range(3)),
            encoding="utf-8",
        )
        languages[lang] = {"dir": str(folder)}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"languages": languages, "stratified_split": True,
                                      "val_split": .2, "processed_dir": str(tmp_path / "out")}), encoding="utf-8")
    train, val = build_dataset(str(config))
    assert {row["language"] for row in train} == set(languages)
    assert {row["language"] for row in val} == set(languages)
    assert len(train) == 6 and len(val) == 3
    assert "### Language: Hán Việt" in format_prompt("han_viet", "i", "cha mẹ")


def test_stratified_split_rejects_insufficient_examples(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    (folder / "seed.jsonl").write_text('{"instruction":"i","output":"o"}\n', encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"languages": {"han_viet": {"dir": str(folder)}},
                                      "stratified_split": True, "val_split": .2,
                                      "processed_dir": str(tmp_path / "out")}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least two"):
        build_dataset(str(config))


def test_notebook_valid_json():
    notebook = Path(__file__).resolve().parents[1] / "colab_literature.ipynb"
    assert json.loads(notebook.read_text(encoding="utf-8"))["nbformat"] == 4


def test_literature_api_auth_gate_and_checks(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from codecoach.inference import auth, serve
    import torch

    prompts = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompt, return_tensors):
            prompts.append(prompt)
            return Inputs(input_ids=torch.tensor([[1, 2]]))

        def decode(self, tokens, skip_special_tokens):
            return "Trăng về soi sáng hiên nhà\nGió đưa hương ngát la đà ngoài sân"

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 3]])

    monkeypatch.setattr(auth, "DB_PATH", str(tmp_path / "users.db"))
    monkeypatch.setattr(serve, "_load_model", lambda: None)
    monkeypatch.delenv("CODECOACH_LITERATURE_ENABLED", raising=False)
    with TestClient(serve.app) as client:
        body = {"task": "han_viet", "text": "cha mẹ"}
        assert client.post("/api/literature/generate", json=body).status_code == 401
        assert client.post("/api/register", json={
            "email": "test@example.com", "name": "Test", "password": "validpassword"
        }).status_code == 201
        assert client.post("/api/literature/generate", json=body).status_code == 503
        assert client.post("/api/literature/generate", json={"task": "bad", "text": "test"}).status_code == 422
        response = client.post("/api/literature/check", json={
            "form": "luc_bat",
            "text": "Trăng về soi sáng hiên nhà\nGió đưa hương ngát la đà ngoài sân",
        })
        assert response.status_code == 200
        assert response.json()["tone_and_length_pass"]
        monkeypatch.setenv("CODECOACH_LITERATURE_ENABLED", "1")
        monkeypatch.setattr(serve, "_tokenizer", Tokenizer())
        monkeypatch.setattr(serve, "_model", Model())
        response = client.post("/api/literature/generate", json={"task": "tho_luc_bat", "text": "trăng"})
        assert response.status_code == 200
        assert response.json()["check"]["tone_and_length_pass"]
        assert prompts[-1] == format_prompt("tho_luc_bat", serve.LITERATURE_INSTRUCTIONS["tho_luc_bat"], "trăng")
        response = client.post("/api/literature/generate", json=body)
        assert response.status_code == 200 and response.json()["check"] is None
