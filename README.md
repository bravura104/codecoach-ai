# CodeCoach AI

A PyTorch solution that turns **StarCoder2** into a multi-language coding expert
(JavaScript, HTML, CSS, SQL, Python, C#, Java) via **parameter-efficient fine-tuning
(QLoRA)** rather than training a foundation model from scratch.

## Why fine-tuning, not from-scratch pretraining

Training a code LLM "from scratch" to expert level needs internet-scale corpora
(trillions of tokens) and thousands of GPU-days. That is not a realistic outcome for
a project like this. Starting from **StarCoder2** (Apache-2.0 licensed, pretrained on
The Stack v2 across 600+ languages) and specializing it with **QLoRA instruction
fine-tuning** gets a genuinely useful multi-language coding assistant with:

- A single consumer/workstation GPU (16-24GB VRAM) instead of a GPU cluster.
- Hours-to-days of training instead of months.
- A small set of trainable adapter weights (tens of MB) instead of retraining billions
  of parameters.

## Architecture

```
codecoach-ai/
├── configs/                  # YAML configs (model, LoRA, training hyperparameters)
├── data/
│   ├── raw/<language>/*.jsonl    # Curated instruction/completion pairs per language
│   └── processed/                # Tokenized, packed HF `datasets` ready for training
├── src/codecoach/
│   ├── data/
│   │   ├── build_dataset.py      # Merge raw JSONL -> unified prompt/response records
│   │   └── tokenize_dataset.py   # Tokenize + pack into model-ready tensors
│   ├── training/
│   │   ├── train.py              # QLoRA SFT training loop (Trainer + PEFT)
│   │   └── merge_adapter.py      # Merge LoRA adapter into base weights for deployment
│   ├── eval/
│   │   └── harness.py            # Per-language held-out eval + MultiPL-E/HumanEval-X hooks
│   └── inference/
│       └── serve.py              # FastAPI inference server (chat-style code completion)
├── scripts/                  # PowerShell entry points wrapping the python modules
└── tests/                    # Fast, dependency-light unit tests for the data pipeline
```

### Pipeline stages

1. **Curate data** (`data/raw/<language>/*.jsonl`): one JSON object per line with
   `{"instruction": "...", "input": "...", "output": "..."}`. Sources should be
   permissively licensed: official docs/tutorials you own or that are
   MIT/Apache/CC-BY licensed, your own repos, synthetic instruction data generated
   from a strong model (self-instruct style), and curated subsets of
   CodeSearchNet / The Stack (deduplicated, license-filtered). Keep languages
   balanced (`configs/data.yaml`).
2. **Build dataset** (`src/codecoach/data/build_dataset.py`): merges all
   per-language JSONL files, applies a unified prompt template that tags the
   target language, shuffles, and writes train/validation splits.
3. **Tokenize & pack** (`src/codecoach/data/tokenize_dataset.py`): tokenizes with
   the StarCoder2 tokenizer, packs to `max_seq_len`, saves an Arrow dataset via
   `datasets.save_to_disk`.
4. **Train** (`src/codecoach/training/train.py`): loads StarCoder2 in 4-bit
   (bitsandbytes NF4) for QLoRA, attaches LoRA adapters to attention/MLP
   projections, trains with HF `Trainer`, checkpoints adapters only.
5. **Merge & export** (`src/codecoach/training/merge_adapter.py`): merges the
   trained LoRA adapter into the base model weights for a standalone deployable
   checkpoint (optional — you can also serve base+adapter directly).
6. **Evaluate** (`src/codecoach/eval/harness.py`): runs held-out prompts per
   language and reports simple pass/fail + hooks to plug in
   [MultiPL-E](https://github.com/nuprl/MultiPL-E) / HumanEval-X for real pass@k
   functional-correctness scoring per language.
7. **Serve** (`src/codecoach/inference/serve.py`): FastAPI endpoint that accepts
   `{language, instruction, context}` and streams generated code.

## Prompt format

```
### Language: {language}
### Instruction:
{instruction}

### Context:
{input}

### Response:
{output}
```

The `Language` tag lets one adapter specialize across all 7 target languages while
letting the model condition generation on the right syntax/idioms.

## Quickstart

```powershell
# 1. Create environment
pip install -r requirements.txt

# 2. Put curated JSONL files in data/raw/<language>/*.jsonl
#    languages: javascript, html, css, sql, python, csharp, java

# 3. Build + tokenize the dataset
./scripts/prepare_data.ps1

# 4. Fine-tune with QLoRA (requires an NVIDIA GPU w/ >=16GB VRAM for the 7B base)
./scripts/train_lora.ps1

# 5. Merge adapter into base weights (optional, for standalone deployment)
./scripts/merge_and_export.ps1

# 6. Evaluate per language
./scripts/evaluate.ps1

# 7. Serve
./scripts/run_server.ps1
```

## Vietnamese + Vietnam geography data

- `python scripts/generate_vietnamese_data.py` – Vietnamese instructions for all 7 languages.
- `data/geo/vn_divisions.json` is not included in the repository. If you have the right to use the data, retrieve the real provinces/districts from `https://provinces.open-api.vn/api/?depth=2` (use `curl -L` and save to that path).
- `python scripts/generate_geo_data.py` – turns that data into SQL/Python/JS/C#/Java/HTML examples (about 1,200 rows).
- Note: the data uses the pre-2025 63-province structure.

## Training on a cloud GPU (StarCoder2-7B)

CPU is only good for the 350M demo. Rent a CUDA GPU (>=16 GB, e.g. T4/A10/L4/A100), upload this folder and run:

```bash
bash scripts/cloud_gpu_run.sh
```

It regenerates the data, trains the QLoRA adapter, merges it and starts the API on port 8000.
It requires the separately obtained `data/geo/vn_divisions.json` described above.

## User accounts

The web page and `/generate` endpoints require sign-in. Open `/register` to create an account, `/login` to sign in.
Accounts live in a SQLite file (`data/users.db`, override with `CODECOACH_DB`); passwords are hashed with scrypt and
sessions use an HttpOnly cookie valid for 7 days. Set `CODECOACH_COOKIE_SECURE=1` when serving over HTTPS.
API: `POST /api/register`, `POST /api/login`, `POST /api/logout`, `GET /api/me`.
This is a prototype, not a production-ready public service; the in-memory login
lockout resets on restart and there is no password reset or email verification.

## Experimental Hán Việt and poetry

The signed-in page includes a separate literature form. It rewrites Vietnamese
using Hán Việt vocabulary in Latin script, or requests lục bát / thất ngôn bát cú.
This is not conversion to Hán characters. Rewriting is context-dependent; review
the meaning rather than assuming every word has a direct equivalent.

The existing coding model has **not** been trained for these tasks. Literature
generation is disabled by default and returns 503; checking a supplied poem at
`POST /api/literature/check` is available to signed-in users without a trained
literature model. The checker verifies line counts, syllable counts, and standard
tone patterns at positions 2, 4, 6 (and 8 for lục bát). It does not check rhyme,
đối, semantic quality or variant forms; passing is not full certification.

The three `data/raw/han_viet`, `data/raw/tho_luc_bat` and
`data/raw/tho_duong_luat` directories contain **seven illustrative examples**,
not a sufficient training corpus. Add substantial, licensed, human-reviewed
JSONL examples using `instruction`, `input`, `output` and the same instructions
as the seeds. At least two records per task are required for the stratified
train/validation split; many more are required for meaningful learning. Keep
separate unseen test examples and assess each task with a Vietnamese expert.

Upload the updated project folder to Drive and run `colab_literature.ipynb` on
Colab. It builds a separate dataset and fine-tunes a **separate experimental**
StarCoder2 adapter in `outputs/starcoder2-literature-experimental`; it does not
retrain or overwrite the coding adapter. A code model may be a poor base for
Vietnamese literature, and no training or quality claim is implied by these files.
Do not upload `data/users.db`, other private data, or model output directories
unless you intend to share them with the cloud environment.

After training and evaluation, run the app with `CODECOACH_MODEL_PATH` set to the
same base model and `CODECOACH_ADAPTER_PATH` set to the literature adapter, and
set `CODECOACH_LITERATURE_ENABLED=1`. This uses the configured model for *both*
the coding and literature forms, so use a separate server instance if you need
to retain the coding model. The normal server loader loads full-precision weights;
a 7B model needs sufficient memory. The opt-in does not verify model quality.
For example, after downloading a trained adapter, start a separate local server
from the project directory in PowerShell:

```powershell
$env:PYTHONPATH = "src"
$env:CODECOACH_MODEL_PATH = "bigcode/starcoder2-7b"
$env:CODECOACH_ADAPTER_PATH = "outputs\starcoder2-literature-experimental"
$env:CODECOACH_LITERATURE_ENABLED = "1"
python -m uvicorn codecoach.inference.serve:app --port 8001
```

## Hardware guidance

| Base model              | GPU VRAM (QLoRA 4-bit) | Notes                          |
|--------------------------|------------------------|---------------------------------|
| `bigcode/starcoder2-3b`  | ~8-10 GB               | Good for prototyping            |
| `bigcode/starcoder2-7b`  | ~14-18 GB              | Recommended balance             |
| `bigcode/starcoder2-15b` | ~28-32 GB              | Best quality, needs a big GPU   |

Set the base model in [configs/model.yaml](configs/model.yaml).

## Data licensing note

Only use data you have the right to train on. Prefer permissively licensed
sources (MIT/Apache/BSD/CC-BY) and de-duplicate/PII-scrub before training. Do not
scrape or include GPL/proprietary code without verifying license compatibility.

## Extending

- Add a language: create `data/raw/<language>/*.jsonl`, add it to
  `configs/data.yaml`, re-run `prepare_data.ps1` and `train_lora.ps1`.
- Swap base model: change `base_model` in `configs/model.yaml` to any
  `AutoModelForCausalLM`-compatible checkpoint (e.g. `bigcode/starcoder2-15b`,
  `codellama/CodeLlama-13b-hf`).
- Preference tuning: after SFT, optionally run DPO on pairwise
  preferred/rejected completions (not included here, but `train.py` is
  structured so a DPO stage can reuse the same data + model loading utilities).
