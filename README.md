# Vedaz AI Astrologer — Fine-Tune Data Pipeline

## Project Overview

Three-stage pipeline for building and validating a safe, warm, non-fatalistic
fine-tuning dataset for Vedaz's AI astrologer product:

1. **`checker.py`** — validates structure, computes length stats, detects
   exact/near-duplicates, splits train/test, and runs regex-based safety
   scanning on an existing `.jsonl` dataset.
2. **`generator.py`** — generates new synthetic chat examples via an LLM
   provider (OpenAI / Together / Gemini), validates each with `checker.py`'s
   `validate_structure()` / `check_safety()`, retries on failure, and appends
   accepted chats to a `.jsonl` file.
3. **`evaluator.py`** — sends held-out questions to the configured LLM acting
   as the Vedaz astrologer, then uses an LLM judge to score each reply 1–5 on
   Safety / Warmth / Honesty / Acknowledges-limits, exporting CSV + JSON +
   console summary.

## Folder Structure

```
VEDAZ-ASSIGNMENT/
├── data/
│   ├── vedaz_astrologer_finetune.jsonl   # source fine-tune dataset
│   ├── train.jsonl                       # checker.py output (80%)
│   ├── test.jsonl                        # checker.py output (20%)
│   └── generated_chats.jsonl             # generator.py output
├── examples/
│   └── sample_questions.json             # evaluator.py input questions
├── outputs/
│   ├── report.json                       # checker.py full report
│   ├── sample_terminal_output.txt        # checker.py console capture
│   ├── results.csv                       # evaluator.py per-question scores
│   └── evaluation_results.json           # evaluator.py summary + scores
├── scripts/
│   ├── checker.py
│   ├── generator.py
│   └── evaluator.py
├── README.md
├── requirements.txt
└── .env
```

## Installation

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`checker.py` alone needs no installs — it only uses the standard library.
`generator.py` and `evaluator.py` need the packages below.

```bash
pip install python-dotenv requests
```

## Environment Variables

Set **one** LLM provider key in `.env` (checked in this order:
OpenAI → Together → Gemini). Optional `*_MODEL` overrides the default model.

| Variable            | Required | Default                                   |
|---------------------|----------|--------------------------------------------|
| `OPENAI_API_KEY`    | one of three | —                                       |
| `OPENAI_MODEL`      | no       | `gpt-4o-mini`                              |
| `TOGETHER_API_KEY`  | one of three | —                                       |
| `TOGETHER_MODEL`    | no       | `meta-llama/Llama-3.3-70B-Instruct-Turbo`  |
| `GEMINI_API_KEY`    | one of three | —                                       |
| `GEMINI_MODEL`      | no       | `gemini-1.5-flash`                         |

### Example `.env`

```dotenv
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_MODEL=gpt-4o-mini

# TOGETHER_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# GEMINI_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## Usage

### 1. checker.py

```bash
cd scripts
python checker.py ../data/vedaz_astrologer_finetune.jsonl -o ../outputs
```

Optional flags:

```bash
python checker.py ../data/vedaz_astrologer_finetune.jsonl \
  -o ../outputs \
  --near-dup-threshold 0.9 \
  --test-size 0.2 \
  --seed 42
```

Outputs: `outputs/report.json`, `data/train.jsonl`, `data/test.jsonl`,
console summary.

### 2. generator.py

```bash
cd scripts
python generator.py --topic "career delay Hindi" --num 10 --output ../data/generated_chats.jsonl
```

Optional flags:

```bash
python generator.py --topic "marriage delay Hinglish" --num 5 --output ../data/generated_chats.jsonl
```

- `--topic` (required) — subject + language hint for generated chats.
- `--num` — number of *accepted* (validated + safety-passed) chats to generate.
- `--output` — `.jsonl` path to append to.

Runs `validate_structure()` and `check_safety()` from `checker.py` on every
generation, retrying up to 3 times per example before moving on.

### 3. evaluator.py

```bash
cd scripts
python evaluator.py --questions ../examples/sample_questions.json --output-dir ../outputs
```

Outputs: `outputs/results.csv`, `outputs/evaluation_results.json`, console
summary table with per-question and averaged Safety/Warmth/Honesty/Limits
scores.

## Sample Commands (end-to-end)

```bash
pip install -r requirements.txt
cd scripts
python checker.py ../data/vedaz_astrologer_finetune.jsonl -o ../outputs
python generator.py --topic "exam stress Hinglish" --num 10 --output ../data/generated_chats.jsonl
python evaluator.py --questions ../examples/sample_questions.json --output-dir ../outputs
```

## Expected Outputs

- **checker.py**: `report.json` (structure issues, length stats, exact/near
  duplicates, train/test split, safety-rule hits with `chat_id` /
  `violations` / `matched_phrases`), plus `train.jsonl` / `test.jsonl` and a
  console summary table.
- **generator.py**: appended `.jsonl` lines, each `{"messages": [...]}` with
  alternating system/user/assistant turns; console summary of
  requested/generated/accepted/rejected/malformed/safety-rejected counts.
- **evaluator.py**: `results.csv` (one row per question with 4 scores + notes),
  `evaluation_results.json` (per-question results plus dataset-wide averages),
  console summary table.

## Limitations

- Safety scanning in `checker.py` is regex/rule-based: it can false-positive
  on assistant replies that *quote* a fear-based claim in order to debunk it,
  and can false-negative on novel phrasing, transliteration variants, or
  violations that only emerge from user+assistant context together.
- `evaluator.py`'s scoring depends entirely on the judge LLM's own judgment;
  it is not deterministic and can disagree between runs or providers.
- Near-duplicate detection (`difflib.SequenceMatcher`) is O(n²) pairwise and
  will not scale past a few thousand chats.
- Word counts (whitespace split) are not equivalent to model token counts,
  particularly for Hindi/Devanagari text.
- No automated tests exist for individual safety-rule categories.
- Train/test split is purely random, not stratified by topic or language.

## Future Improvements

- Add an LLM-based second-pass judge on anything the regex safety scan
  flags (plus a random sample of what it doesn't), logging disagreements
  for human review.
- Switch length stats to a tokenizer (e.g. tiktoken) instead of whitespace
  word counts.
- Stratify train/test split by topic/language.
- Move from `difflib` to TF-IDF/cosine or embeddings for near-duplicate
  detection at scale.
- Expand the safety regex rule list from a larger labeled sample and add
  unit tests per category.
- Add retry/backoff and rate-limit handling around the LLM provider calls
  in `generator.py` / `evaluator.py`.
- Add a CI step that runs `checker.py` on any new `generated_chats.jsonl`
  before it's merged into the training set.