# QLoRA Ticket Classifier

Fine-tunes a 7B open-source LLM (Mistral 7B v0.3) via QLoRA to classify
industrial support tickets — department, category, urgency, and safety
flag — from raw ticket text. Benchmarked against zero-shot baseline
performance on the same instruct model. See [docs/01_use_case.md](docs/01_use_case.md) for the task
definition and [docs/02_model_method_decision.md](docs/02_model_method_decision.md)
for the base model / fine-tuning method decision.

## Results

> Early, small-scale run (20 validation examples, 1 training epoch,
> 25-question MMLU sample) — not a final benchmark. Full caveats:
> [docs/write-up.md](docs/write-up.md).

| Metric | Base (zero-shot) | Fine-tuned | Δ |
|---|---|---|---|
| Valid-output-format rate | 40.0% | 100.0% | +60pp |
| Department accuracy | 100.0% | 100.0% | 0.0pp |
| Urgency F1 (macro) | 0.376 | 0.409 | +0.033 |
| Safety-flag recall | 0.333 | 0.857 | +0.524 |
| ROUGE-L (summary) | 0.351 | 0.832 | +0.481 |
| MMLU retention (overall acc., 5 categories) | 60.0% | 60.0% | 0.0pp |

> *Note: department accuracy (100%→100%) and MMLU retention (60.0%→60.0%)
> show no measured change at this sample size (20 validation examples,
> 25 MMLU questions) — department routing may already be an easy task for
> the base model, and MMLU stability shouldn't yet be read as a confirmed
> "no forgetting" result. Both need a larger eval run before either
> conclusion is reliable.*

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env         # fill in HF_TOKEN, WANDB_API_KEY (and ANTHROPIC_API_KEY if using LLM-augmented data gen)
python scripts/check_env.py  # verify GPU, bitsandbytes 4-bit, HF auth
```

## Data

The training set is synthetic — no real plant ticket data is available for
a portfolio project — built by [scripts/build_dataset.py](scripts/build_dataset.py) as a **template + LLM mix**
rather than a single generation method:

- **Template-generated (default, ~65% of the mix).** An offline bank of 7
  structurally distinct templates per department (direct report, email,
  first-person log, chronological narrative, checklist, terse alert,
  follow-up), varying sentence framing and where safety-relevant cues sit
  in the text, not just slot-filler words. No network calls.
- **LLM-generated (`--llm-fraction`, default 0.35).** Routes a
  configurable fraction of examples through an LLM for phrasing
  diversity templates alone can't produce. Both sources are validated
  against the identical `{instruction, input, output}` schema before
  merging.
  - Default provider is **Ollama** (`--llm-provider ollama`) — free and
    fully local, no API key, no per-call cost. Install
    [Ollama](https://ollama.com), then `ollama pull llama3` (or another
    local model) before running.
  - `--llm-provider anthropic` is available as a paid alternative
    (requires `ANTHROPIC_API_KEY`).
- The LLM path is explicitly gated — it requires `--use-llm-api` **and**
  `I_CONFIRM_API_USAGE=1` in the environment, regardless of provider — so
  no generation calls happen by accident.

```bash
python scripts/build_dataset.py --target 1500                      # template-only, offline

# template + LLM mix, free/local via Ollama (default provider)
ollama pull llama3
I_CONFIRM_API_USAGE=1 python scripts/build_dataset.py \
    --target 1500 --use-llm-api --llm-fraction 0.35

# template + LLM mix, paid via Anthropic
I_CONFIRM_API_USAGE=1 python scripts/build_dataset.py \
    --target 1500 --use-llm-api --llm-provider anthropic --llm-fraction 0.35
```

This produces `data/train.jsonl` / `data/val.jsonl` (stratified 90/10 split
by department) plus a build summary (counts, drop reasons, department
distribution, avg token length).

**Validation is two layers, not one.** `build_dataset.py`'s cleaning pass
only proves examples are well-formed (deduplicated, length-filtered,
schema-valid). Structural diversity is a separate question — run:

```bash
python scripts/check_diversity.py
```

to measure per-department TF-IDF pairwise similarity and distinct-trigram
ratio. A dataset can pass cleaning 100% and still be flagged here if it's
dominated by one or two templates; use this to confirm the template
ceiling is actually broken, not just assumed.
