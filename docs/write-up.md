# QLoRA Ticket Classifier — Write-Up

> **Status note:** the numbers below come from an end-to-end pipeline
> smoke test (1 epoch, small eval samples), used to confirm every stage
> works and to get a directional read before committing to the full run.
> They are explicitly labeled as preliminary throughout — see
> [Next Steps](#next-steps) for what a full run changes.

## Problem

Steel-plant support tickets arrive as free text and are triaged manually
into department, urgency, and safety category. This is slow and
inconsistent at volume. The task: given raw ticket text, output a
structured JSON classification (department, category, urgency,
safety_flag, one-sentence summary). Full task definition, example,
and success metrics: [01_use_case.md](01_use_case.md).

## Approach

**Base model:** Mistral 7B (Apache 2.0, no gate) — chosen over Llama 3 8B
Instruct primarily for license simplicity, with QLoRA fitting the
single-GPU budget either way. Full reasoning: [02_model_method_decision.md](02_model_method_decision.md).

- Decision doc specifies `Mistral-7B-Instruct-v0.3` (gated on HF). The
  smoke run and all numbers below used **`Mistral-7B-Instruct-v0.2`**
  instead (same architecture/size, ungated) since `HF_TOKEN` isn't set up
  yet in this environment — swap back to v0.3 once it is.

**Fine-tuning method:** QLoRA, 4-bit NF4 quantization, LoRA targeting
`q_proj/k_proj/v_proj/o_proj`. Config used for the smoke run: r=16,
alpha=32, lr=2e-4, 1 epoch (full config specifies r=16/3 epochs; see
[configs/train_config.yaml](../configs/train_config.yaml)). A 6-run sweep
over r ∈ {8,16,32} × lr ∈ {1e-4,2e-4} is built ([scripts/run_sweep.py](../scripts/run_sweep.py))
but not yet executed.

## Dataset

1,480 synthetic tickets (1,332 train / 148 val, stratified 90/10 by
department), built by [scripts/build_dataset.py](../scripts/build_dataset.py)
as a template + LLM mix:
- ~65% from 7 structurally distinct offline templates per department
  (varying framing and where safety cues sit in the text)
- ~35% from a locally-run Ollama model (Mistral, free/no-cost), for
  phrasing diversity templates alone can't produce

Structural diversity (not just dedup/validity) is checked separately via
[scripts/check_diversity.py](../scripts/check_diversity.py) — adding the
LLM-generated fraction roughly doubled the distinct-trigram ratio
(0.19 → 0.37) versus template-only, though it's still below the informal
"healthy" threshold, meaning there's more diversity ceiling to break if
the full run underperforms. See [01_use_case.md §3](01_use_case.md#3-data-source-plan)
for the full data-source rationale.

## Training Config

| | |
|---|---|
| Base model | mistralai/Mistral-7B-Instruct-v0.2 (smoke run) |
| Quantization | 4-bit NF4, double quant, bf16 compute |
| LoRA | r=16, alpha=32, dropout=0.05, target: q/k/v/o_proj |
| Epochs | 1 (smoke) / 3 (full config default) |
| Batch size | 4 per device, grad accum 4 (effective 16) |
| LR / schedule | 2e-4, cosine, warmup 3% |
| Optimizer | paged_adamw_8bit |
| Hardware | 1x NVIDIA RTX 4080 SUPER (16GB) |
| Gradient checkpointing | on |

Full config: [configs/train_config.yaml](../configs/train_config.yaml).
Smoke-run variant (ungated model, W&B off): [configs/train_config_smoke.yaml](../configs/train_config_smoke.yaml).

## Results (preliminary — smoke scale)

### Training

1 epoch, 84 steps: train loss 2.01 → 0.23, final `eval_loss` **0.233**,
token accuracy climbed to ~93%.

### Task metrics (20 validation examples)

| Metric | Base (zero-shot) | Fine-tuned | Δ |
|---|---|---|---|
| Department accuracy | 1.000 | 1.000 | 0.000 |
| Urgency F1 (macro) | 0.376 | 0.409 | +0.033 |
| Safety-flag recall | 0.333 | **0.857** | **+0.524** |
| ROUGE-L (summary) | 0.351 | **0.832** | **+0.481** |
| Parse failure rate | 60.0% | **0.0%** | **−60pp** |

Full metrics: [results/baseline_metrics.json](../results/baseline_metrics.json),
[results/finetuned_metrics.json](../results/finetuned_metrics.json).

### MMLU retention (catastrophic-forgetting check)

5 categories × 5 questions (25 total — too small to be conclusive, only
confirms the measurement mechanism works):

| | Base | Fine-tuned | Δ |
|---|---|---|---|
| Overall accuracy | 0.600 | 0.600 | 0.000 |

Zero drop across all 5 categories individually. Full breakdown:
[results/mmlu_comparison.json](../results/mmlu_comparison.json).

### Inference benchmark

10 prompts (2 warmup discarded), max_new_tokens=200, 4-bit NF4, single
RTX 4080 SUPER (16GB):

| | Base | Fine-tuned |
|---|---|---|
| Mean latency | 3.733s | 4.145s |
| P95 latency | 4.534s | 4.720s |
| Tokens/sec | 20.6 | 14.1 |

Full results: [results/inference_benchmark.json](../results/inference_benchmark.json).

**Counterintuitive result, flagged rather than smoothed over:** the
fine-tuned adapter is *slower* per-token here, not faster, despite
producing cleaner/shorter JSON output (early EOS) than the base model's
frequent rambling. Two things are likely compounding at this sample
size: (1) LoRA adds a small per-token matmul overhead on every forward
pass, and (2) tokens/sec is a noisy metric when generations stop at
different lengths via EOS — a 10-prompt sample isn't enough to separate
"LoRA overhead" from "this run happened to generate fewer tokens."
Needs a larger, fixed-length-generation benchmark before treating this
as a real regression.

## What Worked

- **JSON format reliability was the single biggest win.** Zero-shot base
  model failed to produce parseable, schema-valid JSON 60% of the time;
  after 1 epoch of QLoRA, 0% failures on the same 20 examples. This
  alone validates the "consistent structured output at scale" argument
  for fine-tuning made in the use-case doc.
- **Safety-flag recall and summary quality improved substantially**
  (+0.52 recall, +0.48 ROUGE-L) even from a single epoch — suggesting
  the implicit-judgment-cue design in the templates (safety cues at
  front/mid/end/implicit position) gave the model real signal to learn
  from, not just format mimicry.
- **No measurable MMLU degradation** in the smoke sample — QLoRA's
  narrow adapter (q/k/v/o_proj only, no MLP layers touched) appears to
  be doing its job of leaving general capability alone, though this
  needs the full 200-question run to trust.
- **Department accuracy was already perfect zero-shot** — confirms the
  use-case doc's point that department is the easy part; urgency/safety
  judgment is where fine-tuning earns its keep.
- **Free/local tooling held up end-to-end**: Ollama for LLM-augmented
  data generation, all evaluation and training on a single 16GB
  consumer GPU — no cloud spend for any of this.

## What Didn't (or isn't resolved yet)

- **Inference throughput regressed in the small benchmark** (20.6 → 14.1
  tok/s) — unexpected and unexplained at this sample size; needs a
  larger/fixed-length benchmark to confirm whether this is real LoRA
  overhead or measurement noise before it's treated as a finding.
- **Urgency F1 barely moved** (+0.033) — still the weakest metric by a
  wide margin relative to its target (≥0.85 in the use-case doc). Either
  needs more epochs, a higher LoRA rank, or the dataset needs clearer
  urgency signal (the synthetic urgency labels are randomly sampled from
  a pool per template, which may be too noisy a training signal — worth
  auditing before assuming it's a training problem).
- **All numbers are smoke-scale** (20/148 val examples, 25/200 MMLU
  questions, 1/3 epochs) — directionally encouraging but not a result to
  cite as final.
- **The sweep (r/lr grid) hasn't been run** — currently training on a
  single (r=16, lr=2e-4) config with no comparison point for whether
  it's actually the best choice in that space.
- **v0.2 vs v0.3 base model mismatch** — the decision doc calls for the
  gated v0.3; results here are on the ungated v0.2 stand-in. Needs
  re-validation once `HF_TOKEN` is set up, in case behavior differs
  meaningfully between the two.

## Next Steps

1. Set up `HF_TOKEN`, switch to `Mistral-7B-Instruct-v0.3` per the
   decision doc, and re-run.
2. Run the full 6-run sweep (`scripts/run_sweep.py`) over r ∈ {8,16,32} ×
   lr ∈ {1e-4, 2e-4}; pick the config via `results/sweep_summary.md`.
3. Full-scale run of the winning config: 3 epochs, full 148-example val
   set, full 200-question MMLU subset, full inference benchmark.
4. Audit the synthetic urgency labels for noise before concluding urgency
   F1 is a modeling problem rather than a data problem.
5. If urgency F1 still lags after the above, consider raising LoRA rank
   further or expanding template/LLM-generation slot-filler diversity per
   [scripts/check_diversity.py](../scripts/check_diversity.py)'s distinct-3
   signal.
6. Publish the winning adapter + model card (see [model_card/README.md](../model_card/README.md)).
