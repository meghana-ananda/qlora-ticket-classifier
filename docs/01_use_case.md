# Use Case: Steel-Industry Support Ticket Classification

## 1. The Task

Steel manufacturers run maintenance and operations desks that field a constant
stream of free-text support tickets from plant floor staff — equipment
failures, quality deviations, safety incidents, logistics delays. Triage
teams currently read each ticket and manually route it to the right team
(Maintenance, Quality, Safety, Logistics, IT) and tag its urgency. This model
automates that first pass: given raw ticket text, it outputs a structured
classification.

**Input:**
> "Ticket #4471 — Line 3 continuous caster showing intermittent mold level
> sensor faults since shift change. Operator bypassed alarm twice to keep
> pouring. No slag entrapment observed yet but risk is rising."

**Output:**
```json
{
  "department": "Maintenance",
  "category": "Sensor/Instrumentation Fault",
  "urgency": "High",
  "safety_flag": true,
  "summary": "Caster mold level sensor intermittently failing; operator bypassing alarms — escalate before quality/safety impact."
}
```

## 2. Why Fine-Tuning, Not Just Prompting

- **Domain-specific vocabulary and shorthand.** Terms like "mold level
  sensor," "slag entrapment," and equipment/line naming conventions are
  steel-industry-specific and inconsistently explained in tickets. A
  general-purpose model needs this pattern baked in, not re-explained every
  call.
- **Consistent structured output at scale.** Triage runs thousands of
  tickets/month; prompting can produce this schema per-call, but reliability
  drifts across edge cases (ambiguous department, multi-issue tickets) in
  ways few-shot examples in a prompt can't fully pin down.
- **Implicit, non-obvious labeling logic.** "Safety flag" often depends on
  subtle cues (e.g., "operator bypassed alarm") that aren't explicit
  keywords — this is exactly the kind of judgment call that's cheap to teach
  via labeled examples but expensive to hand-encode in prompt rules.
- **Latency/cost at production volume.** A fine-tuned smaller model serving
  this narrow task beats paying frontier-model prices with a long
  instruction+examples prompt on every ticket.

## 3. Data Source Plan

No real plant ticket data is available for a portfolio project, so the
training set is synthetic, built by [scripts/build_dataset.py](../scripts/build_dataset.py) as a
**template + LLM mix**:

- **~65% template-generated (default).** A local, offline bank of 7
  structurally distinct templates per department (direct report, email,
  first-person operator/inspector log, chronological narrative, checklist,
  terse alert, follow-up-on-prior-ticket) — varying not just slot-filler
  words but sentence framing and *where* safety-relevant cues appear in
  the text (front, middle, end, or implied rather than keyworded). This
  runs with zero external calls.
- **~35% LLM-generated** (`--llm-fraction`, configurable), for phrasing
  diversity a fixed template bank can't reach. Default provider is a
  locally-running **Ollama** model (free, no API key, no cost — see
  README) rather than a paid API; a paid Anthropic provider is available
  as an opt-in alternative. Both sources are validated against the
  identical output schema before being merged — cleaning and stratified
  splitting don't distinguish where an example came from.
- The LLM path is explicitly gated (opt-in flag + confirmation
  environment variable) regardless of provider, so no generation calls
  happen without deliberate confirmation first.
- **Validation is two-layered, not one:** the cleaning pass (dedup, length
  filtering, schema/format validation) only proves examples are
  *well-formed*; [scripts/check_diversity.py](../scripts/check_diversity.py) separately checks whether
  they're *structurally diverse* per department, using TF-IDF pairwise
  similarity and distinct-trigram ratio. A dataset can pass cleaning
  100% and still fail the diversity check if it's dominated by one or
  two templates — that's the specific failure mode this second pass
  exists to catch.

## 4. Success Metrics

These are reported as measured results rather than fixed pass/fail
thresholds — at this stage of the project the goal is to see where each
metric actually lands and iterate, not to gate progress on hitting a
number decided before any training run existed.

**Task-specific (quantitative):**
- **Department routing accuracy** — measured against a human-labeled
  holdout set and reported as-is.
- **Urgency classification F1** (macro, across Low/Medium/High) —
  reported; this is the hardest label in the schema and expected to need
  the most iteration.
- **Safety-flag recall** — reported as the primary guardrail metric;
  false negatives here are the costliest failure mode, so this number
  matters most even without a fixed bar.
- **Summary quality (ROUGE-L vs. reference summaries)** — tracked as a
  secondary signal, not the primary bar.

**Qualitative:**
- **Human spot-check pass rate** — reported; a domain reviewer rates a
  sample of model outputs as "would route this the same way."
- **Failure mode review** — misclassifications manually audited to confirm
  errors are reasonable edge cases (ambiguous tickets), not systematic
  blind spots.
- **Comparison baseline** — measured against zero-shot/few-shot prompting
  of a general-purpose model on the same holdout set, to demonstrate
  fine-tuning's marginal lift.
