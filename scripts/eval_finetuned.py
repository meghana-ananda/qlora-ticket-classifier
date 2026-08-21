"""
Post-fine-tuning evaluation: task metrics + catastrophic-forgetting check.

1. Loads the base model + a trained LoRA adapter, runs the identical eval
   pipeline used by baseline_eval.py on data/val.jsonl, and saves
   results/finetuned_metrics.json.

2. Runs an MMLU subset (5 categories, ~40 questions each, ~200 total) on
   BOTH the base model and the fine-tuned model, to check whether QLoRA
   training degraded general knowledge. The base model and adapter share
   one loaded copy of the base weights — PEFT's `disable_adapter()`
   context toggles between "base" and "fine-tuned" behavior without a
   second 7B load, so this fits the same GPU budget as everything else.
   Saves results/mmlu_comparison.json.

3. Prints a side-by-side table: task metric (base vs fine-tuned, reading
   results/baseline_metrics.json if present) and MMLU retention.

The task-eval logic (prompting, JSON parsing, metrics) is imported from
scripts/eval_utils.py / scripts/baseline_eval.py, unchanged, so this stays
apples-to-apples with the pre-fine-tuning baseline.

Usage:
    python scripts/eval_finetuned.py --adapter-path checkpoints/my-run/final
    python scripts/eval_finetuned.py --adapter-path checkpoints/my-run/final --mmlu-limit-per-category 10   # smoke test
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_eval import DEFAULT_MODEL_ID, generate, load_model, run_eval  # noqa: E402
from eval_utils import compute_metrics, load_jsonl  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAL_FILE = PROJECT_ROOT / "data" / "val.jsonl"
DEFAULT_TASK_OUTPUT = PROJECT_ROOT / "results" / "finetuned_metrics.json"
DEFAULT_MMLU_OUTPUT = PROJECT_ROOT / "results" / "mmlu_comparison.json"
DEFAULT_BASELINE_METRICS = PROJECT_ROOT / "results" / "baseline_metrics.json"

MMLU_CATEGORIES = [
    "high_school_mathematics",
    "college_biology",
    "us_foreign_policy",
    "professional_law",
    "computer_security",
]
MMLU_N_PER_CATEGORY = 40  # 5 categories x 40 = ~200 questions
LETTERS = ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# Part 1: task eval (reuses baseline_eval's pipeline unchanged)
# ---------------------------------------------------------------------------

def run_task_eval(model, tokenizer, val_path, output_path, limit=None, max_new_tokens=200, adapter_path=None, model_id=None):
    examples = load_jsonl(val_path)
    if limit:
        examples = examples[:limit]

    print(f"Running task eval on {len(examples)} validation examples...", file=sys.stderr)
    start = time.time()
    records = run_eval(model, tokenizer, examples, max_new_tokens=max_new_tokens)
    elapsed = time.time() - start

    metrics = compute_metrics(records)

    result = {
        "run_type": "finetuned_adapter",
        "model_id": model_id,
        "adapter_path": adapter_path,
        # Stored relative to the repo root so results files don't embed
        # this machine's absolute local path.
        "val_file": str(val_path.relative_to(PROJECT_ROOT)) if val_path.is_absolute() and PROJECT_ROOT in val_path.parents else str(val_path),
        "n_examples_requested": len(examples),
        "elapsed_seconds": round(elapsed, 1),
        "metrics": metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


# ---------------------------------------------------------------------------
# Part 2: MMLU subset — catastrophic-forgetting check
# ---------------------------------------------------------------------------

def load_mmlu_subset(categories, n_per_category, seed=42):
    from datasets import load_dataset

    subset = {}
    for category in categories:
        ds = load_dataset("cais/mmlu", category, split="test")
        ds = ds.shuffle(seed=seed).select(range(min(n_per_category, len(ds))))
        subset[category] = ds
    return subset


def build_mmlu_prompt(question, choices):
    lines = [
        "The following is a multiple-choice question. Answer with ONLY the letter "
        "of the correct choice (A, B, C, or D) and nothing else.",
        "",
        f"Question: {question}",
    ]
    for letter, choice in zip(LETTERS, choices):
        lines.append(f"{letter}) {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


_MMLU_ANSWER_RE = re.compile(r"(?<![A-Za-z])([A-Da-d])(?![A-Za-z])")


def parse_mmlu_answer(raw_text):
    """
    Extract a standalone A/B/C/D letter (not a letter embedded inside a
    word — e.g. the 'a' in "answer" must NOT match) from the model's
    generation. Returns the first such standalone letter, or None.
    """
    match = _MMLU_ANSWER_RE.search(raw_text.strip())
    return match.group(1).upper() if match else None


def run_mmlu_eval(model, tokenizer, mmlu_subset, use_base_weights, verbose_every=50):
    """
    use_base_weights=True runs generation with the LoRA adapter disabled
    (peft's disable_adapter context), i.e. the untouched base model.
    use_base_weights=False runs with the adapter active (fine-tuned model).
    """
    import contextlib

    from peft import PeftModel

    ctx = model.disable_adapter() if (use_base_weights and isinstance(model, PeftModel)) else contextlib.nullcontext()

    per_category = {}
    total_correct = 0
    total_n = 0
    i = 0

    with ctx:
        for category, ds in mmlu_subset.items():
            correct = 0
            n = 0
            for row in ds:
                prompt = build_mmlu_prompt(row["question"], row["choices"])
                raw = generate(model, tokenizer, prompt, max_new_tokens=5)
                pred_letter = parse_mmlu_answer(raw)
                true_letter = LETTERS[row["answer"]]
                if pred_letter == true_letter:
                    correct += 1
                n += 1
                i += 1
                if verbose_every and i % verbose_every == 0:
                    print(f"  ...{i} MMLU questions evaluated", file=sys.stderr)

            per_category[category] = {"correct": correct, "n": n, "accuracy": correct / n if n else None}
            total_correct += correct
            total_n += n

    return {
        "overall_accuracy": total_correct / total_n if total_n else None,
        "overall_correct": total_correct,
        "overall_n": total_n,
        "per_category": per_category,
    }


# ---------------------------------------------------------------------------
# Part 3: side-by-side reporting
# ---------------------------------------------------------------------------

TASK_METRIC_KEYS = [
    ("department_accuracy", "Department Accuracy"),
    ("urgency_f1_macro", "Urgency F1 (macro)"),
    ("safety_flag_recall", "Safety-Flag Recall"),
    ("rouge_l_f1", "ROUGE-L (summary)"),
    ("parse_failure_rate", "Parse Failure Rate"),
]


def fmt(v):
    if v is None:
        return "--"
    return f"{v:.3f}"


def print_comparison(baseline_metrics, finetuned_metrics, mmlu_result):
    print("\n" + "=" * 72)
    print("Task metric comparison (base vs fine-tuned)")
    print("=" * 72)
    print(f"{'Metric':24s} {'Base':>12s} {'Fine-tuned':>14s} {'Delta':>10s}")
    print("-" * 72)
    for key, label in TASK_METRIC_KEYS:
        base_v = baseline_metrics.get(key) if baseline_metrics else None
        ft_v = finetuned_metrics.get(key)
        delta = (ft_v - base_v) if (base_v is not None and ft_v is not None) else None
        print(f"{label:24s} {fmt(base_v):>12s} {fmt(ft_v):>14s} {fmt(delta):>10s}")

    print("\n" + "=" * 72)
    print("MMLU retention check (catastrophic-forgetting proxy)")
    print("=" * 72)
    base_mmlu = mmlu_result["base"]
    ft_mmlu = mmlu_result["finetuned"]
    print(f"{'Category':28s} {'Base Acc':>10s} {'FT Acc':>10s} {'Delta':>8s}")
    print("-" * 72)
    for category in MMLU_CATEGORIES:
        b = base_mmlu["per_category"].get(category, {}).get("accuracy")
        f = ft_mmlu["per_category"].get(category, {}).get("accuracy")
        d = (f - b) if (b is not None and f is not None) else None
        print(f"{category:28s} {fmt(b):>10s} {fmt(f):>10s} {fmt(d):>8s}")
    print("-" * 72)
    b_overall = base_mmlu["overall_accuracy"]
    f_overall = ft_mmlu["overall_accuracy"]
    d_overall = (f_overall - b_overall) if (b_overall is not None and f_overall is not None) else None
    print(f"{'OVERALL':28s} {fmt(b_overall):>10s} {fmt(f_overall):>10s} {fmt(d_overall):>8s}")
    print("=" * 72)
    if d_overall is not None and d_overall < -0.05:
        print(
            f"Warning: MMLU accuracy dropped {abs(d_overall):.1%} after fine-tuning — "
            "check for catastrophic forgetting before shipping this adapter."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter-path", type=str, required=True, help="Path to the trained LoRA adapter dir (e.g. checkpoints/{run_name}/final).")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="Base model id the adapter was trained on top of.")
    parser.add_argument("--val-file", type=str, default=str(DEFAULT_VAL_FILE), help="Path to validation JSONL for task eval.")
    parser.add_argument("--task-output", type=str, default=str(DEFAULT_TASK_OUTPUT), help="Where to save task metrics JSON.")
    parser.add_argument("--mmlu-output", type=str, default=str(DEFAULT_MMLU_OUTPUT), help="Where to save MMLU comparison JSON.")
    parser.add_argument("--baseline-metrics", type=str, default=str(DEFAULT_BASELINE_METRICS), help="Path to baseline_metrics.json for the comparison table (optional).")
    parser.add_argument("--limit", type=int, default=None, help="Limit task-eval examples (smoke testing).")
    parser.add_argument("--mmlu-limit-per-category", type=int, default=MMLU_N_PER_CATEGORY, help="Questions per MMLU category (smoke testing).")
    parser.add_argument("--max-new-tokens", type=int, default=200, help="Max generated tokens for task eval.")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization.")
    parser.add_argument("--skip-mmlu", action="store_true", help="Skip the MMLU retention check (task eval only).")
    args = parser.parse_args()

    val_path = Path(args.val_file)
    if not val_path.exists():
        print(f"Validation file not found: {val_path}.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {args.model_id} + adapter {args.adapter_path} (4-bit={not args.no_4bit})...", file=sys.stderr)
    model, tokenizer = load_model(args.model_id, use_4bit=not args.no_4bit, adapter_path=args.adapter_path)

    # --- Part 1: task eval ---
    task_result = run_task_eval(
        model, tokenizer, val_path, Path(args.task_output),
        limit=args.limit, max_new_tokens=args.max_new_tokens,
        adapter_path=args.adapter_path, model_id=args.model_id,
    )
    print(f"Wrote task metrics -> {args.task_output}")

    # --- Part 2: MMLU retention check ---
    mmlu_result = None
    if not args.skip_mmlu:
        print(f"Loading MMLU subset ({len(MMLU_CATEGORIES)} categories x {args.mmlu_limit_per_category})...", file=sys.stderr)
        mmlu_subset = load_mmlu_subset(MMLU_CATEGORIES, args.mmlu_limit_per_category)

        print("Running MMLU on base model (adapter disabled)...", file=sys.stderr)
        base_mmlu = run_mmlu_eval(model, tokenizer, mmlu_subset, use_base_weights=True)

        print("Running MMLU on fine-tuned model (adapter enabled)...", file=sys.stderr)
        ft_mmlu = run_mmlu_eval(model, tokenizer, mmlu_subset, use_base_weights=False)

        mmlu_result = {
            "categories": MMLU_CATEGORIES,
            "n_per_category": args.mmlu_limit_per_category,
            "model_id": args.model_id,
            "adapter_path": args.adapter_path,
            "base": base_mmlu,
            "finetuned": ft_mmlu,
            "retention_delta": (
                ft_mmlu["overall_accuracy"] - base_mmlu["overall_accuracy"]
                if base_mmlu["overall_accuracy"] is not None and ft_mmlu["overall_accuracy"] is not None
                else None
            ),
        }

        mmlu_output_path = Path(args.mmlu_output)
        mmlu_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(mmlu_output_path, "w", encoding="utf-8") as f:
            json.dump(mmlu_result, f, ensure_ascii=False, indent=2)
        print(f"Wrote MMLU comparison -> {args.mmlu_output}")

    # --- Part 3: side-by-side comparison ---
    baseline_metrics = None
    baseline_path = Path(args.baseline_metrics)
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline_metrics = json.load(f).get("metrics")
    else:
        print(f"Note: {baseline_path} not found — task comparison table will only show fine-tuned numbers.", file=sys.stderr)

    if mmlu_result:
        print_comparison(baseline_metrics, task_result["metrics"], mmlu_result)
    else:
        print("\n" + "=" * 72)
        print("Task metric comparison (base vs fine-tuned)")
        print("=" * 72)
        for key, label in TASK_METRIC_KEYS:
            base_v = baseline_metrics.get(key) if baseline_metrics else None
            ft_v = task_result["metrics"].get(key)
            print(f"{label:24s} base={fmt(base_v)}  fine-tuned={fmt(ft_v)}")


if __name__ == "__main__":
    main()
