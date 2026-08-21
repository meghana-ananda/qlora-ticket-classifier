"""
Evaluation of the base model — or a fine-tuned LoRA adapter on top of it —
on data/val.jsonl.

With no --adapter-path, this is the pre-fine-tuning baseline: loads the
base model chosen in docs/02_model_method_decision.md (Mistral 7B v0.3,
4-bit) and runs it zero-shot on the validation set, producing the task
metrics defined in docs/01_use_case.md:
  - department_accuracy, urgency_f1_macro, safety_flag_recall, rouge_l_f1

With --adapter-path, the identical model+prompting+parsing+metric pipeline
runs against a trained LoRA adapter (e.g. checkpoints/{run_name}/final),
so results are directly comparable to the baseline — used by
scripts/run_sweep.py to score each sweep run on the same footing.

All prompting/parsing/metric logic lives in scripts/eval_utils.py and MUST
be reused unchanged across baseline and adapter runs — only the loaded
model/adapter should differ, so any comparison is apples-to-apples.

Usage:
    python scripts/baseline_eval.py
    python scripts/baseline_eval.py --limit 50          # quick smoke test
    python scripts/baseline_eval.py --model-id mistralai/Mistral-7B-Instruct-v0.3
    python scripts/baseline_eval.py --adapter-path checkpoints/my-run/final
"""

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import build_prompt, compute_metrics, load_jsonl, parse_model_output  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAL_FILE = PROJECT_ROOT / "data" / "val.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "baseline_metrics.json"
# Note: Mistral-7B-Instruct-v0.3 (the pick in docs/02_model_method_decision.md)
# is gated on Hugging Face and requires an HF_TOKEN with the license accepted.
# Defaulting to v0.2 here instead — same architecture/size, Apache 2.0, no
# gate — so baseline eval can run without a token. Pass --model-id to use
# v0.3 (or any other model) once HF_TOKEN is set up.
DEFAULT_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"


def load_model(model_id, use_4bit=True, adapter_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not use_4bit else None,
    )

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, max_new_tokens=200):
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_eval(model, tokenizer, examples, max_new_tokens=200, verbose_every=25):
    records = []
    for i, ex in enumerate(examples):
        prompt = build_prompt(tokenizer, ex["instruction"], ex["input"])
        raw_output = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        prediction, error = parse_model_output(raw_output)

        try:
            reference = json.loads(ex["output"])
        except (json.JSONDecodeError, TypeError):
            # A malformed reference is a dataset bug, not a model failure —
            # skip it rather than silently scoring against garbage.
            continue

        records.append({
            "input": ex["input"],
            "reference": reference,
            "prediction": prediction,
            "raw_output": raw_output,
            "parse_error": error,
        })

        if verbose_every and (i + 1) % verbose_every == 0:
            print(f"  ...{i + 1}/{len(examples)} examples evaluated", file=sys.stderr)

    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HF model id to evaluate.")
    parser.add_argument("--val-file", type=str, default=str(DEFAULT_VAL_FILE), help="Path to validation JSONL.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Path to write metrics JSON.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples (smoke testing).")
    parser.add_argument("--max-new-tokens", type=int, default=200, help="Max generated tokens per example.")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization (needs more VRAM).")
    parser.add_argument("--save-predictions", action="store_true", help="Also save per-example predictions alongside metrics.")
    parser.add_argument("--adapter-path", type=str, default=None, help="Path to a trained LoRA adapter dir to evaluate on top of --model-id (e.g. checkpoints/{run_name}/final). Omit for the zero-shot base-model baseline.")
    args = parser.parse_args()

    val_path = Path(args.val_file)
    if not val_path.exists():
        print(f"Validation file not found: {val_path}. Run scripts/build_dataset.py first.", file=sys.stderr)
        sys.exit(1)

    examples = load_jsonl(val_path)
    if args.limit:
        examples = examples[: args.limit]

    adapter_suffix = f" + adapter {args.adapter_path}" if args.adapter_path else ""
    print(f"Loading {args.model_id} ({'4-bit' if not args.no_4bit else 'full precision'}){adapter_suffix}...", file=sys.stderr)
    model, tokenizer = load_model(args.model_id, use_4bit=not args.no_4bit, adapter_path=args.adapter_path)

    print(f"Running baseline eval on {len(examples)} validation examples...", file=sys.stderr)
    start = time.time()
    records = run_eval(model, tokenizer, examples, max_new_tokens=args.max_new_tokens)
    elapsed = time.time() - start

    metrics = compute_metrics(records)

    result = {
        "run_type": "baseline_pre_finetuning" if not args.adapter_path else "finetuned_adapter",
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "quantization": "4bit_nf4" if not args.no_4bit else "none",
        # Stored relative to the repo root (not str(val_path)) so results
        # files don't embed this machine's absolute local path.
        "val_file": str(val_path.relative_to(PROJECT_ROOT)) if val_path.is_absolute() and PROJECT_ROOT in val_path.parents else str(val_path),
        "n_examples_requested": len(examples),
        "elapsed_seconds": round(elapsed, 1),
        "metrics": metrics,
    }

    if args.save_predictions:
        result["predictions"] = records

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("Baseline evaluation results")
    print("=" * 60)
    print(f"Model             : {args.model_id}")
    print(f"Examples evaluated: {metrics['n']} (parsed: {metrics['n_parsed']})")
    if metrics["parse_failure_rate"] is not None:
        print(f"Parse failure rate: {metrics['parse_failure_rate']:.1%}")
    print(f"Department accuracy: {metrics['department_accuracy']}")
    print(f"Urgency F1 (macro) : {metrics['urgency_f1_macro']}")
    print(f"Safety-flag recall : {metrics['safety_flag_recall']}")
    print(f"ROUGE-L F1 (summary): {metrics['rouge_l_f1']}")
    print(f"\nWrote results -> {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
