"""
Inference latency/throughput benchmark: base model vs fine-tuned adapter,
on the same loaded weights (adapter toggled via PEFT's disable_adapter(),
same trick used in eval_finetuned.py) so timing differences reflect the
adapter's forward-pass overhead, not a different load.

Saves results/inference_benchmark.json.

Usage:
    python scripts/benchmark_inference.py --adapter-path checkpoints/my-run/final
    python scripts/benchmark_inference.py --adapter-path checkpoints/my-run/final --n 10 --warmup 2
"""

import argparse
import contextlib
import json
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_eval import DEFAULT_MODEL_ID, build_prompt, load_model  # noqa: E402
from eval_utils import load_jsonl  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAL_FILE = PROJECT_ROOT / "data" / "val.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "inference_benchmark.json"


def timed_generate(model, tokenizer, prompt, max_new_tokens):
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.perf_counter() - start
    n_new_tokens = output_ids.shape[1] - inputs["input_ids"].shape[1]
    return elapsed, n_new_tokens


def benchmark(model, tokenizer, prompts, max_new_tokens, warmup, use_base_weights):
    from peft import PeftModel

    ctx = model.disable_adapter() if (use_base_weights and isinstance(model, PeftModel)) else contextlib.nullcontext()
    latencies, tokens_per_sec = [], []

    with ctx:
        for i, prompt in enumerate(prompts):
            elapsed, n_tokens = timed_generate(model, tokenizer, prompt, max_new_tokens)
            if i < warmup:
                continue  # discard warmup runs (first-call CUDA/cache overhead)
            latencies.append(elapsed)
            if elapsed > 0:
                tokens_per_sec.append(n_tokens / elapsed)

    return {
        "n_measured": len(latencies),
        "mean_latency_s": statistics.mean(latencies) if latencies else None,
        "p50_latency_s": statistics.median(latencies) if latencies else None,
        "p95_latency_s": (sorted(latencies)[int(0.95 * (len(latencies) - 1))] if len(latencies) > 1 else (latencies[0] if latencies else None)),
        "mean_tokens_per_sec": statistics.mean(tokens_per_sec) if tokens_per_sec else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter-path", type=str, required=True, help="Path to the trained LoRA adapter dir.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--val-file", type=str, default=str(DEFAULT_VAL_FILE))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--n", type=int, default=15, help="Number of prompts to time (after warmup).")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup generations to discard before timing.")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    examples = load_jsonl(Path(args.val_file))[: args.n + args.warmup]

    print(f"Loading {args.model_id} + adapter {args.adapter_path}...", file=sys.stderr)
    model, tokenizer = load_model(args.model_id, use_4bit=not args.no_4bit, adapter_path=args.adapter_path)

    prompts = [build_prompt(tokenizer, ex["instruction"], ex["input"]) for ex in examples]

    print(f"Benchmarking base model ({len(prompts)} prompts, {args.warmup} warmup)...", file=sys.stderr)
    base_result = benchmark(model, tokenizer, prompts, args.max_new_tokens, args.warmup, use_base_weights=True)

    print(f"Benchmarking fine-tuned model ({len(prompts)} prompts, {args.warmup} warmup)...", file=sys.stderr)
    ft_result = benchmark(model, tokenizer, prompts, args.max_new_tokens, args.warmup, use_base_weights=False)

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    result = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "quantization": "4bit_nf4" if not args.no_4bit else "none",
        "gpu": gpu_name,
        "max_new_tokens": args.max_new_tokens,
        "n_prompts_measured": args.n,
        "n_warmup": args.warmup,
        "base": base_result,
        "finetuned": ft_result,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("Inference benchmark (base vs fine-tuned)")
    print("=" * 60)
    print(f"GPU: {gpu_name} | max_new_tokens={args.max_new_tokens} | n={args.n} (+{args.warmup} warmup discarded)")
    print(f"{'':20s} {'Base':>12s} {'Fine-tuned':>12s}")
    print(f"{'Mean latency (s)':20s} {base_result['mean_latency_s']:>12.3f} {ft_result['mean_latency_s']:>12.3f}")
    print(f"{'P95 latency (s)':20s} {base_result['p95_latency_s']:>12.3f} {ft_result['p95_latency_s']:>12.3f}")
    print(f"{'Tokens/sec':20s} {base_result['mean_tokens_per_sec']:>12.1f} {ft_result['mean_tokens_per_sec']:>12.1f}")
    print(f"\nWrote results -> {output_path}")


if __name__ == "__main__":
    main()
