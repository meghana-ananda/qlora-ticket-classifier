"""
Environment sanity check for QLoRA fine-tuning.

Verifies:
  1. GPU availability (CUDA-visible device(s))
  2. bitsandbytes 4-bit quantization support
  3. Hugging Face authentication (HF_TOKEN valid)

Run: python scripts/check_env.py
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

PASS = "PASS"
FAIL = "FAIL"

results = []


def report(check_name, ok, detail=""):
    status = PASS if ok else FAIL
    results.append(ok)
    line = f"[{status}] {check_name}"
    if detail:
        line += f" — {detail}"
    print(line)


def check_gpu():
    try:
        import torch
    except ImportError:
        report("GPU availability", False, "torch is not installed")
        return

    if not torch.cuda.is_available():
        report("GPU availability", False, "torch.cuda.is_available() returned False — no CUDA GPU visible")
        return

    device_count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(device_count)]
    detail = f"{device_count} device(s) found: {', '.join(names)}"
    report("GPU availability", True, detail)


def check_bitsandbytes_4bit():
    try:
        import torch
        import bitsandbytes as bnb
    except ImportError as e:
        report("bitsandbytes 4-bit support", False, f"import failed ({e})")
        return

    if not torch.cuda.is_available():
        report("bitsandbytes 4-bit support", False, "skipped — no CUDA GPU available")
        return

    try:
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        # Exercise the actual 4-bit linear kernel rather than just
        # constructing the config, to catch broken CUDA builds of bnb.
        layer = bnb.nn.Linear4bit(
            16, 16, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4"
        ).to("cuda")
        x = torch.randn(2, 16, dtype=torch.bfloat16, device="cuda")
        _ = layer(x)
        report("bitsandbytes 4-bit support", True, f"bitsandbytes {bnb.__version__}, NF4 Linear4bit forward pass OK")
    except Exception as e:
        report("bitsandbytes 4-bit support", False, f"4-bit kernel test failed ({e})")


def check_hf_auth():
    token = os.environ.get("HF_TOKEN")
    if not token:
        report("Hugging Face authentication", False, "HF_TOKEN not set (check your .env)")
        return

    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        user_info = api.whoami()
        username = user_info.get("name", "<unknown>")
        report("Hugging Face authentication", True, f"authenticated as '{username}'")
    except Exception as e:
        report("Hugging Face authentication", False, f"token present but validation failed ({e})")


def main():
    print("Running environment checks for QLoRA fine-tuning...\n")
    check_gpu()
    check_bitsandbytes_4bit()
    check_hf_auth()

    print()
    if all(results):
        print(f"All checks passed ({len(results)}/{len(results)}). Environment is ready.")
        sys.exit(0)
    else:
        passed = sum(results)
        print(f"{passed}/{len(results)} checks passed. Fix the FAIL items above before training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
