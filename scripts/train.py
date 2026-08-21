"""
QLoRA fine-tuning of the base model (docs/02_model_method_decision.md) on
the ticket-classification dataset, via TRL's SFTTrainer.

All hyperparameters live in a YAML config (default: configs/train_config.yaml)
so sweeps don't require editing this file — copy the config, tweak values,
point --config at the copy.

Saves the trained LoRA adapter to checkpoints/{run_name}/final/.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/train_config_r8.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import build_messages  # noqa: E402 — reused so training prompts match eval prompts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train_config.yaml"


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_quantization_config(cfg):
    import torch
    from transformers import BitsAndBytesConfig

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    return BitsAndBytesConfig(
        load_in_4bit=cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=dtype_map.get(cfg.get("bnb_4bit_compute_dtype", "bfloat16"), torch.bfloat16),
        bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
    )


def build_lora_config(cfg):
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.get("r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        bias=cfg.get("bias", "none"),
        task_type=cfg.get("task_type", "CAUSAL_LM"),
    )


def load_model_and_tokenizer(model_cfg, quant_cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = model_cfg["model_id"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = build_quantization_config(quant_cfg)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    return model, tokenizer


def formatting_func(tokenizer):
    """
    Returns a function that renders a training example into the full
    chat-formatted text (prompt + target completion). Uses the SAME
    `build_messages` helper as scripts/eval_utils.py so the model is
    trained on exactly the prompt shape it will be evaluated with.
    """

    def _format(example):
        messages = build_messages(example["instruction"], example["input"])
        messages.append({"role": "assistant", "content": example["output"]})
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            # Fallback for chat templates that reject a system role.
            folded = [
                {"role": "user", "content": f"{example['instruction']}\n\n{example['input']}"},
                {"role": "assistant", "content": example["output"]},
            ]
            return tokenizer.apply_chat_template(folded, tokenize=False, add_generation_prompt=False)

    return _format


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to YAML training config.")
    args = parser.parse_args()

    config = load_config(args.config)

    run_name = config.get("run_name", "run")
    model_cfg = config["model"]
    quant_cfg = config.get("quantization", {})
    lora_cfg = config.get("lora", {})
    data_cfg = config["data"]
    train_cfg = config["training"]
    wandb_cfg = config.get("wandb", {})

    import os
    os.environ["WANDB_PROJECT"] = wandb_cfg.get("project", "llm-finetuning")
    if wandb_cfg.get("entity"):
        os.environ["WANDB_ENTITY"] = wandb_cfg["entity"]

    from datasets import load_dataset
    from peft import prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    print(f"Loading model {model_cfg['model_id']} in 4-bit...")
    model, tokenizer = load_model_and_tokenizer(model_cfg, quant_cfg)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=train_cfg.get("gradient_checkpointing", True))

    lora_config = build_lora_config(lora_cfg)

    print(f"Loading dataset: train={data_cfg['train_file']}, val={data_cfg['val_file']}")
    dataset = load_dataset(
        "json",
        data_files={"train": data_cfg["train_file"], "validation": data_cfg["val_file"]},
    )

    output_dir = str(Path(train_cfg.get("output_dir", "checkpoints")) / run_name)

    sft_config = SFTConfig(
        output_dir=output_dir,
        run_name=run_name,
        num_train_epochs=train_cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=train_cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        logging_steps=train_cfg.get("logging_steps", 10),
        eval_strategy=train_cfg.get("eval_strategy", "steps"),
        eval_steps=train_cfg.get("eval_steps", 50),
        save_strategy=train_cfg.get("save_strategy", "steps"),
        save_steps=train_cfg.get("save_steps", 50),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        bf16=train_cfg.get("bf16", True),
        seed=train_cfg.get("seed", 42),
        report_to=train_cfg.get("report_to", "wandb"),
        max_length=model_cfg.get("max_seq_length", 1024),
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        formatting_func=formatting_func(tokenizer),
        processing_class=tokenizer,
    )

    print(f"Starting training — run_name={run_name}, output_dir={output_dir}")
    trainer.train()

    final_dir = str(Path(output_dir) / "final")
    trainer.save_model(final_dir)  # saves the LoRA adapter (peft model), not full weights
    tokenizer.save_pretrained(final_dir)
    print(f"Saved LoRA adapter -> {final_dir}")

    # Final eval pass, saved alongside the adapter so downstream tooling
    # (e.g. scripts/run_sweep.py) can read val loss without re-parsing logs.
    import json as _json

    eval_metrics = trainer.evaluate()
    with open(Path(final_dir) / "train_eval_result.json", "w", encoding="utf-8") as f:
        _json.dump({"run_name": run_name, "config_path": str(args.config), "eval_metrics": eval_metrics}, f, indent=2)
    print(f"Final eval_loss: {eval_metrics.get('eval_loss')}")


if __name__ == "__main__":
    main()
