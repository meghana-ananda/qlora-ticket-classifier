"""
Small grid sweep over LoRA rank and learning rate, driven by
configs/sweep_grid.yaml. Runs scripts/train.py once per (r, lr)
combination, then scripts/baseline_eval.py --adapter-path against the
resulting checkpoint, and collects val loss + one task metric per run
into results/sweep_summary.md (+ .json).

This is a plain Python/subprocess loop over config variants, not a W&B
Sweep agent — simpler to reproduce on Windows, and each run still logs
to the same W&B project (configs/train_config.yaml's wandb.project) so
you can compare runs there too if you prefer that view.

Usage:
    python scripts/run_sweep.py                  # run the full grid
    python scripts/run_sweep.py --dry-run         # print planned runs only
    python scripts/run_sweep.py --skip-training   # only re-score existing checkpoints
"""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SWEEP_CONFIG = PROJECT_ROOT / "configs" / "sweep_grid.yaml"
SWEEP_CONFIGS_DIR = PROJECT_ROOT / "configs" / "sweep"
SWEEP_LOGS_DIR = PROJECT_ROOT / "results" / "sweep_logs"
SWEEP_RESULTS_DIR = PROJECT_ROOT / "results" / "sweep"
SUMMARY_MD = PROJECT_ROOT / "results" / "sweep_summary.md"
SUMMARY_JSON = PROJECT_ROOT / "results" / "sweep_summary.json"


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sanitize_lr(lr):
    return f"{lr:.0e}".replace("+", "").replace("-0", "-")


def build_variant_config(base_config, r, lr, num_train_epochs):
    cfg = copy.deepcopy(base_config)
    run_name = f"sweep-r{r}-lr{sanitize_lr(lr)}"
    cfg["run_name"] = run_name
    cfg["lora"]["r"] = r
    cfg["training"]["learning_rate"] = lr
    if num_train_epochs is not None:
        cfg["training"]["num_train_epochs"] = num_train_epochs
    return run_name, cfg


def run_subprocess(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  $ {' '.join(cmd)}")
    with open(log_path, "w", encoding="utf-8") as log_file:
        result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-config", type=str, default=str(DEFAULT_SWEEP_CONFIG))
    parser.add_argument("--dry-run", action="store_true", help="Print the planned run grid without executing anything.")
    parser.add_argument("--skip-training", action="store_true", help="Skip training; only re-run eval + rebuild the summary from existing checkpoints.")
    args = parser.parse_args()

    sweep_cfg = load_yaml(args.sweep_config)
    base_config = load_yaml(PROJECT_ROOT / sweep_cfg["base_config"])

    r_values = sweep_cfg["lora_r_values"]
    lrs = sweep_cfg["learning_rates"]
    primary_metric = sweep_cfg.get("primary_metric", "department_accuracy")
    num_train_epochs = sweep_cfg.get("num_train_epochs")
    eval_limit = sweep_cfg.get("eval_limit")

    base_model_id = base_config["model"]["model_id"]
    val_file = base_config["data"]["val_file"]

    plan = []
    for r in r_values:
        for lr in lrs:
            run_name, variant_cfg = build_variant_config(base_config, r, lr, num_train_epochs)
            plan.append((run_name, r, lr, variant_cfg))

    print(f"Sweep plan: {len(plan)} runs (r in {r_values}, lr in {lrs})")
    for run_name, r, lr, _ in plan:
        print(f"  - {run_name}: r={r}, lr={lr}")

    if args.dry_run:
        print("\n--dry-run: no training or eval executed.")
        return

    SWEEP_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    SWEEP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_name, r, lr, variant_cfg in plan:
        print(f"\n=== {run_name} (r={r}, lr={lr}) ===")
        variant_path = SWEEP_CONFIGS_DIR / f"{run_name}.yaml"
        with open(variant_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(variant_cfg, f, sort_keys=False)

        adapter_dir = PROJECT_ROOT / variant_cfg["training"].get("output_dir", "checkpoints") / run_name / "final"

        if not args.skip_training:
            train_log = SWEEP_LOGS_DIR / f"{run_name}_train.log"
            rc = run_subprocess(
                [sys.executable, str(PROJECT_ROOT / "scripts" / "train.py"), "--config", str(variant_path)],
                train_log,
            )
            if rc != 0:
                print(f"  [FAIL] training failed (exit {rc}) — see {train_log}. Skipping eval for this run.")
                rows.append({"run_name": run_name, "r": r, "lr": lr, "status": "train_failed"})
                continue

        eval_result_path = adapter_dir / "train_eval_result.json"
        val_loss = None
        if eval_result_path.exists():
            with open(eval_result_path, "r", encoding="utf-8") as f:
                val_loss = json.load(f).get("eval_metrics", {}).get("eval_loss")

        metrics_output = SWEEP_RESULTS_DIR / f"{run_name}_metrics.json"
        eval_log = SWEEP_LOGS_DIR / f"{run_name}_eval.log"
        eval_cmd = [
            sys.executable, str(PROJECT_ROOT / "scripts" / "baseline_eval.py"),
            "--model-id", base_model_id,
            "--adapter-path", str(adapter_dir),
            "--val-file", str(PROJECT_ROOT / val_file),
            "--output", str(metrics_output),
        ]
        if eval_limit:
            eval_cmd += ["--limit", str(eval_limit)]
        rc = run_subprocess(eval_cmd, eval_log)
        if rc != 0:
            print(f"  [FAIL] eval failed (exit {rc}) — see {eval_log}.")
            rows.append({"run_name": run_name, "r": r, "lr": lr, "status": "eval_failed", "val_loss": val_loss})
            continue

        with open(metrics_output, "r", encoding="utf-8") as f:
            metrics = json.load(f)["metrics"]

        rows.append({
            "run_name": run_name,
            "r": r,
            "lr": lr,
            "status": "ok",
            "val_loss": val_loss,
            **{k: metrics.get(k) for k in (
                "department_accuracy", "urgency_f1_macro", "safety_flag_recall",
                "rouge_l_f1", "parse_failure_rate",
            )},
        })
        print(f"  val_loss={val_loss}  {primary_metric}={rows[-1].get(primary_metric)}")

    write_summary(rows, primary_metric)


def write_summary(rows, primary_metric):
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    ok_rows = [r for r in rows if r.get("status") == "ok"]

    best_by_loss = min(ok_rows, key=lambda r: r["val_loss"], default=None) if any(r.get("val_loss") is not None for r in ok_rows) else None
    best_by_metric = max(ok_rows, key=lambda r: (r.get(primary_metric) if r.get(primary_metric) is not None else -1), default=None)

    lines = []
    lines.append("# Hyperparameter Sweep Summary")
    lines.append("")
    lines.append(f"Grid: LoRA rank x learning rate. Primary task metric: `{primary_metric}`.")
    lines.append("")
    lines.append("| Run | r | LR | Val Loss | Dept. Acc. | Urgency F1 | Safety Recall | ROUGE-L | Parse Fail % | Status |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        def fmt(v, pct=False):
            if v is None:
                return "--"
            return f"{v:.1%}" if pct else f"{v:.4f}"

        lines.append(
            f"| {r['run_name']} | {r['r']} | {r['lr']} | {fmt(r.get('val_loss'))} | "
            f"{fmt(r.get('department_accuracy'))} | {fmt(r.get('urgency_f1_macro'))} | "
            f"{fmt(r.get('safety_flag_recall'))} | {fmt(r.get('rouge_l_f1'))} | "
            f"{fmt(r.get('parse_failure_rate'), pct=True)} | {r['status']} |"
        )

    lines.append("")
    if best_by_loss:
        lines.append(f"**Lowest val loss:** `{best_by_loss['run_name']}` (val_loss={best_by_loss['val_loss']:.4f})")
    if best_by_metric:
        lines.append(f"**Best {primary_metric}:** `{best_by_metric['run_name']}` ({primary_metric}={best_by_metric.get(primary_metric)})")
    if best_by_loss and best_by_metric and best_by_loss["run_name"] != best_by_metric["run_name"]:
        lines.append("")
        lines.append(
            "Lowest val loss and best task metric point to different runs — inspect both "
            "before picking a config; val loss alone doesn't guarantee the best structured-"
            "output behavior on this task."
        )
    lines.append("")

    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nWrote {SUMMARY_MD}")
    print(f"Wrote {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
