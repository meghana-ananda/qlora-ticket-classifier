"""
Shared evaluation logic for the ticket-classification task (docs/01_use_case.md).

This module exists so baseline_eval.py (pre-fine-tuning) and the future
post-training eval script use the IDENTICAL prompting, parsing, and metric
code — the only thing that should differ between the two runs is which
model/adapter is loaded. Do not fork this logic per-script; import it.
"""

import json
import re

DEPARTMENTS = ["Maintenance", "Quality", "Safety", "Logistics", "IT"]
URGENCIES = ["Low", "Medium", "High"]
REQUIRED_OUTPUT_KEYS = {"department", "category", "urgency", "safety_flag", "summary"}


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

def build_messages(instruction, ticket_input):
    """
    Chat-format messages for a single example. Reused verbatim at both
    baseline and post-fine-tuning eval time so any metric delta reflects
    the model/weights, not a prompt change.
    """
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": ticket_input},
    ]


def build_prompt(tokenizer, instruction, ticket_input):
    messages = build_messages(instruction, ticket_input)
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        # Fallback for tokenizers/chat templates that reject a system role
        # (e.g. some Mistral configs) — fold system content into the user turn.
        folded = [{"role": "user", "content": f"{instruction}\n\n{ticket_input}"}]
        return tokenizer.apply_chat_template(
            folded, tokenize=False, add_generation_prompt=True
        )


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_model_output(raw_text):
    """
    Extract and validate a classification JSON object from raw model text.
    Returns (parsed_dict_or_None, error_reason_or_None).
    """
    match = _JSON_OBJECT_RE.search(raw_text)
    if not match:
        return None, "no_json_object_found"

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "invalid_json"

    if not REQUIRED_OUTPUT_KEYS.issubset(parsed.keys()):
        return None, "missing_keys"

    if parsed["department"] not in DEPARTMENTS:
        return None, "bad_department"

    if parsed["urgency"] not in URGENCIES:
        return None, "bad_urgency"

    if not isinstance(parsed["safety_flag"], bool):
        return None, "bad_safety_flag"

    return parsed, None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _rouge_l_f1(prediction, reference):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    score = scorer.score(reference, prediction)
    return score["rougeL"].fmeasure


def compute_metrics(records):
    """
    records: list of dicts, each with:
        - reference: parsed ground-truth output dict
        - prediction: parsed model output dict, or None if parsing failed

    Returns a metrics dict matching docs/01_use_case.md §3 (renumbered
    §4 after the Data Source Plan section was added):
      department_accuracy, urgency_f1_macro, safety_flag_recall,
      rouge_l_f1 (summary quality), plus parse_failure_rate and n.
    """
    from sklearn.metrics import f1_score, recall_score

    n = len(records)
    parsed_records = [r for r in records if r["prediction"] is not None]
    n_parsed = len(parsed_records)
    parse_failure_rate = 1.0 - (n_parsed / n) if n else None

    if n_parsed == 0:
        return {
            "n": n,
            "n_parsed": 0,
            "parse_failure_rate": parse_failure_rate,
            "department_accuracy": None,
            "urgency_f1_macro": None,
            "safety_flag_recall": None,
            "rouge_l_f1": None,
        }

    dept_correct = sum(
        1 for r in parsed_records
        if r["prediction"]["department"] == r["reference"]["department"]
    )
    department_accuracy = dept_correct / n_parsed

    y_true_urgency = [r["reference"]["urgency"] for r in parsed_records]
    y_pred_urgency = [r["prediction"]["urgency"] for r in parsed_records]
    urgency_f1_macro = f1_score(
        y_true_urgency, y_pred_urgency, labels=URGENCIES, average="macro", zero_division=0
    )

    y_true_safety = [bool(r["reference"]["safety_flag"]) for r in parsed_records]
    y_pred_safety = [bool(r["prediction"]["safety_flag"]) for r in parsed_records]
    safety_flag_recall = recall_score(
        y_true_safety, y_pred_safety, pos_label=True, zero_division=0
    )

    rouge_scores = [
        _rouge_l_f1(r["prediction"]["summary"], r["reference"]["summary"])
        for r in parsed_records
    ]
    rouge_l_f1 = sum(rouge_scores) / len(rouge_scores)

    return {
        "n": n,
        "n_parsed": n_parsed,
        "parse_failure_rate": parse_failure_rate,
        "department_accuracy": department_accuracy,
        "urgency_f1_macro": urgency_f1_macro,
        "safety_flag_recall": safety_flag_recall,
        "rouge_l_f1": rouge_l_f1,
    }


def load_jsonl(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples
