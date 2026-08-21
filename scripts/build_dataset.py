"""
Build an instruction-tuning dataset for steel-industry support ticket
classification (see docs/01_use_case.md).

Produces JSONL records shaped like:
    {"instruction": ..., "input": <raw ticket text>, "output": <JSON string>}

Pipeline:
  1. Generate raw examples from a template+LLM mix (see NOTE below).
  2. Clean: dedup, length filtering, format validation (same schema for
     both sources).
  3. Stratified 90/10 train/val split (stratified by `department`).
  4. Write data/train.jsonl and data/val.jsonl, print a summary.

  After building, run `python scripts/check_diversity.py` to validate that
  the dataset is structurally diverse, not just deduplicated/well-formed.

NOTE on synthetic data generation:
  The default generator is a local, offline template/combinatorics engine
  (7 structurally distinct templates per department, varying sentence
  framing and where safety cues appear) — it does NOT call any external
  API, so it's safe to run as-is.

  `--llm-fraction F` (0.0-1.0, default 0.0) routes that fraction of the
  target dataset through an LLM instead, for higher linguistic diversity
  than templates alone can produce. Both sources are validated against
  the identical output schema before being mixed together.

  Default provider is `ollama` (--llm-provider ollama) — free and fully
  local: it calls a locally-running Ollama server (https://ollama.com),
  no API key, no external network call, no cost. Requires Ollama
  installed and the model pulled first, e.g. `ollama pull llama3`.
  `--llm-provider anthropic` is also available (paid, requires
  ANTHROPIC_API_KEY) as an alternative.

  Either way, calling out to an LLM is explicitly gated: pass
  --use-llm-api AND set I_CONFIRM_API_USAGE=1 in your environment,
  precisely so a stray `python build_dataset.py` never silently triggers
  generation calls. Ask the user for confirmation before setting that
  variable and running with --use-llm-api.

Usage:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --target 2000 --seed 42
    I_CONFIRM_API_USAGE=1 python scripts/build_dataset.py --use-llm-api --llm-fraction 0.35
    I_CONFIRM_API_USAGE=1 python scripts/build_dataset.py --use-llm-api --llm-provider anthropic --llm-fraction 0.35
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INSTRUCTION = (
    "You are a triage assistant for a steel manufacturing plant. Read the "
    "support ticket below and classify it. Respond with a JSON object with "
    "keys: department (one of Maintenance, Quality, Safety, Logistics, IT), "
    "category (short string), urgency (Low, Medium, High), safety_flag "
    "(true/false), and summary (one sentence)."
)

DEPARTMENTS = ["Maintenance", "Quality", "Safety", "Logistics", "IT"]
REQUIRED_OUTPUT_KEYS = {"department", "category", "urgency", "safety_flag", "summary"}

# ---------------------------------------------------------------------------
# Shared slot-filler pools (used by all template structures below)
# ---------------------------------------------------------------------------
EQUIPMENT = [
    "continuous caster", "mold level sensor", "hot strip mill", "reheat furnace",
    "descaler", "coiler", "pickling line", "annealing furnace", "slitter",
    "ladle furnace", "converter", "rolling stand",
]
SHIFTS = ["shift change", "the night shift", "the day shift start", "the weekend run"]
TIMES = ["06:15", "14:40", "22:05", "09:30", "17:50", "03:20"]
BYPASS_CLAUSES = [
    "operator bypassed the alarm twice to keep production moving",
    "operator flagged it immediately and paused the line",
    "crew lead escalated to supervisor before continuing",
    "no bypass occurred; unit was shut down as precaution",
]
IMPLICIT_RISK_CLAUSES = [
    "the crew kept the line running through the warning light",
    "nobody paused the run despite the recurring alert",
    "the shift continued as scheduled without further review",
    "production continued while the issue was monitored informally",
]
SLAG_CLAUSES = [
    "no slag entrapment observed yet but risk is rising.",
    "quality team has not yet been notified.",
    "risk of downstream damage is considered low for now.",
    "escalating before this affects the next batch.",
]

# ---------------------------------------------------------------------------
# Local, offline template bank for synthetic ticket generation.
#
# Each department has 7 structurally distinct templates: they vary sentence
# framing (direct report, first-person log, email, chronological narrative,
# checklist, terse alert, follow-up-on-prior-ticket) and where the
# safety-relevant cue sits in the text (front, middle, end, or implicit —
# no explicit "bypass"/"alarm" keyword, forcing inference). This is meant
# to stop the model from learning "safety_flag = keyword present" as a
# shortcut. No external API calls happen anywhere in this file by default.
# ---------------------------------------------------------------------------
TEMPLATES = {
    "Maintenance": [
        {  # A: direct report, cue front-loaded
            "category": "Sensor/Instrumentation Fault",
            "lines": [
                "Ticket #{tid} — Line {line} {equipment} showing intermittent {sensor} faults since {shift}. "
                "Operator {bypass_clause}. {slag_clause}",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # B: email/subject style, cue absent (routine wear)
            "category": "Mechanical Wear",
            "lines": [
                "Subject: Bearing vibration on {equipment}, Line {line}\n"
                "Abnormal vibration and noise reported on the {equipment}. Last serviced {days} days ago; "
                "recommend inspection before next run.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # C: first-person operator log, cue mid-sentence
            "category": "Hydraulic Leak",
            "lines": [
                "Operator log ({shift}): noticed hydraulic fluid pooling near the {equipment} on Line {line}; "
                "{slag_clause} logged for maintenance follow-up.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # D: chronological narrative, cue at end
            "category": "Overheating",
            "lines": [
                "At approx. {time}, temperature readings on the {equipment} (Line {line}) began trending above "
                "normal range. By {time2}, readings had not stabilized. {bypass_clause}.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # E: checklist/handover style, cue implicit
            "category": "Scheduled Wear Inspection",
            "lines": [
                "Shift handover notes, Line {line}:\n"
                "- {equipment} due for {days}-day service interval\n"
                "- minor noise noted, {implicit_risk_clause}\n"
                "- flagging for next maintenance window",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # F: terse alert, cue front-loaded
            "category": "Power/Drive Fault",
            "lines": [
                "ALERT — {equipment} drive fault, Line {line}. Repeated trip on restart. {bypass_clause}.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # G: follow-up on prior ticket, cue mid-sentence
            "category": "Sensor/Instrumentation Fault",
            "lines": [
                "Re: Ticket #{prior_tid} — the {sensor} fault on Line {line} {equipment} has recurred; "
                "{implicit_risk_clause} since the last fix. Requesting permanent repair, not a workaround.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False, True],
        },
    ],
    "Quality": [
        {  # A: direct report, cue absent
            "category": "Dimensional Deviation",
            "lines": [
                "Ticket #{tid} — Coil batch {batch} on Line {line} measuring outside thickness tolerance "
                "({delta}mm deviation). QC hold placed on downstream shipment pending re-inspection.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
        {  # B: email style
            "category": "Surface Defect",
            "lines": [
                "Subject: Surface scaling on batch {batch}\n"
                "Surface scaling/pitting observed on Line {line}. Customer spec requires cosmetic grade; "
                "defect rate estimated at {pct}%.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # C: first-person inspector log
            "category": "Chemical Composition Deviation",
            "lines": [
                "Inspector log ({shift}): spectrometer reading on batch {batch} shows carbon content "
                "{pct}% off spec. Isolating batch pending metallurgy review.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
        {  # D: chronological
            "category": "Coating Adhesion Failure",
            "lines": [
                "At {time}, coating adhesion test on batch {batch} (Line {line}) failed peel-strength spec. "
                "Retest at {time2} confirmed the failure across the batch.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
        {  # E: checklist
            "category": "Surface Defect",
            "lines": [
                "QC shift notes, Line {line}:\n"
                "- batch {batch} showing minor pitting\n"
                "- within tolerance but trending up\n"
                "- {implicit_risk_clause}",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # F: terse alert
            "category": "Dimensional Deviation",
            "lines": [
                "ALERT — batch {batch} out-of-spec on Line {line}, {delta}mm deviation. Hold for QC review.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
        {  # G: follow-up
            "category": "Chemical Composition Deviation",
            "lines": [
                "Re: Ticket #{prior_tid} — re-test on batch {batch} still shows composition drift "
                "({pct}% off spec). Recommend halting shipment until root cause is found.",
            ],
            "urgency_pool": ["High"], "safety_flag_pool": [False],
        },
    ],
    "Safety": [
        {  # A: direct report, cue front-loaded, explicit
            "category": "Near-Miss Incident",
            "lines": [
                "Ticket #{tid} — Near-miss reported on Line {line}: {equipment} guard was found open during "
                "operation. No injury occurred; {bypass_clause}.",
            ],
            "urgency_pool": ["High"], "safety_flag_pool": [True],
        },
        {  # B: email style, cue implicit
            "category": "PPE Non-Compliance",
            "lines": [
                "Subject: PPE compliance, Line {line}\n"
                "Floor supervisor flagged repeated PPE non-compliance near {equipment}. "
                "{implicit_risk_clause}. Requesting corrective coaching for {shift} crew.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [True, False],
        },
        {  # C: first-person supervisor log
            "category": "Hazard Observation",
            "lines": [
                "Supervisor log ({shift}): observed slippery floor near {equipment}, Line {line}, from "
                "coolant overspray. No incident yet but marking for immediate cleanup.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True],
        },
        {  # D: chronological, no explicit safety keyword until the end
            "category": "Near-Miss Incident",
            "lines": [
                "At {time}, a crane load shifted unexpectedly near Line {line}. By {time2}, the area was "
                "cleared and the load secured. {implicit_risk_clause} beforehand.",
            ],
            "urgency_pool": ["High"], "safety_flag_pool": [True],
        },
        {  # E: checklist / audit style
            "category": "PPE Non-Compliance",
            "lines": [
                "Safety walk-through notes, Line {line}:\n"
                "- two operators without hearing protection near {equipment}\n"
                "- guard rail on north side loose\n"
                "- flagging both for immediate correction",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True],
        },
        {  # F: terse alert
            "category": "Near-Miss Incident",
            "lines": [
                "ALERT — near-miss, Line {line}, {equipment} guard interlock failed to engage. Line stopped.",
            ],
            "urgency_pool": ["High"], "safety_flag_pool": [True],
        },
        {  # G: follow-up, cue mid-sentence
            "category": "Hazard Observation",
            "lines": [
                "Re: Ticket #{prior_tid} — the coolant overspray hazard near {equipment} recurred; "
                "{bypass_clause}. Requesting permanent guard rather than repeated cleanup.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True],
        },
    ],
    "Logistics": [
        {  # A: direct report
            "category": "Shipment Delay",
            "lines": [
                "Ticket #{tid} — Outbound shipment of batch {batch} delayed; carrier reports {days}-day slip. "
                "Downstream customer notified; production schedule for Line {line} may need adjustment.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # B: email
            "category": "Inventory Discrepancy",
            "lines": [
                "Subject: Inventory count mismatch\n"
                "Raw material inventory for {equipment} feedstock off by {pct}% vs. system record. "
                "Requesting reconciliation before next production run on Line {line}.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # C: first-person dispatcher log
            "category": "Shipment Delay",
            "lines": [
                "Dispatcher log ({shift}): carrier confirmed a {days}-day delay on batch {batch}. "
                "Rebooking transport; customer service looped in.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # D: chronological
            "category": "Customs/Export Hold",
            "lines": [
                "At {time}, batch {batch} was flagged at customs for documentation review. As of {time2}, "
                "release is still pending, risking the Line {line} downstream delivery window.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
        {  # E: checklist
            "category": "Inventory Discrepancy",
            "lines": [
                "Warehouse shift notes:\n"
                "- {equipment} feedstock count short by {pct}%\n"
                "- recount scheduled\n"
                "- Line {line} run may need feedstock substitution",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # F: terse alert
            "category": "Shipment Delay",
            "lines": [
                "ALERT — batch {batch} shipment delayed {days} days. Line {line} schedule impact likely.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # G: follow-up
            "category": "Customs/Export Hold",
            "lines": [
                "Re: Ticket #{prior_tid} — customs hold on batch {batch} still unresolved after {days} days. "
                "Requesting escalation to avoid missing the Line {line} delivery commitment.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
    ],
    "IT": [
        {  # A: direct report, cue mid-sentence
            "category": "SCADA/HMI Outage",
            "lines": [
                "Ticket #{tid} — HMI panel controlling Line {line} {equipment} unresponsive since {shift}. "
                "Operators reverting to manual control; {slag_clause}",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # B: email
            "category": "Data Logging Failure",
            "lines": [
                "Subject: Historian gap, Line {line}\n"
                "Historian data logging for {equipment} gapped for {days} hours. Requesting IT investigate "
                "before quality audit.",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # C: first-person IT log
            "category": "Network Latency",
            "lines": [
                "IT on-call log ({shift}): plant network latency spiking on Line {line} segment, affecting "
                "{equipment} control loop responsiveness. Investigating switch config.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
        {  # D: chronological, cue implicit
            "category": "SCADA/HMI Outage",
            "lines": [
                "At {time}, the HMI for {equipment} on Line {line} froze. By {time2} it had not recovered; "
                "{implicit_risk_clause}.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # E: checklist
            "category": "Access/Credential Issue",
            "lines": [
                "IT shift notes:\n"
                "- shared operator login for {equipment} console still not rotated\n"
                "- flagged in last two audits\n"
                "- Line {line} team requesting individual credentials",
            ],
            "urgency_pool": ["Low", "Medium"], "safety_flag_pool": [False],
        },
        {  # F: terse alert
            "category": "SCADA/HMI Outage",
            "lines": [
                "ALERT — HMI outage, Line {line} {equipment}. Manual override in effect.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [True, False],
        },
        {  # G: follow-up
            "category": "Network Latency",
            "lines": [
                "Re: Ticket #{prior_tid} — network latency on Line {line} recurred; {bypass_clause} while "
                "waiting on the fix. Requesting permanent switch replacement.",
            ],
            "urgency_pool": ["Medium", "High"], "safety_flag_pool": [False],
        },
    ],
}


def render_ticket(dept, tmpl, tid, rng):
    equipment = rng.choice(EQUIPMENT)
    line = rng.randint(1, 6)
    shift = rng.choice(SHIFTS)
    time1, time2 = rng.sample(TIMES, 2)
    bypass_clause = rng.choice(BYPASS_CLAUSES)
    implicit_risk_clause = rng.choice(IMPLICIT_RISK_CLAUSES)
    slag_clause = rng.choice(SLAG_CLAUSES)
    batch = f"{rng.randint(1000,9999)}-{rng.choice('ABCDE')}"
    days = rng.randint(1, 30)
    delta = round(rng.uniform(0.1, 2.5), 2)
    pct = rng.randint(2, 25)
    prior_tid = tid - rng.randint(50, 400)

    text = "\n".join(tmpl["lines"]).format(
        tid=tid, line=line, equipment=equipment, sensor=rng.choice(
            ["mold level sensor", "temperature probe", "flow meter", "pressure sensor"]
        ),
        shift=shift, time=time1, time2=time2, bypass_clause=bypass_clause,
        implicit_risk_clause=implicit_risk_clause, slag_clause=slag_clause,
        batch=batch, days=days, delta=delta, pct=pct, prior_tid=prior_tid,
    )
    urgency = rng.choice(tmpl["urgency_pool"])
    safety_flag = rng.choice(tmpl["safety_flag_pool"])
    summary = f"{tmpl['category']} on Line {line} ({dept.lower()}) — urgency {urgency.lower()}."

    output = {
        "department": dept,
        "category": tmpl["category"],
        "urgency": urgency,
        "safety_flag": safety_flag,
        "summary": summary,
    }
    return text, output


def generate_template_examples(count, seed, tid_start=1000):
    """Offline template-based generator. No external API calls."""
    rng = random.Random(seed)
    examples = []
    tid = tid_start
    depts_cycle = list(DEPARTMENTS)
    while len(examples) < count:
        dept = rng.choice(depts_cycle)
        tmpl = rng.choice(TEMPLATES[dept])
        tid += 1
        text, output = render_ticket(dept, tmpl, tid, rng)
        examples.append({
            "instruction": INSTRUCTION,
            "input": text,
            "output": json.dumps(output, ensure_ascii=False),
        })
    return examples


# ---------------------------------------------------------------------------
# LLM-based generation path (gated — see module docstring)
# ---------------------------------------------------------------------------

LLM_SYSTEM_PROMPT = (
    "You generate synthetic support-ticket data for training a classifier. "
    "Invent ONE realistic, plausible steel-plant support ticket (2-5 sentences, "
    "varied phrasing/structure — not a template) for the given department, then "
    "classify it yourself. Respond with ONLY a JSON object with two keys: "
    "\"ticket_text\" (the ticket, as plain text) and \"classification\" "
    "(an object with keys department, category, urgency [Low/Medium/High], "
    "safety_flag [true/false], summary [one sentence]). No prose outside the JSON."
)


def _call_ollama(model, user_prompt, host):
    """
    Free, local generation via Ollama (https://ollama.com). No API key, no
    per-token cost — the model runs on your own machine. Requires the
    Ollama daemon running locally and the model already pulled, e.g.:
        ollama pull llama3
    """
    import urllib.request

    payload = json.dumps({
        "model": model,
        "system": LLM_SYSTEM_PROMPT,
        "prompt": user_prompt,
        "stream": False,
        "format": "json",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/generate", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["response"]


def _call_anthropic(model, user_prompt, client):
    """Paid generation via the Anthropic API. Kept as an opt-in alternative."""
    resp = client.messages.create(
        model=model,
        max_tokens=400,
        system=LLM_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return resp.content[0].text


def generate_llm_examples(count, seed, provider="ollama", model=None, ollama_host="http://localhost:11434"):
    """
    Generate `count` examples via an LLM, one call per example,
    round-robining across departments for balance. Each response is parsed
    and reshaped into the same {instruction, input, output} record shape
    used by the template generator, then validated by the shared
    `clean_examples` pass later in the pipeline — so both sources are held
    to the identical schema.

    provider="ollama" (default): free, runs entirely on your own machine via
      a local Ollama server — no API key, no external network call, no cost.
    provider="anthropic": paid, requires ANTHROPIC_API_KEY.

    This function performs real generation calls. It must only be reached
    via the --use-llm-api + I_CONFIRM_API_USAGE=1 gate in main().
    """
    if provider == "anthropic":
        try:
            import anthropic
        except ImportError:
            print(
                "The 'anthropic' package is required for --llm-provider anthropic "
                "(pip install anthropic). Aborting LLM generation.",
                file=sys.stderr,
            )
            return []
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print(
                "ANTHROPIC_API_KEY is not set — cannot call the Anthropic API. "
                "Aborting LLM generation.",
                file=sys.stderr,
            )
            return []
        client = anthropic.Anthropic(api_key=api_key)
        model = model or "claude-sonnet-4-5"
    elif provider == "ollama":
        model = model or "llama3"
    else:
        print(f"Unknown --llm-provider '{provider}'. Use 'ollama' or 'anthropic'.", file=sys.stderr)
        return []

    depts_cycle = list(DEPARTMENTS)
    examples = []

    for i in range(count):
        dept = depts_cycle[i % len(depts_cycle)]
        user_prompt = f"Department: {dept}\nGenerate one ticket + classification now."
        try:
            if provider == "ollama":
                raw_text = _call_ollama(model, user_prompt, ollama_host)
            else:
                raw_text = _call_anthropic(model, user_prompt, client)
            parsed = json.loads(raw_text)
            ticket_text = parsed["ticket_text"]
            classification = parsed["classification"]
            examples.append({
                "instruction": INSTRUCTION,
                "input": ticket_text,
                "output": json.dumps(classification, ensure_ascii=False),
            })
        except Exception as e:
            print(f"  [llm-gen] skipped example {i} ({dept}): {e}", file=sys.stderr)
            continue

    return examples


# ---------------------------------------------------------------------------
# Cleaning: dedup, length filtering, format validation
# (Applied identically to template-generated and LLM-generated examples.)
# ---------------------------------------------------------------------------

def normalize_for_dedup(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def clean_examples(examples, min_chars=30, max_chars=1200):
    seen_hashes = set()
    cleaned = []
    stats = Counter()

    for ex in examples:
        stats["total_seen"] += 1

        if not all(k in ex for k in ("instruction", "input", "output")):
            stats["dropped_missing_fields"] += 1
            continue

        try:
            parsed = json.loads(ex["output"])
        except (json.JSONDecodeError, TypeError):
            stats["dropped_invalid_json"] += 1
            continue

        if not REQUIRED_OUTPUT_KEYS.issubset(parsed.keys()):
            stats["dropped_missing_output_keys"] += 1
            continue

        if parsed["department"] not in DEPARTMENTS:
            stats["dropped_bad_department"] += 1
            continue

        if parsed["urgency"] not in ("Low", "Medium", "High"):
            stats["dropped_bad_urgency"] += 1
            continue

        if not isinstance(parsed["safety_flag"], bool):
            stats["dropped_bad_safety_flag"] += 1
            continue

        input_len = len(ex["input"])
        if input_len < min_chars or input_len > max_chars:
            stats["dropped_length"] += 1
            continue

        key = hashlib.sha256(normalize_for_dedup(ex["input"]).encode("utf-8")).hexdigest()
        if key in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(key)

        ex["_department"] = parsed["department"]  # used for stratified split, stripped before write
        cleaned.append(ex)
        stats["kept"] += 1

    return cleaned, stats


# ---------------------------------------------------------------------------
# Stratified 90/10 split by department
# ---------------------------------------------------------------------------

def stratified_split(examples, val_ratio=0.1, seed=42):
    rng = random.Random(seed)
    by_dept = defaultdict(list)
    for ex in examples:
        by_dept[ex["_department"]].append(ex)

    train, val = [], []
    for dept, group in by_dept.items():
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_ratio)) if len(group) > 1 else 0
        val.extend(group[:n_val])
        train.extend(group[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def strip_internal_fields(examples):
    return [{k: v for k, v in ex.items() if not k.startswith("_")} for ex in examples]


def write_jsonl(examples, path):
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def approx_token_count(text):
    return len(text.split())


def print_summary(train, val, stats, n_template, n_llm):
    all_examples = train + val
    print("=" * 60)
    print("Dataset build summary")
    print("=" * 60)
    print(f"Raw examples generated : {stats['total_seen']} (template: {n_template}, LLM: {n_llm})")
    print("Cleaning drops:")
    for k in (
        "dropped_missing_fields", "dropped_invalid_json", "dropped_missing_output_keys",
        "dropped_bad_department", "dropped_bad_urgency", "dropped_bad_safety_flag",
        "dropped_length", "dropped_duplicate",
    ):
        if stats.get(k):
            print(f"  - {k}: {stats[k]}")
    print(f"Total kept (clean)     : {stats['kept']}")
    print(f"Train split            : {len(train)}")
    print(f"Val split               : {len(val)}")

    dept_counts_train = Counter(ex["_department"] for ex in train)
    dept_counts_val = Counter(ex["_department"] for ex in val)
    print("\nDepartment distribution (train / val):")
    for dept in DEPARTMENTS:
        print(f"  {dept:12s}: {dept_counts_train.get(dept,0):4d} / {dept_counts_val.get(dept,0):4d}")

    lengths = [approx_token_count(ex["input"]) + approx_token_count(ex["output"]) for ex in all_examples]
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    print(f"\nAvg approx. token length (input+output, whitespace-split): {avg_len:.1f}")
    print("\nNext step: run `python scripts/check_diversity.py` to validate structural")
    print("diversity (not just dedup/validity) before training.")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=int, default=1500, help="Target number of raw examples to generate before cleaning (500-5000 recommended).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for generation and split.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation split fraction.")
    parser.add_argument(
        "--use-llm-api", action="store_true",
        help="Generate a fraction of examples (see --llm-fraction) via an LLM instead of "
             "the local template engine only. Requires I_CONFIRM_API_USAGE=1 in the "
             "environment; otherwise this script exits without making any generation call.",
    )
    parser.add_argument(
        "--llm-fraction", type=float, default=0.35,
        help="Fraction of --target examples to source from the LLM when --use-llm-api "
             "is set (default 0.35, i.e. 35%%). Ignored otherwise.",
    )
    parser.add_argument(
        "--llm-provider", type=str, default="ollama", choices=["ollama", "anthropic"],
        help="Which backend to use for --use-llm-api. 'ollama' (default) is free and fully "
             "local — requires Ollama running with the model pulled (e.g. `ollama pull "
             "llama3`), no API key, no cost. 'anthropic' is paid and requires ANTHROPIC_API_KEY.",
    )
    parser.add_argument(
        "--llm-model", type=str, default=None,
        help="Model id/name to use for LLM-generated examples. Defaults to 'llama3' for "
             "--llm-provider ollama, or 'claude-sonnet-4-5' for --llm-provider anthropic.",
    )
    parser.add_argument(
        "--ollama-host", type=str, default="http://localhost:11434",
        help="Base URL of the local Ollama server (only used with --llm-provider ollama).",
    )
    args = parser.parse_args()

    if not (500 <= args.target <= 5000):
        print(f"Warning: --target={args.target} is outside the recommended 500-5000 range.", file=sys.stderr)

    if not (0.0 <= args.llm_fraction <= 1.0):
        print(f"--llm-fraction must be between 0.0 and 1.0, got {args.llm_fraction}", file=sys.stderr)
        sys.exit(1)

    n_llm_target = 0
    llm_examples = []

    if args.use_llm_api:
        if os.environ.get("I_CONFIRM_API_USAGE") != "1":
            print(
                "Refusing to call an LLM for data generation without explicit confirmation.\n"
                "This script does NOT call any LLM by default. To proceed, first confirm with "
                "the user, then set I_CONFIRM_API_USAGE=1 in your environment and re-run.\n"
                "Exiting without making any generation call.",
                file=sys.stderr,
            )
            sys.exit(1)

        n_llm_target = round(args.target * args.llm_fraction)
        model_label = args.llm_model or ("llama3" if args.llm_provider == "ollama" else "claude-sonnet-4-5")
        print(
            f"[llm-gen] Confirmed. Requesting {n_llm_target} examples from "
            f"{args.llm_provider}:{model_label}...",
            file=sys.stderr,
        )
        llm_examples = generate_llm_examples(
            n_llm_target, args.seed, provider=args.llm_provider,
            model=args.llm_model, ollama_host=args.ollama_host,
        )
        print(f"[llm-gen] Received {len(llm_examples)}/{n_llm_target} usable responses.", file=sys.stderr)

    n_template_target = args.target - len(llm_examples)
    template_examples = generate_template_examples(n_template_target, args.seed)

    raw = template_examples + llm_examples

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    cleaned, stats = clean_examples(raw)

    if not cleaned:
        print("No examples survived cleaning — aborting.", file=sys.stderr)
        sys.exit(1)

    train, val = stratified_split(cleaned, val_ratio=args.val_ratio, seed=args.seed)

    train_out = strip_internal_fields(train)
    val_out = strip_internal_fields(val)

    write_jsonl(train_out, DATA_DIR / "train.jsonl")
    write_jsonl(val_out, DATA_DIR / "val.jsonl")

    print_summary(train, val, stats, n_template=len(template_examples), n_llm=len(llm_examples))
    print(f"\nWrote {len(train_out)} train examples -> {DATA_DIR / 'train.jsonl'}")
    print(f"Wrote {len(val_out)} val examples   -> {DATA_DIR / 'val.jsonl'}")


if __name__ == "__main__":
    main()
