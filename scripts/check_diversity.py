"""
Measure structural diversity of the built dataset — a check that goes
beyond the validity/dedup pass in build_dataset.py.

Two complementary signals are computed per department (and overall):

  1. Mean pairwise cosine similarity of TF-IDF vectors over ticket texts.
     Lower mean similarity = more structurally/lexically diverse tickets.
     This is an "embedding-based" measure in the classic sense (TF-IDF is
     a sparse embedding); it catches templates that reuse the same
     scaffolding even when slot-fillers differ.

  2. Distinct-n ratio (unique trigrams / total trigrams) across all
     ticket texts in the group — a standard NLG diversity metric
     (higher = more diverse phrasing, ceiling 1.0).

A department dominated by 1-2 templates will show HIGH mean cosine
similarity and LOW distinct-trigram ratio, even if every example is
unique and schema-valid — that's the template ceiling this check exists
to catch.

Usage:
    python scripts/check_diversity.py
    python scripts/check_diversity.py --file data/train.jsonl
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEPARTMENTS = ["Maintenance", "Quality", "Safety", "Logistics", "IT"]

# Similarity below this is considered healthy; above is flagged as
# template-ceiling risk. Thresholds are heuristic, not ground truth.
SIMILARITY_WARN_THRESHOLD = 0.35
DISTINCT3_WARN_THRESHOLD = 0.55


def load_examples(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            try:
                output = json.loads(ex["output"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            dept = output.get("department")
            if dept:
                examples.append({"input": ex["input"], "department": dept})
    return examples


def group_by_department(examples):
    groups = defaultdict(list)
    for ex in examples:
        groups[ex["department"]].append(ex["input"])
    return groups


def mean_pairwise_cosine_similarity(texts):
    if len(texts) < 2:
        return None
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    sims = cosine_similarity(matrix)
    n = sims.shape[0]
    # Exclude diagonal (self-similarity = 1.0) from the mean.
    off_diag_sum = sims.sum() - np.trace(sims)
    off_diag_count = n * n - n
    return float(off_diag_sum / off_diag_count) if off_diag_count else None


def distinct_n_ratio(texts, n=3):
    total = 0
    unique = set()
    for text in texts:
        tokens = text.lower().split()
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            unique.add(ngram)
            total += 1
    if total == 0:
        return None
    return len(unique) / total


def score_group(texts):
    sim = mean_pairwise_cosine_similarity(texts)
    distinct3 = distinct_n_ratio(texts, n=3)
    return sim, distinct3


def verdict(sim, distinct3):
    flags = []
    if sim is not None and sim > SIMILARITY_WARN_THRESHOLD:
        flags.append("HIGH SIMILARITY (possible template ceiling)")
    if distinct3 is not None and distinct3 < DISTINCT3_WARN_THRESHOLD:
        flags.append("LOW PHRASING VARIETY")
    return "OK" if not flags else " / ".join(flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=str, default=str(DATA_DIR / "train.jsonl"), help="JSONL file to analyze.")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"File not found: {path}. Run scripts/build_dataset.py first.", file=sys.stderr)
        sys.exit(1)

    try:
        import sklearn  # noqa: F401
    except ImportError:
        print(
            "scikit-learn is required for this check (pip install scikit-learn). Aborting.",
            file=sys.stderr,
        )
        sys.exit(1)

    examples = load_examples(path)
    if not examples:
        print("No valid examples found in file.", file=sys.stderr)
        sys.exit(1)

    groups = group_by_department(examples)

    print("=" * 72)
    print(f"Structural diversity report — {path}")
    print("=" * 72)
    print(f"{'Department':12s} {'N':>5s} {'MeanCosSim':>11s} {'Distinct-3':>11s}  Verdict")
    print("-" * 72)

    all_texts = []
    for dept in DEPARTMENTS:
        texts = groups.get(dept, [])
        all_texts.extend(texts)
        if not texts:
            print(f"{dept:12s} {0:5d} {'--':>11s} {'--':>11s}  NO DATA")
            continue
        sim, distinct3 = score_group(texts)
        sim_str = f"{sim:.3f}" if sim is not None else "n/a"
        d3_str = f"{distinct3:.3f}" if distinct3 is not None else "n/a"
        print(f"{dept:12s} {len(texts):5d} {sim_str:>11s} {d3_str:>11s}  {verdict(sim, distinct3)}")

    print("-" * 72)
    overall_sim, overall_d3 = score_group(all_texts)
    overall_sim_str = f"{overall_sim:.3f}" if overall_sim is not None else "n/a"
    overall_d3_str = f"{overall_d3:.3f}" if overall_d3 is not None else "n/a"
    print(f"{'OVERALL':12s} {len(all_texts):5d} {overall_sim_str:>11s} {overall_d3_str:>11s}  {verdict(overall_sim, overall_d3)}")
    print("=" * 72)
    print(
        f"Reference thresholds: MeanCosSim > {SIMILARITY_WARN_THRESHOLD} or "
        f"Distinct-3 < {DISTINCT3_WARN_THRESHOLD} is flagged as a possible template ceiling.\n"
        "These are heuristic starting points, not validated cutoffs — recalibrate them once "
        "you have a sense of what a genuinely diverse batch scores."
    )


if __name__ == "__main__":
    main()
