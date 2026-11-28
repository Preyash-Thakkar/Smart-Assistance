"""Evaluate the intent classifier on real, non-paraphrased complaint text.

Two data sources:

``--dataset real-source`` (default)
    The 199 original human-written questions in ``Real Data/test.complains.json``,
    labelled through their source row in ``data/processed/complains_cleaned.json``.
    Training paraphrases were generated *from* those rows, so this is a
    near-leakage sanity check and an **upper bound**, not a production estimate.

``--dataset file --data <path>``
    A JSONL file of ``{"text": ..., "intent_code": ...}`` rows. Use this for
    fresh user utterances collected outside the training pipeline — that is the
    only number that estimates real-world accuracy.

Reports accuracy, macro/weighted F1, per-class F1, confidence distribution, the
share of requests that would trigger clarification at ``--threshold``, and
single-request latency percentiles. Also writes the report as JSON and prints
the misclassified rows for manual review.

Usage::

    python scripts/eval_real.py
    python scripts/eval_real.py --dataset file --data data/real/utterances.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation.evaluate import compute_metrics  # noqa: E402

REAL_COMPLAINS = os.path.join(ROOT, "Real Data", "test.complains.json")
CLEANED = os.path.join(ROOT, "data", "processed", "complains_cleaned.json")
DEFAULT_MODEL = os.path.join(ROOT, "models", "intent_classifier")


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_real_source() -> tuple[list[str], list[str]]:
    """Pair each original complaint question with its source-row intent."""
    with open(REAL_COMPLAINS, "r", encoding="utf-8") as handle:
        real = json.load(handle)
    with open(CLEANED, "r", encoding="utf-8") as handle:
        cleaned = json.load(handle)
    by_id = {row["_id"]["$oid"]: row for row in cleaned}

    texts, labels = [], []
    for row in real:
        source = by_id.get(row["_id"]["$oid"])
        if source is None:
            continue
        texts.append(row["question"])
        labels.append(source["intent_code"])
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("real-source", "file"), default="real-source")
    parser.add_argument("--data", help="JSONL with text/intent_code rows (for --dataset file)")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--report-out", default=os.path.join(ROOT, "evaluation", "real_check.json"))
    args = parser.parse_args()

    if args.dataset == "file":
        if not args.data:
            raise SystemExit("--dataset file requires --data <path>")
        rows = load_jsonl(args.data)
        texts = [r["text"] for r in rows]
        labels = [r["intent_code"] for r in rows]
    else:
        texts, labels = load_real_source()
        print("NOTE: real-source rows seeded the training paraphrases; treat this")
        print("      score as an upper bound, not production accuracy.\n")

    if not texts:
        raise SystemExit("No rows to evaluate.")

    print(f"Loading model from {args.model_dir} ...")
    from setfit import SetFitModel

    model = SetFitModel.from_pretrained(args.model_dir)

    started = time.perf_counter()
    predictions = [str(p) for p in model.predict(texts)]
    batch_seconds = time.perf_counter() - started
    probabilities = model.predict_proba(texts)
    confidences = [float(max(row)) for row in probabilities]

    # Per-request latency (what the API actually pays), not amortised batching.
    per_request = []
    for text in texts:
        started = time.perf_counter()
        model.predict([text])
        per_request.append((time.perf_counter() - started) * 1000)

    accuracy, macro_f1, weighted_f1, report, _, class_labels = compute_metrics(labels, predictions)

    auto = [i for i, c in enumerate(confidences) if c >= args.threshold]
    clarified = [i for i, c in enumerate(confidences) if c < args.threshold]
    auto_correct = sum(predictions[i] == labels[i] for i in auto)
    clarified_correct = sum(predictions[i] == labels[i] for i in clarified)

    def pct(part: int, whole: int) -> str:
        return f"{part / whole * 100:5.1f}%" if whole else "  n/a"

    print(f"\nRows:        {len(texts)}")
    print(f"Accuracy:    {accuracy * 100:.2f}%")
    print(f"Macro F1:    {macro_f1 * 100:.2f}%")
    print(f"Weighted F1: {weighted_f1 * 100:.2f}%")
    print(
        f"Latency:     {statistics.median(per_request):.1f} ms/req median, "
        f"{sorted(per_request)[int(len(per_request) * 0.95)]:.1f} ms p95 "
        f"(batched {batch_seconds / len(texts) * 1000:.2f} ms/req)"
    )
    print(f"\nAt threshold {args.threshold:.2f}:")
    print(f"  auto-answered   {len(auto):4d} ({pct(len(auto), len(texts))})  correct {pct(auto_correct, len(auto))}")
    print(f"  clarified       {len(clarified):4d} ({pct(len(clarified), len(texts))})  correct {pct(clarified_correct, len(clarified))}")
    print(f"  errors caught   {pct(len(clarified) - clarified_correct, len(texts) - auto_correct)} of all errors")

    print("\nWeakest classes:")
    scored = [
        (label, values["f1-score"], values["support"])
        for label, values in report.items()
        if label not in ("accuracy", "macro avg", "weighted avg")
    ]
    for label, f1, support in sorted(scored, key=lambda item: item[1])[:6]:
        print(f"  {label:<34} F1={f1 * 100:5.1f}  support={int(support)}")

    errors = [(i, confidences[i]) for i in range(len(texts)) if predictions[i] != labels[i]]
    if errors:
        print(f"\nMisclassified ({len(errors)}):")
        for i, confidence in sorted(errors, key=lambda item: -item[1])[:15]:
            print(
                f"  {confidence * 100:5.1f}%  {labels[i]:<32} -> {predictions[i]:<32} "
                f"{texts[i][:56]!r}"
            )

    payload = {
        "dataset": args.dataset,
        "data": args.data,
        "model": args.model_dir,
        "rows": len(texts),
        "threshold": args.threshold,
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "latency_ms": {
            "median": round(statistics.median(per_request), 2),
            "p95": round(sorted(per_request)[int(len(per_request) * 0.95)], 2),
            "batched_per_request": round(batch_seconds / len(texts) * 1000, 2),
        },
        "clarification": {
            "threshold": args.threshold,
            "auto_answered": len(auto),
            "auto_answered_correct": auto_correct,
            "clarified": len(clarified),
            "clarified_correct": clarified_correct,
        },
        "labels": class_labels,
        "per_class": report,
        "misclassified": [
            {
                "text": texts[i],
                "expected": labels[i],
                "predicted": predictions[i],
                "confidence": round(confidences[i], 4),
            }
            for i, _ in errors
        ],
    }
    os.makedirs(os.path.dirname(args.report_out) or ".", exist_ok=True)
    with open(args.report_out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nWrote {args.report_out}")


if __name__ == "__main__":
    main()
