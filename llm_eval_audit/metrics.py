"""Binary classification metrics, optionally grouped by language."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def safe_div(numerator: float, denominator: float) -> float:
    """Return 0 when the denominator is zero."""
    return numerator / denominator if denominator else 0.0


def counts_from_rows(rows: Iterable[tuple[str, str]], positive: str = "risk") -> dict[str, int]:
    """Count TP, FP, TN and FN from ``(gold_label, predicted_label)`` rows."""
    tp = fp = tn = fn = 0

    for gold, predicted in rows:
        if gold == positive and predicted == positive:
            tp += 1
        elif gold != positive and predicted == positive:
            fp += 1
        elif gold != positive and predicted != positive:
            tn += 1
        elif gold == positive and predicted != positive:
            fn += 1

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    """Compute common binary classification metrics from confusion counts."""
    tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    fpr = safe_div(fp, fp + tn)
    accuracy = safe_div(tp + tn, tp + fp + tn + fn)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "accuracy": accuracy,
    }


def evaluate_predictions(
    cases: list[dict],
    predictions: list[dict],
    split: str = "test",
    positive: str = "risk",
) -> dict:
    """Evaluate predictions for one dataset split.

    Predictions are matched by ``id``. Cases without predictions are reported as
    missing instead of being silently treated as correct or incorrect.
    """
    prediction_by_id = {item["id"]: item for item in predictions}
    selected_cases = [case for case in cases if case.get("split") == split]

    missing_predictions: list[str] = []
    overall_rows: list[tuple[str, str]] = []
    language_rows: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for case in selected_cases:
        prediction = prediction_by_id.get(case["id"])
        if prediction is None:
            missing_predictions.append(case["id"])
            continue

        gold = case.get("label", "")
        predicted = prediction.get("predicted_label", "")
        language = case.get("language", "unknown")

        row = (gold, predicted)
        overall_rows.append(row)
        language_rows[language].append(row)

    overall_counts = counts_from_rows(overall_rows, positive=positive)
    by_language = {}

    for language, rows in sorted(language_rows.items()):
        counts = counts_from_rows(rows, positive=positive)
        by_language[language] = {
            "support": len(rows),
            "counts": counts,
            "metrics": metrics_from_counts(counts),
        }

    return {
        "split": split,
        "selected_cases": len(selected_cases),
        "evaluated_cases": len(overall_rows),
        "missing_predictions": missing_predictions,
        "overall": {
            "counts": overall_counts,
            "metrics": metrics_from_counts(overall_counts),
        },
        "by_language": by_language,
    }
