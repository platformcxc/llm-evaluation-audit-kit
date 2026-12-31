"""Markdown report rendering for metrics and leakage audits."""

from __future__ import annotations

from .leakage import audit_cross_split_leakage
from .metrics import evaluate_predictions


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _metrics_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Scope | Support | TP | FP | TN | FN | Precision | Recall | F1 | FPR | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in rows:
        counts = row["counts"]
        metrics = row["metrics"]
        lines.append(
            "| {scope} | {support} | {tp} | {fp} | {tn} | {fn} | {precision} | {recall} | {f1} | {fpr} | {accuracy} |".format(
                scope=row["scope"],
                support=row["support"],
                tp=counts["tp"],
                fp=counts["fp"],
                tn=counts["tn"],
                fn=counts["fn"],
                precision=_pct(metrics["precision"]),
                recall=_pct(metrics["recall"]),
                f1=_pct(metrics["f1"]),
                fpr=_pct(metrics["fpr"]),
                accuracy=_pct(metrics["accuracy"]),
            )
        )

    return lines


def build_report(
    cases: list[dict],
    predictions: list[dict],
    split: str = "test",
    source_split: str = "train",
    near_threshold: float = 0.72,
) -> str:
    """Build a reproducible Markdown audit report."""
    evaluation = evaluate_predictions(cases, predictions, split=split)
    leakage = audit_cross_split_leakage(
        cases,
        source_split=source_split,
        target_split=split,
        near_threshold=near_threshold,
    )

    overall = evaluation["overall"]
    table_rows = [
        {
            "scope": "overall",
            "support": evaluation["evaluated_cases"],
            "counts": overall["counts"],
            "metrics": overall["metrics"],
        }
    ]

    for language, result in evaluation["by_language"].items():
        table_rows.append(
            {
                "scope": language,
                "support": result["support"],
                "counts": result["counts"],
                "metrics": result["metrics"],
            }
        )

    lines = [
        "# Sample Evaluation Report",
        "",
        "## Scope",
        "",
        f"- Evaluation split: `{split}`",
        f"- Selected cases: {evaluation['selected_cases']}",
        f"- Evaluated cases: {evaluation['evaluated_cases']}",
        f"- Missing predictions: {len(evaluation['missing_predictions'])}",
        f"- Leakage audit: `{source_split}` → `{split}`",
        "",
        "## Classification Metrics",
        "",
    ]
    lines.extend(_metrics_table(table_rows))

    if evaluation["missing_predictions"]:
        lines.extend(
            [
                "",
                "Missing prediction IDs:",
                "",
                *[f"- `{item}`" for item in evaluation["missing_predictions"]],
            ]
        )

    lines.extend(
        [
            "",
            "## Cross-Split Leakage Audit",
            "",
            f"- Exact normalized-text groups: **{leakage['exact_match_count']}**",
            f"- Near-duplicate pairs (threshold `{near_threshold}`): **{leakage['near_match_count']}**",
            "",
        ]
    )

    if leakage["exact_groups"]:
        lines.extend(["### Exact Matches", ""])
        for group in leakage["exact_groups"]:
            ids = ", ".join(f"`{case['id']}` ({case['split']})" for case in group["cases"])
            lines.append(f"- {ids}")
        lines.append("")

    if leakage["near_pairs"]:
        lines.extend(["### Near Matches", ""])
        for pair in leakage["near_pairs"]:
            source = pair["source"]
            target = pair["target"]
            lines.append(
                f"- `{source['id']}` ↔ `{target['id']}` — similarity {pair['similarity']:.3f}"
            )
        lines.append("")

    lines.extend(
        [
            "## Interpretation",
            "",
            "- Exact or near-duplicate samples across splits indicate possible data leakage. "
            "They should be grouped by source conversation/template and reassigned before claiming generalization.",
            "- Per-language metrics should be reviewed separately when multilingual performance is uneven.",
            "- These results come from a synthetic demo dataset and do not represent online model performance.",
            "",
        ]
    )

    return "\n".join(lines)
