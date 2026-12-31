"""Command-line entry point for generating an evaluation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import build_report


def load_jsonl(path: str | Path) -> list[dict]:
    """Load a JSONL file into a list of dictionaries."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic evaluation audit report.")
    parser.add_argument("--cases", required=True, help="Path to cases JSONL file.")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL file.")
    parser.add_argument("--output", required=True, help="Path to output Markdown report.")
    parser.add_argument("--split", default="test", help="Evaluation split name. Default: test.")
    parser.add_argument(
        "--source-split",
        default="train",
        help="Source split for leakage audit. Default: train.",
    )
    parser.add_argument(
        "--near-threshold",
        type=float,
        default=0.72,
        help="Near-duplicate Jaccard threshold. Default: 0.72.",
    )

    args = parser.parse_args(argv)

    cases = load_jsonl(args.cases)
    predictions = load_jsonl(args.predictions)
    report = build_report(
        cases,
        predictions,
        split=args.split,
        source_split=args.source_split,
        near_threshold=args.near_threshold,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()
