"""Cross-split duplicate and near-duplicate text audits."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable


def normalize_text(text: str) -> str:
    """Lowercase and remove whitespace/punctuation while keeping Unicode letters."""
    return re.sub(r"[\s\W_]+", "", str(text).lower(), flags=re.UNICODE)


def character_ngrams(text: str, n: int = 5) -> set[str]:
    """Return character n-grams. Short strings are represented by themselves."""
    if not text:
        return set()
    if len(text) <= n:
        return {text}
    return {text[index : index + n] for index in range(len(text) - n + 1)}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    """Jaccard similarity between two sets."""
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _public_case(case: dict, normalized: str | None = None) -> dict:
    item = {
        "id": case.get("id"),
        "split": case.get("split"),
        "language": case.get("language"),
        "label": case.get("label"),
    }
    if normalized is not None:
        item["normalized_text"] = normalized
    return item


def find_exact_cross_split_groups(
    cases: Iterable[dict],
    source_split: str = "train",
    target_split: str = "test",
) -> list[dict]:
    """Find normalized text groups containing both source and target splits."""
    groups: dict[str, list[dict]] = defaultdict(list)

    for case in cases:
        normalized = normalize_text(case.get("text", ""))
        if normalized:
            groups[normalized].append(_public_case(case, normalized))

    matches = []
    for normalized, members in groups.items():
        splits = {member["split"] for member in members}
        if source_split in splits and target_split in splits:
            matches.append({"normalized_text": normalized, "cases": members})

    return sorted(matches, key=lambda item: item["normalized_text"])


def find_near_cross_split_pairs(
    cases: Iterable[dict],
    source_split: str = "train",
    target_split: str = "test",
    threshold: float = 0.72,
    ngram_size: int = 5,
) -> list[dict]:
    """Find near-duplicate source/target pairs using shared n-gram candidates."""
    source_items = []
    target_items = []

    for case in cases:
        normalized = normalize_text(case.get("text", ""))
        if not normalized:
            continue

        item = {
            "case": _public_case(case),
            "normalized": normalized,
            "ngrams": character_ngrams(normalized, ngram_size),
        }

        if case.get("split") == source_split:
            source_items.append(item)
        elif case.get("split") == target_split:
            target_items.append(item)

    inverted_index: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(source_items):
        for gram in item["ngrams"]:
            inverted_index[gram].append(index)

    pairs = []
    seen_pairs: set[tuple[str, str]] = set()

    for target in target_items:
        candidate_indices = set()
        for gram in target["ngrams"]:
            candidate_indices.update(inverted_index.get(gram, []))

        for source_index in candidate_indices:
            source = source_items[source_index]

            if source["normalized"] == target["normalized"]:
                continue

            score = jaccard_similarity(source["ngrams"], target["ngrams"])
            if score < threshold:
                continue

            pair_key = (source["case"]["id"], target["case"]["id"])
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            pairs.append(
                {
                    "similarity": round(score, 4),
                    "source": source["case"],
                    "target": target["case"],
                }
            )

    return sorted(pairs, key=lambda item: item["similarity"], reverse=True)


def audit_cross_split_leakage(
    cases: list[dict],
    source_split: str = "train",
    target_split: str = "test",
    near_threshold: float = 0.72,
) -> dict:
    """Run exact and near-duplicate audits between two splits."""
    exact_groups = find_exact_cross_split_groups(cases, source_split, target_split)
    near_pairs = find_near_cross_split_pairs(
        cases,
        source_split=source_split,
        target_split=target_split,
        threshold=near_threshold,
    )

    return {
        "source_split": source_split,
        "target_split": target_split,
        "near_threshold": near_threshold,
        "exact_match_count": len(exact_groups),
        "near_match_count": len(near_pairs),
        "exact_groups": exact_groups,
        "near_pairs": near_pairs,
    }
