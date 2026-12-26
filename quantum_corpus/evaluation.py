"""Reproducible retrieval evaluation utilities.

The helpers operate on ranked id lists (or dicts with an ``id`` field) and a
collection of relevant ids. Relevance is binary and the module is pure stdlib.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence


def _id(item: Any) -> Any:
    """Return the id of a ranked/relevant item (dicts expose ``id``)."""
    return item.get("id") if isinstance(item, dict) else item


def _ids(items: Iterable[Any]) -> list[Any]:
    return [_id(item) for item in items]


def _relevant_set(relevant: Iterable[Any]) -> set[Any]:
    return {_id(item) for item in relevant}


def ndcg_at_k(ranked: Sequence[Any], relevant: Iterable[Any], k: int = 5) -> float:
    """Binary-relevance normalized discounted cumulative gain at ``k``.

    Args:
        ranked: Ordered retrieved items (ids or dicts with ``id``).
        relevant: Collection of relevant ids (or dicts with ``id``).
        k: Cutoff rank.

    Returns:
        nDCG@k in ``[0.0, 1.0]``; ``0.0`` when there are no relevant items.
    """
    rel = _relevant_set(relevant)
    if not rel or k <= 0:
        return 0.0

    dcg = 0.0
    for position, rid in enumerate(_ids(ranked)[:k], start=1):
        if rid in rel:
            dcg += 1.0 / math.log2(position + 1)

    ideal_hits = min(len(rel), k)
    ideal = sum(
        1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1)
    )
    return dcg / ideal if ideal else 0.0


def mrr(ranked: Sequence[Any], relevant: Iterable[Any]) -> float:
    """Reciprocal rank of the first relevant item (``0.0`` if none is found)."""
    rel = _relevant_set(relevant)
    if not rel:
        return 0.0
    for position, rid in enumerate(_ids(ranked), start=1):
        if rid in rel:
            return 1.0 / position
    return 0.0


def evaluate_retrieval(cases: Iterable[dict], k: int = 5) -> dict:
    """Aggregate ``nDCG@k`` and ``MRR`` over retrieval cases.

    Each case is a mapping with ``retrieved`` (ordered items) and ``relevant``
    (collection of relevant ids). Returns the per-case rows plus the mean
    ``nDCG@k`` and mean ``MRR``.
    """
    rows = []
    for case in cases:
        retrieved = _ids(case.get("retrieved", []))
        relevant = case.get("relevant", [])
        rows.append(
            {
                "id": case.get("id"),
                "ndcg": ndcg_at_k(retrieved, relevant, k),
                "mrr": mrr(retrieved, relevant),
                "retrieved": retrieved,
            }
        )

    n = len(rows)
    return {
        "n": n,
        f"ndcg@{k}": (sum(row["ndcg"] for row in rows) / n) if n else 0.0,
        "mrr": (sum(row["mrr"] for row in rows) / n) if n else 0.0,
        "per_case": rows,
    }


SYNTHETIC_RETRIEVAL_CASES = [
    {"id": "both-relevant-early", "retrieved": [1, 2, 3, 4, 5], "relevant": [1, 3]},
    {"id": "relevant-mid-list", "retrieved": [2, 9, 1, 3, 8], "relevant": [1, 3]},
    {"id": "no-relevant-hit", "retrieved": [7, 8, 9, 10, 11], "relevant": [1, 3]},
]
