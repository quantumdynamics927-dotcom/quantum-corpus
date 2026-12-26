"""Tests for the retrieval-evaluation utilities."""

from __future__ import annotations

import math

import pytest

from quantum_corpus.evaluation import (
    SYNTHETIC_RETRIEVAL_CASES,
    evaluate_retrieval,
    mrr,
    ndcg_at_k,
)


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k([1, 2, 3], [1], k=5) == pytest.approx(1.0)


def test_ndcg_known_value():
    # One relevant item at rank 2 contributes 1 / log2(3).
    assert ndcg_at_k([2, 1, 3], [1], k=5) == pytest.approx(1 / math.log2(3))


def test_ndcg_empty_inputs_are_zero():
    assert ndcg_at_k([], [], k=5) == 0.0
    assert ndcg_at_k([1, 2], [], k=5) == 0.0


def test_mrr_known_values():
    assert mrr([1, 2, 3], [1]) == 1.0
    assert mrr([2, 1, 3], [1]) == pytest.approx(0.5)
    assert mrr([2, 3], [1]) == 0.0


def test_metrics_accept_dict_items():
    ranked = [{"id": 10}, {"id": 20}]
    relevant = [{"id": 20}]
    assert mrr(ranked, relevant) == pytest.approx(0.5)
    assert ndcg_at_k(ranked, relevant, k=5) == pytest.approx(1 / math.log2(3))


def test_evaluate_synthetic_cases():
    summary = evaluate_retrieval(SYNTHETIC_RETRIEVAL_CASES, k=5)

    assert summary["n"] == 3
    assert 0.0 < summary["ndcg@5"] < 1.0
    assert 0.0 < summary["mrr"] < 1.0

    by_id = {row["id"]: row for row in summary["per_case"]}
    assert by_id["both-relevant-early"]["mrr"] == 1.0
    assert by_id["no-relevant-hit"]["ndcg"] == 0.0
    assert by_id["no-relevant-hit"]["mrr"] == 0.0


def test_evaluate_empty_cases():
    summary = evaluate_retrieval([], k=5)
    assert summary["n"] == 0
    assert summary["ndcg@5"] == 0.0
    assert summary["mrr"] == 0.0
