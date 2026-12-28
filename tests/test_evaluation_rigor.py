"""Statistical-rigor and hard-negative benchmark tests."""

from __future__ import annotations

import pytest

from quantum_corpus.evaluation import (
    HARD_NEGATIVE_CORPUS,
    HARD_NEGATIVE_QUERIES,
    HARD_NEGATIVE_REGIMES,
    SYNTHETIC_RETRIEVAL_CASES,
    compare_rankers,
    evaluate_retrieval,
    paired_bootstrap_ci,
    paired_bootstrap_difference_ci,
    provenance_leakage_at_k,
    run_hard_negative_benchmark,
)


def _hit(item_id, regime):
    return {"id": item_id, "execution_regime": regime}


def test_provenance_leakage_definition():
    ranked = [
        _hit(1, "analytical"),
        _hit(2, "hardware"),
        _hit(3, "unknown"),
        _hit(4, "ideal_sim"),
    ]
    allowed = ["analytical", "ideal_sim"]
    assert provenance_leakage_at_k(ranked, allowed, k=1) == 0.0
    assert provenance_leakage_at_k(ranked, allowed, k=3) == pytest.approx(2 / 3)
    assert provenance_leakage_at_k(ranked, allowed, k=10) == pytest.approx(2 / 4)
    assert provenance_leakage_at_k(ranked, ["unknown"], k=3) == pytest.approx(2 / 3)
    assert provenance_leakage_at_k([], allowed, k=5) == 0.0
    assert provenance_leakage_at_k(ranked, allowed, k=0) == 0.0

    with pytest.raises(ValueError):
        provenance_leakage_at_k(ranked, ["not-a-regime"], k=5)


def test_evaluate_retrieval_backward_compatible_keys():
    summary = evaluate_retrieval(
        SYNTHETIC_RETRIEVAL_CASES, k=5, bootstrap_B=100
    )
    assert summary["n"] == 3
    assert 0.0 < summary["ndcg@5"] < 1.0
    assert 0.0 < summary["mrr"] < 1.0
    assert summary["empty_rate"] == 0.0
    assert "bootstrap" in summary
    by_id = {row["id"]: row for row in summary["per_case"]}
    assert by_id["both-relevant-early"]["mrr"] == 1.0
    assert by_id["no-relevant-hit"]["ndcg"] == 0.0
    assert by_id["no-relevant-hit"]["mrr"] == 0.0

    empty = evaluate_retrieval([], k=5, bootstrap_B=10)
    assert empty["n"] == 0
    assert empty["ndcg@5"] == 0.0
    assert empty["mrr"] == 0.0
    assert empty["empty_rate"] == 0.0


def test_empty_result_has_zero_leakage_but_nonzero_empty_rate():
    cases = [
        {
            "id": "empty",
            "retrieved": [],
            "relevant": [1],
            "allowed_regimes": ["analytical"],
        },
        {
            "id": "leaky",
            "retrieved": [_hit(2, "hardware")],
            "relevant": [1],
            "allowed_regimes": ["analytical"],
        },
    ]
    summary = evaluate_retrieval(cases, k=5, bootstrap_B=100)
    assert summary["empty_rate"] == pytest.approx(0.5)
    assert summary["provenance_leakage@5"] == pytest.approx(0.5)
    assert summary["provenance_leakage_cases"] == 2
    assert summary["per_case"][0]["provenance_leakage"] == 0.0
    assert summary["per_case"][1]["provenance_leakage"] == 1.0


def test_paired_bootstrap_is_deterministic_and_brackets_the_mean():
    metrics = {
        "ndcg@5": [1.0, 0.5, 0.0, 0.75],
        "mrr": [1.0, 0.5, 0.0, 1.0],
    }
    first = paired_bootstrap_ci(metrics, n_bootstrap=200, seed=42)
    second = paired_bootstrap_ci(metrics, n_bootstrap=200, seed=42)
    assert first == second
    for name, values in metrics.items():
        mean = sum(values) / len(values)
        assert first["metrics"][name]["mean"] == pytest.approx(mean)
        low, high = first["metrics"][name]["ci95"]
        assert low <= mean <= high


def test_paired_bootstrap_difference_ci():
    a = {"ndcg@5": [1.0, 0.0, 1.0]}
    b = {"ndcg@5": [0.0, 0.0, 0.0]}
    result = paired_bootstrap_difference_ci(a, b, n_bootstrap=200, seed=42)
    assert result["metrics"]["ndcg@5"]["mean"] == pytest.approx(2 / 3)
    low, high = result["metrics"]["ndcg@5"]["ci95"]
    assert low <= 2 / 3 <= high


def _perfect_cases(count):
    return [
        {
            "id": f"a-{index}",
            "retrieved": [_hit(index + 1, "analytical")],
            "relevant": [index + 1],
            "allowed_regimes": ["analytical"],
        }
        for index in range(count)
    ]


def _bad_cases(count):
    return [
        {
            "id": f"b-{index}",
            "retrieved": [_hit(1000 + index, "hardware")],
            "relevant": [index + 1],
            "allowed_regimes": ["analytical"],
        }
        for index in range(count)
    ]


def test_compare_rankers_exact_for_small_n():
    result = compare_rankers(
        _perfect_cases(5), _bad_cases(5), k=5, seed=42
    )
    assert result["n"] == 5
    for name in ("ndcg@5", "mrr"):
        entry = result["metrics"][name]
        assert entry["method"] == "exact"
        assert entry["n_permutations"] == 32
        assert entry["observed_difference"] == pytest.approx(1.0)
        assert entry["p_value"] == pytest.approx(2 / 32)
    leakage = result["metrics"]["provenance_leakage@5"]
    assert leakage["observed_difference"] == pytest.approx(-1.0)
    assert leakage["p_value"] == pytest.approx(2 / 32)


def test_compare_rankers_monte_carlo_and_pairing():
    cases = _perfect_cases(25)
    identical = compare_rankers(
        cases, cases, k=5, n_permutations=500, seed=42
    )
    assert identical["n"] == 25
    for entry in identical["metrics"].values():
        assert entry["method"] == "permutation"
        assert entry["n_permutations"] == 500
        assert entry["observed_difference"] == 0.0
        assert entry["p_value"] == 1.0

    with pytest.raises(ValueError):
        compare_rankers(cases, cases[:-1], k=5)


def test_hard_negative_fixture_shape():
    assert len(HARD_NEGATIVE_QUERIES) == 25
    assert len(HARD_NEGATIVE_CORPUS) == 450
    assert HARD_NEGATIVE_REGIMES == (
        "analytical", "ideal_sim", "noisy_sim", "hardware", "experimental",
    )
    corpus_ids = {doc["id"] for doc in HARD_NEGATIVE_CORPUS}
    # Every document text is unique: no arrival-order tie can decide a query.
    assert len({doc["text"] for doc in HARD_NEGATIVE_CORPUS}) == 450
    for query in HARD_NEGATIVE_QUERIES:
        assert query["allowed_regimes"] == [query["execution_regime"]]
        assert query["execution_regime"] in HARD_NEGATIVE_REGIMES
        assert query["relevant"][0] in corpus_ids
        target = next(
            doc for doc in HARD_NEGATIVE_CORPUS
            if doc["id"] == query["relevant"][0]
        )
        assert target["execution_regime"] == query["execution_regime"]
        same_regime = [
            doc for doc in HARD_NEGATIVE_CORPUS
            if doc["doc_id"].startswith(query["topic"] + ":")
            and doc["execution_regime"] == query["execution_regime"]
        ]
        assert len(same_regime) == 8
    regime_counts = {
        regime: sum(
            1 for query in HARD_NEGATIVE_QUERIES
            if query["execution_regime"] == regime
        )
        for regime in HARD_NEGATIVE_REGIMES
    }
    assert regime_counts == {regime: 5 for regime in HARD_NEGATIVE_REGIMES}
    assert sum(
        1 for doc in HARD_NEGATIVE_CORPUS
        if doc["execution_regime"] == "unknown"
    ) == 50


def test_hard_negative_benchmark_four_arms():
    result = run_hard_negative_benchmark(
        k=5, n_bootstrap=200, n_permutations=1000, seed=42
    )
    assert result["n_queries"] == 25
    assert result["n_documents"] == 450
    assert result["queries_per_regime"] == {
        regime: 5 for regime in HARD_NEGATIVE_REGIMES
    }
    assert set(result["arms"]) == {
        "A_plain", "B_scientific", "C_gated_plain", "D_gated_scientific",
    }

    plain = result["arms"]["A_plain"]
    scientific = result["arms"]["B_scientific"]
    gated_plain = result["arms"]["C_gated_plain"]
    gated_scientific = result["arms"]["D_gated_scientific"]

    for arm in (plain, scientific, gated_plain, gated_scientific):
        assert arm["empty_rate"] == 0.0
        assert "bootstrap" in arm
        for entry in arm["bootstrap"]["metrics"].values():
            low, high = entry["ci95"]
            assert low <= entry["mean"] <= high

    # The null control must have real query-to-query variance.
    assert len({round(row["ndcg"], 6) for row in plain["per_case"]}) > 1
    assert len({round(row["mrr"], 6) for row in plain["per_case"]}) > 1
    assert len({
        round(row["provenance_leakage"], 6)
        for row in plain["per_case"]
    }) > 1

    assert plain["provenance_leakage@5"] > 0.0
    assert scientific["provenance_leakage@5"] > 0.0
    assert gated_plain["provenance_leakage@5"] == 0.0
    assert gated_scientific["provenance_leakage@5"] == 0.0

    assert gated_scientific["ndcg@5"] > plain["ndcg@5"]
    assert gated_scientific["mrr"] > plain["mrr"]

    for name in ("B_minus_A", "C_minus_A", "D_minus_A"):
        comparison = result["comparisons"][name]
        metrics = comparison["permutation"]["metrics"]
        assert set(metrics) == {"ndcg@5", "mrr", "provenance_leakage@5"}
        for entry in metrics.values():
            assert 0.0 <= entry["p_value"] <= 1.0
            assert entry["method"] == "permutation"
        assert "bootstrap_difference" in comparison

    assert result["comparisons"]["D_minus_A"]["permutation"]["metrics"][
        "provenance_leakage@5"
    ]["p_value"] <= 0.01
    assert result["comparisons"]["D_minus_A"]["permutation"]["metrics"][
        "ndcg@5"
    ]["observed_difference"] > 0.0
