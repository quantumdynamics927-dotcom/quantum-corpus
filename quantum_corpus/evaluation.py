"""Reproducible retrieval evaluation utilities.

The helpers operate on ranked id lists (or dicts with an ``id`` field) and a
collection of relevant ids. Relevance is binary and the module is pure stdlib.

Besides the original ``nDCG@k`` / ``MRR`` helpers, this module provides:

* ``provenance_leakage_at_k``: share of top-``k`` hits whose declared
  ``execution_regime`` is outside an allowlist (``0.0`` for an empty result).
* Paired query-level bootstrap confidence intervals (default ``B = 5000``,
  seed ``42``).
* ``compare_rankers``: two-sided paired permutation test on per-query metric
  differences (exact enumeration for ``n <= 14``, otherwise deterministic
  resampling with seed ``42``).
* A reproducible synthetic hard-negative benchmark (``HARD_NEGATIVE_CORPUS``
  and ``HARD_NEGATIVE_QUERIES``) with ``n = 25`` queries, five per valid
  execution regime, evaluated across four BM25 arms (plain, scientific
  tokenizer, regime gate, and both).
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from quantum_corpus.schema import (
    EXECUTION_REGIMES,
    validate_execution_regime,
)

DEFAULT_BOOTSTRAP = 5000
DEFAULT_PERMUTATIONS = 10000
DEFAULT_SEED = 42


# ── Basic metrics (unchanged public API) ─────────────────────────────────────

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


# ── Provenance leakage ───────────────────────────────────────────────────────

def _regime_of(item: Any) -> str:
    if isinstance(item, dict):
        value = item.get("execution_regime", "unknown")
        return value if value in EXECUTION_REGIMES else "unknown"
    return "unknown"


def _allowed_set(allowed_regimes) -> set[str]:
    if allowed_regimes is None:
        raise ValueError("allowed_regimes is required for provenance leakage")
    if isinstance(allowed_regimes, str):
        allowed_regimes = [allowed_regimes]
    try:
        allowed = set(allowed_regimes)
    except TypeError as exc:
        raise ValueError("allowed_regimes must be an iterable of regimes") from exc
    for value in allowed:
        validate_execution_regime(value)
    return allowed


def provenance_leakage_at_k(ranked: Sequence[Any],
                            allowed_regimes,
                            k: int = 5) -> float:
    """Fraction of top-``k`` hits outside ``allowed_regimes``.

    If ``r`` items are returned (``r = min(len(ranked), k) > 0``), the value is
    ``(1 / r) * sum(1[regime(item) not in allowed_regimes])``. If ``r == 0``
    the value is ``0.0``. Items without an ``execution_regime`` are treated as
    ``"unknown"``. Empty results are reported separately via ``empty_rate`` so
    that returning nothing cannot masquerade as low leakage.
    """
    allowed = _allowed_set(allowed_regimes)
    top = list(ranked)[:max(0, int(k))]
    if not top:
        return 0.0
    leaks = sum(1 for item in top if _regime_of(item) not in allowed)
    return leaks / len(top)


# ── Paired query-level bootstrap ─────────────────────────────────────────────

def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * q
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(sorted_values[low])
    weight = position - low
    return float(
        sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight
    )


def _resample_indices(rng: random.Random, n: int) -> List[int]:
    return [rng.randrange(n) for _ in range(n)]


def paired_bootstrap_ci(metric_values: Dict[str, Sequence[float]],
                        n_bootstrap: int = DEFAULT_BOOTSTRAP,
                        seed: int = DEFAULT_SEED) -> dict:
    """Query-paired percentile bootstrap CI for every metric.

    All metrics must have the same number of per-query values. One set of
    resampled query indices is used for every metric and every replicate, so
    the joint (paired) structure is preserved.
    """
    names = list(metric_values)
    arrays = {name: [float(v) for v in metric_values[name]] for name in names}
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) > 1:
        raise ValueError("all metric vectors must have the same length")
    n = lengths.pop() if lengths else 0

    if n == 0:
        return {
            "n": 0,
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "metrics": {
                name: {"mean": 0.0, "ci95": [0.0, 0.0]} for name in names
            },
        }

    rng = random.Random(int(seed))
    draws: Dict[str, List[float]] = {name: [] for name in names}
    for _ in range(int(n_bootstrap)):
        indices = _resample_indices(rng, n)
        for name, values in arrays.items():
            draws[name].append(
                sum(values[i] for i in indices) / n
            )

    result = {
        "n": n,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "metrics": {},
    }
    for name, values in arrays.items():
        ordered = sorted(draws[name])
        result["metrics"][name] = {
            "mean": float(sum(values) / n),
            "ci95": [
                _percentile(ordered, 0.025),
                _percentile(ordered, 0.975),
            ],
        }
    return result


def paired_bootstrap_difference_ci(metrics_a: Dict[str, Sequence[float]],
                                    metrics_b: Dict[str, Sequence[float]],
                                    n_bootstrap: int = DEFAULT_BOOTSTRAP,
                                    seed: int = DEFAULT_SEED) -> dict:
    """Paired bootstrap CI of the per-query difference ``a - b``."""
    if set(metrics_a) != set(metrics_b):
        raise ValueError("metrics_a and metrics_b must have the same names")
    differences = {
        name: [
            float(a) - float(b)
            for a, b in zip(metrics_a[name], metrics_b[name])
        ]
        for name in metrics_a
    }
    return paired_bootstrap_ci(
        differences, n_bootstrap=n_bootstrap, seed=seed
    )


# ── Paired permutation test ──────────────────────────────────────────────────

def _permutation_p_value(differences: Sequence[float],
                         n_permutations: int,
                         seed: int) -> Tuple[float, str, int]:
    values = [float(v) for v in differences]
    n = len(values)
    if n == 0:
        return 0.0, "empty", 0
    observed = sum(values) / n
    threshold = abs(observed) - 1e-15

    if n <= 14:
        total = 1 << n
        hits = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            mean = sum(sign * value for sign, value in zip(signs, values)) / n
            if abs(mean) >= threshold:
                hits += 1
        return hits / total, "exact", total

    rng = random.Random(int(seed))
    hits = 0
    for _ in range(int(n_permutations)):
        mean = sum(
            (1.0 if rng.random() < 0.5 else -1.0) * value
            for value in values
        ) / n
        if abs(mean) >= threshold:
            hits += 1
    return (
        (hits + 1) / (int(n_permutations) + 1),
        "permutation",
        int(n_permutations),
    )


def _case_metric_vectors(cases: Sequence[dict], k: int,
                         allowed_regimes=None) -> Dict[str, List[float]]:
    ndcg_values: List[float] = []
    mrr_values: List[float] = []
    leakage_values: List[float] = []
    for case in cases:
        retrieved = case.get("retrieved", [])
        relevant = case.get("relevant", [])
        ndcg_values.append(ndcg_at_k(retrieved, relevant, k))
        mrr_values.append(mrr(retrieved, relevant))
        case_allowed = (
            allowed_regimes
            if allowed_regimes is not None
            else case.get("allowed_regimes")
        )
        if case_allowed is None:
            leakage_values.append(0.0)
        else:
            leakage_values.append(
                provenance_leakage_at_k(retrieved, case_allowed, k)
            )
    return {
        f"ndcg@{k}": ndcg_values,
        "mrr": mrr_values,
        f"provenance_leakage@{k}": leakage_values,
    }


def compare_rankers(cases_a: Sequence[dict], cases_b: Sequence[dict],
                    k: int = 5, n_permutations: int = DEFAULT_PERMUTATIONS,
                    seed: int = DEFAULT_SEED,
                    allowed_regimes=None) -> dict:
    """Two-sided paired permutation test on per-query metric differences.

    The return value reports ``observed_difference = mean(a - b)`` for
    ``nDCG@k``, ``MRR`` and ``provenance_leakage@k``. For ``n <= 14`` the test
    enumerates all ``2**n`` sign flips exactly; otherwise it uses
    ``n_permutations`` deterministic sign flips with the fixed ``seed``.
    """
    if len(cases_a) != len(cases_b):
        raise ValueError("cases_a and cases_b must be paired (same length)")
    metrics_a = _case_metric_vectors(cases_a, k, allowed_regimes)
    metrics_b = _case_metric_vectors(cases_b, k, allowed_regimes)
    n = len(cases_a)

    result = {
        "n": n,
        "k": int(k),
        "seed": int(seed),
        "metrics": {},
    }
    for name in metrics_a:
        differences = [
            a - b for a, b in zip(metrics_a[name], metrics_b[name])
        ]
        p_value, method, used = _permutation_p_value(
            differences, n_permutations, seed
        )
        result["metrics"][name] = {
            "observed_difference": (
                float(sum(differences) / n) if n else 0.0
            ),
            "p_value": float(p_value),
            "method": method,
            "n_permutations": int(used),
        }
    return result


# ── Aggregate evaluation ─────────────────────────────────────────────────────

def evaluate_retrieval(cases: Iterable[dict], k: int = 5,
                       allowed_regimes=None,
                       bootstrap_B: int = DEFAULT_BOOTSTRAP,
                       bootstrap_seed: int = DEFAULT_SEED) -> dict:
    """Aggregate retrieval metrics over cases.

    Backward-compatible keys ``n``, ``ndcg@k``, ``mrr`` and ``per_case`` are
    preserved. Added keys:

    * ``empty_rate``: fraction of cases with no retrieved items.
    * ``provenance_leakage@k`` (when an allowlist is available).
    * ``bootstrap``: paired query-level 95 % CIs for every reported metric.

    Each case is a mapping with ``retrieved`` (ordered items), ``relevant``
    (collection of relevant ids) and, optionally, a case-level
    ``allowed_regimes`` allowlist.
    """
    rows = []
    ndcg_values: List[float] = []
    mrr_values: List[float] = []
    leakage_values: List[float] = []
    empty_values: List[float] = []
    leakage_applicable = 0

    for case in cases:
        retrieved = list(case.get("retrieved", []))
        relevant = case.get("relevant", [])
        ndcg_value = ndcg_at_k(retrieved, relevant, k)
        mrr_value = mrr(retrieved, relevant)
        empty_value = 0.0 if retrieved else 1.0
        case_allowed = (
            allowed_regimes
            if allowed_regimes is not None
            else case.get("allowed_regimes")
        )
        leakage_value = None
        if case_allowed is not None:
            leakage_value = provenance_leakage_at_k(
                retrieved, case_allowed, k
            )
            leakage_values.append(leakage_value)
            leakage_applicable += 1

        ndcg_values.append(ndcg_value)
        mrr_values.append(mrr_value)
        empty_values.append(empty_value)
        rows.append(
            {
                "id": case.get("id"),
                "ndcg": ndcg_value,
                "mrr": mrr_value,
                "empty": bool(empty_value),
                "provenance_leakage": leakage_value,
                "retrieved": _ids(retrieved),
            }
        )

    n = len(rows)
    result = {
        "n": n,
        f"ndcg@{k}": (sum(ndcg_values) / n) if n else 0.0,
        "mrr": (sum(mrr_values) / n) if n else 0.0,
        "empty_rate": (sum(empty_values) / n) if n else 0.0,
        "per_case": rows,
    }
    if leakage_applicable:
        result[f"provenance_leakage@{k}"] = (
            sum(leakage_values) / leakage_applicable
        )
        result["provenance_leakage_cases"] = leakage_applicable

    metric_vectors: Dict[str, List[float]] = {
        f"ndcg@{k}": ndcg_values,
        "mrr": mrr_values,
        "empty_rate": empty_values,
    }
    if leakage_applicable == n and n > 0:
        metric_vectors[f"provenance_leakage@{k}"] = leakage_values
    result["bootstrap"] = paired_bootstrap_ci(
        metric_vectors, n_bootstrap=bootstrap_B, seed=bootstrap_seed
    )
    return result


SYNTHETIC_RETRIEVAL_CASES = [
    {"id": "both-relevant-early", "retrieved": [1, 2, 3, 4, 5], "relevant": [1, 3]},
    {"id": "relevant-mid-list", "retrieved": [2, 9, 1, 3, 8], "relevant": [1, 3]},
    {"id": "no-relevant-hit", "retrieved": [7, 8, 9, 10, 11], "relevant": [1, 3]},
]


# ── Synthetic hard-negative benchmark ────────────────────────────────────────
# 25 topics, five per target regime. Each topic contains one relevant document,
# seven same-regime confusors, two confusors in every other regime and two
# ``unknown`` controls. All documents share the topic token and the scientific
# lexicon; they differ in term frequencies, filler and numeric values. The
# valid document is placed at a rotating position and every topic's documents
# are shuffled before insertion, so neither insertion order nor term frequency
# gives any regime an artificial advantage. The gate is therefore tested as a
# provenance filter, not as a rigged tie-breaker.

HARD_NEGATIVE_REGIMES = (
    "analytical",
    "ideal_sim",
    "noisy_sim",
    "hardware",
    "experimental",
)

HARD_NEGATIVE_SHARED_LEXICON = (
    "bell", "state", "vqe", "h2", "sto-3g", "heh+", "6-31g*",
    "ctqw", "l_norm", "ghz", "zz", "crosstalk", "t_5%", "1e-7",
    "(2e,2o)",
)
_HARD_NEGATIVE_FILLER = (
    "analysis", "calibration", "dataset", "protocol", "result",
    "session", "sample", "model", "metric", "run", "note", "table",
    "batch", "pipeline", "report",
)
HARD_NEGATIVE_TOPIC_COUNT = 25
HARD_NEGATIVE_SAME_REGIME_DOCS = 8
HARD_NEGATIVE_OTHER_REGIME_DOCS = 2
HARD_NEGATIVE_UNKNOWN_DOCS = 2


def _make_hard_negative_text(rng: random.Random, topic: str,
                             value: str) -> str:
    tokens = [topic] * (1 + rng.randrange(2))
    for term in HARD_NEGATIVE_SHARED_LEXICON:
        tokens.extend([term] * (1 + rng.randrange(2)))
    rng.shuffle(tokens)
    tokens.extend(["reported", "value", value])
    tokens.extend(
        rng.choice(_HARD_NEGATIVE_FILLER)
        for _ in range(rng.randrange(0, 8))
    )
    return " ".join(tokens)


def _build_hard_negative_fixtures() -> Tuple[List[dict], List[dict]]:
    corpus: List[dict] = []
    queries: List[dict] = []
    for topic_index in range(HARD_NEGATIVE_TOPIC_COUNT):
        topic = f"topic-{topic_index:02d}"
        target = HARD_NEGATIVE_REGIMES[
            topic_index % len(HARD_NEGATIVE_REGIMES)
        ]
        valid_index = (
            topic_index * 7 + 3
        ) % HARD_NEGATIVE_SAME_REGIME_DOCS
        docs: List[dict] = []
        doc_index = 0
        valid_id: Optional[str] = None

        def add_doc(regime: str, label: str) -> str:
            nonlocal doc_index
            record_id = f"doc-{topic}-{label}"
            text_rng = random.Random(
                10000 + topic_index * 1000 + doc_index
            )
            value_rng = random.Random(
                20000 + topic_index * 1000 + doc_index
            )
            docs.append(
                {
                    "id": record_id,
                    "doc_id": f"{topic}:{label}",
                    "project": f"project-{regime}",
                    "source_type": "record",
                    "execution_regime": regime,
                    "text": _make_hard_negative_text(
                        text_rng, topic,
                        f"{value_rng.uniform(0.0, 1.0):.4f}",
                    ),
                }
            )
            doc_index += 1
            return record_id

        for index in range(HARD_NEGATIVE_SAME_REGIME_DOCS):
            record_id = add_doc(target, f"same-{index}")
            if index == valid_index:
                valid_id = record_id
        for regime in HARD_NEGATIVE_REGIMES:
            if regime == target:
                continue
            for index in range(HARD_NEGATIVE_OTHER_REGIME_DOCS):
                add_doc(regime, f"{regime}-{index}")
        for index in range(HARD_NEGATIVE_UNKNOWN_DOCS):
            add_doc("unknown", f"unknown-{index}")

        random.Random(30000 + topic_index).shuffle(docs)
        corpus.extend(docs)
        assert valid_id is not None
        queries.append(
            {
                "id": f"q-{topic}",
                "topic": topic,
                "query": (
                    f"{topic} "
                    + " ".join(HARD_NEGATIVE_SHARED_LEXICON)
                    + " reported value"
                ),
                "relevant": [valid_id],
                "allowed_regimes": [target],
                "execution_regime": target,
            }
        )
    return corpus, queries


HARD_NEGATIVE_CORPUS, HARD_NEGATIVE_QUERIES = _build_hard_negative_fixtures()


def _hard_negative_cases(index, gated: bool, k: int) -> List[dict]:
    cases: List[dict] = []
    for query in HARD_NEGATIVE_QUERIES:
        hits = index.query(
            query["query"], k=k,
            allowed_regimes=query["allowed_regimes"] if gated else None,
        )
        cases.append(
            {
                "id": query["id"],
                "topic": query["topic"],
                "relevant": query["relevant"],
                "allowed_regimes": query["allowed_regimes"],
                "execution_regime": query["execution_regime"],
                "retrieved": hits,
            }
        )
    return cases


def _hard_negative_comparison(treatment_cases: List[dict],
                              control_cases: List[dict],
                              k: int,
                              n_bootstrap: int,
                              n_permutations: int,
                              seed: int) -> dict:
    permutation = compare_rankers(
        treatment_cases, control_cases, k=k,
        n_permutations=n_permutations, seed=seed,
    )
    difference = paired_bootstrap_difference_ci(
        _case_metric_vectors(treatment_cases, k),
        _case_metric_vectors(control_cases, k),
        n_bootstrap=n_bootstrap, seed=seed,
    )
    return {
        "permutation": permutation,
        "bootstrap_difference": difference,
    }


def run_hard_negative_benchmark(k: int = 5,
                                n_bootstrap: int = DEFAULT_BOOTSTRAP,
                                n_permutations: int = DEFAULT_PERMUTATIONS,
                                seed: int = DEFAULT_SEED) -> dict:
    """Compare four BM25 arms on the synthetic hard-negative fixture.

    * ``A_plain``: legacy tokenizer, no regime gate (null control).
    * ``B_scientific``: scientific tokenizer, no gate.
    * ``C_gated_plain``: legacy tokenizer, regime gate.
    * ``D_gated_scientific``: scientific tokenizer and regime gate.

    Every arm is evaluated on the same 25 paired queries. Per-arm metrics are
    reported with paired query-level bootstrap 95 % CIs; ``comparisons`` holds
    two-sided paired permutation tests (and paired difference CIs) for
    ``B - A``, ``C - A`` and ``D - A``.
    """
    from quantum_corpus.rag import RAGIndex

    plain_index = RAGIndex.build(HARD_NEGATIVE_CORPUS, scientific=False)
    scientific_index = RAGIndex.build(HARD_NEGATIVE_CORPUS, scientific=True)

    arm_cases = {
        "A_plain": _hard_negative_cases(plain_index, False, k),
        "B_scientific": _hard_negative_cases(scientific_index, False, k),
        "C_gated_plain": _hard_negative_cases(plain_index, True, k),
        "D_gated_scientific": _hard_negative_cases(
            scientific_index, True, k
        ),
    }
    arm_summaries = {
        name: evaluate_retrieval(
            cases, k=k,
            bootstrap_B=n_bootstrap, bootstrap_seed=seed,
        )
        for name, cases in arm_cases.items()
    }
    comparisons = {
        "B_minus_A": _hard_negative_comparison(
            arm_cases["B_scientific"], arm_cases["A_plain"], k,
            n_bootstrap, n_permutations, seed,
        ),
        "C_minus_A": _hard_negative_comparison(
            arm_cases["C_gated_plain"], arm_cases["A_plain"], k,
            n_bootstrap, n_permutations, seed,
        ),
        "D_minus_A": _hard_negative_comparison(
            arm_cases["D_gated_scientific"], arm_cases["A_plain"], k,
            n_bootstrap, n_permutations, seed,
        ),
    }

    return {
        "n_queries": len(HARD_NEGATIVE_QUERIES),
        "n_documents": len(HARD_NEGATIVE_CORPUS),
        "queries_per_regime": {
            regime: sum(
                1 for query in HARD_NEGATIVE_QUERIES
                if query["execution_regime"] == regime
            )
            for regime in HARD_NEGATIVE_REGIMES
        },
        "k": int(k),
        "arms": arm_summaries,
        "comparisons": comparisons,
    }


# ── self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")

    def _ok(condition, message):
        print(("OK  " if condition else "FAIL") + " " + message)
        assert condition, message

    _ok(ndcg_at_k([1, 2, 3], [1], 5) == 1.0, "nDCG perfect")
    _ok(mrr([2, 1], [1]) == 0.5, "MRR rank 2")
    _ok(provenance_leakage_at_k(
        [{"id": 1, "execution_regime": "ideal_sim"}],
        ["ideal_sim"], 5) == 0.0, "no leakage inside allowlist")
    _ok(provenance_leakage_at_k([], ["ideal_sim"], 5) == 0.0,
        "empty result leakage is 0 by definition")
    _ok(provenance_leakage_at_k(
        [{"id": 1, "execution_regime": "unknown"}],
        ["ideal_sim"], 5) == 1.0, "unknown outside allowlist leaks")

    summary = evaluate_retrieval(SYNTHETIC_RETRIEVAL_CASES, k=5,
                                 bootstrap_B=200)
    _ok(summary["n"] == 3, "evaluate n")
    _ok("empty_rate" in summary, "empty_rate present")
    _ok("bootstrap" in summary, "bootstrap present")

    result = run_hard_negative_benchmark(
        k=5, n_bootstrap=200, n_permutations=2000
    )
    _ok(result["n_queries"] == 25, "25 hard-negative queries")
    _ok(result["n_documents"] == 450, "450 synthetic documents")
    _ok(set(result["arms"]) == {
        "A_plain", "B_scientific", "C_gated_plain", "D_gated_scientific",
    }, "four benchmark arms")
    for arm in result["arms"].values():
        _ok(arm["empty_rate"] == 0.0, "no empty arm results")

    plain = result["arms"]["A_plain"]
    scientific = result["arms"]["B_scientific"]
    gated_plain = result["arms"]["C_gated_plain"]
    gated_scientific = result["arms"]["D_gated_scientific"]
    _ok(plain["provenance_leakage@5"] > 0.0, "plain arm leaks")
    _ok(scientific["provenance_leakage@5"] > 0.0,
        "scientific-only arm leaks")
    _ok(gated_plain["provenance_leakage@5"] == 0.0,
        "gate-only arm has zero leakage")
    _ok(gated_scientific["provenance_leakage@5"] == 0.0,
        "gated scientific arm has zero leakage")
    _ok(len({round(row["ndcg"], 6) for row in plain["per_case"]}) > 1,
        "plain nDCG is not degenerate")
    _ok(gated_scientific["ndcg@5"] > plain["ndcg@5"],
        "gate improves nDCG@5")
    _ok(gated_scientific["mrr"] > plain["mrr"], "gate improves MRR")
    for name in ("B_minus_A", "C_minus_A", "D_minus_A"):
        comparison = result["comparisons"][name]
        _ok(set(comparison["permutation"]["metrics"]) == {
            "ndcg@5", "mrr", "provenance_leakage@5",
        }, f"{name} metrics present")
        _ok("bootstrap_difference" in comparison,
            f"{name} difference CI present")
    _ok(
        result["comparisons"]["D_minus_A"]["permutation"]["metrics"][
            "provenance_leakage@5"
        ]["p_value"] < 0.01,
        "gate leakage reduction is significant",
    )
    print("SELF-TEST PASSED")
