"""Scientific tokenizer and evidence-gated retrieval tests."""

from __future__ import annotations

import pytest

from quantum_corpus import rag


def test_scientific_tokenizer_preserves_notation():
    tokens = rag.tokenize(
        "HeH+ STO-3G 6-31G* cc-pVDZ L_norm T_5% 1e-7 (2e,2o)"
    )
    assert tokens == [
        "heh+", "sto-3g", "6-31g*", "cc-pvdz",
        "l_norm", "t_5%", "1e-7", "(2e,2o)",
    ]


def test_normal_text_tokenizer_still_works():
    tokens = rag.tokenize("The Bell state circuit uses a Hadamard gate.")
    assert "bell" in tokens and "state" in tokens
    assert "the" not in tokens


def test_plain_tokenizer_is_available_for_the_control_arm():
    assert rag.tokenize("HeH+ STO-3G T_5%", scientific=False) == [
        "heh", "sto", "3g", "t_5",
    ]


def test_count_tokens_matches_tokenizer():
    text = "HeH+ STO-3G 6-31G* L_norm T_5% 1e-7"
    assert rag.count_tokens(text) == len(rag.tokenize(text)) == 6


def _regime_records():
    return [
        {"id": 1, "project": "p", "source_type": "repo", "doc_id": "d1",
         "execution_regime": "analytical", "text": "bell state ideal result"},
        {"id": 2, "project": "p", "source_type": "repo", "doc_id": "d2",
         "execution_regime": "ideal_sim", "text": "bell state ideal result"},
        {"id": 3, "project": "p", "source_type": "repo", "doc_id": "d3",
         "execution_regime": "hardware", "text": "bell state ideal result"},
        {"id": 4, "project": "p", "source_type": "repo", "doc_id": "d4",
         "text": "bell state ideal result"},  # implicit unknown
    ]


def test_allowed_regimes_filters_strictly():
    index = rag.RAGIndex.build(_regime_records())

    all_hits = index.query("bell state ideal", k=10)
    assert len(all_hits) == 4

    analytical = index.query(
        "bell state ideal", k=10, allowed_regimes=["analytical"]
    )
    assert [hit["id"] for hit in analytical] == [1]

    two_regimes = index.query(
        "bell state ideal", k=10,
        allowed_regimes=["ideal_sim", "hardware"],
    )
    assert {hit["id"] for hit in two_regimes} == {2, 3}

    unknown_only = index.query(
        "bell state ideal", k=10, allowed_regimes=["unknown"]
    )
    assert [hit["id"] for hit in unknown_only] == [4]

    assert index.query(
        "bell state ideal", k=10, allowed_regimes=[]
    ) == []


def test_unknown_excluded_by_default_when_allowlist_given():
    index = rag.RAGIndex.build(_regime_records())
    hits = index.query(
        "bell state ideal", k=10, allowed_regimes=["analytical", "ideal_sim"]
    )
    assert 4 not in [hit["id"] for hit in hits]
    for hit in hits:
        assert hit["execution_regime"] in {"analytical", "ideal_sim"}


def test_invalid_allowed_regime_raises():
    index = rag.RAGIndex.build(_regime_records())
    with pytest.raises(ValueError):
        index.query(
            "bell state", k=3, allowed_regimes=["not-a-regime"]
        )


def test_hits_expose_execution_regime():
    index = rag.RAGIndex.build(_regime_records())
    hit = index.query("bell state", k=1)[0]
    assert hit["execution_regime"] == "analytical"


def test_scientific_tokenizer_prevents_ion_collision():
    records = [
        {"id": "ion", "text": "ion HeH+ spectrum", "execution_regime": "analytical"},
        {"id": "neutral", "text": "neutral HeH spectrum", "execution_regime": "analytical"},
    ]
    scientific = rag.RAGIndex.build(records, scientific=True)
    plain = rag.RAGIndex.build(records, scientific=False)

    sci_hits = scientific.query("HeH+", k=5)
    assert [hit["id"] for hit in sci_hits] == ["ion"]

    plain_hits = plain.query("HeH+", k=5)
    assert {hit["id"] for hit in plain_hits} == {"ion", "neutral"}
