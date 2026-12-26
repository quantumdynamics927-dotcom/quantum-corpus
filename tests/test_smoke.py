"""Smoke tests for the public package surface."""

from __future__ import annotations

import quantum_corpus
from quantum_corpus import rag, redact


def test_version_is_041():
    assert quantum_corpus.__version__ == "0.4.1"


def test_rag_index_retrieves_relevant_record():
    records = [
        {"id": 1, "text": "bell state circuit on an ideal simulator", "source_type": "repo"},
        {"id": 2, "text": "vqe ground state energy", "source_type": "repo"},
    ]
    index = rag.RAGIndex.build(records)
    hits = index.query("bell state", k=1)
    assert hits and hits[0]["id"] == 1


def test_expand_query_is_passthrough():
    assert rag.expand_query("bell state") == "bell state"


def test_redact_leaves_clean_text_unchanged():
    text = "A bell state circuit with no secrets."
    redacted, counts = redact.redact_text(text)
    assert redacted == text
    assert counts == {}
