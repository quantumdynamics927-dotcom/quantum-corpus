"""
quantum_corpus
==============
Local, reproducible corpus pipeline: ingest -> redact -> split -> freeze ->
retrieve -> evaluate.

State lives in a local ``quantum_corpus.db`` beside this module, overridable
via the ``QUANTUM_CORPUS_DB`` env var. The database is local and is excluded
from the sdist; it is never shipped with the package.

The core modules are pure standard library. Optional dense-retrieval and PDF
helpers live behind extras and degrade gracefully when unavailable.
"""

from __future__ import annotations

__version__ = "0.5.0"

__all__ = [
    "schema",
    "redact",
    "secrets",
    "extract",
    "split",
    "tokenize_count",
    "rag",
    "build",
    "freeze",
    "evaluation",
    "__version__",
]
