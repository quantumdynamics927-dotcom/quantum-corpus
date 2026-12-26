"""
quantum_corpus
==============
Local corpus pipeline that turns quantum-research material (documents, notes
and Quantum job exports) into a versioned, metadata-tagged, split-aware
corpus.

State lives in a local ``quantum_corpus.db`` beside this module, overridable
via the ``QUANTUM_CORPUS_DB`` env var. That database is local and is not
distributed. It is excluded from the sdist and never shipped with the package.

Two-track use:
  * RAG track        : structured records (hardware jobs, manifest, repo corpus)
                      retrieved at query time -> ``quantum_corpus.rag``.
  * Fine-tune track  : prose-only records (docs/READMEs/docstrings/research
                      text) used for domain adaptation -> the ``train`` split.
"""

from __future__ import annotations

__version__ = "0.4.0"

__all__ = [
    "schema",
    "redact",
    "extract",
    "split",
    "tokenize_count",
    "rag",
    "build",
    "freeze",
    "evaluation",
    "__version__",
]
