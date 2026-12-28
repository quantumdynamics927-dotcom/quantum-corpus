"""
quantum_corpus.tokenize_count
=============================
Pure-stdlib token counting for corpus records.

The legacy implementation depended on an unshipped project tokenizer module
(``tokenizer.py``), which made ``build.py`` fail outside the original private
checkout. This version uses the same scientific tokenizer as the BM25 index
(``quantum_corpus.rag.tokenize``), so counts are deterministic and the core
package has no external dependency.

Run ``python -m quantum_corpus.tokenize_count`` for the self-test.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from typing import Dict, Iterable

from quantum_corpus.rag import tokenize

_TOKENIZER = tokenize


def get_tokenizer():
    """Return the cached scientific tokenizer callable."""
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Body-token count for ``text`` using the scientific tokenizer."""
    return len(_TOKENIZER(text or ""))


def count_records(records: Iterable[dict]) -> Dict[str, int]:
    """Aggregate body-token counts per ``source_type``."""
    totals: Dict[str, int] = defaultdict(int)
    for record in records:
        totals[record.get("source_type", "unknown")] += count_tokens(
            record.get("text", "")
        )
    return dict(totals)


# ── self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    def _ok(condition, message):
        print(("OK  " if condition else "FAIL") + " " + message)
        assert condition, message

    english = "The OTOC circuit measures out-of-time-order correlations."
    qasm = "OPENQASM 3.0; qreg q[2]; h q[0]; cx q[0], q[1];"

    _ok(count_tokens("") == 0, "empty text -> 0 tokens")
    _ok(count_tokens(english) > 0, "English prose counts")
    _ok(count_tokens(qasm) > 0, "QASM text counts")
    _ok(count_tokens(english) == count_tokens(english), "deterministic count")
    _ok(count_tokens("HeH+ STO-3G 6-31G* L_norm T_5% 1e-7") == 6,
        "scientific tokens count as single units")
    _ok(get_tokenizer() is _TOKENIZER, "tokenizer cached")
    _ok(count_records([
        {"source_type": "docs", "text": "alpha beta"},
        {"source_type": "docs", "text": "gamma"},
    ]) == {"docs": 3}, "per-source aggregation")

    print("SELF-TEST PASSED")
