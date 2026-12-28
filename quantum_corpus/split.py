"""
quantum_corpus.split
====================
Deterministic partitioning and near-duplicate auditing.

Two related jobs live here:

1. **Split assignment.** Records are assigned by document, not by chunk, so
   every chunk of one document lands in the same partition. The default
   assignment is stable across runs (``sha256(seed, doc_id)`` buckets).
2. **Near-duplicate auditing.** A dependency-free MinHash index over
   normalised scientific 5-shingles proposes candidate pairs; every candidate
   is verified with exact Jaccard similarity. This is used both to audit
   cross-partition leakage and to merge source groups that share nearly
   identical text before allocation.

Determinism: all hashes use SHA-256 with fixed seeds (default ``42``); no
process-randomised ``hash()`` and no external libraries.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from quantum_corpus.rag import tokenize

TRAIN, VAL, TEST = "train", "val", "test"

DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.80
DEFAULT_MINHASH_HASHES = 128
DEFAULT_MINHASH_SEED = 42
DEFAULT_MINHASH_BANDS = 32
DEFAULT_SMALL_CORPUS_EXHAUSTIVE = 200


# ── Deterministic sampling ───────────────────────────────────────────────────

def _content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", "replace")).hexdigest()


def record_id(row: dict) -> str:
    """Stable record identifier used by the hash sampler."""
    for key in ("record_id", "id", "doc_id", "source_identity"):
        value = row.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return _content_hash(row.get("text", ""))


def hash_priority(row: dict, seed: int = DEFAULT_MINHASH_SEED) -> str:
    """``sha256(seed, record_id)`` priority (ascending = retained first)."""
    raw = f"{int(seed)}\x1f{record_id(row)}".encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()


def hash_sample_rows(rows: Sequence[dict],
                     max_rows: int,
                     seed: int = DEFAULT_MINHASH_SEED
                     ) -> Tuple[List[dict], List[dict]]:
    """Retain ``max_rows`` rows by deterministic hash priority.

    This replaces arrival-order truncation. The same seed and record ids
    always retain the same rows, independent of input order. Returns
    ``(retained, excluded)``; when ``max_rows <= 0`` or no cap is needed, the
    original rows are returned as retained.
    """
    rows = list(rows)
    if max_rows is None or max_rows <= 0 or len(rows) <= max_rows:
        return rows, []
    ordered = sorted(
        rows,
        key=lambda row: (hash_priority(row, seed), record_id(row)),
    )
    return ordered[:max_rows], ordered[max_rows:]


def _bucket(key: str, seed: int = DEFAULT_MINHASH_SEED) -> int:
    """Stable 0..99 bucket from a key and seed."""
    h = hashlib.sha256(f"{int(seed)}\x1f{key}".encode("utf-8", "replace"))
    return int(h.hexdigest()[:8], 16) % 100


# ── Scientific shingles and exact Jaccard ────────────────────────────────────

def normalized_tokens(text: str) -> List[str]:
    """Scientific-token normalization shared with BM25."""
    return tokenize(text, scientific=True)


def shingles(text: str, size: int = 5) -> Set[Tuple[str, ...]]:
    """5-shingles over normalised scientific tokens.

    Texts with fewer than ``size`` tokens fall back to the full token tuple
    (the specification's small-text rule). Empty texts produce an empty set so
    two empty documents are not treated as duplicates.
    """
    tokens = normalized_tokens(text)
    if not tokens:
        return set()
    if len(tokens) < size:
        return {tuple(tokens)}
    return {
        tuple(tokens[index:index + size])
        for index in range(len(tokens) - size + 1)
    }


def jaccard_exact(left: Set[Tuple[str, ...]],
                  right: Set[Tuple[str, ...]]) -> float:
    """Exact Jaccard similarity of two shingle sets.

    Two empty sets are treated as non-matching (an empty document carries no
    evidence of duplication).
    """
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


# ── MinHash candidate generation ─────────────────────────────────────────────

_MINHASH_PRIME = (1 << 61) - 1
_MINHASH_COEFF_CACHE: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}


def _minhash_coefficients(n_hashes: int,
                          seed: int) -> List[Tuple[int, int]]:
    key = (int(n_hashes), int(seed))
    cached = _MINHASH_COEFF_CACHE.get(key)
    if cached is not None:
        return cached
    coefficients: List[Tuple[int, int]] = []
    for index in range(int(n_hashes)):
        digest = hashlib.sha256(
            f"{int(seed)}:minhash:{index}".encode("utf-8")
        ).digest()
        a = int.from_bytes(digest[:8], "big") % (_MINHASH_PRIME - 1) + 1
        b = int.from_bytes(digest[8:16], "big") % _MINHASH_PRIME
        coefficients.append((a, b))
    _MINHASH_COEFF_CACHE[key] = coefficients
    return coefficients


def _shingle_base_hash(shingle: Tuple[str, ...]) -> int:
    raw = "\x1f".join(shingle).encode("utf-8", "replace")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def minhash_signature(shingle_set: Set[Tuple[str, ...]],
                      n_hashes: int = DEFAULT_MINHASH_HASHES,
                      seed: int = DEFAULT_MINHASH_SEED) -> Tuple[int, ...]:
    """Deterministic MinHash signature (SHA-256-derived permutations)."""
    if not shingle_set:
        return tuple()
    base_hashes = [_shingle_base_hash(shingle) for shingle in shingle_set]
    signature: List[int] = []
    for a, b in _minhash_coefficients(n_hashes, seed):
        signature.append(
            min((a * value + b) % _MINHASH_PRIME for value in base_hashes)
        )
    return tuple(signature)


def _band_keys(signature: Tuple[int, ...],
               bands: int = DEFAULT_MINHASH_BANDS) -> List[Tuple[int, tuple]]:
    if not signature:
        return []
    rows = max(1, len(signature) // max(1, int(bands)))
    keys: List[Tuple[int, tuple]] = []
    for band in range(int(bands)):
        start = band * rows
        if start >= len(signature):
            break
        stop = min(len(signature), start + rows)
        keys.append((band, signature[start:stop]))
    return keys


def near_duplicate_pairs(docs: Sequence[dict],
                         threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
                         n_hashes: int = DEFAULT_MINHASH_HASHES,
                         seed: int = DEFAULT_MINHASH_SEED,
                         bands: int = DEFAULT_MINHASH_BANDS,
                         exhaustive_limit: int = DEFAULT_SMALL_CORPUS_EXHAUSTIVE
                         ) -> dict:
    """Find pairs of documents with exact Jaccard >= ``threshold``.

    ``docs`` is a sequence of mappings with ``id`` and ``text`` (extra fields
    are preserved in the output metadata only if supplied by the caller).
    MinHash banding proposes candidates; exact Jaccard is then computed on the
    shingle sets. Small corpora (``len(docs) <= exhaustive_limit``) use every
    pair as a candidate, which makes the result exact while still exercising
    the same verifier.
    """
    docs = list(docs)
    shingle_sets = [shingles(doc.get("text", "")) for doc in docs]
    signatures = [
        minhash_signature(shingle_set, n_hashes=n_hashes, seed=seed)
        for shingle_set in shingle_sets
    ]

    candidates: Set[Tuple[int, int]] = set()
    # MinHash banding proposes candidates for every corpus size.
    buckets: Dict[Tuple[int, tuple], List[int]] = {}
    for index, signature in enumerate(signatures):
        for key in _band_keys(signature, bands=bands):
            buckets.setdefault(key, []).append(index)
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for position, left in enumerate(indices):
            for right in indices[position + 1:]:
                candidates.add((min(left, right), max(left, right)))

    # Small corpora additionally get every pair as a candidate, which makes
    # the exact verifier exhaustive without changing the public behaviour.
    if len(docs) <= exhaustive_limit:
        for left in range(len(docs)):
            for right in range(left + 1, len(docs)):
                candidates.add((left, right))

    pairs: List[dict] = []
    for left, right in sorted(candidates):
        similarity = jaccard_exact(shingle_sets[left], shingle_sets[right])
        if similarity >= threshold:
            pairs.append({
                "i": int(left),
                "j": int(right),
                "id_a": docs[left].get("id"),
                "id_b": docs[right].get("id"),
                "jaccard": float(similarity),
            })
    pairs.sort(key=lambda item: (
        str(item["id_a"]), str(item["id_b"]),
    ))
    return {
        "threshold": float(threshold),
        "n_documents": len(docs),
        "n_candidate_pairs": len(candidates),
        "pairs": pairs,
        "max_jaccard": max(
            (item["jaccard"] for item in pairs), default=0.0
        ),
    }


def cross_split_duplicate_report(docs_by_split: Dict[str, Sequence[dict]],
                                 threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
                                 n_hashes: int = DEFAULT_MINHASH_HASHES,
                                 seed: int = DEFAULT_MINHASH_SEED,
                                 bands: int = DEFAULT_MINHASH_BANDS
                                 ) -> dict:
    """Audit near-duplicate leakage between partitions."""
    flat: List[dict] = []
    labels: List[str] = []
    for split, docs in docs_by_split.items():
        for doc in docs:
            flat.append(doc)
            labels.append(split)
    report = near_duplicate_pairs(
        flat, threshold=threshold, n_hashes=n_hashes, seed=seed, bands=bands
    )
    pairs: List[dict] = []
    for pair in report["pairs"]:
        left = int(pair["i"])
        right = int(pair["j"])
        if labels[left] == labels[right]:
            continue
        pairs.append({
            "split_a": labels[left],
            "split_b": labels[right],
            "id_a": pair["id_a"],
            "id_b": pair["id_b"],
            "jaccard": float(pair["jaccard"]),
        })
    pairs.sort(key=lambda item: (
        item["split_a"], item["split_b"],
        str(item["id_a"]), str(item["id_b"]),
    ))
    max_similarity = max(
        (item["jaccard"] for item in pairs), default=0.0
    )
    return {
        "threshold": float(threshold),
        "max_cross_split_jaccard": float(max_similarity),
        "pairs": pairs,
        "n_documents": len(flat),
        "n_candidate_pairs": report["n_candidate_pairs"],
    }


def max_cross_split_jaccard(docs_by_split: Dict[str, Sequence[dict]],
                            threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
                            **kwargs) -> float:
    """Convenience wrapper returning only the maximum cross-split Jaccard."""
    return cross_split_duplicate_report(
        docs_by_split, threshold=threshold, **kwargs
    )["max_cross_split_jaccard"]


# ── Source entropy and grouping ──────────────────────────────────────────────

def source_entropy(counts: Dict[str, int]) -> float:
    """``H_src = -sum(p_s * ln(p_s))`` over source row counts."""
    total = sum(int(value) for value in counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in counts.values():
        if value > 0:
            probability = value / total
            entropy -= probability * math.log(probability)
    return max(0.0, float(entropy))


class _UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != root:
            self.parent[value], value = root, self.parent[value]
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            # Deterministic root choice: lexicographically smaller root wins.
            if left_root < right_root:
                self.parent[right_root] = left_root
            else:
                self.parent[left_root] = right_root


def group_near_duplicates(docs: Sequence[dict],
                          group_key: str = "source_id",
                          threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
                          n_hashes: int = DEFAULT_MINHASH_HASHES,
                          seed: int = DEFAULT_MINHASH_SEED
                          ) -> dict:
    """Merge groups whose documents are near-duplicates.

    Returns ``{mapping: {group: cluster}, clusters: {cluster: [groups]}}``.
    A group is merged with another when any cross-group document pair has
    exact shingle Jaccard >= ``threshold``. The union-find root is chosen
    deterministically (lexicographically smaller), so the mapping is stable.
    """
    docs = list(docs)
    report = near_duplicate_pairs(
        docs, threshold=threshold, n_hashes=n_hashes, seed=seed
    )
    union = _UnionFind()
    for pair in report["pairs"]:
        left_doc = docs[int(pair["i"])]
        right_doc = docs[int(pair["j"])]
        left_group = str(left_doc.get(group_key, "unknown"))
        right_group = str(right_doc.get(group_key, "unknown"))
        if left_group != right_group:
            union.union(left_group, right_group)
    groups = sorted({
        str(doc.get(group_key, "unknown")) for doc in docs
    })
    clusters: Dict[str, List[str]] = {}
    for group in groups:
        clusters.setdefault(union.find(group), []).append(group)
    mapping = {
        group: root for root, members in clusters.items() for group in members
    }
    return {
        "threshold": float(threshold),
        "mapping": mapping,
        "clusters": {
            root: sorted(members) for root, members in sorted(clusters.items())
        },
        "pairs": report["pairs"],
    }


# ── Split assignment ─────────────────────────────────────────────────────────

def assign_splits(records: Sequence[dict],
                  ratios=(0.8, 0.1, 0.1),
                  near_duplicate_threshold: Optional[float] = None,
                  seed: int = DEFAULT_MINHASH_SEED) -> List[Dict]:
    """Assign records to train/val/test by document.

    With ``near_duplicate_threshold=None`` the historical behaviour is kept:
    each ``doc_id`` is bucketed by ``sha256(seed, doc_id)``. When a threshold is
    supplied, documents whose texts are near-duplicates (exact shingle Jaccard
    >= threshold) are unioned and the whole cluster receives one split, so a
    duplicated document cannot straddle partitions.
    """
    tr, va, _te = ratios
    assert 0 < tr + va + _te <= 1.0 + 1e-9, "ratios must sum to <= 1"
    train_cut = int(tr * 100)
    val_cut = train_cut + int(va * 100)

    if near_duplicate_threshold is None:
        seen: Dict[str, str] = {}
        out: List[Dict] = []
        for row in records:
            doc = row["doc_id"]
            if doc not in seen:
                bucket = _bucket(doc, seed=seed)
                seen[doc] = (
                    TRAIN if bucket < train_cut
                    else (VAL if bucket < val_cut else TEST)
                )
            out.append({"id": row["id"], "split": seen[doc]})
        return out

    docs = [
        {"id": row["id"], "doc_id": row["doc_id"], "text": row.get("text", "")}
        for row in records
    ]
    grouping = group_near_duplicates(
        docs,
        group_key="doc_id",
        threshold=near_duplicate_threshold,
        seed=seed,
    )
    cluster_split: Dict[str, str] = {}
    for cluster in sorted(grouping["clusters"]):
        bucket = _bucket(f"{seed}:{cluster}", seed=seed)
        cluster_split[cluster] = (
            TRAIN if bucket < train_cut
            else (VAL if bucket < val_cut else TEST)
        )
    out = []
    for row in records:
        cluster = grouping["mapping"][str(row["doc_id"])]
        out.append({"id": row["id"], "split": cluster_split[cluster]})
    return out


def split_summary(assignments: Iterable[dict]) -> Dict[str, int]:
    summary = {TRAIN: 0, VAL: 0, TEST: 0}
    for assignment in assignments:
        split = assignment["split"]
        summary[split] = summary.get(split, 0) + 1
    return summary


# ── self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")

    def _ok(condition, message):
        print(("OK  " if condition else "FAIL") + " " + message)
        assert condition, message

    records = [{"id": i, "doc_id": f"proj:doc{i}"} for i in range(2000)]
    assignments = assign_splits(records)
    by_doc: Dict[str, set] = {}
    for row, assignment in zip(records, assignments):
        by_doc.setdefault(row["doc_id"], set()).add(assignment["split"])
    _ok(all(len(splits) == 1 for splits in by_doc.values()),
        "one split per doc_id")
    _ok(assign_splits(records) == assignments, "deterministic")

    # Hash sampling: order-independent and deterministic.
    rows = [{"id": i, "text": f"row {i}"} for i in range(50)]
    kept, dropped = hash_sample_rows(rows, 10, seed=42)
    _ok(len(kept) == 10 and len(dropped) == 40, "hash cap sizes")
    kept_reversed, _ = hash_sample_rows(list(reversed(rows)), 10, seed=42)
    _ok({r["id"] for r in kept} == {r["id"] for r in kept_reversed},
        "hash sample is order-independent")

    # 5-shingles + exact Jaccard.
    text_a = "Bell state VQE H2 STO-3G CTQW L_norm T_5%"
    text_b = "Bell state VQE H2 STO-3G CTQW L_norm T_5% extra"
    _ok(shingles("HeH+") == {("heh+",)}, "short-text full-tuple fallback")
    _ok(jaccard_exact(shingles(text_a), shingles(text_b)) > 0.5,
        "exact shingle Jaccard")

    # Near-duplicate cross-split audit.
    audit = cross_split_duplicate_report(
        {"train": [{"id": "a", "text": text_a}],
         "val": [{"id": "b", "text": text_b}]},
        threshold=0.80,
    )
    _ok(audit["max_cross_split_jaccard"] >= 0.80,
        "near-duplicate cross-split detected")

    # Entropy.
    _ok(abs(source_entropy({"a": 5, "b": 5}) - math.log(2)) < 1e-9,
        "balanced source entropy")

    print("SELF-TEST PASSED")
