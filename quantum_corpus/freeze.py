"""
quantum_corpus.freeze
=====================
Reproducible corpus freeze: source-disjoint capped split + manifest + gates.

Policy ``source_disjoint_capped_v2``:

  * whole source groups are assigned to exactly one partition (source-disjoint);
  * a deterministic per-source row cap (``max_rows_per_source``) is applied
    BEFORE allocation using ``sha256(seed, record_id)`` priority, so the
    retained rows are independent of input order;
  * source groups that share near-duplicate text (exact shingle Jaccard >= the
    configured threshold) are merged before allocation, so two different
    sources cannot leak almost-identical text across partitions;
  * rows beyond the cap are preserved in ``excluded_by_cap.jsonl`` (recorded,
    not deleted);
  * the manifest records the retained fraction, source entropy
    ``H_src = -sum(p_s * ln(p_s))``, cap/exclusion provenance, and a
    cross-partition near-duplicate audit with ``max_cross_split_jaccard``;
  * an opt-in ``max_source_row_share <= 0.25`` gate is enforced only when
    ``--max-source-share`` is passed (tiny synthetic corpora cannot satisfy it).

CLI::

    quantum-corpus-freeze --corpus-dir <deduped> --output-dir <out> \
        --max-rows-per-source 400 --max-source-share 0.25 --revision 2
    quantum-corpus-validate --manifest <MANIFEST.json> --corpus-dir <out> \
        --near-dup-threshold 0.80
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from quantum_corpus.split import (
    DEFAULT_MINHASH_HASHES,
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    cross_split_duplicate_report,
    hash_sample_rows,
    source_entropy,
)

# Split policy identifier recorded in split_meta.json and MANIFEST.json.
SPLIT_POLICY = "source_disjoint_capped_v2"

# Default per-source row cap. Configurable via --max-rows-per-source.
DEFAULT_MAX_ROWS_PER_SOURCE = 400

# Default max-source-share gate threshold. Configurable via --max-source-share.
DEFAULT_MAX_SOURCE_SHARE = 0.25

# A meaningful 3-way source-disjoint split needs at least this many groups.
MIN_SOURCE_GROUPS = 3

# Split file stem -> partition name used in the manifest's overlap/counts dicts.
_SPLIT_NAMES = {"train": "train", "val": "val", "hard_dev": "hard_dev"}


# ── Split (source_disjoint_capped_v2) ────────────────────────────────────────

def _source_of(row: dict) -> str:
    """Source identifier for a row (the grouping unit for source-disjointness)."""
    return row.get("source_id", row.get("source", row.get("domain", "unknown")))


def split_source_disjoint_capped(
    rows: list[dict],
    seed: int = 42,
    train_pct: float = 0.80,
    val_pct: float = 0.10,
    max_rows_per_source: int = DEFAULT_MAX_ROWS_PER_SOURCE,
    near_duplicate_threshold: float | None = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    minhash_hashes: int = DEFAULT_MINHASH_HASHES,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    """Split rows into train/val/hard_dev with ``source_disjoint_capped_v2``.

    Each source is capped by ``sha256(seed, record_id)`` priority (never by
    arrival order), then sources sharing near-duplicate text are merged into
    one group. Whole groups are assigned to exactly one partition. Rows beyond
    the cap are returned as ``excluded`` (preserved, not deleted).
    """
    if not rows:
        raise ValueError("split_source_disjoint_capped: no rows to split")

    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_source[_source_of(row)].append(row)

    source_keys = sorted(by_source)
    if len(source_keys) < MIN_SOURCE_GROUPS:
        raise ValueError(
            f"source-disjoint split requires >={MIN_SOURCE_GROUPS} independent "
            f"source groups, got {len(source_keys)}. Refusing to slice sources "
            f"across partitions."
        )

    pre_cap_rows = len(rows)
    retained_by_source: dict[str, list[dict]] = {}
    excluded_rows: list[dict] = []
    capped_sources: list[dict] = []

    # Deterministic hash sampling. Order-independent, unlike arrival-order
    # truncation.
    for source_key in source_keys:
        group = by_source[source_key]
        retained, dropped = hash_sample_rows(
            group, max_rows_per_source, seed=seed
        )
        retained_by_source[source_key] = retained
        excluded_rows.extend(dropped)
        if dropped:
            capped_sources.append({
                "source_id": source_key,
                "original_rows": len(group),
                "retained_rows": len(retained),
                "excluded_rows": len(dropped),
                "retained_fraction": round(len(retained) / len(group), 6),
            })

    # Merge source groups that share near-duplicate documents. This is what
    # prevents two different sources with almost identical text from being
    # placed in different partitions.
    retained_rows = [
        row for source_key in source_keys
        for row in retained_by_source[source_key]
    ]
    probe_docs = [
        {
            "id": f"probe-{index}",
            "source_id": _source_of(row),
            "text": row.get("text", ""),
        }
        for index, row in enumerate(retained_rows)
    ]
    if near_duplicate_threshold is None:
        mapping = {source_key: source_key for source_key in source_keys}
        clusters = {source_key: [source_key] for source_key in source_keys}
        near_duplicate_pairs: list[dict] = []
    else:
        from quantum_corpus.split import group_near_duplicates

        grouping = group_near_duplicates(
            probe_docs,
            group_key="source_id",
            threshold=near_duplicate_threshold,
            n_hashes=minhash_hashes,
            seed=seed,
        )
        mapping = {
            source_key: grouping["mapping"].get(source_key, source_key)
            for source_key in source_keys
        }
        merged: dict[str, list[str]] = defaultdict(list)
        for source_key, root in mapping.items():
            merged[root].append(source_key)
        clusters = {
            root: sorted(members) for root, members in sorted(merged.items())
        }
        near_duplicate_pairs = list(grouping["pairs"])

    cluster_rows: dict[str, list[dict]] = defaultdict(list)
    for source_key in source_keys:
        cluster_rows[mapping[source_key]].extend(
            retained_by_source[source_key]
        )
    cluster_keys = sorted(cluster_rows)
    n_groups = len(cluster_keys)
    if n_groups < MIN_SOURCE_GROUPS:
        raise ValueError(
            f"near-duplicate merging left {n_groups} source cluster(s); "
            f"need >={MIN_SOURCE_GROUPS} for a meaningful split."
        )

    # Deterministic pseudo-random allocation of whole clusters.
    cluster_keys.sort(
        key=lambda key: (
            hashlib.sha256(
                f"{int(seed)}\x1fcluster\x1f{key}".encode("utf-8", "replace")
            ).hexdigest(),
            key,
        )
    )
    target_train_groups = train_pct * n_groups
    target_val_groups = val_pct * n_groups

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    hard_dev_rows: list[dict] = []

    index = 0
    train_groups = 0
    while (
        index < n_groups
        and train_groups < target_train_groups
        and (n_groups - index) > 2
    ):
        train_rows.extend(cluster_rows[cluster_keys[index]])
        train_groups += 1
        index += 1

    val_groups = 0
    while (
        index < n_groups
        and val_groups < target_val_groups
        and (n_groups - index) > 1
    ):
        val_rows.extend(cluster_rows[cluster_keys[index]])
        val_groups += 1
        index += 1

    for remaining in range(index, n_groups):
        hard_dev_rows.extend(cluster_rows[cluster_keys[remaining]])

    # Verify source-disjointness and exact-text disjointness.
    train_sources = {_source_of(row) for row in train_rows}
    val_sources = {_source_of(row) for row in val_rows}
    hard_sources = {_source_of(row) for row in hard_dev_rows}
    train_texts = {row.get("text", "") for row in train_rows}
    val_texts = {row.get("text", "") for row in val_rows}
    hard_texts = {row.get("text", "") for row in hard_dev_rows}

    assert train_sources.isdisjoint(val_sources), "train/val source overlap!"
    assert train_sources.isdisjoint(hard_sources), "train/hard_dev source overlap!"
    assert val_sources.isdisjoint(hard_sources), "val/hard_dev source overlap!"
    assert train_texts.isdisjoint(val_texts), "train/val text overlap!"
    assert train_texts.isdisjoint(hard_texts), "train/hard_dev text overlap!"
    assert val_texts.isdisjoint(hard_texts), "val/hard_dev text overlap!"

    source_counts = {
        "train": len(train_sources),
        "val": len(val_sources),
        "hard_dev": len(hard_sources),
    }
    source_overlap = {
        "train_val": len(train_sources & val_sources),
        "train_hard_dev": len(train_sources & hard_sources),
        "val_hard_dev": len(val_sources & hard_sources),
    }
    text_overlap = {
        "train_val": len(train_texts & val_texts),
        "train_hard_dev": len(train_texts & hard_texts),
        "val_hard_dev": len(val_texts & hard_texts),
    }

    def _max_share(dist: dict, n_rows: int) -> float:
        return round(max(dist.values()) / n_rows, 4) if dist and n_rows else 0.0

    train_src_counts = Counter(_source_of(row) for row in train_rows)
    val_src_counts = Counter(_source_of(row) for row in val_rows)
    hard_src_counts = Counter(_source_of(row) for row in hard_dev_rows)

    max_source_row_share = {
        "train": _max_share(train_src_counts, len(train_rows)),
        "val": _max_share(val_src_counts, len(val_rows)),
        "hard_dev": _max_share(hard_src_counts, len(hard_dev_rows)),
    }

    post_cap_rows = len(train_rows) + len(val_rows) + len(hard_dev_rows)
    all_retained = train_rows + val_rows + hard_dev_rows
    retained_counts = Counter(_source_of(row) for row in all_retained)
    source_entropy_by_split = {
        "train": source_entropy(dict(train_src_counts)),
        "val": source_entropy(dict(val_src_counts)),
        "hard_dev": source_entropy(dict(hard_src_counts)),
    }

    meta = {
        "split_policy": SPLIT_POLICY,
        "split_seed": seed,
        "sampling_method": "sha256(seed, record_id)",
        "max_rows_per_source": max_rows_per_source,
        "pre_cap_rows": pre_cap_rows,
        "post_cap_rows": post_cap_rows,
        "retained_fraction": (
            round(post_cap_rows / pre_cap_rows, 6) if pre_cap_rows else 0.0
        ),
        "capped_sources": capped_sources,
        "rows_dropped_by_cap": len(excluded_rows),
        "source_entropy": source_entropy(dict(retained_counts)),
        "source_entropy_by_split": source_entropy_by_split,
        "near_duplicate_threshold": (
            None if near_duplicate_threshold is None
            else float(near_duplicate_threshold)
        ),
        "near_duplicate_clusters": clusters,
        "near_duplicate_pairs": near_duplicate_pairs,
        "max_source_row_share": max_source_row_share,
        "source_counts": source_counts,
        "source_overlap": source_overlap,
        "text_overlap": text_overlap,
    }

    return train_rows, val_rows, hard_dev_rows, excluded_rows, meta


# ── Manifest ─────────────────────────────────────────────────────────────────

def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower())


def _load_split_meta(corpus_dir: Path) -> dict:
    """Read split_meta.json written by the freeze CLI, if present."""
    meta_path = corpus_dir / "split_meta.json"
    if meta_path.exists():
        try:
            return json.loads(open(meta_path, encoding="utf-8").read())
        except Exception:
            return {}
    return {}


def build_manifest(
    corpus_dir: Path,
    revision: int | None = None,
    max_source_share_threshold: float | None = None,
    scope: str | None = None,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    minhash_hashes: int = DEFAULT_MINHASH_HASHES,
) -> dict:
    """
    Build a frozen-corpus manifest from a directory with train/val/hard_dev
    JSONL split files.

    Only the three primary splits are part of the frozen corpus.
    excluded_by_cap.jsonl (rows dropped by the per-source cap) is an audit
    artifact, not a split, and must not enter the corpus hash or the
    unique/subdomain tallies. The manifest also records the retained fraction,
    source entropy and the cross-partition near-duplicate audit.
    """
    splits = {}
    split_rows: dict[str, list[dict]] = {}
    all_rows = []

    for f in sorted(corpus_dir.glob("*.jsonl")):
        if f.stem not in _SPLIT_NAMES:
            continue
        rows = [json.loads(line) for line in open(f, encoding="utf-8")]
        splits[f.name] = {
            "rows": len(rows),
            "sha256": _hash_file(f),
        }
        all_rows.extend(rows)
        split_rows[f.stem] = rows

    # Aggregate corpus hash
    corp_h = hashlib.sha256()
    for f in sorted(corpus_dir.glob("*.jsonl")):
        if f.stem not in _SPLIT_NAMES:
            continue
        corp_h.update(_hash_file(f).encode())
    corpus_hash = corp_h.hexdigest()[:16]

    # Unique normalized facts
    norms = set(_normalize(r["text"]) for r in all_rows)

    # Subdomain distribution
    subdomains = {}
    for r in all_rows:
        sd = r.get("subdomain", "unknown")
        subdomains[sd] = subdomains.get(sd, 0) + 1

    # Source/text disjointness metrics, computed directly from the frozen split
    # files (independent verification of the split's claims).
    train_sources = {_source_of(r) for r in split_rows.get("train", [])}
    val_sources = {_source_of(r) for r in split_rows.get("val", [])}
    hard_sources = {_source_of(r) for r in split_rows.get("hard_dev", [])}
    train_texts = {r.get("text", "") for r in split_rows.get("train", [])}
    val_texts = {r.get("text", "") for r in split_rows.get("val", [])}
    hard_texts = {r.get("text", "") for r in split_rows.get("hard_dev", [])}

    source_counts = {
        "train": len(train_sources),
        "val": len(val_sources),
        "hard_dev": len(hard_sources),
    }
    source_overlap = {
        "train_val": len(train_sources & val_sources),
        "train_hard_dev": len(train_sources & hard_sources),
        "val_hard_dev": len(val_sources & hard_sources),
    }
    text_overlap = {
        "train_val": len(train_texts & val_texts),
        "train_hard_dev": len(train_texts & hard_texts),
        "val_hard_dev": len(val_texts & hard_texts),
    }

    # Largest single source's share of each partition's rows, computed directly
    # from the frozen split files (independent verification of the split's
    # claim). A partition dominated by one source is not a representative
    # held-out set, so this is gated at freeze time.
    train_src_counts = Counter(_source_of(r) for r in split_rows.get("train", []))
    val_src_counts = Counter(_source_of(r) for r in split_rows.get("val", []))
    hard_src_counts = Counter(_source_of(r) for r in split_rows.get("hard_dev", []))

    def _max_share(counts, n_rows: int) -> float:
        return round(max(counts.values()) / n_rows, 4) if counts and n_rows else 0.0

    max_source_row_share = {
        "train": _max_share(train_src_counts, len(split_rows.get("train", []))),
        "val": _max_share(val_src_counts, len(split_rows.get("val", []))),
        "hard_dev": _max_share(hard_src_counts, len(split_rows.get("hard_dev", []))),
    }

    # Cross-partition near-duplicate audit. This is computed from the frozen
    # split files themselves (independent of the split-time grouping claim).
    near_duplicate_audit = cross_split_duplicate_report(
        split_rows,
        threshold=near_duplicate_threshold,
        n_hashes=minhash_hashes,
    )

    # Rows excluded by the per-source cap are preserved (not deleted) for audit
    # and optional long-tail eval segments. Record their location + hash. The
    # path is kept relative so a generated manifest does not leak a local
    # absolute path.
    excluded_path = corpus_dir / "excluded_by_cap.jsonl"
    excluded_by_cap = None
    if excluded_path.exists():
        excluded_by_cap = {
            "path": excluded_path.name,
            "rows": sum(1 for _ in open(excluded_path, encoding="utf-8")),
            "sha256": _hash_file(excluded_path),
        }

    meta = _load_split_meta(corpus_dir)
    pre_cap_rows = meta.get("pre_cap_rows")
    post_cap_rows = len(all_rows)
    retained_fraction = meta.get("retained_fraction")
    if retained_fraction is None and pre_cap_rows:
        retained_fraction = round(post_cap_rows / pre_cap_rows, 6)

    retained_counts = Counter(_source_of(row) for row in all_rows)
    source_entropy_by_split = {
        split: source_entropy(
            dict(Counter(_source_of(row) for row in rows))
        )
        for split, rows in split_rows.items()
    }

    manifest = {
        "corpus_hash": corpus_hash,
        "splits": splits,
        "total_rows": len(all_rows),
        "unique_normalized": len(norms),
        "subdomains": subdomains,
        "split_policy": meta.get("split_policy", SPLIT_POLICY),
        "split_seed": meta.get("split_seed", 42),
        "sampling_method": meta.get("sampling_method", "sha256(seed, record_id)"),
        "max_rows_per_source": meta.get("max_rows_per_source"),
        "pre_cap_rows": pre_cap_rows,
        "post_cap_rows": post_cap_rows,
        "retained_fraction": retained_fraction,
        "source_entropy": source_entropy(dict(retained_counts)),
        "source_entropy_by_split": source_entropy_by_split,
        "capped_sources": meta.get("capped_sources", []),
        "near_duplicate_threshold": float(near_duplicate_threshold),
        "max_cross_split_jaccard": near_duplicate_audit[
            "max_cross_split_jaccard"
        ],
        "near_duplicate_pairs": near_duplicate_audit["pairs"],
        "max_source_row_share": max_source_row_share,
        "excluded_by_cap": excluded_by_cap,
        "source_counts": source_counts,
        "source_overlap": source_overlap,
        "text_overlap": text_overlap,
    }
    if revision is not None:
        manifest["corpus_revision"] = int(revision)
    if max_source_share_threshold is not None:
        manifest["max_source_share_gate_threshold"] = float(max_source_share_threshold)
    if scope:
        manifest["scope"] = scope
    return manifest


# ── Gate ─────────────────────────────────────────────────────────────────────

def gate_max_source_share(manifest: dict, threshold: float = DEFAULT_MAX_SOURCE_SHARE) -> tuple[bool, float | None]:
    """
    Evaluate the max-source-share gate: the largest single source's share of any
    primary partition must be <= threshold. Returns (passed, actual).

    Opt-in by design: a tiny synthetic corpus (smoke fixture) cannot satisfy a
    dominance gate by construction, so callers only enforce it on real corpora.
    """
    max_share = manifest.get("max_source_row_share", {})
    actual = max(max_share.values()) if max_share else None
    if actual is None:
        return False, None
    return actual <= threshold, actual


# ── Validate ─────────────────────────────────────────────────────────────────

def validate_manifest(manifest_path: Path, corpus_dir: Path,
                      near_duplicate_threshold: float | None = None,
                      minhash_hashes: int = DEFAULT_MINHASH_HASHES) -> dict:
    """
    Validate a frozen MANIFEST.json against its corpus directory.

    Recomputes split hashes and ``corpus_hash``, reports source/text overlap
    and ``max_source_row_share`` versus the manifest gate, and recomputes the
    cross-partition near-duplicate audit. Validation fails when
    ``max_cross_split_jaccard`` exceeds the threshold (CLI argument, else the
    manifest's recorded threshold, else ``0.80``).
    """
    manifest = json.loads(open(manifest_path, encoding="utf-8").read())

    checks = {}
    for name, info in manifest.get("splits", {}).items():
        f = corpus_dir / name
        if not f.exists():
            checks[name] = {"status": "missing", "expected": info["sha256"]}
            continue
        actual = _hash_file(f)
        checks[name] = {
            "status": "ok" if actual == info["sha256"] else "MISMATCH",
            "expected": info["sha256"],
            "actual": actual,
        }

    # Recompute the aggregate corpus hash the same way build_manifest does.
    corp_h = hashlib.sha256()
    for f in sorted(corpus_dir.glob("*.jsonl")):
        if f.stem not in _SPLIT_NAMES:
            continue
        corp_h.update(_hash_file(f).encode())
    actual_corpus_hash = corp_h.hexdigest()[:16]
    expected_corpus_hash = manifest.get("corpus_hash")
    corpus_hash_ok = actual_corpus_hash == expected_corpus_hash

    source_overlap = manifest.get("source_overlap", {})
    text_overlap = manifest.get("text_overlap", {})
    max_share = manifest.get("max_source_row_share", {})
    threshold = manifest.get("max_source_share_gate_threshold")
    actual_max_share = max(max_share.values()) if max_share else None
    gate_passed = actual_max_share is not None and (
        threshold is None or actual_max_share <= threshold
    )

    if near_duplicate_threshold is None:
        near_duplicate_threshold = float(
            manifest.get("near_duplicate_threshold",
                         DEFAULT_NEAR_DUPLICATE_THRESHOLD)
        )
    split_rows = {}
    for name in _SPLIT_NAMES:
        path = corpus_dir / f"{name}.jsonl"
        if path.exists():
            split_rows[name] = [
                json.loads(line)
                for line in open(path, encoding="utf-8")
                if line.strip()
            ]
    near_duplicate_audit = cross_split_duplicate_report(
        split_rows,
        threshold=near_duplicate_threshold,
        n_hashes=minhash_hashes,
    )
    near_duplicate_ok = (
        near_duplicate_audit["max_cross_split_jaccard"]
        <= near_duplicate_threshold
    )

    hashes_ok = all(c["status"] == "ok" for c in checks.values())
    return {
        "manifest": str(manifest_path),
        "corpus_dir": str(corpus_dir),
        "corpus_hash": {
            "expected": expected_corpus_hash,
            "actual": actual_corpus_hash,
            "ok": corpus_hash_ok,
        },
        "split_hashes": checks,
        "all_split_hashes_ok": hashes_ok,
        "source_overlap_total": sum(int(v) for v in source_overlap.values()),
        "text_overlap_total": sum(int(v) for v in text_overlap.values()),
        "max_source_row_share": actual_max_share,
        "max_source_share_gate_threshold": threshold,
        "gate_passed": gate_passed,
        "near_duplicate_threshold": float(near_duplicate_threshold),
        "max_cross_split_jaccard": near_duplicate_audit[
            "max_cross_split_jaccard"
        ],
        "near_duplicate_pairs": near_duplicate_audit["pairs"],
        "near_duplicate_ok": bool(near_duplicate_ok),
        "valid": bool(
            corpus_hash_ok and hashes_ok and near_duplicate_ok
        ),
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

def _write_jsonl(path: Path, rows: list[dict]) -> int:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def _load_input_rows(corpus_dir: Path) -> list[dict]:
    """Load deduped.jsonl (or the first jsonl) from the corpus dir."""
    input_path = corpus_dir / "deduped.jsonl"
    if not input_path.exists():
        candidates = list(corpus_dir.glob("*.jsonl"))
        input_path = candidates[0] if candidates else None
    if not input_path or not input_path.exists():
        raise FileNotFoundError(f"No deduped.jsonl found in {corpus_dir}")
    rows = []
    for line in open(input_path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def freeze(
    corpus_dir: Path,
    output_dir: Path,
    seed: int = 42,
    train_pct: float = 0.80,
    val_pct: float = 0.10,
    max_rows_per_source: int = DEFAULT_MAX_ROWS_PER_SOURCE,
    max_source_share: float | None = None,
    revision: int | None = None,
    scope: str | None = None,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    minhash_hashes: int = DEFAULT_MINHASH_HASHES,
) -> dict:
    """
    Run the full freeze: hash-capped source-disjoint split -> near-duplicate
    merge -> write splits -> manifest -> optional gates. Returns a summary.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_input_rows(corpus_dir)

    train, val, hard_dev, excluded, meta = split_source_disjoint_capped(
        rows, seed=seed, train_pct=train_pct, val_pct=val_pct,
        max_rows_per_source=max_rows_per_source,
        near_duplicate_threshold=near_duplicate_threshold,
        minhash_hashes=minhash_hashes,
    )

    _write_jsonl(output_dir / "train.jsonl", train)
    _write_jsonl(output_dir / "val.jsonl", val)
    _write_jsonl(output_dir / "hard_dev.jsonl", hard_dev)
    n_excluded = _write_jsonl(output_dir / "excluded_by_cap.jsonl", excluded)

    with open(output_dir / "split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    manifest = build_manifest(
        output_dir,
        revision=revision,
        max_source_share_threshold=max_source_share,
        scope=scope,
        near_duplicate_threshold=near_duplicate_threshold,
        minhash_hashes=minhash_hashes,
    )
    manifest_path = output_dir / "MANIFEST.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    gate = None
    if max_source_share is not None:
        passed, actual = gate_max_source_share(manifest, threshold=max_source_share)
        gate = {"passed": passed, "actual": actual, "threshold": max_source_share}
        if not passed:
            raise ValueError(
                f"max-source-share gate FAILED: max_source_row_share={actual} "
                f"(expected <= {max_source_share}). Corpus not frozen."
            )

    near_duplicate_ok = (
        manifest["max_cross_split_jaccard"] <= near_duplicate_threshold
    )
    if not near_duplicate_ok:
        raise ValueError(
            "near-duplicate gate FAILED: max_cross_split_jaccard="
            f"{manifest['max_cross_split_jaccard']} "
            f"(expected <= {near_duplicate_threshold}). Corpus not frozen."
        )

    return {
        "manifest_path": str(manifest_path),
        "corpus_hash": manifest["corpus_hash"],
        "total_rows": manifest["total_rows"],
        "splits": {k: v["rows"] for k, v in manifest["splits"].items()},
        "excluded_by_cap_rows": n_excluded,
        "retained_fraction": manifest["retained_fraction"],
        "source_entropy": manifest["source_entropy"],
        "max_cross_split_jaccard": manifest["max_cross_split_jaccard"],
        "max_source_row_share": manifest["max_source_row_share"],
        "gate": gate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantum-corpus-freeze",
        description="Reproducible corpus freeze: hash-capped source-disjoint split, "
                    "near-duplicate merge, manifest and optional gates.",
    )
    parser.add_argument("--corpus-dir", required=True,
                        help="Directory containing deduped.jsonl (or a single jsonl) to split")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for train/val/hard_dev/excluded_by_cap + MANIFEST.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-pct", type=float, default=0.80)
    parser.add_argument("--val-pct", type=float, default=0.10)
    parser.add_argument("--max-rows-per-source", type=int, default=DEFAULT_MAX_ROWS_PER_SOURCE,
                        help=f"Cap rows per source group before splitting (default {DEFAULT_MAX_ROWS_PER_SOURCE})")
    parser.add_argument("--max-source-share", type=float, default=None,
                        help=f"Enforce the max-source-share gate with this threshold "
                             f"(default {DEFAULT_MAX_SOURCE_SHARE} when set). Omit to skip the gate "
                             f"(smoke/synthetic corpora).")
    parser.add_argument("--near-dup-threshold", type=float,
                        default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
                        help="Exact shingle-Jaccard threshold for merging sources and "
                             f"for the cross-split audit (default {DEFAULT_NEAR_DUPLICATE_THRESHOLD}).")
    parser.add_argument("--minhash-hashes", type=int, default=DEFAULT_MINHASH_HASHES,
                        help=f"MinHash signature size (default {DEFAULT_MINHASH_HASHES}).")
    parser.add_argument("--revision", type=int, default=None,
                        help="Corpus revision number written into MANIFEST.json")
    parser.add_argument("--scope", default=None,
                        help="Experiment scope written into MANIFEST.json")
    args = parser.parse_args(argv)

    try:
        summary = freeze(
            Path(args.corpus_dir), Path(args.output_dir),
            seed=args.seed, train_pct=args.train_pct, val_pct=args.val_pct,
            max_rows_per_source=args.max_rows_per_source,
            max_source_share=args.max_source_share,
            revision=args.revision, scope=args.scope,
            near_duplicate_threshold=args.near_dup_threshold,
            minhash_hashes=args.minhash_hashes,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantum-corpus-validate",
        description="Validate a frozen MANIFEST.json against its corpus directory.",
    )
    parser.add_argument("--manifest", required=True, help="Path to MANIFEST.json")
    parser.add_argument("--corpus-dir", required=True,
                        help="Directory containing the split JSONL files")
    parser.add_argument("--near-dup-threshold", type=float, default=None,
                        help="Override the cross-split near-duplicate threshold "
                             f"(default: manifest value or {DEFAULT_NEAR_DUPLICATE_THRESHOLD}).")
    parser.add_argument("--minhash-hashes", type=int, default=DEFAULT_MINHASH_HASHES)
    args = parser.parse_args(argv)

    try:
        result = validate_manifest(
            Path(args.manifest), Path(args.corpus_dir),
            near_duplicate_threshold=args.near_dup_threshold,
            minhash_hashes=args.minhash_hashes,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
