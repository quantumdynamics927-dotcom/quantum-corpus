"""Deterministic sampling, near-duplicate auditing and freeze-gate tests."""

from __future__ import annotations

import json
import math

import pytest

from quantum_corpus import split
from quantum_corpus.freeze import (
    build_manifest,
    freeze,
    split_source_disjoint_capped,
    validate_manifest,
)


def _row(row_id, source, text):
    return {"id": row_id, "source_id": source, "text": text,
            "subdomain": "docs"}


def test_hash_sample_rows_is_deterministic_and_order_independent():
    rows = [_row(f"r{i}", "s", f"unique record {i}") for i in range(40)]
    kept_a, dropped_a = split.hash_sample_rows(rows, 10, seed=42)
    kept_b, dropped_b = split.hash_sample_rows(
        list(reversed(rows)), 10, seed=42
    )
    assert len(kept_a) == len(kept_b) == 10
    assert len(dropped_a) == len(dropped_b) == 30
    assert {row["id"] for row in kept_a} == {row["id"] for row in kept_b}
    assert {row["id"] for row in dropped_a} == {
        row["id"] for row in dropped_b
    }

    kept_c, _ = split.hash_sample_rows(rows, 10, seed=43)
    assert {row["id"] for row in kept_a} != {
        row["id"] for row in kept_c
    }


def test_hash_sample_rows_no_cap_returns_all():
    rows = [_row(f"r{i}", "s", f"text {i}") for i in range(5)]
    kept, dropped = split.hash_sample_rows(rows, 10, seed=42)
    assert kept == rows and dropped == []


def test_shingles_short_text_fallback_and_empty():
    assert split.shingles("HeH+") == {("heh+",)}
    assert split.shingles("") == set()
    tokens = split.normalized_tokens("b c d e f g")
    assert split.shingles("b c d e f g") == {
        tuple(tokens[index:index + 5]) for index in range(2)
    }


def test_exact_jaccard():
    left = split.shingles("Bell state VQE H2 STO-3G CTQW L_norm T_5%")
    right = split.shingles(
        "Bell state VQE H2 STO-3G CTQW L_norm T_5% extra"
    )
    assert split.jaccard_exact(left, right) == pytest.approx(0.8)
    assert split.jaccard_exact(left, set()) == 0.0


def test_minhash_signature_is_deterministic():
    shingles = split.shingles(
        "Bell state VQE H2 STO-3G CTQW L_norm T_5% 1e-7"
    )
    first = split.minhash_signature(shingles, n_hashes=64, seed=42)
    second = split.minhash_signature(shingles, n_hashes=64, seed=42)
    assert first == second
    assert len(first) == 64


def test_near_duplicate_pairs_and_cross_split_report():
    text_a = "Bell state VQE H2 STO-3G CTQW L_norm T_5%"
    text_b = "Bell state VQE H2 STO-3G CTQW L_norm T_5% extra"
    docs = [
        {"id": "a", "text": text_a},
        {"id": "b", "text": text_b},
        {"id": "c", "text": "HeH+ 6-31G* completely different tokens here"},
    ]
    report = split.near_duplicate_pairs(docs, threshold=0.80)
    assert report["max_jaccard"] == pytest.approx(0.8)
    assert any(
        {pair["id_a"], pair["id_b"]} == {"a", "b"}
        for pair in report["pairs"]
    )

    cross = split.cross_split_duplicate_report(
        {"train": [{"id": "a", "text": text_a}],
         "val": [{"id": "b", "text": text_b}],
         "hard_dev": [{"id": "c", "text": "unrelated text with other words"}]},
        threshold=0.80,
    )
    assert cross["max_cross_split_jaccard"] == pytest.approx(0.8)
    assert cross["pairs"] and cross["pairs"][0]["split_a"] == "train"


def test_group_near_duplicates_merges_sources():
    text = "Bell state VQE H2 STO-3G CTQW L_norm T_5%"
    docs = [
        {"id": "1", "source_id": "alpha", "text": text},
        {"id": "2", "source_id": "beta", "text": text},
        {"id": "3", "source_id": "gamma", "text": "unrelated content words"},
    ]
    grouping = split.group_near_duplicates(docs, threshold=0.80)
    assert grouping["mapping"]["alpha"] == grouping["mapping"]["beta"]
    assert grouping["mapping"]["gamma"] != grouping["mapping"]["alpha"]


def test_assign_splits_keeps_near_duplicates_together():
    text = "Bell state VQE H2 STO-3G CTQW L_norm T_5%"
    records = [
        {"id": 1, "doc_id": "doc-a", "text": text},
        {"id": 2, "doc_id": "doc-b", "text": text},
        {"id": 3, "doc_id": "doc-c", "text": "unrelated content words"},
        {"id": 4, "doc_id": "doc-d", "text": "more unrelated content words"},
    ]
    assignments = split.assign_splits(
        records, near_duplicate_threshold=0.80
    )
    by_id = {row["id"]: row["split"] for row in assignments}
    assert by_id[1] == by_id[2]
    assert split.assign_splits(
        records, near_duplicate_threshold=0.80
    ) == assignments


def test_source_entropy_formula():
    assert split.source_entropy({"a": 5, "b": 5}) == pytest.approx(
        math.log(2)
    )
    assert split.source_entropy({"a": 7}) == 0.0
    assert split.source_entropy({}) == 0.0


def test_split_source_disjoint_capped_retention_entropy_and_merge():
    shared = "Bell state VQE H2 STO-3G CTQW L_norm T_5% shared text"
    rows = []
    for source in ("alpha", "beta", "gamma", "delta"):
        for index in range(4):
            text = shared if source in {"alpha", "beta"} else (
                f"{source} unique record {index} with other content"
            )
            rows.append(_row(f"{source}-{index}", source, text))

    train, val, hard_dev, excluded, meta = split_source_disjoint_capped(
        rows, seed=42, max_rows_per_source=2,
        near_duplicate_threshold=0.80,
    )

    assert meta["split_policy"] == "source_disjoint_capped_v2"
    assert meta["sampling_method"] == "sha256(seed, record_id)"
    assert meta["pre_cap_rows"] == 16
    assert meta["post_cap_rows"] == 8
    assert meta["retained_fraction"] == pytest.approx(0.5)
    assert len(excluded) == 8
    assert all(
        source["retained_fraction"] == pytest.approx(0.5)
        for source in meta["capped_sources"]
    )
    assert meta["source_entropy"] == pytest.approx(math.log(4))

    merged = [
        members for members in meta["near_duplicate_clusters"].values()
        if {"alpha", "beta"} <= set(members)
    ]
    assert len(merged) == 1

    split_of = {}
    for name, partition in (
        ("train", train), ("val", val), ("hard_dev", hard_dev)
    ):
        for row in partition:
            split_of[row["source_id"]] = name
    assert split_of["alpha"] == split_of["beta"]


def test_validate_manifest_fails_on_cross_split_near_duplicate(repo_tmp):
    corpus_dir = repo_tmp / "corpus"
    corpus_dir.mkdir()
    text_a = "Bell state VQE H2 STO-3G CTQW L_norm T_5%"
    text_b = "Bell state VQE H2 STO-3G CTQW L_norm T_5%"  # identical -> Jaccard 1.0
    rows = {
        "train": [_row("a", "source-a", text_a)],
        "val": [_row("b", "source-b", text_b)],
        "hard_dev": [_row("c", "source-c", "unrelated content words here")],
    }
    for name, split_rows in rows.items():
        with open(corpus_dir / f"{name}.jsonl", "w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row) + "\n")

    manifest = build_manifest(
        corpus_dir, near_duplicate_threshold=0.80
    )
    manifest_path = corpus_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_manifest(
        manifest_path, corpus_dir, near_duplicate_threshold=0.80
    )
    assert result["all_split_hashes_ok"] is True
    assert result["max_cross_split_jaccard"] >= 0.80
    assert result["near_duplicate_ok"] is False
    assert result["valid"] is False
    assert result["near_duplicate_pairs"]


def test_freeze_merges_near_duplicates_and_manifest_records_metrics(repo_tmp):
    source_dir = repo_tmp / "source"
    output_dir = repo_tmp / "output"
    source_dir.mkdir()
    shared = "Bell state VQE H2 STO-3G CTQW L_norm T_5% shared text"
    rows = []
    for source in ("alpha", "beta", "gamma", "delta"):
        for index in range(3):
            text = shared if source in {"alpha", "beta"} else (
                f"{source} unique record {index} with other content"
            )
            rows.append(_row(f"{source}-{index}", source, text))
    with open(source_dir / "deduped.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    summary = freeze(
        source_dir, output_dir, max_rows_per_source=2,
        near_duplicate_threshold=0.80,
    )
    assert summary["max_cross_split_jaccard"] == 0.0
    assert summary["retained_fraction"] == pytest.approx(8 / 12)

    manifest = json.loads(
        (output_dir / "MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["split_policy"] == "source_disjoint_capped_v2"
    assert manifest["source_entropy"] > 0.0
    assert manifest["max_cross_split_jaccard"] == 0.0
    assert manifest["retained_fraction"] == pytest.approx(8 / 12)

    split_of = {}
    for name in ("train", "val", "hard_dev"):
        for line in (output_dir / f"{name}.jsonl").read_text(
            encoding="utf-8"
        ).splitlines():
            row = json.loads(line)
            split_of[row["source_id"]] = name
    assert split_of["alpha"] == split_of["beta"]

    validation = validate_manifest(
        output_dir / "MANIFEST.json", output_dir,
        near_duplicate_threshold=0.80,
    )
    assert validation["valid"] is True
    assert validation["near_duplicate_ok"] is True
