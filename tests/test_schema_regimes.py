"""Schema, execution-regime and SQLite migration tests."""

from __future__ import annotations

import sqlite3

import pytest

from quantum_corpus import schema


def test_execution_regimes_closed_vocabulary():
    assert schema.EXECUTION_REGIMES == (
        "analytical",
        "ideal_sim",
        "noisy_sim",
        "hardware",
        "experimental",
        "unknown",
    )
    assert schema.DEFAULT_EXECUTION_REGIME == "unknown"


def test_record_defaults_and_validation():
    record = schema.Record("repo", "example", "text", "doc:1")
    assert record.execution_regime == "unknown"
    assert record.n_qubits is None
    assert record.shots is None
    assert record.depth_2q is None
    assert record.noise_model is None
    assert record.mitigation is None

    with pytest.raises(ValueError):
        schema.Record(
            "repo", "example", "text", "doc:1", execution_regime="not-a-regime"
        )
    with pytest.raises(ValueError):
        schema.Record("repo", "example", "text", "doc:1", shots=-1)
    with pytest.raises(ValueError):
        schema.Record("repo", "example", "text", "doc:1", n_qubits=True)


def test_write_fetch_roundtrip_with_physical_metadata(repo_tmp):
    db_path = str(repo_tmp / "corpus.db")
    schema.init_db(db_path)
    record = schema.Record(
        "job", "example-jobs", "a synthetic hardware record", "job:1",
        execution_regime="hardware", n_qubits=27, shots=8192,
        depth_2q=12, noise_model="synthetic-depolarizing",
        mitigation="readout",
    )
    inserted, duplicates = schema.write_records(db_path, [record])
    assert (inserted, duplicates) == (1, 0)

    rows = schema.fetch_all(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["execution_regime"] == "hardware"
    assert row["n_qubits"] == 27
    assert row["shots"] == 8192
    assert row["depth_2q"] == 12
    assert row["noise_model"] == "synthetic-depolarizing"
    assert row["mitigation"] == "readout"
    assert schema.stats(db_path)["by_regime"] == {"hardware": 1}


def test_write_rejects_mutated_invalid_regime(repo_tmp):
    db_path = str(repo_tmp / "corpus.db")
    schema.init_db(db_path)
    record = schema.Record("repo", "example", "text", "doc:1")
    record.execution_regime = "bogus"
    with pytest.raises(ValueError):
        schema.write_records(db_path, [record])


OLD_SCHEMA = """
CREATE TABLE corpus_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type      TEXT    NOT NULL,
    project          TEXT    NOT NULL,
    subdomain        TEXT,
    doc_id           TEXT    NOT NULL,
    text             TEXT    NOT NULL,
    split            TEXT    NOT NULL,
    token_count      INTEGER NOT NULL DEFAULT 0,
    source_license   TEXT,
    provenance_url   TEXT,
    sensitivity      TEXT    NOT NULL,
    risk_tier        INTEGER NOT NULL DEFAULT 0,
    content_hash     TEXT    NOT NULL,
    cleaning_version TEXT    NOT NULL,
    source_identity  TEXT    NOT NULL,
    created_at       TEXT    NOT NULL
);
CREATE UNIQUE INDEX idx_corpus_source_identity
    ON corpus_records(source_identity);
"""


def test_init_db_migrates_old_schema_with_unknown_default(repo_tmp):
    db_path = str(repo_tmp / "old.db")
    conn = sqlite3.connect(db_path)
    conn.executescript(OLD_SCHEMA)
    conn.execute(
        "INSERT INTO corpus_records "
        "(source_type, project, subdomain, doc_id, text, split, token_count, "
        " source_license, provenance_url, sensitivity, risk_tier, content_hash, "
        " cleaning_version, source_identity, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("repo", "legacy", "", "doc:legacy", "legacy text", "train", 2,
         "unknown", "", "internal", 0, "a" * 64, "v1", "b" * 64,
         "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    schema.init_db(db_path)  # must add the new columns in place

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    columns = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(corpus_records)").fetchall()
    }
    assert {
        "execution_regime", "n_qubits", "shots", "depth_2q",
        "noise_model", "mitigation",
    } <= columns
    row = conn.execute(
        "SELECT execution_regime, n_qubits, shots, depth_2q, "
        "noise_model, mitigation FROM corpus_records"
    ).fetchone()
    assert row["execution_regime"] == "unknown"
    assert row["n_qubits"] is None
    conn.close()

    rows = schema.fetch_all(db_path)
    assert rows[0]["execution_regime"] == "unknown"
    assert schema.stats(db_path)["by_regime"] == {"unknown": 1}

    # New records still insert after migration.
    inserted, _ = schema.write_records(db_path, [
        schema.Record(
            "job", "new", "new text", "job:new",
            execution_regime="ideal_sim", n_qubits=4,
        )
    ])
    assert inserted == 1
    assert {row["execution_regime"] for row in schema.fetch_all(db_path)} == {
        "unknown", "ideal_sim",
    }
