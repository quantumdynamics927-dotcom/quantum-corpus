# Changelog

## 0.5.0 (2026-12-28)

### Added

- Closed execution-regime vocabulary (`analytical`, `ideal_sim`, `noisy_sim`,
  `hardware`, `experimental`, `unknown`) on every record, with optional
  `n_qubits`, `shots`, `depth_2q`, `noise_model` and `mitigation` metadata.
  Existing SQLite databases are migrated in place; old rows become `unknown`.
- Regime-gated retrieval: `RAGIndex.query(..., allowed_regimes=...)` validates
  the allowlist and excludes `unknown` unless it is explicitly allowed.
- Scientific BM25 tokenizer preserving `HeH+`, `H2`, `STO-3G`, `6-31G*`,
  `cc-pVDZ`, `L_norm`, `T_5%`, `1e-7` and `(2e,2o)`.
- Cross-partition near-duplicate audit: scientific 5-shingles, deterministic
  128-signature MinHash candidates, exact Jaccard verification, default
  threshold `0.80`, and source merging before split allocation.
- Hash-based per-source sampling with `sha256(seed, record_id)`, retained
  fraction and source entropy `H_src = -sum(p_s * ln(p_s))`.
- `provenance_leakage_at_k`, `empty_rate`, paired query-level bootstrap 95 %
  intervals (`B = 5000`, seed `42`) and paired two-sided permutation tests
  (exact for `n <= 14`, otherwise `10000` resamples with seed `42`).
- Four-arm hard-negative benchmark (plain BM25, scientific tokenizer, regime
  gate, both) with 25 queries, five per valid regime.
- Strengthened redaction stress test: 21 synthetic positive cases, 6 clean
  scientific texts, zero false positives, ingestion-layer coverage.
- CI workflow running `pytest` and `ruff check` on Python 3.10 and 3.12.
- Fully synthetic example manifest
  (`quantum_corpus/data/synthetic-example-MANIFEST.json`).

### Changed

- `build.py` now uses generic, optional source directories
  (`QC_DOCS_DIR`, `QC_JOBS_DIR`, `QC_PDF_DIR`) instead of private project
  checkouts.
- `tokenize_count.py` rewritten in pure standard library; it no longer depends
  on an unshipped `tokenizer` module.
- `publish.yml` explicitly builds and verifies both wheel and sdist.
- Version bumped to 0.5.0.

### Removed

- Private `quantum_corpus/data/exp-004-rev2-MANIFEST.json`.
- Broken private-corpus evaluation scripts: `build_qa.py`, `dev_baseline.py`,
  `run_faunans.py`, `runner.py`, `test_runner_parity.py`, `tune.py`.
