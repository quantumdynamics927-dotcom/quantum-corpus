# quantum-corpus

`quantum-corpus` is a local, reproducible corpus pipeline for quantum-research
material. It does six things:

- **ingest** documents and job exports into records;
- **redact** secrets and account identifiers;
- **split** records into source-disjoint partitions with near-duplicate auditing;
- **freeze** and validate a versioned, hash-manifested corpus revision;
- **retrieve** records with a dependency-free BM25 index and an execution-regime gate;
- **evaluate** retrieval with `nDCG@5`, `MRR`, provenance leakage, paired bootstrap
  intervals and paired permutation tests.

The core is pure standard library.

## Install

```bash
pip install quantum-corpus
```

Optional extras for embeddings and PDF extraction:

```bash
pip install "quantum-corpus[advanced]"
```

## Quick start

```python
from quantum_corpus import rag

records = [
    {"id": 1, "text": "Bell state circuit on an ideal simulator", "source_type": "repo"},
    {"id": 2, "text": "Readout calibration for a hardware backend", "source_type": "job"},
]

index = rag.RAGIndex.build(records)
for hit in index.query("bell state", k=3):
    print(hit["score"], hit["snippet"])
```

```python
from quantum_corpus.evaluation import SYNTHETIC_RETRIEVAL_CASES, evaluate_retrieval

summary = evaluate_retrieval(SYNTHETIC_RETRIEVAL_CASES, k=5)
print(summary["ndcg@5"], summary["mrr"], summary["empty_rate"])
```

The corpus database stays on the local machine and is never shipped with the
package. Override its path with `QUANTUM_CORPUS_DB`.

## Provenance regimes

Every record carries a closed-vocabulary `execution_regime`:
`analytical`, `ideal_sim`, `noisy_sim`, `hardware`, `experimental`, `unknown`.
Optional metadata (`n_qubits`, `shots`, `depth_2q`, `noise_model`,
`mitigation`) stays nullable. Existing SQLite databases are migrated in place;
old rows receive `unknown`.

`RAGIndex.query(..., allowed_regimes=[...])` validates the allowlist and returns
zero hits outside it. `unknown` is excluded by default and appears only when it
is passed explicitly.

```python
hits = index.query("Bell state", k=5, allowed_regimes=["ideal_sim", "noisy_sim"])
```

## Scientific tokenizer

The BM25 tokenizer preserves ions, basis sets, identifiers and scientific
notation instead of splitting them on punctuation: `HeH+`, `H2`, `STO-3G`,
`6-31G*`, `cc-pVDZ`, `L_norm`, `T_5%`, `1e-7`, `(2e,2o)`. Normal prose queries
continue to work. `scientific=False` reproduces the legacy plain tokenizer for
the benchmark's null-control arm.

In the included benchmark the tokenizer alone does **not** improve ranking:
`B - A` has `p = 0.75`, and the gated arms are identical (`C = D`). All the
measured improvement comes from the regime gate.

## Leakage, statistics and hard negatives

- `split.near_duplicate_pairs` uses scientific 5-shingles, deterministic
  128-signature MinHash candidates and exact Jaccard verification. Texts with
  fewer than five tokens fall back to the full token tuple.
- `freeze` caps rows by `sha256(seed, record_id)` (never arrival order), records
  the retained fraction and source entropy
  `H_src = -sum(p_s * ln(p_s))`, and merges sources that share near-duplicate
  text before allocation.
- The example manifest is synthetic and has very few sources. `H_src = 0` in
  `val` and `hard_dev` there does **not** indicate source diversity.
- `quantum-corpus-validate` recomputes `max_cross_split_jaccard` and fails when
  it exceeds the threshold (default `0.80`).
- `evaluate_retrieval` reports `empty_rate`, `provenance_leakage@k` and paired
  query-level 95 % bootstrap intervals (`B = 5000`, seed `42`).
- `compare_rankers` runs a two-sided paired permutation test on per-query
  `nDCG@k`, `MRR` and `provenance_leakage@k` differences (exact for `n <= 14`,
  otherwise `10000` deterministic resamples with seed `42`).
- `run_hard_negative_benchmark` compares four arms on 25 synthetic queries
  (five per valid regime): A plain BM25, B scientific tokenizer, C regime gate,
  D scientific tokenizer + regime gate. It reports `nDCG@5`, `MRR`,
  `provenance_leakage@5` and `empty_rate` with paired query-level bootstrap
  95 % CIs, plus paired permutation tests for `B - A`, `C - A` and `D - A`.
- The regime gate is a **deterministic provenance check**, not a statistical
  result: when an allowlist is supplied, every returned hit is checked against
  it, and `unknown` is excluded unless explicitly allowed. Zero cross-regime
  leakage is therefore a hard guarantee, not a p-value. The gated `nDCG@5`
  around `0.36` measures how hard it is to choose the right document among one
  valid document and seven same-regime confusors.
- The hard-negative fixture gives the valid document and its confusors the
  same shared lexicon and varied term frequencies/lengths; no regime is placed
  first, repeated more often, or otherwise given an artificial lexical
  advantage. The null control therefore has non-degenerate query-to-query
  variance rather than a zero-variance tie.

## Scope (honest)

- The pipeline runs locally and is reproducible. It ships no data, models,
  weights, or credentials.
- It does **not** execute circuits. Records are text plus provenance metadata.
- Regime labels describe declared provenance; they are not verified claims
  about a particular run.
- The benchmarks are small, dependency-free sanity checks, not leaderboards.

## Commands

```bash
quantum-corpus-freeze --near-dup-threshold 0.80   # freeze a corpus revision
quantum-corpus-validate --near-dup-threshold 0.80 # validate a frozen revision
```

## License

AGPL-3.0-only. A commercial license is available for proprietary or SaaS use;
see `LICENSING.md`.
