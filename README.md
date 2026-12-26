# quantum-corpus

`quantum-corpus` is a local, reproducible corpus pipeline for quantum-research
material. It does six things:

- **ingest** documents and job exports into records;
- **redact** secrets and account identifiers;
- **split** records into source-disjoint partitions;
- **freeze** and validate a versioned, hash-manifested corpus revision;
- **retrieve** records with a dependency-free BM25 index;
- **evaluate** retrieval with `nDCG@5` and `MRR` on a small reproducible set.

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
print(summary["ndcg@5"], summary["mrr"])
```

The corpus database stays on the local machine and is never shipped with the
package. Override its path with `QUANTUM_CORPUS_DB`.

## Scope (honest)

- The pipeline runs locally and is reproducible. It ships no data, models,
  weights, or credentials.
- It does **not** execute circuits. Records are text plus provenance metadata.
- Records carry `source_type`/`project` provenance, so ideal-simulation
  metadata, noisy-simulation metadata, and hardware/job metadata stay
  distinguishable. These labels describe provenance; they are not verified
  claims about a particular run.
- The retrieval benchmark is a small, dependency-free sanity check
  (`nDCG@5` and `MRR`), not a leaderboard.

## Commands

```bash
quantum-corpus-freeze      # freeze a corpus revision
quantum-corpus-validate    # validate a frozen revision
```

## License

AGPL-3.0-only. A commercial license is available for proprietary or SaaS use;
see `LICENSING.md`.
