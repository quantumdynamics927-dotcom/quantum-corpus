"""
quantum_corpus.build
=====================
End-to-end orchestrator: ingest configured source directories -> redact ->
write to a separate ``quantum_corpus.db`` -> split-by-document -> count tokens
-> build a BM25 RAG index -> run smoke queries -> print an honest report.

Nothing here touches a training DB or any external service. The DB path
defaults to ``quantum_corpus.db`` beside this module (override with
``QUANTUM_CORPUS_DB`` or ``--db``).

Source directories are generic and optional:

* ``QC_DOCS_DIR`` (default ``<repo>/corpus_docs``): a tree of text documents;
* ``QC_JOBS_DIR`` (default ``<repo>/corpus_jobs``): workload zips, loose
  ``job-*-info.json`` files, CSV summaries and an optional
  ``experiment_manifest.json``;
* ``QC_PDF_DIR`` (optional): a curated PDF directory.

Missing directories contribute nothing and never abort the build.

CLI::

    python -m quantum_corpus.build            # full build + report
    python -m quantum_corpus.build --no-reset # add to existing corpus
    python -m quantum_corpus.build --report    # just print stats from existing db
    python -m quantum_corpus.build --query "what does the OTOC circuit measure?"
    python -m quantum_corpus.build --smoke-tests  # run all sub-module self-tests
"""

from __future__ import annotations

import os
import sys
import glob as _glob

# repo root on sys.path so tokenizer + config import cleanly
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from quantum_corpus import schema, extract, split, tokenize_count, rag


# ── default source config ────────────────────────────────────────────────────
# Generic, optional directories. Override with QC_DOCS_DIR / QC_JOBS_DIR /
# QC_PDF_DIR. No default points outside the checkout.

def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DOCS_DIR = _env("QC_DOCS_DIR", os.path.join(_REPO_ROOT, "corpus_docs"))
JOBS_DIR = _env("QC_JOBS_DIR", os.path.join(_REPO_ROOT, "corpus_jobs"))
PDF_DIR = _env("QC_PDF_DIR", "")


def _collect_sources():
    """Return a list of (label, callable->(records,counts)). Order = ingest order."""
    tasks = []

    if os.path.isdir(DOCS_DIR):
        tasks.append((
            "docs",
            lambda: extract.extract_repo(
                DOCS_DIR, "docs", "unknown", "internal", ""
            ),
        ))
    else:
        tasks.append(("docs", lambda: ([], {"_missing": 1})))

    if os.path.isdir(JOBS_DIR):
        zips = sorted(_glob.glob(os.path.join(JOBS_DIR, "workloads*.zip")))
        for archive in zips:
            tasks.append((
                f"job_exports:{os.path.basename(archive)}",
                lambda archive=archive: extract.extract_jobs_zip(
                    archive, "jobs", archive
                ),
            ))
        loose = _glob.glob(os.path.join(JOBS_DIR, "job-*-info.json"))
        if loose:
            tasks.append((
                "job_exports:loose",
                lambda: extract.extract_jobs_dir(JOBS_DIR, "jobs", JOBS_DIR),
            ))
        manifest_path = os.path.join(JOBS_DIR, "experiment_manifest.json")
        if os.path.isfile(manifest_path):
            tasks.append((
                "manifest:experiment",
                lambda: extract.extract_manifest(
                    manifest_path, "experiments", manifest_path
                ),
            ))
        for csv_path in sorted(
            _glob.glob(os.path.join(JOBS_DIR, "workload*.csv"))
        ):
            tasks.append((
                f"workload_csv:{os.path.basename(csv_path)}",
                lambda csv_path=csv_path: extract.extract_workload_csv(
                    csv_path, "jobs", csv_path
                ),
            ))

    if PDF_DIR and os.path.isdir(PDF_DIR):
        for pdf_path in sorted(_glob.glob(os.path.join(PDF_DIR, "*.pdf"))):
            tasks.append((
                f"pdf:{os.path.basename(pdf_path)}",
                lambda pdf_path=pdf_path: extract.extract_pdf(
                    pdf_path, "research-papers", pdf_path
                ),
            ))

    return tasks


def run_build(db_path: str, reset: bool = True, verbose: bool = True) -> dict:
    """Run the full ingest -> split -> count -> index pipeline. Returns a report dict."""
    if reset and os.path.exists(db_path):
        os.remove(db_path)
    schema.init_db(db_path)

    total_records = 0
    all_counts: dict = {}
    per_source: dict = {}

    for label, fn in _collect_sources():
        try:
            recs, counts = fn()
        except Exception as e:  # never fatal
            per_source[label] = {"records": 0, "error": str(e)}
            if verbose:
                print(f"  [FAIL] {label}: {e}")
            continue
        ins, dup = schema.write_records(db_path, recs)
        total_records += ins
        per_source[label] = {"records": ins, "duplicates": dup}
        for k, v in counts.items():
            all_counts[k] = all_counts.get(k, 0) + v
        if verbose:
            print(f"  [ok]   {label}: {ins} records (+{dup} dup)")

    # split-by-document + token count
    rows = schema.fetch_all(db_path)
    assignments = split.assign_splits(rows)
    # token counts per row
    tok_counts = []
    for r, a in zip(rows, assignments):
        tok_counts.append({"id": a["id"], "split": a["split"],
                            "token_count": tokenize_count.count_tokens(r["text"])})
    schema.update_split_and_tokens(db_path, tok_counts)

    s = schema.stats(db_path)

    # RAG index + smoke
    idx = rag.RAGIndex.build(rows)
    smoke = {
        "otoc": idx.query("what does the OTOC circuit measure?", k=3),
        "backend": idx.query("backend job sampler", k=3),
        "retrieval": idx.query("scientific tokenizer retrieval", k=3),
        "evaluation": idx.query("retrieval evaluation metrics", k=3),
    }
    # trim snippets for the report
    smoke = {q: [{**h, "snippet": h["snippet"][:80]} for h in hits]
             for q, hits in smoke.items()}

    report = {
        "db_path": db_path,
        "total_records": total_records,
        "stats": s,
        "per_source": per_source,
        "redactions": all_counts,
        "rag_docs": len(idx),
        "smoke": {k: [{kk: vv for kk, vv in h.items() if kk != "snippet"} | {"snippet": h["snippet"][:80]}
                      for h in v] for k, v in smoke.items()},
    }
    return report


def print_report(report: dict) -> None:
    s = report["stats"]
    print("\n" + "=" * 64)
    print(f"QUANTUM CORPUS BUILD  ->  {report['db_path']}")
    print("=" * 64)
    print(f"Total records (deduped): {report['total_records']}  | RAG docs: {report['rag_docs']}")
    print(f"Total tokens (body, project tokenizer): {s['total_tokens']:,}")
    print("\nBy split:")
    for sp in ("train", "val", "test"):
        d = s["by_split"].get(sp, {"records": 0, "tokens": 0})
        print(f"  {sp:5s}: {d['records']:6d} records | {d['tokens']:>10,} tokens")
    print("\nBy source_type:")
    for k, v in sorted(s["by_source"].items()):
        print(f"  {k:14s}: {v}")
    print("\nBy project:")
    for k, v in sorted(s["by_project"].items()):
        print(f"  {k:22s}: {v}")
    print("\nPer-source ingest:")
    for k, v in sorted(report["per_source"].items()):
        print(f"  {k:34s}: {v}")
    rc = report["redactions"]
    print("\nRedactions applied (identifiers/credentials stripped):")
    if not rc:
        print("  (none recorded)")
    for k in sorted(rc):
        print(f"  {k:24s}: {rc[k]}")
    print("\nRAG smoke (top hit per query):")
    for q, hits in report["smoke"].items():
        if hits:
            h = hits[0]
            print(f"  {q:12s} -> [{h['project']}:{h['source_type']}] score={h['score']}  {h['snippet']}")
        else:
            print(f"  {q:12s} -> (no hits)")
    print("=" * 64)


def run_smoke_tests() -> int:
    """Run every sub-module's __main__ self-test as a real subprocess; return
    the number of modules that failed (non-zero exit)."""
    import subprocess
    mods = ["quantum_corpus.schema", "quantum_corpus.redact", "quantum_corpus.extract",
            "quantum_corpus.split", "quantum_corpus.tokenize_count", "quantum_corpus.rag"]
    fails = 0
    for m in mods:
        print(f"\n--- self-test: {m} ---")
        try:
            r = subprocess.run([sys.executable, "-m", m], cwd=_REPO_ROOT,
                               capture_output=True, text=True, encoding="utf-8")
            print(r.stdout.rstrip())
            if r.stderr.strip():
                print("  STDERR:", r.stderr.rstrip()[:500])
            if r.returncode == 0:
                print(f"  OK {m}")
            else:
                print(f"  FAIL {m} (exit {r.returncode})")
                fails += 1
        except Exception as e:
            print(f"  FAIL {m}: {type(e).__name__}: {e}")
            fails += 1
    return fails


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    db_path = schema.default_db_path()

    if "--smoke-tests" in argv:
        return run_smoke_tests()

    if "--query" in argv:
        i = argv.index("--query")
        q = argv[i + 1] if i + 1 < len(argv) else ""
        schema.init_db(db_path)
        rows = schema.fetch_all(db_path)
        idx = rag.RAGIndex.build(rows)
        print(f"RAG index: {len(idx)} docs  (db: {db_path})")
        for h in idx.query(q, k=8):
            print(f"\n[{h['score']}] {h['project']}:{h['source_type']}  ({h['doc_id']})\n  {h['snippet']}")
        return 0

    if "--report" in argv:
        schema.init_db(db_path)
        s = schema.stats(db_path)
        rows = schema.fetch_all(db_path)
        print_report({"db_path": db_path, "total_records": s["total"], "stats": s,
                      "per_source": {}, "redactions": {}, "rag_docs": len(rag.RAGIndex.build(rows)),
                      "smoke": {}})
        return 0

    reset = "--no-reset" not in argv
    report = run_build(db_path, reset=reset)
    print_report(report)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1252 fix
    raise SystemExit(main())