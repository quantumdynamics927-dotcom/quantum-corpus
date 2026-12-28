"""Repository-hygiene and packaging regression tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Constructed at runtime so this test file does not itself contain the
# forbidden literals it scans for.
FORBIDDEN_TERMS = (
    "IB" + "M",
    "Quantum" + "_Vault",
    "dna" + "_circuits",
    "QA" + "P",
    "G" + "RE" + ":imports",
    "meta" + "tron",
    "tiny" + "meta" + "tron",
    "mer" + "kaba",
    "conscious" + "_dna",
    "Q" + "SG",
)
FORBIDDEN_PATH_FRAGMENTS = (
    "E:" + "\\",
    "C:" + "\\",
    "/" + "mnt/",
    "/" + "home/",
    "experiments" + "/exp-004",
    "workers" + ".corpus",
    "Des" + "cargas",
)
TEXT_SUFFIXES = {
    ".py", ".md", ".toml", ".yml", ".yaml", ".json", ".in", ".txt",
    ".cfg", ".ini", ".rst",
}
SKIP_PARTS = {
    ".git", "dist", "build", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", ".venv", "venv",
}


def _text_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_PARTS or part.endswith(".egg-info")
               for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {
            "LICENSE", "LICENSING.md", ".gitignore", "MANIFEST.in",
        }:
            yield path


def test_no_forbidden_terms_or_private_paths():
    hits = []
    for path in _text_files():
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lowered = text.lower()
        for term in FORBIDDEN_TERMS:
            if term.lower() in lowered:
                hits.append((str(path.relative_to(ROOT)), term))
        for fragment in FORBIDDEN_PATH_FRAGMENTS:
            if fragment in text:
                hits.append((str(path.relative_to(ROOT)), fragment))
    assert not hits, f"forbidden terms/paths found: {hits}"


def test_private_manifest_removed_and_synthetic_example_present():
    private = ROOT / "quantum_corpus" / "data" / "exp-004-rev2-MANIFEST.json"
    synthetic = ROOT / "quantum_corpus" / "data" / "synthetic-example-MANIFEST.json"
    assert not private.exists()
    assert synthetic.exists()

    manifest = json.loads(synthetic.read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True
    assert manifest["scope"] == "synthetic example only"
    blob = json.dumps(manifest).lower()
    for term in FORBIDDEN_TERMS:
        assert term.lower() not in blob
    assert "path" in manifest["excluded_by_cap"]
    assert not manifest["excluded_by_cap"]["path"].startswith("/")
    assert "\\" not in manifest["excluded_by_cap"]["path"]


def test_orphaned_eval_scripts_removed():
    removed = [
        "build_qa.py",
        "dev_baseline.py",
        "run_faunans.py",
        "runner.py",
        "test_runner_parity.py",
        "tune.py",
    ]
    eval_dir = ROOT / "quantum_corpus" / "eval"
    for name in removed:
        assert not (eval_dir / name).exists(), f"{name} should be removed"
    assert (eval_dir / "build_canaries.py").exists()
    assert (eval_dir / "test_stable_identity.py").exists()


def test_tokenize_count_is_pure_stdlib():
    text = (ROOT / "quantum_corpus" / "tokenize_count.py").read_text(
        encoding="utf-8"
    )
    assert "from tokenizer import" not in text
    assert "quantum_corpus.rag import tokenize" in text


def test_ci_workflow_runs_pytest_and_ruff_on_python_310_and_312():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "pytest -q" in workflow
    assert "ruff check ." in workflow
    assert '"3.10"' in workflow and '"3.12"' in workflow
    assert "branches: [\"main\"]" in workflow or "branches: ['main']" in workflow
    assert "pull_request:" in workflow


def test_publish_workflow_builds_and_publishes_wheel_and_sdist():
    workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )
    assert "--sdist --wheel" in workflow
    assert "*.whl" in workflow
    assert "*.tar.gz" in workflow
    assert "pypa/gh-action-pypi-publish" in workflow

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'data/*.json' in pyproject
    assert 'license = "AGPL-3.0-only"' in pyproject
