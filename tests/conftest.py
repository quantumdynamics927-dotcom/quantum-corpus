"""Shared fixtures. Temporary directories stay inside the repository."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_tmp():
    """A temporary directory inside the repository, removed after the test."""
    path = Path(tempfile.mkdtemp(prefix="qc_test_", dir=str(ROOT)))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
