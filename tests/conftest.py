"""Pytest configuration for the offline test suite.

Points `ARTICLEGEN_CACHE_DIR` at a session-scoped temporary directory before
any `articlegen` module is imported, so tests never read or pollute the user's
real `~/.articlegen/cache.json`.
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile

import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
for _p in (_REPO_ROOT, _TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_TEST_CACHE_DIR = tempfile.mkdtemp(prefix="articlegen-test-cache-")
os.environ["ARTICLEGEN_CACHE_DIR"] = _TEST_CACHE_DIR

# Scrub live provider/service credentials from the test process environment so
# offline tests can never accidentally hit a real paid API on a developer machine
# (matching CI runners, which have no keys set).
for _env_var in (
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "TYPESAFE_API_KEY",
    "SEMANTIC_SCHOLAR_API_KEY",
    "NCBI_API_KEY",
    "CORE_API_KEY",
    "ARTICLEGEN_PROVIDER",
    "ARTICLEGEN_JEV",
    "ARTICLEGEN_GALLERY_TOKEN",
    "ARTICLEGEN_GALLERY_WRITE_TOKEN",
    "ARTICLEGEN_ANALYTICS_GIST",
):
    os.environ.pop(_env_var, None)


def _cleanup_cache_dir() -> None:
    shutil.rmtree(_TEST_CACHE_DIR, ignore_errors=True)


atexit.register(_cleanup_cache_dir)


@pytest.fixture(autouse=True)
def _isolate_env() -> object:
    """Restore process environment after each test so tests are order-independent."""
    snapshot = dict(os.environ)
    yield
    for key in list(os.environ):
        if key not in snapshot:
            os.environ.pop(key, None)
    for key, value in snapshot.items():
        if os.environ.get(key) != value:
            os.environ[key] = value
    os.environ["ARTICLEGEN_CACHE_DIR"] = _TEST_CACHE_DIR
