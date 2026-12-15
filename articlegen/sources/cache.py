"""In-memory and on-disk JSON cache for searches, full texts, PMCIDs, and record status."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from .models import Paper

# How long a search result stays usable. The literature for a topic does not
# change hour to hour, but the free tiers of these APIs refuse constantly — so
# the same query re-run an hour later is far more likely to fail than to return
# something new. Caching turns "unreliable" into "unreliable once per topic".
#
# Set ARTICLEGEN_SEARCH_CACHE_TTL=0 to disable (used by the tests, which need to
# observe every call).
_CACHE_TTL = float(os.environ.get("ARTICLEGEN_SEARCH_CACHE_TTL", 24 * 3600))

# A refusal is cached too, but only briefly. Without this, a rate-limited source
# is re-attempted — three tries with backoff, about ten seconds — by every
# request that arrives while the limit is still in force, which both stalls the
# caller and deepens the throttle that caused it.
_CACHE_FAILURE_TTL = 120.0

_CACHE_MAX_ENTRIES = 256

_cache_lock = threading.Lock()
# (source, query, limit) -> (expires_at, papers, error). A non-empty error means
# the entry records a refusal rather than a result.
_search_cache: dict[tuple[str, str, int], tuple[float, list[Paper], str]] = {}

# pmcid or "papers:<doi>" -> (expiry, text, status). Same lifecycle as the
# search cache: full text does not change hour to hour, and each fetch is a
# real request against the one scholarly API that reliably answers — do not
# spend it twice. `status` is the papers CLI's outcome and "" on the Europe
# PMC route.
_fulltext_cache: dict[str, tuple[float, str, str]] = {}

# doi -> (expiry, pmcid, is_open_access). See `resolve_pmcid`.
_pmcid_cache: dict[str, tuple[float, str, bool]] = {}

# doi -> (expiry, is_retracted, correction_note). See `check_record_status`.
_status_cache: dict[str, tuple[float, bool, str]] = {}

# The three caches (search, full text, PMCID) also live in one JSON file so a
# CLI run — a fresh process every time — gets the same 24 hours of memory the
# web server always had. The dicts stay the front layer: a read never touches
# the disk after the first load, and a write goes to the dicts and then to the
# file. Default location `~/.articlegen/cache.json`; `ARTICLEGEN_CACHE_DIR`
# moves the folder (the tests point it at a temp dir so they never touch the
# real one). `ARTICLEGEN_SEARCH_CACHE_TTL=0` switches the file off with the
# rest. The file holds search results, full texts and DOI->PMCID lookups —
# never an API key, which the cache keys do not carry either.
_CACHE_FILE_NAME = "cache.json"
_cache_loaded = False


def _cache_file() -> Path:
    folder = os.environ.get("ARTICLEGEN_CACHE_DIR") or Path.home() / ".articlegen"
    return Path(folder) / _CACHE_FILE_NAME


def _paper_to_json(paper: Paper) -> dict:
    record = asdict(paper)
    # Full text has its own cache and is not part of what a search returned;
    # a Paper the pipeline has since filled in would otherwise be written back
    # under the search entry, and the file would carry every text twice.
    record["full_text"] = ""
    record["full_text_via"] = ""
    record["full_text_not_oa"] = False
    record["design_label"] = ""  # a run's judgment, not part of what search returned
    record["publication_types"] = list(paper.publication_types)
    return record


def _paper_from_json(record: dict) -> Paper:
    record = dict(record)
    record["publication_types"] = tuple(record.get("publication_types") or ())
    return Paper(**record)


def _load_cache_locked() -> None:
    """Fill the dicts from the file once per process. Caller holds the lock."""
    global _cache_loaded
    if _cache_loaded or _CACHE_TTL <= 0:
        return
    _cache_loaded = True
    path = _cache_file()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        now = time.time()
        for item in raw.get("search", []):
            if item["expires"] > now:
                key = (item["source"], item["query"], int(item["limit"]))
                papers = [_paper_from_json(p) for p in item["papers"]]
                _search_cache[key] = (item["expires"], papers, item.get("error", ""))
        for key, item in raw.get("full_text", {}).items():
            if item["expires"] > now:
                _fulltext_cache[key] = (item["expires"], item["text"], item.get("status", ""))
        for doi, item in raw.get("pmcid", {}).items():
            if item["expires"] > now:
                _pmcid_cache[doi] = (item["expires"], item["pmcid"], bool(item["open_access"]))
        for doi, item in raw.get("status", {}).items():
            if item.get("expires", 0) > now:
                _status_cache[doi] = (
                    item["expires"],
                    bool(item.get("is_retracted")),
                    item.get("correction_note", ""),
                )
    except FileNotFoundError:
        return
    except Exception as exc:  # corrupt, unreadable, or an older shape
        # One line, then start empty: a broken cache must never fail a run.
        _search_cache.clear()
        _fulltext_cache.clear()
        _pmcid_cache.clear()
        _status_cache.clear()
        print(f"articlegen: ignoring unreadable cache {path}: {exc}", file=sys.stderr)


def _save_cache_locked() -> None:
    """Write the dicts to the file. Caller holds the lock.

    Expired entries are dropped on the way out, so the file never holds more
    than a day of activity. Written to a temp file then renamed, so a run
    killed mid-write leaves the previous file rather than half of a new one.
    """
    if _CACHE_TTL <= 0:
        return
    now = time.time()
    payload = {
        "search": [
            {
                "source": k[0],
                "query": k[1],
                "limit": k[2],
                "expires": exp,
                "error": error,
                "papers": [_paper_to_json(p) for p in papers],
            }
            for k, (exp, papers, error) in _search_cache.items()
            if exp > now
        ],
        "full_text": {
            key: {
                "expires": entry[0],
                "text": entry[1],
                "status": entry[2] if len(entry) > 2 else "",
            }
            for key, entry in _fulltext_cache.items()
            if entry[0] > now
        },
        "pmcid": {
            doi: {"expires": exp, "pmcid": pmcid, "open_access": oa}
            for doi, (exp, pmcid, oa) in _pmcid_cache.items()
            if exp > now
        },
        "status": {
            doi: {"expires": exp, "is_retracted": retracted, "correction_note": note}
            for doi, (exp, retracted, note) in _status_cache.items()
            if exp > now
        },
    }
    path = _cache_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        # A read-only home or a full disk costs the next process its memory,
        # not this run its result.
        print(f"articlegen: could not write cache {path}: {exc}", file=sys.stderr)


@contextlib.contextmanager
def _cache_open():
    """Hold the cache lock with the file loaded. Every dict access goes here."""
    with _cache_lock:
        _load_cache_locked()
        yield


def clear_search_cache() -> None:
    """Forget every cached search, in memory and on disk.

    For tests, and for forcing a fresh look. Marks the file as loaded so the
    next access does not read the entries back from disk.
    """
    global _cache_loaded
    with _cache_lock:
        _search_cache.clear()
        _fulltext_cache.clear()
        _pmcid_cache.clear()
        _status_cache.clear()
        _cache_loaded = True
        try:
            _cache_file().unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                f"articlegen: could not remove cache {_cache_file()}: {exc}",
                file=sys.stderr,
            )


class _ShortLived(list):
    """Search results that are usable now but should not be kept for a day.

    `search_pubmed` returns one when its metadata lookup failed: the records
    lack authors, year and open-access status, so they get the failure TTL.
    """


def _cache_get(key: tuple[str, str, int]) -> tuple[list[Paper], str] | None:
    """The cached (papers, error) for this key, or None if absent or stale."""
    if _CACHE_TTL <= 0:
        return None
    now = time.time()
    with _cache_open():
        entry = _search_cache.get(key)
        if entry is None:
            return None
        expires_at, papers, error = entry
        if expires_at <= now:
            del _search_cache[key]
            return None
    # Hand back a copy of the list: callers collect into their own lists and a
    # shared one would accumulate across runs.
    return list(papers), error


def _cache_put(key: tuple[str, str, int], papers: list[Paper], error: str) -> None:
    if _CACHE_TTL <= 0:
        return
    ttl = _CACHE_FAILURE_TTL if error or isinstance(papers, _ShortLived) else _CACHE_TTL
    with _cache_open():
        _search_cache[key] = (time.time() + ttl, list(papers), error)
        if len(_search_cache) > _CACHE_MAX_ENTRIES:
            now = time.time()
            for stale in [k for k, (exp, _, _) in _search_cache.items() if exp <= now]:
                del _search_cache[stale]
            while len(_search_cache) > _CACHE_MAX_ENTRIES:
                soonest = min(_search_cache, key=lambda k: _search_cache[k][0])
                del _search_cache[soonest]
        _save_cache_locked()
