"""Privacy and public-repo hygiene gate for tracked files.

Scans git-tracked files to prevent local workspace paths, private workflow
files, employer-specific names, or credential prefixes from leaking into the
public repository.

Run with:  python tests/test_privacy_hygiene.py   (exits non-zero on failure)
Also pytest-compatible (`python -m pytest tests/test_privacy_hygiene.py`).
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_PATH = Path(__file__).resolve()

FAILURES: list[str] = []

# (label, pattern, allow_in_gitignore)
# `.gitignore` is allowed to name gitignored local workflow entries so they
# cannot be committed, while still being scanned for local paths, employer
# terms, and secrets.
FORBIDDEN_CONTENT: list[tuple[str, re.Pattern[str], bool]] = [
    ("local-claudeos-path", re.compile(r"C:[\\/]+claudeOS", re.I), False),
    ("local-os-path", re.compile(r"C:[\\/]+OS[\\/]", re.I), False),
    ("local-projects-path", re.compile(r"Projects\\+", re.I), False),
    ("local-win-users-path", re.compile(r"[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+", re.I), False),
    ("local-mac-users-path", re.compile(r"/Users/[A-Za-z0-9._-]+/"), False),
    ("local-linux-home-path", re.compile(r"/home/(?!user\b)[A-Za-z0-9._-]+/"), False),
    ("factory-adws-ref", re.compile(r"adws/", re.I), True),
    ("next-session-ref", re.compile(r"NEXT-SESSION\.md", re.I), True),
    ("archive-md-ref", re.compile(r"ARCHIVE\.md", re.I), False),
    ("state-md-ref", re.compile(r"STATE\.md", re.I), True),
    ("employer-ckn-ref", re.compile(r"\bCKN\b", re.I), False),
    (
        "secret-token-prefix",
        re.compile(r"\b(?:sk-ant-[A-Za-z0-9_-]{20,}|sk-or-v1-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b"),
        False,
    ),
]

# Tracked relative paths that must never appear in the public repository.
FORBIDDEN_PATHS: list[tuple[str, re.Pattern[str]]] = [
    ("tracked-archive-md", re.compile(r"(?:^|/)ARCHIVE\.md$", re.I)),
    ("tracked-state-md", re.compile(r"(?:^|/)STATE\.md$", re.I)),
    ("tracked-next-session-md", re.compile(r"(?:^|/)NEXT-SESSION\.md$", re.I)),
    ("tracked-adws-dir", re.compile(r"(?:^|/)adws/", re.I)),
    ("tracked-env-file", re.compile(r"(?:^|/)\.env(?!\.sample$)(?:\.|$)", re.I)),
]

_FALLBACK_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "dist",
    "build",
    ".eggs",
    "adws",
    "specs",
    "requests",
    "app_docs",
    "archive",
    "evals",
    "ideas",
    "gallery",
}


def check(name: str, cond: bool) -> None:
    """Record a failed check. Raises instead when pytest is the runner.

    Matches the dual-runner convention in `tests/test_replays.py` so both
    `python tests/test_privacy_hygiene.py` and `pytest` fail loudly on any
    violation.
    """
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        FAILURES.append(name)
        if "PYTEST_CURRENT_TEST" in os.environ:
            raise AssertionError(name)


def _tracked_files() -> list[Path]:
    """Return git-tracked files under REPO_ROOT, falling back to a safe walk."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
        raw = proc.stdout.decode("utf-8", errors="surrogateescape")
        paths = [REPO_ROOT / entry for entry in raw.split("\0") if entry]
        return sorted(p for p in paths if p.is_file())
    except (OSError, subprocess.CalledProcessError):
        out: list[Path] = []
        for path in sorted(REPO_ROOT.rglob("*")):
            if any(part in _FALLBACK_SKIP_DIRS for part in path.parts):
                continue
            if path.is_file():
                out.append(path)
        return out


def scan_repo() -> tuple[list[str], list[str]]:
    """Return (path_violations, content_violations) across tracked files."""
    path_violations: list[str] = []
    content_violations: list[str] = []

    for path in _tracked_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        for label, rx in FORBIDDEN_PATHS:
            if rx.search(rel):
                path_violations.append(f"{rel} matched [{label}]")

        if path.resolve() == SELF_PATH:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        is_gitignore = rel == ".gitignore"
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx, allow_in_gitignore in FORBIDDEN_CONTENT:
                if is_gitignore and allow_in_gitignore:
                    continue
                if rx.search(line):
                    content_violations.append(f"{rel}:{lineno} matched [{label}]: {line.strip()[:120]}")

    return path_violations, content_violations


def test_tracked_files_privacy_hygiene() -> None:
    path_violations, content_violations = scan_repo()
    for v in path_violations:
        print(f"  VIOLATION (path): {v}")
    for v in content_violations:
        print(f"  VIOLATION (content): {v}")
    check("no forbidden files are tracked", not path_violations)
    check(
        "no forbidden paths, internal docs, employer terms, or tokens in tracked files",
        not content_violations,
    )


def test_privacy_hygiene_patterns_match_samples() -> None:
    """Guard against broken regexes by checking synthetic samples."""
    samples = {
        "local-claudeos-path": r"C:\claudeOS\Projects\foo",
        "local-os-path": r"C:\OS\Projects\foo",
        "local-projects-path": r"Projects\articlegenerator\bar",
        "factory-adws-ref": "see adws/run.py",
        "next-session-ref": "read NEXT-SESSION.md",
        "archive-md-ref": "see ARCHIVE.md",
        "state-md-ref": "update STATE.md",
        "employer-ckn-ref": "one CKN download away",
    }
    by_label = {label: rx for label, rx, _ in FORBIDDEN_CONTENT}
    for label, sample in samples.items():
        check(f"pattern [{label}] catches synthetic leak", bool(by_label[label].search(sample)))
    check(
        "pattern [local-claudeos-path] catches JSON-escaped path",
        bool(by_label["local-claudeos-path"].search(r"C:\\claudeOS\\Projects\\foo")),
    )
    check(
        "pattern [employer-ckn-ref] does not false-positive on 'acknowledgment'",
        by_label["employer-ckn-ref"].search("acknowledgment") is None,
    )


def main() -> int:
    FAILURES.clear()
    for fn in (
        test_tracked_files_privacy_hygiene,
        test_privacy_hygiene_patterns_match_samples,
    ):
        print(f"\n# {fn.__name__}")
        fn()
    print(f"\n{'FAILED: ' + ', '.join(FAILURES) if FAILURES else 'ALL PASS'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
