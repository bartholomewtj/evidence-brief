"""One real call to each seam. Opt-in: `python tests/live_smoke.py`.

The offline pytest suite fakes every transport, which is the right default —
but faking is exactly what makes provider drift undetectable, and every
production failure on record happened on this seam (issue #98). This is the
smallest thing that would have caught them: one cheap `generate_json` and
one `gather_evidence` query.

Costs a few cents of real credit and one request against the shared scholarly
quota, so it never runs in the default suite.

`python tests/live_smoke.py --agy` instead checks the Gemini-subscription
default, which only works on a machine signed in to `agy`. Google retires those
model names every few months and nothing else notices.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILURES: list[str] = []


def check(name: str, cond: bool) -> None:
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        FAILURES.append(name)


def agy_smoke() -> int:
    from articlegen import llm

    FAILURES.clear()
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    name = f"live: agy runs the default model ({llm.GEMINI_CLI_DEFAULT_MODEL})"
    try:
        out = llm.generate_json('Reply with {"answer": "ok"}.', schema, model=llm.GEMINI_CLI_PREFIX)
        check(name, isinstance(out.get("answer"), str))
    except Exception as exc:
        check(f"{name}: {exc}", False)
    return 1 if FAILURES else 0


def live_smoke() -> int:
    from articlegen import llm
    from articlegen.sources import gather_evidence

    FAILURES.clear()
    if not (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")):
        check("live: a key is available", False)
        return 1
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    try:
        out = llm.generate_json(
            'Reply with {"answer": "ok"} and nothing else.',
            schema,
            system="You return JSON matching the schema.",
            deep=False,
        )
        check(
            "live: the provider honours the schema",
            isinstance(out, dict) and isinstance(out.get("answer"), str),
        )
    except Exception as exc:
        check(f"live: generate_json succeeded ({type(exc).__name__}: {exc})", False)

    outcomes: list[dict] = []
    try:
        papers = gather_evidence(
            ["shift work sleep"],
            max_papers=3,
            per_query=3,
            topic="shift work sleep",
            outcomes=outcomes,
            use_cache=False,
        )
        check(
            f"live: at least one scholarly API answered ({len(papers)} papers)",
            any(not o["error"] for o in outcomes),
        )
        for outcome in outcomes:
            if outcome["error"]:
                print(f"     {outcome['source']}: {outcome['error']}")
    except Exception as exc:
        check(f"live: gather_evidence succeeded ({type(exc).__name__}: {exc})", False)

    print(f"\n{'FAILED: ' + ', '.join(FAILURES) if FAILURES else 'ALL PASS'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(agy_smoke() if "--agy" in sys.argv[1:] else live_smoke())
