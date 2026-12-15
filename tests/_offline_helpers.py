"""Shared helpers, fakes, and fixtures for the offline pytest suite."""

from __future__ import annotations

import contextlib
import html
import http.server
import os
import sys
import threading
from collections.abc import Iterator
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(name: str, cond: bool) -> None:
    """Assert a named condition cleanly under pytest."""
    assert cond, name


def html_escaped(value: str, haystack: str) -> bool:
    return html.escape(value) in haystack


class _FakeAnthropic:
    """Enough of the Anthropic SDK to drive `_anthropic_generate` offline.

    `_anthropic_generate` imports `anthropic` inside the function, so putting
    this in `sys.modules` is all it takes. Everything the real client is asked
    for is here: the constructor's `api_key`, `beta.messages.create`, the
    streaming context manager the deep path uses, and the kwargs of each call.
    """

    calls: list[dict[str, Any]] = []
    reply: Any = None  # the response object the next call returns
    keys: list[Any] = []  # api_key seen by each constructor

    class _Message:
        def __init__(
            self,
            stop_reason: str = "end_turn",
            text: str = '{"ok": true}',
            category: str | None = None,
        ) -> None:
            self.stop_reason = stop_reason
            self.content = [_FakeAnthropic._Block(text)] if text else []
            if category:
                self.stop_details = type("D", (), {"category": category})()

    class _Block:
        def __init__(self, text: str) -> None:
            self.type, self.text = "text", text

    class _Stream:
        def __enter__(self) -> _FakeAnthropic._Stream:
            return self

        def __exit__(self, *a: object) -> bool:
            return False

        def get_final_message(self) -> Any:
            return _FakeAnthropic.reply

    class _Messages:
        def create(self, **kwargs: Any) -> Any:
            _FakeAnthropic.calls.append(kwargs)
            return _FakeAnthropic.reply

        def stream(self, **kwargs: Any) -> _FakeAnthropic._Stream:
            _FakeAnthropic.calls.append(kwargs)
            return _FakeAnthropic._Stream()

    class Anthropic:
        def __init__(self, api_key: str | None = None) -> None:
            _FakeAnthropic.keys.append(api_key)
            self.beta = type("B", (), {"messages": _FakeAnthropic._Messages()})()

    @classmethod
    def install(cls, reply: Any) -> type[_FakeAnthropic]:
        cls.calls, cls.keys, cls.reply = [], [], reply
        sys.modules["anthropic"] = cls  # type: ignore[assignment]
        return cls


def _capture_openrouter(
    monkey_response: Any,
    model: str = "anthropic/claude-opus-5",
    deep: bool = False,
) -> list[dict[str, Any]]:
    """Run `_openrouter_generate` against a fake transport; return sent payloads."""
    import requests

    from articlegen import llm

    sent: list[dict[str, Any]] = []
    real_post = requests.post

    def fake_post(
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: Any = None,
    ) -> Any:
        sent.append(json)
        return monkey_response(len(sent), json)

    os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-test"
    try:
        requests.post = fake_post  # type: ignore[assignment]
        try:
            llm._openrouter_generate("p", {"type": "object"}, "sys", model, deep)
        except Exception:
            pass  # the caller asserts on what was sent, not on the result
    finally:
        requests.post = real_post
        os.environ.pop("OPENROUTER_API_KEY", None)
    return sent


class _FakeHTTP:
    def __init__(
        self,
        status: int = 200,
        body: Any = None,
        text: str = "",
    ) -> None:
        self.status_code = status
        self._body = (
            body
            if body is not None
            else {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"title": "t"}'},
                    }
                ]
            }
        )
        self.text = text or "{}"

    def json(self) -> Any:
        return self._body


def _sample_draft() -> tuple[dict[str, Any], list[Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    from articlegen.sources import Paper

    papers = [
        Paper(
            title=f"Study {i}",
            abstract="a",
            year=2000 + i,
            authors=[f"Ann A{'bcdef'[i - 1]}"],
            venue=f"Journal {i}",
            citation_count=100 * i,
            doi=f"10/{i}",
        )
        for i in range(1, 6)
    ]
    article = {
        "title": "Bright light therapy in schizophrenia",
        "abstract": "A summary paragraph of the evidence.",
        "keywords": ["schizophrenia", "light therapy"],
        "evidence_note": "Only one source is directly on schizophrenia [1].",
        "featured_study": {
            "source_index": 2,
            "why": "Best trial.",
            "method": "RCT, n=40.",
            "results": "Improved.",
        },
        "sections": [
            {"heading": "Introduction", "paragraphs": ["Claim [1] and [2]."]},
            {"heading": "Trial evidence", "paragraphs": ["More [2]."]},
            {"heading": "Conclusions", "paragraphs": ["Unresolved [1]."]},
        ],
        "key_points": ["Point [1]."],
        "glossary": [{"term": "Lux", "definition": "A unit of illuminance."}],
        "references": [1, 2, 3],
    }
    curation = {
        "relevance": {1: "direct", 2: "related", 3: "tangential"},
        "most_relevant_index": 2,
        "counts": {"direct": 1, "related": 1, "tangential": 1},
    }
    verification = {"unverified": ["-0.90", "4.91"], "misattributed": ["1.24"], "total": 6}
    # `databases` names the sources that actually answered. A real run always
    # records it; nothing is inferred when it is absent (see
    # test_methods_names_only_sources_that_answered).
    provenance = {
        "queries": ["light therapy schizophrenia"],
        "databases": ["Semantic Scholar Graph API", "OpenAlex"],
        "model": "test-model",
    }
    return article, papers, curation, verification, provenance


def _validate(instance: Any, schema: dict[str, Any], path: str = "") -> list[str]:
    """The slice of JSON Schema `_ARTICLE_SCHEMA` actually uses.

    A dependency for this would be a third one in a project with two, and the
    schema is deliberately plain: object, array, string, integer, required.
    """
    errors: list[str] = []
    kind = schema.get("type")
    types: dict[str, Any] = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }
    if kind in types and not isinstance(instance, types[kind]):
        return [f"{path or '<root>'}: expected {kind}, got {type(instance).__name__}"]
    if kind == "object":
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}.{key}: required, missing")
        for key, sub in (schema.get("properties") or {}).items():
            if key in instance:
                errors += _validate(instance[key], sub, f"{path}.{key}")
    elif kind == "array" and schema.get("items"):
        for i, item in enumerate(instance):
            errors += _validate(item, schema["items"], f"{path}[{i}]")
    return errors


@contextlib.contextmanager
def run_web_server(
    drafts_dir: str | None = None,
    stateless: bool = True,
) -> Iterator[str]:
    """Start `web.ArticleGenHandler` on an ephemeral localhost port and yield base URL."""
    from articlegen import web

    saved_dir = web.DRAFTS_DIR
    saved_stateless = web.STATELESS
    if drafts_dir is not None:
        web.DRAFTS_DIR = drafts_dir
    web.STATELESS = stateless
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), web.ArticleGenHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        web.DRAFTS_DIR = saved_dir
        web.STATELESS = saved_stateless
