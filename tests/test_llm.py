"""LLM provider routing, payload contracts, refusal fallbacks, and CLI wrappers."""

from __future__ import annotations

import json
import os
import sys

from _offline_helpers import _capture_openrouter, _FakeAnthropic, _FakeHTTP, check


def test_provider_resolution() -> None:
    for var in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER"):
        os.environ.pop(var, None)
    from articlegen.llm import (
        ANTHROPIC_DEFAULT_MODEL,
        OPENROUTER_DEFAULT_MODEL,
        resolve_provider,
    )

    check("no keys -> openrouter default", resolve_provider() == ("openrouter", OPENROUTER_DEFAULT_MODEL))
    os.environ["ANTHROPIC_API_KEY"] = "x"
    check("only anthropic -> anthropic", resolve_provider() == ("anthropic", ANTHROPIC_DEFAULT_MODEL))
    os.environ["OPENROUTER_API_KEY"] = "y"
    check("both keys -> openrouter wins", resolve_provider()[0] == "openrouter")
    check("claude-* model name forces anthropic", resolve_provider("claude-opus-5")[0] == "anthropic")
    check("superseded claude-* names still route", resolve_provider("claude-opus-4-8")[0] == "anthropic")
    # Groq is gone. A bare Groq-era name must fail loudly here rather than
    # reaching OpenRouter as a slug it has never heard of and 404ing seconds
    # later, which names neither the removed provider nor the fix.
    try:
        resolve_provider("llama-3.3-70b-versatile")
        bare_llama_raises = False
    except RuntimeError as exc:
        bare_llama_raises = "meta-llama/llama-3.3-70b-instruct" in str(exc)
    check("a bare Groq-era name errors and names the replacement", bare_llama_raises)
    check(
        "the resold llama slug is the supported route",
        resolve_provider("meta-llama/llama-3.3-70b-instruct")[0] == "openrouter",
    )
    os.environ["ARTICLEGEN_PROVIDER"] = "anthropic"
    check("provider override respected", resolve_provider()[0] == "anthropic")
    for var in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER"):
        os.environ.pop(var, None)


def test_per_request_api_key() -> None:
    """Keys must travel as arguments, never through the process environment.

    The web server is threaded; an env-var handoff lets one request's pipeline
    pick up another request's key several seconds later, and bill it.
    """
    for var in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER"):
        os.environ.pop(var, None)
    from articlegen.llm import resolve_provider

    check("sk-ant- key -> anthropic", resolve_provider(None, "sk-ant-abc")[0] == "anthropic")
    check("sk-or- key -> openrouter", resolve_provider(None, "sk-or-v1-abc")[0] == "openrouter")
    check(
        "explicit model still beats the key prefix",
        resolve_provider("claude-opus-5", "sk-or-v1-abc")[0] == "anthropic",
    )

    # The whole point: a passed key must not leak into the environment.
    import inspect

    from articlegen import ideas, llm, writer

    for fn in (
        llm.generate_json,
        ideas.generate_ideas,
        writer.plan_queries,
        writer.curate_sources,
        writer.write_briefing,
        writer.write_article,
        writer.revise_prose,
    ):
        check(f"{fn.__name__} accepts api_key", "api_key" in inspect.signature(fn).parameters)

    # Scan every source file in articlegen/ (including subpackages) to ensure no
    # module ever mutates os.environ, then verify behaviourally with fake transports.
    import pathlib as _pathlib
    import re as _re

    assign = _re.compile(r"os\.environ\s*(?:\[[^\]]*\]\s*=(?!=)|\.update\s*\(|\.setdefault\s*\()")
    pkg_dir = _pathlib.Path(llm.__file__).resolve().parent
    for py_file in sorted(pkg_dir.rglob("*.py")):
        hits = [
            line.strip()
            for line in py_file.read_text(encoding="utf-8").splitlines()
            if assign.search(line) and not line.strip().startswith("#")
        ]
        rel = py_file.relative_to(pkg_dir.parent).as_posix()
        check(f"{rel} never writes into os.environ", not hits)

    # And the real thing: run a call with a fake transport and prove the
    # environment is untouched, whatever the code happens to look like.
    import requests

    snapshot = dict(os.environ)
    real_post = requests.post
    saved_anthropic = sys.modules.get("anthropic")
    try:
        requests.post = lambda *a, **kw: _FakeHTTP()
        llm.generate_json(
            "p",
            {"type": "object"},
            model="anthropic/claude-opus-5",
            api_key="sk-or-v1-secret",
        )
        _FakeAnthropic.install(_FakeAnthropic._Message(text="{}"))
        llm.generate_json(
            "p",
            {"type": "object"},
            model="claude-fable-5",
            api_key="sk-ant-secret",
        )
    except Exception:
        pass
    finally:
        requests.post = real_post
        if saved_anthropic is not None:
            sys.modules["anthropic"] = saved_anthropic
        else:
            sys.modules.pop("anthropic", None)

    check("a per-call key never reaches the environment", dict(os.environ) == snapshot)
    for var in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY"):
        check(
            f"{var} is not set by a call that was given a key",
            os.environ.get(var) == snapshot.get(var),
        )

    seen_headers: list[dict] = []

    def _capture_headers(url, headers=None, json=None, timeout=None):
        seen_headers.append(dict(headers or {}))
        return _FakeHTTP()

    os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-env-fallback"
    try:
        requests.post = _capture_headers
        llm._openrouter_generate(
            "p", {"type": "object"}, "sys", "anthropic/claude-opus-5", False, api_key=None
        )
    finally:
        requests.post = real_post
        os.environ.pop("OPENROUTER_API_KEY", None)
    check(
        "openrouter key still falls back to the environment",
        bool(seen_headers) and seen_headers[0].get("Authorization") == "Bearer sk-or-v1-env-fallback",
    )


def test_anthropic_generate_behaviour() -> None:
    """The direct Anthropic path, exercised rather than grepped.

    Every production failure on record happened on the provider seam, and two
    of the three provider functions were covered only by reading their source
    (issue #98). A #77 (truncation) or #79 (refusal) class failure here would
    have passed a green run.
    """
    from articlegen import llm

    saved = sys.modules.get("anthropic")
    try:
        # -- happy path: the parsed object comes back, and the key is passed
        #    as an argument rather than reaching the environment ------------
        before = dict(os.environ)
        _FakeAnthropic.install(_FakeAnthropic._Message(text='{"title": "t"}'))
        out = llm._anthropic_generate(
            "p", {"type": "object"}, "sys", "claude-fable-5", False, api_key="sk-ant-test"
        )
        check("a good reply is parsed", out == {"title": "t"})
        check(
            "the key goes to the client, not the environment",
            _FakeAnthropic.keys == ["sk-ant-test"] and dict(os.environ) == before,
        )
        check(
            "the schema is pinned as structured output",
            _FakeAnthropic.calls[0]["output_config"]["format"]
            == {"type": "json_schema", "schema": {"type": "object"}},
        )
        check(
            "the system prompt is sent separately from the user prompt",
            _FakeAnthropic.calls[0]["system"] == "sys"
            and _FakeAnthropic.calls[0]["messages"][0]["content"] == "p",
        )

        # -- refusal (#79). This arrives as a normal 200 with no text block,
        #    so without the explicit check it surfaced as a bare StopIteration.
        _FakeAnthropic.install(_FakeAnthropic._Message(stop_reason="refusal", text="", category="bio"))
        try:
            llm._anthropic_generate("p", {}, None, "claude-opus-5", False)
            refusal_msg = ""
        except RuntimeError as exc:
            refusal_msg = str(exc)
        check("a refusal raises rather than dying on StopIteration", "declined this request" in refusal_msg)
        check(
            "and names the category and a model without the classifier",
            "bio" in refusal_msg and "claude-sonnet-5" in refusal_msg,
        )

        # -- truncation (#77). A truncated reply is invalid JSON, not a short
        #    one, so it must be named here rather than surfacing as a parse
        #    error nowhere near its cause.
        _FakeAnthropic.install(_FakeAnthropic._Message(stop_reason="max_tokens", text='{"title": "unfinis'))
        try:
            llm._anthropic_generate("p", {}, None, "claude-fable-5", False)
            truncation_msg = ""
        except RuntimeError as exc:
            truncation_msg = str(exc)
        check("truncation is reported as truncation, not as bad JSON", "output limit" in truncation_msg)

        # -- an empty reply with an unremarkable stop_reason ----------------
        _FakeAnthropic.install(_FakeAnthropic._Message(text=""))
        try:
            llm._anthropic_generate("p", {}, None, "claude-fable-5", False)
            empty_msg = ""
        except RuntimeError as exc:
            empty_msg = str(exc)
        check("an empty reply names the stop reason", "stop_reason=end_turn" in empty_msg)

        # -- malformed JSON from a model that claims to have finished -------
        _FakeAnthropic.install(_FakeAnthropic._Message(text="Here is your article!"))
        try:
            llm._anthropic_generate("p", {}, None, "claude-fable-5", False)
            malformed = False
        except json.JSONDecodeError:
            malformed = True
        except RuntimeError:
            malformed = True
        check("prose where JSON was demanded fails loudly", malformed)

        # -- the deep path uses the streaming API, and reserves more room ---
        _FakeAnthropic.install(_FakeAnthropic._Message(text="{}"))
        llm._anthropic_generate("p", {}, None, "claude-opus-5", True)
        deep_kwargs = _FakeAnthropic.calls[0]
        check("the deep call reserves more than the shallow one", deep_kwargs["max_tokens"] > 16000)
        check("and asks for adaptive thinking", deep_kwargs["thinking"] == {"type": "adaptive"})
        # Opus/Fable opt into the server-side refusal fallback by model prefix;
        # older models reject the beta outright.
        check("a fallback-eligible model carries the beta", deep_kwargs.get("fallbacks") == "default")
        _FakeAnthropic.install(_FakeAnthropic._Message(text="{}"))
        llm._anthropic_generate("p", {}, None, "claude-haiku-4-5", False)
        check("an older model does not", "fallbacks" not in _FakeAnthropic.calls[0])
    finally:
        if saved is not None:
            sys.modules["anthropic"] = saved
        else:
            sys.modules.pop("anthropic", None)


def test_openrouter_request_is_asserted_on_the_payload() -> None:
    """Assert on what goes over the wire, not on the text of the function.

    `'"type": "json_schema"' in src` passes if the string sits in a comment or
    a dead branch, and breaks on a harmless refactor. These were the guards on
    the seam where #77, #79 and #81 all happened (issue #98).
    """
    from articlegen import llm

    sent = _capture_openrouter(lambda n, payload: _FakeHTTP())
    check("exactly one request when it succeeds", len(sent) == 1)
    payload = sent[0]
    check("structured output is demanded", payload["response_format"]["type"] == "json_schema")
    check("in strict mode", payload["response_format"]["json_schema"]["strict"] is True)
    check(
        "and the schema travels with it",
        payload["response_format"]["json_schema"]["schema"] == {"type": "object"},
    )
    # `require_parameters` filters on what a provider *advertises*, and the
    # advertisement can be wrong — OpenRouter listed an Azure endpoint as
    # supporting structured outputs and it returned 400 (#81).
    check(
        "providers that ignore response_format are filtered out",
        payload["provider"]["require_parameters"] is True,
    )
    check("Anthropic slugs prefer Anthropic's own endpoint", payload["provider"]["order"][0] == "anthropic")
    check(
        "with Google Vertex as the only fallback (passes ZDR)",
        payload["provider"]["only"] == ["anthropic", "google-vertex"],
    )
    check("no reasoning effort is sent by default", "reasoning" not in payload)
    os.environ["ARTICLEGEN_OPENROUTER_EFFORT"] = "high"
    try:
        hyd = _capture_openrouter(lambda n, payload: _FakeHTTP(), model="google/gemini-4-hydrogen")[0]
    finally:
        os.environ.pop("ARTICLEGEN_OPENROUTER_EFFORT", None)
    check("an explicit effort is sent as reasoning.effort", hyd.get("reasoning") == {"effort": "high"})
    check("and gets the reasoning output budget", hyd["max_tokens"] == llm.OPENROUTER_REASONING_OUTPUT)

    llama = _capture_openrouter(lambda n, payload: _FakeHTTP(), model="meta-llama/llama-3.3-70b-instruct")
    check("other vendors keep open routing", "only" not in llama[0]["provider"])

    # A reasoning model exposes no `temperature`, and `require_parameters`
    # demands every sent parameter — so sending it 404s with "No endpoints
    # found". The retry must drop temperature and keep the routing: giving up
    # `provider` instead would reach an endpoint that answers in prose.
    def temperature_404(n, payload):
        if n == 1:
            return _FakeHTTP(status=404, text="No endpoints found matching temperature")
        return _FakeHTTP()

    retried = _capture_openrouter(temperature_404)
    check("a temperature 404 is retried", len(retried) == 2)
    check("the retry drops temperature", "temperature" not in retried[1])
    check("and keeps the provider routing", retried[1]["provider"] == retried[0]["provider"])
    check("and keeps the schema", "response_format" in retried[1])

    # A refusal can arrive mid-reply with partial content. That fragment is
    # discarded, or it resurfaces as "invalid JSON" pointing at the model's own
    # half-written sentence (#79).
    def refusal_then_ok(n, payload):
        if n == 1:
            return _FakeHTTP(
                body={
                    "choices": [
                        {
                            "finish_reason": "content_filter",
                            "native_finish_reason": "refusal",
                            "message": {"content": '{"title": "I cannot'},
                        }
                    ]
                }
            )
        return _FakeHTTP()

    fell_back = _capture_openrouter(refusal_then_ok)
    check("a refusal is retried on the fallback model", len(fell_back) == 2)
    check(
        "and the fallback is a model without elevated classifiers",
        fell_back[1]["model"] == llm.OPENROUTER_REFUSAL_FALLBACK,
    )

    # The failure messages, taken from the failures rather than from the
    # source. Telling them apart is the whole value: topping up credit does
    # nothing about a per-key spending cap, and they are different pages.
    def raised(response_factory) -> str:
        import requests

        real_post = requests.post
        os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-test"
        try:
            requests.post = lambda *a, **kw: response_factory()
            try:
                llm._openrouter_generate("p", {"type": "object"}, None, "anthropic/claude-opus-5", False)
            except Exception as exc:
                return str(exc)
            return ""
        finally:
            requests.post = real_post
            os.environ.pop("OPENROUTER_API_KEY", None)

    credit = raised(lambda: _FakeHTTP(status=402, text="insufficient credit"))
    check("running out of credit is named", "402" in credit or "credit" in credit.lower())
    cap = raised(lambda: _FakeHTTP(status=403, text="key spending limit exceeded"))
    check("a per-key spending cap is named separately from spent credit", "limit" in cap.lower())
    check("and the two messages differ", credit != cap and cap != "")
    # A 200 can still carry an error body, which is why the status code is not
    # the only thing checked.
    body_error = raised(lambda: _FakeHTTP(body={"error": {"message": "upstream exploded"}}))
    check("an error body behind a 200 is still an error", body_error != "")
    truncated = raised(
        lambda: _FakeHTTP(
            body={"choices": [{"finish_reason": "length", "message": {"content": '{"title": "unfinis'}}]}
        )
    )
    check(
        "a truncated reply names the ceiling, not the JSON",
        "output limit" in truncated.lower() or "max_tokens" in truncated.lower(),
    )


def test_every_provider_reports_what_it_sent() -> None:
    """Reported input has to be comparable against what was actually sent.

    This pairing is what answered #116. The revision call's input looked
    unexplainable for as long as the log printed what was charged and never
    what was sent, so the comparison meant re-deriving the prompt by hand — and
    the figure it got re-derived against left out the SOURCES block entirely.
    Once both were on the same line, reported input turned out to be a fixed
    floor plus the prompt counted once (`docs/decisions.md`).

    Keep the pair logged. The measurement is only repeatable while it is there.
    """
    import contextlib
    import io
    import shutil
    import subprocess

    import requests

    from articlegen import llm

    check("a prompt's size is reported in both units", llm._prompt_size("x" * 4000) == "chars=4000 ~tok=1000")

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    # 1. OpenRouter: logs shared prefix, charged prompt_tokens, and sent[...] size.
    real_post = requests.post
    or_err = io.StringIO()
    try:
        requests.post = lambda *a, **kw: _FakeHTTP(
            body={
                "usage": {"prompt_tokens": 123, "completion_tokens": 45},
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            }
        )
        with contextlib.redirect_stderr(or_err):
            llm._openrouter_generate(
                "hello world",
                schema,
                "sys",
                "anthropic/claude-opus-5",
                False,
                api_key="sk-or-v1-test",
            )
    finally:
        requests.post = real_post
    or_log = or_err.getvalue()
    check(
        "_openrouter_generate logs what it sent beside what it was charged",
        "sent[chars=" in or_log and "~tok=" in or_log,
    )
    check("_openrouter_generate uses the shared log prefix", "[articlegen] openrouter " in or_log)
    check("the metered path reports its input count too", "in=123" in or_log)

    # 2. Claude CLI and Gemini CLI: exercise subprocess wrappers and check stderr.
    real_which = shutil.which
    real_run = subprocess.run
    cl_err = io.StringIO()
    gm_err = io.StringIO()
    try:
        shutil.which = lambda cmd: f"/fake/{cmd}"

        def _fake_claude_run(*a, **kw):
            return subprocess.CompletedProcess(
                a[0],
                0,
                stdout=json.dumps(
                    {
                        "result": '{"ok": true}',
                        "usage": {"input_tokens": 11, "output_tokens": 7},
                    }
                ),
                stderr="",
            )

        subprocess.run = _fake_claude_run
        with contextlib.redirect_stderr(cl_err):
            llm._claude_cli_generate("hello world", schema, "sys", "sonnet")

        def _fake_gemini_run(*a, **kw):
            return subprocess.CompletedProcess(
                a[0],
                0,
                stdout=json.dumps(
                    {
                        "status": "SUCCESS",
                        "response": '{"ok": true}',
                        "stats": {
                            "models": {
                                "gemini-helium-high": {
                                    "tokens": {"prompt": 13, "candidates": 5, "cached": 0, "thoughts": 0},
                                    "api": {"totalRequests": 1},
                                }
                            }
                        },
                    }
                ),
                stderr="",
            )

        subprocess.run = _fake_gemini_run
        with contextlib.redirect_stderr(gm_err):
            llm._gemini_cli_generate("hello world", schema, "sys", "gemini-helium-high")
    finally:
        shutil.which = real_which
        subprocess.run = real_run

    cl_log = cl_err.getvalue()
    gm_log = gm_err.getvalue()
    check(
        "_claude_cli_generate logs what it sent beside what it was charged",
        "sent[chars=" in cl_log and "~tok=" in cl_log,
    )
    check("_claude_cli_generate uses the shared log prefix", "[articlegen] claude-cli " in cl_log)
    check(
        "_gemini_cli_generate logs what it sent beside what it was charged",
        "sent[chars=" in gm_log and "~tok=" in gm_log,
    )
    check("_gemini_cli_generate uses the shared log prefix", "[articlegen] gemini-cli " in gm_log)
    check("the gemini path reports the schema it also exposes", f"schema={len(json.dumps(schema))}" in gm_log)


def test_output_ceilings_follow_the_default_model() -> None:
    """The ceiling must be right for the model actually in use.

    #77 happened because #74 repointed the default without resizing the
    ceiling, and the test pinned named models rather than the default — so it
    stayed green while live requests truncated (issue #98).
    """
    from articlegen import llm

    default = llm.OPENROUTER_DEFAULT_MODEL
    fallback = llm.OPENROUTER_REFUSAL_FALLBACK
    for name, model in (("default", default), ("refusal fallback", fallback)):
        deep = llm._openrouter_max_tokens(model, True)
        shallow = llm._openrouter_max_tokens(model, False)
        # Whatever the default becomes, it is a reasoning model unless someone
        # deliberately changes that, and reasoning is spent from this budget.
        check(
            f"the {name} model gets the reasoning-sized ceiling",
            deep == llm.OPENROUTER_REASONING_DEEP_OUTPUT and shallow == llm.OPENROUTER_REASONING_OUTPUT,
        )
        check(f"and the deep call gets more room than the shallow one ({name})", deep > shallow)

    # The published per-vendor maxima. Raising a ceiling past one trades a
    # truncation bug for a rejected request.
    ANTHROPIC_CEILING, LLAMA_CEILING = 128_000, 16_384
    llama = "meta-llama/llama-3.3-70b-instruct"
    for deep in (False, True):
        check(
            f"the default stays inside its vendor limit (deep={deep})",
            llm._openrouter_max_tokens(default, deep) <= ANTHROPIC_CEILING,
        )
        check(
            f"Llama stays inside its own limit (deep={deep})",
            llm._openrouter_max_tokens(llama, deep) <= LLAMA_CEILING,
        )
        check(
            f"a thinking model gets more room than one that doesn't (deep={deep})",
            llm._openrouter_max_tokens(default, deep) > llm._openrouter_max_tokens(llama, deep),
        )
    check(
        "the shallow ceiling matches what the direct Anthropic path reserves",
        llm._openrouter_max_tokens(default, False) == 16000,
    )
    check(
        "an unrecognised vendor keeps the conservative pair",
        llm._openrouter_max_tokens("mistralai/mistral-large", False)
        == llm._openrouter_max_tokens(llama, False),
    )


def test_openrouter_routing() -> None:
    """OpenRouter is the default provider — it must not steal the other
    providers' traffic, and must not hand their own model ids back to them
    prefixed.

    The slash is the whole discriminator: OpenRouter re-sells Claude as
    `anthropic/claude-sonnet-5`, which routed to Anthropic's SDK would 404.
    """
    for var in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER"):
        os.environ.pop(var, None)
    from articlegen.llm import OPENROUTER_DEFAULT_MODEL, resolve_provider

    check(
        "vendor/model slug -> openrouter",
        resolve_provider("meta-llama/llama-3.3-70b-instruct")[0] == "openrouter",
    )
    check(
        "a resold claude slug stays on openrouter",
        resolve_provider("anthropic/claude-sonnet-5")[0] == "openrouter",
    )
    check(
        "and keeps the slug as given",
        resolve_provider("anthropic/claude-sonnet-5")[1] == "anthropic/claude-sonnet-5",
    )
    check(
        "bare claude name still goes direct to anthropic", resolve_provider("claude-opus-5")[0] == "anthropic"
    )

    os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-x"
    check("openrouter key alone selects it", resolve_provider()[0] == "openrouter")
    check("and supplies its default model", resolve_provider()[1] == OPENROUTER_DEFAULT_MODEL)
    os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
    check("openrouter wins when both keys are set", resolve_provider()[0] == "openrouter")
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ["ARTICLEGEN_PROVIDER"] = "openrouter"
    check("provider override accepts openrouter", resolve_provider()[0] == "openrouter")

    for var in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER"):
        os.environ.pop(var, None)


def test_openrouter_refusal_falls_back() -> None:
    """A safety classifier decline must retry elsewhere, not surface as bad JSON.

    OpenRouter cannot pass Anthropic's server-side `fallbacks` parameter, so the
    protection the direct path gets from #45 has to be re-implemented here. The
    trigger is real: Fable declined a circadian-biology topic mid-reply, and
    because the refusal went unrecognised the caller saw a JSON parse error
    pointing at the fragment it had already written (issue #79).
    """
    from articlegen import llm

    calls: list[str] = []
    refuse_everything = False

    class _Resp:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_post(url, headers=None, json=None, timeout=None):
        model = json["model"]
        calls.append(model)
        if refuse_everything or model != llm.OPENROUTER_REFUSAL_FALLBACK:
            # Mid-reply decline: partial content, normalised to content_filter.
            return _Resp(
                {
                    "choices": [
                        {
                            "finish_reason": "content_filter",
                            "native_finish_reason": "refusal",
                            "message": {"content": '{"ideas": [{"title": "Circadian'},
                        }
                    ]
                }
            )
        return _Resp(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"ideas": []}'},
                    }
                ]
            }
        )

    import requests

    original = requests.post
    requests.post = _fake_post
    try:
        out = llm._openrouter_generate(
            "p", {"type": "object"}, None, llm.OPENROUTER_DEFAULT_MODEL, False, "sk-or-v1-x"
        )
        check(
            "a refusal is retried on the fallback model",
            calls == [llm.OPENROUTER_DEFAULT_MODEL, llm.OPENROUTER_REFUSAL_FALLBACK],
        )
        check(
            "the fallback is not itself an elevated-classifier model",
            llm.OPENROUTER_REFUSAL_FALLBACK != llm.OPENROUTER_DEFAULT_MODEL,
        )
        check("and the fallback's answer is what comes back", out == {"ideas": []})

        # When nothing will serve it, the partial fragment must still never reach
        # the caller: it parses as broken JSON, which is the confusing failure
        # this whole check replaces.
        refuse_everything = True
        calls.clear()
        raised = ""
        try:
            llm._openrouter_generate(
                "p", {"type": "object"}, None, llm.OPENROUTER_DEFAULT_MODEL, False, "sk-or-v1-x"
            )
        except RuntimeError as exc:
            raised = str(exc)
        check(
            "a refusal by the fallback too is a clear error, not a parse error",
            "declined this request on safety grounds" in raised and "invalid JSON" not in raised,
        )
        check(
            "and the retry happens once, never in a loop",
            calls == [llm.OPENROUTER_DEFAULT_MODEL, llm.OPENROUTER_REFUSAL_FALLBACK],
        )
    finally:
        requests.post = original


def test_refusal_fallbacks() -> None:
    """Opus 5's safety classifiers can decline a clinical topic outright.

    The server-side fallback re-runs a declined request on Anthropic's
    recommended substitute model inside the same call, so a false positive
    doesn't cost the whole run (issue #45). Models without those classifiers
    reject the parameter, so it must only be attached where they fire.
    """
    from articlegen import llm

    kwargs = llm._refusal_fallback_kwargs("claude-opus-5")
    check("opus 5 opts into the server-side fallback", kwargs.get("fallbacks") == "default")
    check("and sends the matching beta header", kwargs.get("betas") == [llm._REFUSAL_FALLBACK_BETA])
    check("fable gets the fallback too", "fallbacks" in llm._refusal_fallback_kwargs("claude-fable-5"))
    check("opus 4.8 does not take the parameter", llm._refusal_fallback_kwargs("claude-opus-4-8") == {})
    check("haiku does not either", llm._refusal_fallback_kwargs("claude-haiku-4-5") == {})

    saved_anthropic = sys.modules.get("anthropic")
    try:
        # _FakeAnthropic exposes only `client.beta.messages` (no `client.messages`),
        # so invoking both shallow and deep paths proves both use the beta endpoint
        # and attach the refusal fallback kwargs.
        fake = _FakeAnthropic.install(_FakeAnthropic._Message(text='{"ok": true}'))
        llm._anthropic_generate(
            "p", {"type": "object"}, "sys", "claude-opus-5", deep=False, api_key="sk-ant-test"
        )
        llm._anthropic_generate(
            "p", {"type": "object"}, "sys", "claude-opus-5", deep=True, api_key="sk-ant-test"
        )
        check("anthropic calls go through the beta endpoint", len(fake.calls) == 2)
        check(
            "both call paths attach the fallback kwargs",
            all(
                call.get("fallbacks") == "default" and call.get("betas") == [llm._REFUSAL_FALLBACK_BETA]
                for call in fake.calls
            ),
        )
    finally:
        if saved_anthropic is not None:
            sys.modules["anthropic"] = saved_anthropic
        else:
            sys.modules.pop("anthropic", None)


def test_claude_cli_provider() -> None:
    """Drafting on a Claude subscription, which issues no API key.

    The invariant worth pinning is that this provider stays opt-in. It answers
    as whoever is signed into the CLI on the machine, so auto-selecting it on a
    threaded server would answer every visitor's request from the host's own
    seat — and no deployment host has a `claude` binary anyway.
    """
    import json as _json

    from articlegen import llm, web

    saved = {v: os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER")}
    try:
        for v in saved:
            os.environ.pop(v, None)

        check(
            "cli: prefix routes to the CLI, stripped to the alias",
            llm.resolve_provider("cli:sonnet") == ("claude-cli", "sonnet"),
        )
        check(
            "a bare cli: takes the default model",
            llm.resolve_provider("cli:") == ("claude-cli", llm.CLAUDE_CLI_DEFAULT_MODEL),
        )
        check(
            "ARTICLEGEN_PROVIDER can select it",
            (os.environ.update({"ARTICLEGEN_PROVIDER": "claude-cli"}) or llm.resolve_provider())
            == ("claude-cli", llm.CLAUDE_CLI_DEFAULT_MODEL),
        )
        os.environ.pop("ARTICLEGEN_PROVIDER")

        # The point of the whole guard: nothing about the environment should
        # ever land a caller here by accident.
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
        check("a present Anthropic key does not select the CLI", llm.resolve_provider()[0] == "anthropic")
        os.environ.pop("ANTHROPIC_API_KEY")
        check(
            "no keys at all still falls back to OpenRouter, not the CLI",
            llm.resolve_provider()[0] == "openrouter",
        )
        check(
            "an sk-ant- key routes to the API, never the subscription",
            llm.resolve_provider(api_key="sk-ant-x")[0] == "anthropic",
        )

        check(
            "the CLI model is not offered to the web app",
            llm.CLAUDE_CLI_DEFAULT_MODEL not in web.ALLOWED_MODELS
            and not any(m.startswith(llm.CLAUDE_CLI_PREFIX) for m in web.ALLOWED_MODELS),
        )
        check(
            "the web app drops a cli: model rather than honouring it",
            web._requested_model({"model": "cli:opus"}) is None,
        )

        # -- the subprocess contract -------------------------------------
        captured = {}

        class FakeProc:
            returncode = 0
            stderr = ""
            stdout = _json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "duration_ms": 1200,
                    "usage": {"input_tokens": 3, "output_tokens": 9},
                    "result": '```json\n{"ok": true}\n```',
                }
            )

        def fake_run(args, **kwargs):
            captured["args"], captured["kwargs"] = args, kwargs
            return FakeProc()

        import subprocess

        real_run, real_which = subprocess.run, __import__("shutil").which
        try:
            subprocess.run = fake_run
            __import__("shutil").which = lambda name: "/fake/claude"
            out = llm.generate_json("PROMPT", {"type": "object"}, system="SYS", model="cli:sonnet", deep=True)
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        args = captured["args"]
        check("fenced JSON from the CLI is still parsed", out == {"ok": True})
        check("the alias is passed, not the cli: name", "sonnet" in args and "cli:sonnet" not in args)
        check(
            "effort is set high, since subscription time is not per-token",
            args[args.index("--effort") + 1] == llm.CLAUDE_CLI_EFFORT,
        )
        check(
            "the schema and the caller's system text ride on stdin, not in argv",
            "JSON Schema:" in captured["kwargs"]["input"]
            and "SYS" in captured["kwargs"]["input"]
            and "JSON Schema:" not in " ".join(args)
            and "SYS" not in " ".join(args),
        )
        # `claude` is a .cmd shim on Windows, so cmd.exe builds the command
        # line and its ceiling is 8,191 characters, not the 32,767 of a native
        # CreateProcess. _WRITER_SYSTEM (8,168) plus the article schema (3,102)
        # busted it at the article stage, four calls into a run. Nothing that
        # scales with the article, the schema or the sources may go in argv.
        check("argv stays small enough for the cmd.exe 8,191-char ceiling", len(" ".join(args)) < 2000)
        check(
            "MCP servers are suppressed, a measured 10x prompt-token tax",
            "--strict-mcp-config" in args and args[args.index("--mcp-config") + 1] == '{"mcpServers":{}}',
        )
        check("no tools, so the model answers instead of working", args[args.index("--tools") + 1] == "")
        check(
            "the prompt goes on stdin, never in argv",
            "PROMPT" in captured["kwargs"]["input"] and "PROMPT" not in " ".join(args),
        )
        check(
            "the format demand is last, after the sources, not only up front",
            captured["kwargs"]["input"].rstrip().endswith("no YAML."),
        )
        check(
            "argv still carries the JSON-only contract",
            "one JSON object" in args[args.index("--system-prompt") + 1],
        )
        check(
            "it runs outside the repo, so no CLAUDE.md is auto-discovered",
            captured["kwargs"]["cwd"] and "articlegen" not in captured["kwargs"]["cwd"],
        )

        # -- prose replies ------------------------------------------------
        # The failure this provider actually has. The API paths are given a
        # response_format and cannot return prose; the first real call here
        # answered a JSON-schema prompt in YAML and cost the whole run at the
        # first of eight stages.
        check(
            "a JSON object is recovered from a reply wrapped in prose",
            llm._extract_json_object('Sure!\n```json\n{"a": {"b": 1}}\n```\nHope that helps')
            == '{"a": {"b": 1}}',
        )
        check(
            "braces and escaped quotes inside strings do not end the object",
            llm._extract_json_object('{"a": "has } and \\" quote"} trailing')
            == '{"a": "has } and \\" quote"}',
        )
        check(
            "a reply with no object at all is passed through untouched",
            llm._extract_json_object("core_entity: safety planning") == "core_entity: safety planning",
        )

        # -- deterministic repair (#147) ---------------------------------------
        # 3 of 5 write_article calls on cli:opus returned non-JSON at least once,
        # and one run died after its retry on "Expecting ',' delimiter: line 1
        # column 4942" — a complete article object one comma short.
        check(
            "a missing comma between two values is repaired",
            llm._repair_json('{"a": "one" "b": "two"}') == {"a": "one", "b": "two"},
        )
        check(
            "and the same slip between two objects in an array",
            llm._repair_json('{"sections": [{"heading": "H1"} {"heading": "H2"}]}')
            == {"sections": [{"heading": "H1"}, {"heading": "H2"}]},
        )
        check(
            "a trailing comma before } or ] is dropped",
            llm._repair_json('{"a": [1, 2,], "b": 3,}') == {"a": [1, 2], "b": 3},
        )
        check(
            "a bare newline inside a string is escaped",
            llm._repair_json('{"a": "line one\nline two"}') == {"a": "line one\nline two"},
        )
        # The acceptance rule is parses AND dict. This repairs into valid JSON
        # that no caller of generate_json can use.
        check("a repair that yields a list is refused", llm._repair_json("[1, 2,]") is None)
        # A refusal is prose. There is nothing in it to salvage, and inventing a
        # dict from an apology would hand the pipeline a fake article.
        check(
            "a refusal does not repair into anything",
            llm._repair_json("I'm sorry, I can't help with that.") is None,
        )
        check(
            "neither does a YAML reply",
            llm._repair_json("core_entity: safety planning\nqueries:\n  - a") is None,
        )
        # The pass is a no-op on anything that already parses: in valid JSON a
        # value is only ever followed by , : } ] or the end.
        _valid = '{"a": "x, y", "b": [1, 2], "c": {"d": "has } and \\" quote"}}'
        check("valid JSON passes through the repair untouched", llm._repair_json_text(_valid) == _valid)

        near_miss_calls = []

        def near_miss_proc(args_, **kwargs):
            near_miss_calls.append(kwargs["input"])

            class P:
                returncode, stderr = 0, ""
                stdout = _json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": False,
                        "usage": {},
                        "duration_ms": 1,
                        "result": '{"article": "body" "title": "T"}',
                    }
                )

            return P()

        try:
            subprocess.run = near_miss_proc
            __import__("shutil").which = lambda name: "/fake/claude"
            out = llm.generate_json("P", {"type": "object"}, model="cli:sonnet")
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        check(
            "a near-miss reply is repaired on the first call, no retry spent",
            out == {"article": "body", "title": "T"} and len(near_miss_calls) == 1,
        )

        unfixable_calls = []

        def unfixable_proc(args_, **kwargs):
            unfixable_calls.append(kwargs["input"])

            class P:
                returncode, stderr = 0, ""
                stdout = _json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": False,
                        "usage": {},
                        "duration_ms": 1,
                        "result": "Just plain conversational prose with no JSON at all.",
                    }
                )

            return P()

        try:
            subprocess.run = unfixable_proc
            __import__("shutil").which = lambda name: "/fake/claude"
            llm.generate_json("P", {"type": "object"}, model="cli:sonnet")
            check("an unfixable reply raises after two calls", False)
        except RuntimeError as exc:
            check(
                "an unfixable reply raises after two calls", len(unfixable_calls) == 2 and "twice" in str(exc)
            )
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        calls = []

        def yaml_then_json(args_, **kwargs):
            calls.append(kwargs["input"])

            class P:
                returncode, stderr = 0, ""
                stdout = _json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": False,
                        "usage": {},
                        "duration_ms": 1,
                        "result": (
                            "core_entity: safety planning\nqueries:\n  - a"
                            if len(calls) == 1
                            else '{"recovered": true}'
                        ),
                    }
                )

            return P()

        try:
            subprocess.run = yaml_then_json
            __import__("shutil").which = lambda name: "/fake/claude"
            out = llm.generate_json("P", {"type": "object"}, model="cli:sonnet")
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        check(
            "a YAML reply is retried rather than losing the run",
            out == {"recovered": True} and len(calls) == 2,
        )
        check(
            "the retry tells the model its last reply was unusable",
            "was not valid JSON" in calls[1] and "P" in calls[1],
        )
        check("the retry is not infinite", len(calls) == 2)

        # A refusal is a successful invocation carrying an apology. It has to
        # fail here, not later as "invalid JSON" pointing at that apology.
        class RefusedProc(FakeProc):
            stdout = _json.dumps(
                {
                    "type": "result",
                    "subtype": "error_during_execution",
                    "is_error": True,
                    "result": "I can't help with that.",
                }
            )

        try:
            subprocess.run = lambda args, **kw: RefusedProc()
            __import__("shutil").which = lambda name: "/fake/claude"
            llm.generate_json("P", {"type": "object"}, model="cli:opus")
            check("a refusal raises rather than parsing as JSON", False)
        except RuntimeError as exc:
            check("a refusal raises rather than parsing as JSON", "error_during_execution" in str(exc))
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        try:
            __import__("shutil").which = lambda name: None
            llm.generate_json("P", {"type": "object"}, model="cli:opus")
            check("a missing binary names the fix", False)
        except RuntimeError as exc:
            check("a missing binary names the fix", "not on PATH" in str(exc))
        finally:
            __import__("shutil").which = real_which
    finally:
        for var, val in saved.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val


def test_gemini_cli_provider() -> None:
    """Drafting on a Gemini subscription, through the Antigravity CLI.

    Same opt-in invariant as `claude-cli`: it answers as whoever is signed in
    on this machine, so nothing about the environment may select it and the web
    app must never offer it.

    The transport is what needs pinning. `agy` ignores stdin, and the article
    prompt runs to ~95,000 characters against a 32,767-character Windows
    command line, so the prompt is handed over as an inlined `@file` reference
    and only small fixed flags go in argv. It does enforce the schema, which
    the Claude CLI cannot, so the parsed object comes straight out of the
    envelope.
    """
    import json as _json

    from articlegen import llm, web

    saved = {v: os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "ARTICLEGEN_PROVIDER")}
    try:
        for v in saved:
            os.environ.pop(v, None)

        check(
            "agy: prefix routes to the Antigravity CLI, stripped to the model",
            llm.resolve_provider("agy:gemini-3.1-pro-high") == ("gemini-cli", "gemini-3.1-pro-high"),
        )
        check(
            "a bare agy: takes the default model",
            llm.resolve_provider("agy:") == ("gemini-cli", llm.GEMINI_CLI_DEFAULT_MODEL),
        )
        check(
            "no keys at all still falls back to OpenRouter, not the CLI",
            llm.resolve_provider()[0] == "openrouter",
        )
        check(
            "the CLI model is not offered to the web app",
            llm.GEMINI_CLI_DEFAULT_MODEL not in web.ALLOWED_MODELS
            and not any(m.startswith(llm.GEMINI_CLI_PREFIX) for m in web.ALLOWED_MODELS),
        )
        check(
            "the web app drops an agy: model rather than honouring it",
            web._requested_model({"model": "agy:gemini-helium-high"}) is None,
        )

        # -- the subprocess contract -------------------------------------
        captured = {}

        def fake_run(args, **kwargs):
            captured["args"], captured["kwargs"] = args, kwargs
            # Read back what was written into the scratch directory before the
            # TemporaryDirectory that holds it is torn down.
            prompt_path = args[args.index("-p") + 1].lstrip("@")
            captured["prompt"] = open(prompt_path, encoding="utf-8").read()
            captured["schema"] = _json.load(open(args[args.index("--json-schema") + 1], encoding="utf-8"))

            class P:
                returncode, stderr = 0, ""
                stdout = _json.dumps(
                    {
                        "status": "SUCCESS",
                        "duration_seconds": 1.5,
                        "usage": {"input_tokens": 3, "output_tokens": 9},
                        "response": '{"ok": true}',
                        "structured_output": {"ok": True},
                    }
                )

            return P()

        import subprocess

        real_run, real_which = subprocess.run, __import__("shutil").which
        try:
            subprocess.run = fake_run
            __import__("shutil").which = lambda name: "/fake/agy"
            out = llm.generate_json(
                "PROMPT", {"type": "object"}, system="SYS", model="agy:gemini-helium-high", deep=True
            )
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        args = captured["args"]
        check("the enforced structured output is used directly", out == {"ok": True})
        check(
            "the model name is passed without the agy: prefix",
            args[args.index("--model") + 1] == "gemini-helium-high",
        )

        check("the schema is enforced, not merely requested", captured["schema"] == {"type": "object"})
        # The whole reason for the file: argv cannot carry the article prompt.
        check(
            "the prompt is an inlined @file, never an argument",
            args[args.index("-p") + 1].startswith("@") and "PROMPT" not in " ".join(args),
        )
        check(
            "the caller's system text rides in that file",
            "SYS" in captured["prompt"] and "PROMPT" in captured["prompt"],
        )
        check("argv stays small regardless of the sources", len(" ".join(args)) < 2000)
        check(
            "slash-command expansion is off, since a source may start with /",
            "--disable-slash-commands" in args,
        )
        check(
            "it runs outside the repo",
            captured["kwargs"]["cwd"] and "articlegen" not in captured["kwargs"]["cwd"],
        )

        # -- reasoning tier --------------------------------------------------
        # Running the shallow stages a tier down was tried and reverted. It is a
        # one-line change that looks free, so this pins the outcome rather than
        # leaving the next person to rediscover it: at -low, curation agreed with
        # -high on only 14 of 20 relevance labels and collapsed everything toward
        # "related", which is the gate that stops topic drift. See the note above
        # GEMINI_CLI_DEFAULT_MODEL in llm.py.
        shallow = {}

        def capture_shallow(args_, **kwargs):
            shallow["args"] = args_

            class P:
                returncode, stderr = 0, ""
                stdout = _json.dumps(
                    {"status": "SUCCESS", "response": "{}", "structured_output": {"ok": True}, "usage": {}}
                )

            return P()

        try:
            subprocess.run = capture_shallow
            __import__("shutil").which = lambda name: "/fake/agy"
            llm.generate_json("P", {"type": "object"}, model="agy:gemini-helium-high")
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which
        check(
            "a shallow call still runs the model the operator named",
            shallow["args"][shallow["args"].index("--model") + 1] == "gemini-helium-high",
        )
        check("no tier-rewriting helper survives the revert", not hasattr(llm, "_gemini_cli_model"))

        # -- failures ------------------------------------------------------
        class Failed:
            returncode, stderr = 0, ""
            stdout = _json.dumps({"status": "ERROR", "response": "quota exhausted"})

        try:
            subprocess.run = lambda args_, **kw: Failed()
            __import__("shutil").which = lambda name: "/fake/agy"
            llm.generate_json("P", {"type": "object"}, model="agy:")
            check("a non-SUCCESS status raises rather than parsing as JSON", False)
        except RuntimeError as exc:
            check("a non-SUCCESS status raises rather than parsing as JSON", "status=ERROR" in str(exc))
            check("and gives the reason it was handed", "quota exhausted" in str(exc))
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        # A retired model name, as `agy` 1.6 reports it: exit 1, the reason in
        # `error`, and an empty `response`.
        class Retired:
            returncode, stderr = 1, "error: invalid model selection\nAvailable models:\n  ..."
            stdout = _json.dumps(
                {"status": "ERROR", "response": "", "error": "invalid model selection (...)"}
            )

        try:
            subprocess.run = lambda args_, **kw: Retired()
            __import__("shutil").which = lambda name: "/fake/agy"
            for model, is_default in (("agy:", True), ("agy:gone-high", False)):
                try:
                    llm.generate_json("P", {"type": "object"}, model=model)
                    check("a retired model name raises", False)
                except RuntimeError as exc:
                    said = str(exc)
                    check("a retired model name says how to pick another", "agy models" in said)
                    check(
                        "only the default asks for a code change",
                        ("GEMINI_CLI_DEFAULT_MODEL" in said) == is_default,
                    )
                    check(
                        "the local web app shows that message rather than its generic one",
                        any(hint in said.lower() for hint in web.ArticleGenHandler._ACTIONABLE),
                    )
        finally:
            subprocess.run = real_run
            __import__("shutil").which = real_which

        try:
            __import__("shutil").which = lambda name: None
            llm.generate_json("P", {"type": "object"}, model="agy:")
            check("a missing binary names the fix", False)
        except RuntimeError as exc:
            check("a missing binary names the fix", "not on PATH" in str(exc))
        finally:
            __import__("shutil").which = real_which
    finally:
        for var, val in saved.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val
