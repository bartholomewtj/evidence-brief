"""HTTP API endpoints, rate limiting, security headers/sandbox, front-end UX, and run logging."""

from __future__ import annotations

import json
import os
import sys

from _offline_helpers import check, run_web_server


def test_rate_limit() -> None:
    from articlegen import web

    original_max = web.RATE_LIMIT_MAX
    original_total = web.RATE_LIMIT_TOTAL
    original_trust = web.TRUST_PROXY
    web.RATE_LIMIT_MAX = 3
    web.RATE_LIMIT_TOTAL = 10_000
    web._rate_hits.clear()
    web._rate_hits_all.clear()
    try:
        allowed = [web._rate_limited("10.0.0.1") is None for _ in range(4)]
        check("first N requests allowed", allowed[:3] == [True, True, True])
        check("request over the limit is blocked", allowed[3] is False)
        check("a different address is unaffected", web._rate_limited("10.0.0.2") is None)

        # The per-IP limit protects nothing the scholarly APIs care about: they
        # meter against this server's single egress IP, so upstream load scales
        # with visitor count while every individual stays politely under 20
        # (#96). The aggregate ceiling is the one that matches the real quota.
        web._rate_hits.clear()
        web._rate_hits_all.clear()
        web.RATE_LIMIT_TOTAL = 4
        spread = [web._rate_limited(f"10.0.1.{i}") for i in range(6)]
        check(
            "the aggregate ceiling stops a crowd of polite visitors",
            spread[:4] == [None, None, None, None] and spread[4] is not None,
        )
        check("and says it is not the visitor's own limit", "not your limit" in spread[4])

        # Behind Render's load balancer client_address[0] is the proxy, so
        # every visitor shared one bucket: one abuser locked out everybody.
        web._rate_hits.clear()
        web._rate_hits_all.clear()
        web.RATE_LIMIT_TOTAL = 10_000
        web.TRUST_PROXY = True
        for _ in range(3):
            web._rate_limited(web._client_ip("10.0.0.9", "203.0.113.5"))
        check(
            "a proxied caller fills their own bucket",
            web._rate_limited(web._client_ip("10.0.0.9", "203.0.113.5")) is not None,
        )
        check(
            "and does not lock out the next visitor behind the same proxy",
            web._rate_limited(web._client_ip("10.0.0.9", "203.0.113.6")) is None,
        )
    finally:
        web.RATE_LIMIT_MAX = original_max
        web.RATE_LIMIT_TOTAL = original_total
        web.TRUST_PROXY = original_trust
        web._rate_hits.clear()
        web._rate_hits_all.clear()

    # X-Forwarded-For is caller-controlled unless a proxy is known to rewrite
    # it, so trusting it by default would let anyone pick their own bucket. And
    # the *rightmost* entry is the one to use: a caller can send their own
    # header and the proxy appends the real peer to whatever arrived, so the
    # leftmost entry is attacker-chosen.
    try:
        web.TRUST_PROXY = False
        check(
            "an untrusted deployment ignores the header",
            web._client_ip("10.0.0.1", "203.0.113.5") == "10.0.0.1",
        )
        web.TRUST_PROXY = True
        check(
            "a trusted deployment takes the rightmost entry",
            web._client_ip("10.0.0.1", "1.2.3.4, 203.0.113.5") == "203.0.113.5",
        )
        check("and falls back to the peer with no header", web._client_ip("10.0.0.1", None) == "10.0.0.1")
    finally:
        web.TRUST_PROXY = original_trust

    # /api/diag deliberately bypasses the search cache and is charged against
    # the rate limit. Exercise it over HTTP on an ephemeral server.
    import urllib.error
    import urllib.request

    diag_use_cache: list[bool] = []
    saved_diag = (web.gather_evidence, web.probe_unpaywall, web.RATE_LIMIT_MAX)
    web._rate_hits.clear()
    web._rate_hits_all.clear()
    try:

        def _spy_diag_gather(*a, **kw):
            diag_use_cache.append(kw.get("use_cache"))
            return []

        web.gather_evidence = _spy_diag_gather
        web.probe_unpaywall = lambda: {"source": "unpaywall", "is_oa": True, "error": ""}
        web.RATE_LIMIT_MAX = 1
        with run_web_server() as base:
            with urllib.request.urlopen(f"{base}/api/diag", timeout=5) as resp:
                check("/api/diag first call succeeds", resp.status == 200)
            got_429 = False
            try:
                urllib.request.urlopen(f"{base}/api/diag", timeout=5)
            except urllib.error.HTTPError as exc:
                got_429 = exc.code == 429
            check("/api/diag is charged against the rate limit", got_429)
            check("/api/diag probes live rather than serving a cached answer", diag_use_cache == [False])
    finally:
        web.gather_evidence, web.probe_unpaywall, web.RATE_LIMIT_MAX = saved_diag
        web._rate_hits.clear()
        web._rate_hits_all.clear()


def test_keepalive_connection_reuse() -> None:
    """Several requests must survive on ONE connection.

    The server ran on http.server's default HTTP/1.0 for a while, which closes
    the connection after every response. Browsers and reverse proxies pool
    connections, so they kept reusing sockets the server had already hung up on
    and roughly every other request to the deployed backend failed in ~140ms.
    curl never caught it — each invocation opens a fresh connection, so only a
    pooling client reproduces it.
    """
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    from articlegen.web import ArticleGenHandler

    check("handler speaks HTTP/1.1", ArticleGenHandler.protocol_version == "HTTP/1.1")

    server = ThreadingHTTPServer(("127.0.0.1", 0), ArticleGenHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        statuses, closes = [], []
        for _ in range(3):
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            resp.read()
            statuses.append(resp.status)
            # will_close is the assertion that matters. Python's http.client
            # transparently reconnects when the server hangs up, so simply
            # issuing three requests passes under HTTP/1.0 too and proves
            # nothing — a browser's connection pool is what breaks. This asks
            # the server directly whether it intends to keep the socket open.
            closes.append(resp.will_close)
        conn.close()
        check("three requests succeed", statuses == [200, 200, 200])
        check("server keeps the connection open", closes == [False, False, False])

        # OPTIONS must not strand a pooling client waiting for a body.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("OPTIONS", "/api/draft")
        resp = conn.getresponse()
        resp.read()
        opt_status, opt_len = resp.status, resp.getheader("Content-Length")
        conn.request("GET", "/api/health")
        follow = conn.getresponse()
        follow.read()
        check("OPTIONS returns 204", opt_status == 204)
        check("OPTIONS declares Content-Length: 0", opt_len == "0")
        check("connection still usable after OPTIONS", follow.status == 200)
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_front_end_models_match_the_allowlist() -> None:
    """The web app has no model picker; the public path is Luna.

    A Settings dropdown used to send a visitor-chosen model. That UI is gone.
    The remaining invariant is that the hosted model is on the allowlist, and
    the page does not advertise a model the server would drop.
    """
    import re

    from articlegen import llm
    from articlegen.web import ALLOWED_MODELS

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "index.html"), encoding="utf-8") as f:
        page = f.read()

    check("the public model is on the allowlist", llm.OPENROUTER_PUBLIC_MODEL in ALLOWED_MODELS)
    check("the page has no provider picker", 'id="providerSelect"' not in page)
    check("the page has no PROVIDERS map", "const PROVIDERS" not in page)
    offered = re.findall(r"^\s*model: '([^']+)'", page, re.MULTILINE)
    for model in offered:
        check(f"index.html names {model}, which the server accepts", model in ALLOWED_MODELS)


def test_public_generation_forces_luna_on_the_hosted_key() -> None:
    """A request on the hosted key must write Luna, never Opus.

    The public site pays from ARTICLEGEN_PUBLIC_OPENROUTER_KEY. If `_credentials`
    honoured the payload's model, a crafted POST could select
    `anthropic/claude-opus-5` and bill the host at $5/$25. A visitor-supplied
    key in the payload is ignored for the same reason.
    """
    from articlegen import llm, web

    check("Luna is the public model", llm.OPENROUTER_PUBLIC_MODEL == "openai/gpt-5.6-luna")
    check("and the server accepts it", llm.OPENROUTER_PUBLIC_MODEL in web.ALLOWED_MODELS)
    check("CLI default is still Opus", llm.OPENROUTER_DEFAULT_MODEL == "anthropic/claude-opus-5")
    check(
        "the two defaults are not the same model", llm.OPENROUTER_PUBLIC_MODEL != llm.OPENROUTER_DEFAULT_MODEL
    )

    saved = {
        k: os.environ.get(k)
        for k in ("ARTICLEGEN_PUBLIC_OPENROUTER_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")
    }
    try:
        os.environ.pop("OPENROUTER_API_KEY", None)
        os.environ.pop("ANTHROPIC_API_KEY", None)
        os.environ["ARTICLEGEN_PUBLIC_OPENROUTER_KEY"] = "sk-or-v1-hosted"

        check("hosted key enables public generation", web.public_generation_enabled())
        key, model = web._credentials({"model": llm.OPENROUTER_DEFAULT_MODEL, "key": ""})
        check("keyless hosted request uses the hosted key", key == "sk-or-v1-hosted")
        check("and forces Luna even if the payload asked for Opus", model == llm.OPENROUTER_PUBLIC_MODEL)

        key, model = web._credentials({"model": llm.OPENROUTER_DEFAULT_MODEL, "key": "sk-or-v1-visitor"})
        check("a visitor key in the payload is ignored", key == "sk-or-v1-hosted")
        check("and Luna is still forced", model == llm.OPENROUTER_PUBLIC_MODEL)

        os.environ.pop("ARTICLEGEN_PUBLIC_OPENROUTER_KEY", None)
        check("no hosted key means public generation is off", not web.public_generation_enabled())
        key, model = web._credentials({"model": llm.OPENROUTER_PUBLIC_MODEL})
        check("keyless with no host key has no api_key", key is None)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_first_visit_does_not_dead_end() -> None:
    """The longest possible wait must not end in "you needed a key".

    A stranger opened the site, typed a theme, tapped, sat through the ~50s
    Render cold start, and used to get the server's 400 as a raw browser
    alert() telling them to open a gear icon (issue #95). Generating is host
    paid now, so the page must not ask for a key and must not fail as an
    alert.
    """
    import re as _re

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = open(os.path.join(root, "index.html"), encoding="utf-8").read()

    # 1. Neither entry point waits on a visitor key.
    check("the page does not gate on a visitor key", "requireKey()" not in page)
    check("ideas still fetches", "apiUrl('/api/ideas')" in page)
    check("draft still fetches", "apiUrl('/api/draft')" in page)

    # 2. The backend is woken on load, and a slow request says why it is slow.
    check("the backend is warmed on page load", "warmBackend()" in page and "/api/health" in page)
    check(
        "a slow request explains itself while it is still running",
        "whileWaking(" in page and "Waking the free server" in page,
    )

    # 3. No alert() anywhere; failures land in the page with something to press.
    code = "\n".join(_re.findall(r"<script>(.*?)</script>", page, _re.S))
    code = _re.sub(r"//[^\n]*", "", code)
    check("no browser alert() survives", "alert(" not in code)
    check("failures land in the progress card", 'id="progressError"' in page and "showProgressError(" in page)
    check(
        "and offer a retry that repeats the same action",
        "retryLastAction()" in page and "lastAction = function ()" in page,
    )
    check("a long dropped request does not claim the backend is down", "Search was still running" in page)

    # 4. No setup card, no settings, no version badge.
    check("there is no first-run key card", 'id="setupCard"' not in page)
    check("there is no settings panel", 'id="settingsModal"' not in page)
    check("the version badge is gone", "SyncFix" not in page and "v2.3" not in page)

    readme = open(os.path.join(root, "README.md"), encoding="utf-8").read()
    check("the landing view does not link the drafts index", 'href="drafts/"' not in page)
    check(
        "and the topic input is above the visitor gallery",
        page.index('id="themeInput"') < page.index('id="publicBand"'),
    )
    check("README says no key is needed", "No key and no account needed" in readme)
    check("README says the public site generates for free", "free on the public site" in readme)

    # 5. The timeline covers the whole plausible run, not just the first 30s.
    marks = sorted(int(m) for m in _re.findall(r"\}, (\d{4,6})\)", page))
    check(
        "progress messages continue past 30 seconds",
        any(m >= 55000 for m in marks) and any(m >= 80000 for m in marks),
    )

    # Server side: an unexpected fault gets a safe sentence, not a stack trace.
    import urllib.error
    import urllib.request

    from articlegen import web as _web

    logged_errors: list[str] = []
    msg = _web._unexpected_message("testing", RuntimeError("secret-traceback-payload"), logged_errors.append)
    check(
        "produce_draft catch-all hides raw exception details",
        "secret-traceback-payload" not in msg and "Something went wrong" in msg,
    )
    check(
        "the raw detail still reaches the log",
        any("secret-traceback-payload" in line for line in logged_errors),
    )

    actionable = _web._unexpected_message(
        "testing", RuntimeError("OpenRouter rejected the request: out of credits"), lambda m: None
    )
    check("but an actionable message is passed through", "out of credits" in actionable)

    saved_web_err = (_web.generate_draft, _web.generate_ideas, _web.STATELESS, _web._credentials)
    try:
        _web.STATELESS = True
        _web._credentials = lambda payload: ("sk-or-v1-test", "openai/gpt-5.6-luna")

        def _boom(*a, **kw):
            raise RuntimeError("secret-internal-failure-xyz")

        _web.generate_draft = _boom
        _web.generate_ideas = _boom

        status, body, _ = _web.produce_draft(
            {
                "topic": "t",
                "style": "",
                "search_terms": None,
                "pico": None,
                "api_key": None,
                "model": None,
                "resolved": "m",
            },
            log=lambda m: None,
        )
        check(
            "produce_draft does not return the raw exception",
            status == 500 and "secret-internal-failure-xyz" not in body.get("error", ""),
        )

        with run_web_server() as base:
            req = urllib.request.Request(
                f"{base}/api/ideas",
                data=json.dumps({"theme": "sleep"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            ideas_status, ideas_body = 0, {}
            try:
                urllib.request.urlopen(req, timeout=5)
            except urllib.error.HTTPError as exc:
                ideas_status = exc.code
                ideas_body = json.loads(exc.read().decode("utf-8"))
        check(
            "_handle_ideas does not return the raw exception",
            ideas_status == 500 and "secret-internal-failure-xyz" not in ideas_body.get("error", ""),
        )
    finally:
        _web.generate_draft, _web.generate_ideas, _web.STATELESS, _web._credentials = saved_web_err


def test_the_landing_page_leads_with_the_input() -> None:
    """The topic input is the first thing on the page, above the browse links.

    #152 and #111 put finished reviews above the key prompt, on the theory that
    a stranger should see output before being asked for anything. Generating is
    free on the hosted backend now, so the ask is the input, not a key — the
    input leads and the shared-visitor list follows it. The drafts/ index is
    the local CLI review surface, not a public browse link.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = open(os.path.join(root, "index.html"), encoding="utf-8").read()

    check(
        "the topic input comes before the shared-visitor list",
        page.index('id="themeInput"') < page.index('id="publicBand"'),
    )
    check(
        "the published-briefings band is gone",
        'href="drafts/"' not in page and "All published briefings" not in page,
    )
    # drafts/ is gitignored local output now; the committed showcase is docs/examples/.
    check(
        "curated example briefings are committed",
        all(
            os.path.exists(os.path.join(root, "docs", "examples", f"{stem}.{ext}"))
            for stem in ("seclusion-restraint", "co-responder", "ketamine-trd")
            for ext in ("html", "md")
        ),
    )
    wf = open(os.path.join(root, ".github", "workflows", "deploy-pages.yml"), encoding="utf-8").read()
    check("Pages deploy excludes drafts/", "exclude 'drafts'" in wf and "path: '_site'" in wf)
    check("the removed per-draft cards are not left behind", "Recent evidence briefings" not in page)
    check(
        "the head frames the output as a briefing, not an article generator",
        "Research-Grounded Articles on Mobile" not in page,
    )
    check(
        "the product name is Evidence brief",
        "<title>Evidence brief" in page and ">Evidence brief</a>" in page,
    )
    check("ArticleGen is gone from the page", "ArticleGen" not in page)
    check("the library is briefings, not articles", "Your briefings" in page and "Your articles" not in page)
    check(
        "the description names the statistic check",
        "Every statistic is checked against the cited papers" in page,
    )
    readme = open(os.path.join(root, "README.md"), encoding="utf-8").read()
    check("README is titled Evidence brief", readme.startswith("# Evidence brief\n"))
    check(
        "README lead is the product description",
        "Sourced evidence briefings from a question. Every statistic is checked against" in readme,
    )
    check(
        "README live site is the evidence-brief Pages URL",
        "https://bartholomewtj.github.io/evidence-brief/" in readme
        and "github.io/article-generator" not in readme,
    )
    health = open(os.path.join(root, ".github", "workflows", "health.yml"), encoding="utf-8").read()
    check(
        "health check curls the evidence-brief Pages URL",
        "https://bartholomewtj.github.io/evidence-brief/" in health
        and "github.io/article-generator" not in health,
    )
    check("landing page uses the general recipe", "recipe: general" in page and "#6ec4bb" in page)
    check("invented sky accent is gone", "#38bdf8" not in page)


def test_the_web_app_does_not_take_a_visitor_key() -> None:
    """The page has no Settings, no key box, and does not send a key.

    A remembered OpenRouter key on bartholomewtj.github.io was readable by
    every other Pages site on that origin (issue #113). Removing the
    component is the fix. The backend must also ignore a crafted `key` in
    the payload, or the UI removal is only cosmetic.
    """

    from articlegen import web

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = open(os.path.join(root, "index.html"), encoding="utf-8").read()
    readme = open(os.path.join(root, "README.md"), encoding="utf-8").read()

    check("no settings modal", 'id="settingsModal"' not in page)
    check("no API key input", 'id="apiKeyInput"' not in page)
    check("no remember-key checkbox", 'id="rememberKey"' not in page)
    check("no Settings nav item", ">Settings</button>" not in page)
    check(
        "ideas request does not send a key or model",
        "JSON.stringify({ theme, guidance: styleGuidance(guidance), n: 6 })" in page,
    )
    check(
        "draft request does not send a key or model",
        "style: styleGuidance(style),\n            search_terms: terms" in page,
    )
    check(
        "the page does not store a visitor key",
        "function saveApiKey" not in page and "function activeKey" not in page,
    )
    check(
        "the page clears leftover keys",
        "articlegen_key_openrouter" in page
        and "removeItem"
        in page[page.index("purgeLegacyGistCredentials") : page.index("purgeLegacyGistCredentials") + 500],
    )
    check(
        "README does not tell visitors to paste a key",
        "Where your key is kept" not in readme and "Settings still accepts" not in readme,
    )

    saved_key = os.environ.get("OPENROUTER_API_KEY")
    try:
        os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-host-key"
        api_key, _ = web._credentials({"key": "sk-or-v1-attacker-key"})
        check("the server ignores a payload key", api_key == "sk-or-v1-host-key")
    finally:
        if saved_key is None:
            os.environ.pop("OPENROUTER_API_KEY", None)
        else:
            os.environ["OPENROUTER_API_KEY"] = saved_key


def test_the_front_end_has_one_article_list() -> None:
    """One library, one storage key, one renderer.

    There were two of each: a "Draft Review Queue" over
    articlegen_local_drafts and a "Published Library" over
    articlegen_published_library. Same articles, duplicated search / delete /
    clear-all / open, and saving to the second stored a second full copy of the
    article HTML — ~65KB against a ~5MB quota, written with a bare setItem that
    silently lost the article when it threw.
    """
    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()

    check(
        "only one personal library view",
        page.count('id="libraryView"') == 1 and 'id="publishedView"' not in page,
    )
    check(
        "only one personal search box",
        page.count('id="librarySearchInput"') == 1 and 'id="publishedSearchInput"' not in page,
    )
    check(
        "the visitor gallery is a separate view, not a second library",
        'id="publicListView"' in page and 'id="publicPreview"' in page,
    )

    # The legacy keys may still be *touched* only inside the one-time migration,
    # which folds them in and deletes them. A localStorage call on one of them
    # anywhere else means a second store came back. (Prose mentions are fine —
    # match on the call, not the name.)
    import re as _re

    migration = page[page.index("function migrateLegacyLibraries") :]
    migration = migration[: migration.index("\n  }\n")]
    for legacy in ("articlegen_local_drafts", "articlegen_published_library"):
        calls = _re.findall(rf"localStorage\.\w+\(\s*'{legacy}'", page)
        in_migration = _re.findall(rf"localStorage\.\w+\(\s*'{legacy}'", migration)
        check(f"{legacy} is only touched by the migration", len(calls) == len(in_migration) and in_migration)
        check(f"and the migration removes {legacy}", f"localStorage.removeItem('{legacy}')" in migration)

    # A bare setItem for the library is the bug this replaced: on
    # QuotaExceededError it threw away the article the user just waited for.
    body = page[page.index("const LIBRARY_KEY") :]
    check(
        "library writes go through writeLibrary, which handles a full quota",
        "function writeLibrary" in body
        and "catch (e)" in body
        and "localStorage.setItem(LIBRARY_KEY" in body,
    )
    check("nothing else writes the library key directly", body.count("localStorage.setItem(LIBRARY_KEY") == 1)


def test_article_in_the_web_app_cannot_run_scripts() -> None:
    """The reader iframe is sandboxed, and what goes into it carries no script.

    The iframe used to run same-origin with no sandbox, and `#read=` / `#p=`
    links mean the HTML in it is not merely model-written but attacker-choosable:
    one localStorage.getItem reaches the visitor's saved articles. Two halves fix
    it and both have to hold — the sandbox attribute, and an article rendered
    without the scripted toolbar so the sandbox costs nothing (issue #100).
    """
    from articlegen import demo, render, web

    standalone = render.render_article(demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, "t")
    embedded = render.render_article(demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, "t", standalone=False)

    check("the embedded article has no script tag", "<script" not in embedded)
    check("no inline event handlers either", "onclick" not in embedded)
    check("and never touches localStorage", "localStorage" not in embedded)
    check("the toolbar goes with them", 'class="toolbar"' not in embedded)
    check(
        "but the article itself is all still there",
        "<h1>" in embedded and "References" in embedded and "Methods" in embedded and "Table 1" in embedded,
    )

    # A file written to drafts/ is opened on its own, so it keeps all three.
    check(
        "a standalone draft still carries its toolbar",
        'class="toolbar"' in standalone and "<script" in standalone,
    )

    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()
    frame = page[page.index('<iframe id="articleIframe"') :]
    frame = frame[: frame.index(">") + 1]
    check("the reader iframe is sandboxed", "sandbox=" in frame)
    # allow-scripts would hand the whole thing back. allow-same-origin on its own
    # does not grant script execution; it is what keeps contentDocument reachable
    # for the theme sync, edit mode and save-to-library.
    check("and never with allow-scripts", "allow-scripts" not in frame)
    check("but keeps allow-same-origin", "allow-same-origin" in frame)

    from articlegen import gallery as _gal
    from articlegen import pipeline as _pipe

    saved_web_sf = (web.generate_draft, web.STATELESS, _gal.try_publish)
    try:
        web.STATELESS = True
        _gal.try_publish = lambda *a, **kw: None
        web.generate_draft = lambda *a, **kw: _pipe.Draft(
            topic="t",
            article=demo.SAMPLE_ARTICLE,
            papers=demo.SAMPLE_PAPERS,
            curation=demo.SAMPLE_CURATION,
            verification={"unverified": []},
            provenance=demo.SAMPLE_PROVENANCE,
        )
        status, body, _ = web.produce_draft(
            {
                "topic": "t",
                "style": "",
                "search_terms": None,
                "pico": None,
                "api_key": None,
                "model": None,
                "resolved": "m",
            },
            log=lambda m: None,
        )
    finally:
        web.generate_draft, web.STATELESS, _gal.try_publish = saved_web_sf
    api_html = body.get("html", "")
    check(
        "the API returns the script-free copy",
        status == 200 and "<script" not in api_html and 'class="toolbar"' not in api_html,
    )


def test_desktop_article_uses_the_full_window() -> None:
    """On a desktop the article is the remaining window, not a boxed column.

    A clamp to 52rem plus a 1120px iframe card left a phone-width page sitting
    in the middle of a wide screen. Newly rendered articles drop the column
    cap; the web app's reader, above 1100px, drops the card and fills the
    space beside the sidebar.
    """
    from articlegen import demo, render

    html = render.render_article(demo.SAMPLE_BRIEFING, demo.SAMPLE_PAPERS, "t")
    check("article CSS does not cap the column at 52rem", "clamp(40rem, 72vw, 52rem)" not in html)
    check(
        "article main has no boxed max-width",
        "max-width: 40rem" not in html and "max-width: 52rem" not in html,
    )
    check("article main uses the window", "max-width: none" in html)

    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()
    check(
        "the reader is not a 1120px card", "min(92vw, 1120px)" not in page and "min(88vw, 1040px)" not in page
    )
    check(
        "desktop reader takes the remaining window",
        "main.container:has(#readerView.active)" in page and "max-width: none" in page,
    )
    check(
        "desktop reader drops the iframe card chrome",
        "#readerView.active .reader-frame-wrapper" in page and "border: none" in page,
    )
    check("the build stamp is hidden while reading", "body:has(#readerView.active) .build-stamp" in page)


def test_browser_back_from_an_article_returns_home() -> None:
    """Opening an article writes a hash; Back used to leave the reader on screen.

    The page is one HTML file with views toggled in JS. Opening an article sets
    #read= / #g= / #p=, which is a history entry, but nothing listened for
    hashchange — so the browser Back button cleared the hash and the article
    stayed on screen. Home next to the wordmark is the in-page equivalent.
    """
    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()

    home = page[page.index("function goHome(") :]
    home = home[: home.index("\n  }\n")]
    check("goHome shows the landing view", "showView('themeView')" in home)
    check("and strips the article hash without adding history", "history.replaceState" in home)

    check(
        "hashchange sends an empty hash back to the landing view",
        "addEventListener('hashchange'" in page
        and "showView('themeView')" in page[page.index("addEventListener('hashchange'") :],
    )
    check(
        "opening an article goes through setArticleHash",
        "function setArticleHash(" in page and "window.location.hash = hash" not in page,
    )

    check(
        "a home control sits next to the wordmark",
        'class="brand"' in page and 'class="home-btn"' in page and 'onclick="goHome()"' in page,
    )
    # One top bar on every screen size replaced the phone header plus the
    # desktop sidebar, so there is exactly one brand and one home control.
    check(
        "the one top bar has it on every screen size",
        page.count('class="brand"') == 1
        and page.count('class="home-btn"') == 1
        and 'class="app-header"' in page
        and 'class="sidebar"' not in page,
    )


def test_citation_clicks_in_the_reader_do_not_leave_the_article() -> None:
    """srcdoc iframes leak #ref-N onto the parent URL; that used to mean Home.

    Articles live in a sandboxed iframe via srcdoc. Clicking <a href="#ref-1">
    in that document changes this page's hash in Chrome/Safari, and the
    hashchange listener treated anything that was not #read=/#p=/#g= as
    "leave the article". The click is intercepted inside the frame so the
    citation scrolls to the reference, and a leaked fragment is not treated
    as navigation. Back still clears an empty hash to the landing view.
    """
    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()

    check(
        "fragment clicks in the iframe are intercepted",
        "function bindIframeFragmentLinks(" in page and "function scrollIframeToId(" in page,
    )
    load = page[page.index("iframe.addEventListener('load'") :]
    check("the iframe load handler binds them", "bindIframeFragmentLinks()" in load)

    handler = page[page.index("addEventListener('hashchange'") :]
    handler = handler[: handler.index("\n  });\n") + 6]
    check(
        "a leaked fragment scrolls inside the frame instead of leaving",
        "scrollIframeToId" in handler and "history.replaceState" in handler,
    )
    check("an empty hash still returns to the landing view", "showView('themeView')" in handler)


def test_health_reports_which_build_is_running() -> None:
    """The deployment must be able to say what it is running, and from where.

    `/api/diag` exists because a deployment's behaviour is undiagnosable from
    outside; the same was true of its *identity*. "Is the running backend the
    code I merged?" and "which branch does this host deploy from?" both needed a
    dashboard login, which is what made renaming the default branch risky — the
    deploy could stop silently and nothing observable would say so (#47).
    """
    from articlegen import web

    for var in ("RENDER_GIT_COMMIT", "RENDER_GIT_BRANCH"):
        os.environ.pop(var, None)
    check("no build keys off Render", web._build_info() == {})

    os.environ["RENDER_GIT_COMMIT"] = "0123456789abcdef0123456789abcdef01234567"
    os.environ["RENDER_GIT_BRANCH"] = "main"
    info = web._build_info()
    check("the commit is reported short", info.get("commit") == "0123456")
    check("the deploying branch is reported", info.get("branch") == "main")

    os.environ["RENDER_GIT_BRANCH"] = ""
    check("an empty value is omitted, not reported blank", "branch" not in web._build_info())
    for var in ("RENDER_GIT_COMMIT", "RENDER_GIT_BRANCH"):
        os.environ.pop(var, None)

    import urllib.request

    os.environ["RENDER_GIT_COMMIT"] = "abcdef0123456789"
    os.environ["RENDER_GIT_BRANCH"] = "main"
    try:
        with run_web_server() as base:
            with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
                health_data = json.loads(resp.read().decode("utf-8"))
        check(
            "health carries it",
            health_data.get("commit") == "abcdef0" and health_data.get("branch") == "main",
        )
    finally:
        for var in ("RENDER_GIT_COMMIT", "RENDER_GIT_BRANCH"):
            os.environ.pop(var, None)


def test_light_is_the_default() -> None:
    """Light unless the visitor chooses dark (or "system", which follows the OS).

    Both the site and every rendered briefing used to follow the OS, so a
    dark-mode machine saw a dark site on first visit.
    """
    from articlegen import demo
    from articlegen.render import render_article

    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()
    check(
        "site: nothing stored means light",
        "localStorage.getItem('articlegen_theme') || 'light'" in page and "|| 'system'" not in page,
    )
    check(
        "site: dark palette only under data-theme=dark",
        'html[data-theme="dark"] {' in page and ':root:not([data-theme="light"])' not in page,
    )
    h = render_article(demo.SAMPLE_BRIEFING, demo.SAMPLE_PAPERS, "t")
    check("briefing: nothing stored means light", "localStorage.getItem('articlegen_theme') || 'light'" in h)
    check("briefing: no automatic dark from the OS", ':root:not([data-theme="light"])' not in h)
    check(
        "briefing: the text stops at a readable measure", "article { max-width: 68rem; margin: 0 auto; }" in h
    )


def test_draft_runs_as_a_polled_job() -> None:
    """A hosted draft outlives Cloudflare's ~100s window, so it runs as a job.

    The page POSTs with `async: true`, gets a job id at once, and polls
    GET /api/draft/<id>. The poll carries the real stage, mapped from the
    pipeline's own log lines, and never a query, title or error detail.
    """
    import time as _time

    from articlegen import web

    check(
        "stage: relevance counts",
        web.public_stage("  relevance: 9 direct / 14 related / 17 tangential")
        == ("screening", "9 papers address the question directly, 14 are related"),
    )
    check(
        "stage: full texts read",
        web.public_stage("  full text retrieved for 1 cited source(s): [3]")
        == ("reading", "Read 1 full text"),
    )
    check(
        "a query never becomes a stage", web.public_stage("Queries: secret query; another  (core: x)") is None
    )

    seen: list[str] = []

    def fake_produce(params, log):
        log("Fetching journal articles...")
        seen.append(web.job_snapshot(job_ids[0])["stage"] if job_ids else "")
        log("Collected 40 candidate papers.")
        return 200, {"ok": True, "title": "T", "html": "<p>x</p>"}, {"cited": 3}

    real_produce, real_append = web.produce_draft, web.gallery.append_run
    job_ids: list[str] = []
    try:
        web.produce_draft = fake_produce
        web.gallery.append_run = lambda record: None
        params = {
            "topic": "t",
            "style": "",
            "api_key": None,
            "model": None,
            "resolved": None,
            "search_terms": [],
            "pico": {},
        }
        job_id = web.start_draft_job(params)
        job_ids.append(job_id)
        check("a job id is 32 hex characters", bool(job_id) and len(job_id) == 32)
        for _ in range(100):
            snap = web.job_snapshot(job_id)
            if snap and snap["status"] != "running":
                break
            _time.sleep(0.02)
        check(
            "the finished job returns the briefing",
            snap["status"] == "done" and snap["result"]["html"] == "<p>x</p>",
        )
        check("and its last stage", snap["message"] == "Found 40 candidate papers")
        check(
            "an unknown or malformed id is missing, not an error",
            web.job_snapshot("0" * 32) is None and web.job_snapshot("../etc") is None,
        )

        def slow(params, log):
            _time.sleep(0.5)
            return 200, {"ok": True}, {}

        web.produce_draft = slow
        real_max, web.MAX_RUNNING_JOBS = web.MAX_RUNNING_JOBS, 1
        try:
            first = web.start_draft_job(params)
            check(
                "the job cap refuses a second concurrent run",
                first is not None and web.start_draft_job(params) is None,
            )
        finally:
            web.MAX_RUNNING_JOBS = real_max
    finally:
        # A job reports "done" before its thread writes the run line. Wait for
        # the threads, or a late line lands in a later test's patched stderr.
        import threading

        for thread in threading.enumerate():
            if thread.name.startswith("draft-"):
                thread.join(timeout=5)
        web.produce_draft, web.gallery.append_run = real_produce, real_append

    page = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html"),
        encoding="utf-8",
    ).read()
    check("the page asks for a job", "async: true" in page)
    check("and polls it", "/api/draft/' + encodeURIComponent(jobId)" in page)


def test_web_server() -> None:
    from io import BytesIO

    from articlegen.web import ArticleGenHandler

    class DummyRequest:
        def makefile(self, *args, **kwargs):
            return BytesIO(b"GET /api/drafts HTTP/1.1\r\nHost: localhost\r\n\r\n")

    class FakeSocket:
        def __init__(self):
            self.rfile = BytesIO(b"GET /api/drafts HTTP/1.1\r\nHost: localhost\r\n\r\n")
            self.wfile = BytesIO()

        def sendall(self, data):
            self.wfile.write(data)

        def makefile(self, mode, *args, **kwargs):
            if "r" in mode:
                return self.rfile
            return self.wfile

    sock = FakeSocket()
    ArticleGenHandler(sock, ("127.0.0.1", 8000), None)
    output = sock.wfile.getvalue().decode("utf-8")
    check("web handler GET /api/drafts returns 200 OK", "200 OK" in output and "application/json" in output)


def test_run_log_never_carries_the_topic() -> None:
    """A run log line carries counts, durations and fixed vocabulary — never content.

    The shared host is stateless because visitor research topics are sensitive.
    An allowlist (RUN_FIELDS) ensures no topic, prompt, search term, query string,
    article text, API key, or IP address reaches the log.
    """
    import json as json_mod
    from types import SimpleNamespace

    from articlegen import web

    # 1. Check forbidden field names are absent from web.RUN_FIELDS
    forbidden = (
        "topic",
        "theme",
        "question",
        "title",
        "search_terms",
        "queries",
        "html",
        "markdown",
        "api_key",
        "ip",
        "client_ip",
        "error_message",
    )
    for name in forbidden:
        check(f"forbidden field {name!r} not in RUN_FIELDS", name not in web.RUN_FIELDS)

    sentinels = [
        "SENTINEL-TOPIC",
        "SENTINEL-QUERY-1",
        "SENTINEL-QUERY-2",
        "SENTINEL-NAMED-QUERY",
        "sk-or-v1-SENTINEL-KEY",
        "203.0.113.9",
        "SENTINEL-UNVERIFIED-42",
        "SENTINEL-MISATTRIBUTED-12",
        "SENTINEL-CLINICAL",
        "SENTINEL-EXCERPT",
        "SENTINEL-TITLE",
    ]

    fake_draft = SimpleNamespace(
        papers=[{"title": "Paper 1"}],
        cited_refs=[1],
        curation={
            "counts": {"direct": 1, "related": 0, "tangential": 0},
            "relevance": {1: "direct"},
        },
        provenance={
            "queries": ["SENTINEL-QUERY-1", "SENTINEL-QUERY-2"],
            "named_sources": {
                "added": 1,
                "queries": ["SENTINEL-NAMED-QUERY"],
            },
            "full_text_sources": [1],
            "full_text_via": {"papers": 1, "europe_pmc": 0},
            "model": "openai/gpt-5.6-luna",
        },
        verification={
            "total": 2,
            "unverified": ["SENTINEL-UNVERIFIED-42%"],
            "misattributed": ["SENTINEL-MISATTRIBUTED-12%"],
        },
        style_report={
            "stats": {
                "sentences": 20,
                "mean_sentence_words": 18,
                "hedges_per_sentence": 0.3,
                "passive_ratio": 0.1,
            },
            "issues": [
                {
                    "severity": "error",
                    "rule": "clinical-directive",
                    "where": "Conclusions",
                    "detail": "SENTINEL-CLINICAL",
                    "excerpt": "SENTINEL-EXCERPT",
                }
            ],
        },
        article={"title": "SENTINEL-TITLE"},
        topic="SENTINEL-TOPIC",
    )

    fields = web.draft_run_fields(fake_draft)
    check("screened count is 1", fields["screened"] == 1)
    check("cited count is 1", fields["cited"] == 1)
    check("cited_direct count is 1", fields["cited_direct"] == 1)
    check("direct count is 1", fields["direct"] == 1)
    check("full_text count is 1", fields["full_text"] == 1)
    check("named_added count is 1", fields["named_added"] == 1)
    check(
        "named_queries is int count 1",
        fields["named_queries"] == 1 and isinstance(fields["named_queries"], int),
    )
    check("figures count is 2", fields["figures"] == 2)
    check("unverified is int count 1", fields["unverified"] == 1 and isinstance(fields["unverified"], int))
    check(
        "misattributed is int count 1",
        fields["misattributed"] == 1 and isinstance(fields["misattributed"], int),
    )
    check("style_errors count is 1", fields["style_errors"] == 1)
    check("style_rules lists rule name", fields["style_rules"] == ["clinical-directive"])
    check("working_draft is boolean True", fields["working_draft"] is True)

    raw_payload = {
        "topic": "SENTINEL-TOPIC",
        "api_key": "sk-or-v1-SENTINEL-KEY",
        "html": "<h1>SENTINEL-TITLE</h1>",
        "ip": "203.0.113.9",
        "queries": ["SENTINEL-QUERY-1"],
    }
    extra = {**fields, **raw_payload}
    record = web.build_run_record("/api/draft", "POST", 200, 1234, extra)
    record_json = json_mod.dumps(record)

    for sentinel in sentinels:
        check(f"sentinel absent from run record: {sentinel}", sentinel not in record_json)

    handler = web.ArticleGenHandler.__new__(web.ArticleGenHandler)
    handler._run_extra = {}
    handler._note_run(topic="SENTINEL-TOPIC", api_key="sk-or-v1-SENTINEL-KEY", screened=5)
    check("topic dropped by _note_run", "topic" not in handler._run_extra)
    check("api_key dropped by _note_run", "api_key" not in handler._run_extra)
    check("screened kept by _note_run", handler._run_extra.get("screened") == 5)

    check(
        "build_run_record ok is True for 200",
        web.build_run_record("/api/draft", "POST", 200, 100)["ok"] is True,
    )
    check(
        "build_run_record ok is False for 500",
        web.build_run_record("/api/draft", "POST", 500, 100)["ok"] is False,
    )


def test_every_endpoint_logs_one_run_line() -> None:
    """Every request to /api/ideas, /api/draft and /api/gallery emits one JSON line to stderr."""
    import io
    import json as json_mod
    import shutil
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    from articlegen import gallery, web
    from articlegen.pipeline import NoPapersFound

    saved_env = {
        k: os.environ.get(k)
        for k in (
            "ARTICLEGEN_ANALYTICS_GIST",
            "ARTICLEGEN_PUBLIC_OPENROUTER_KEY",
            "OPENROUTER_API_KEY",
            "ANTHROPIC_API_KEY",
        )
    }
    # The successful draft requests run in local mode, which writes the draft
    # and rebuilds the queue index. Keep those writes out of the repo's drafts/.
    saved_drafts_dir = web.DRAFTS_DIR
    web.DRAFTS_DIR = tempfile.mkdtemp(prefix="articlegen-test-drafts-")
    try:
        os.environ.pop("ARTICLEGEN_ANALYTICS_GIST", None)
        os.environ.pop("ARTICLEGEN_PUBLIC_OPENROUTER_KEY", None)
        os.environ["OPENROUTER_API_KEY"] = "sk-test-fake"

        def make_handler(
            method: str, path: str, body: dict | None = None, raw_body: bytes | None = None
        ) -> tuple[web.ArticleGenHandler, list[dict], io.StringIO]:
            handler = web.ArticleGenHandler.__new__(web.ArticleGenHandler)
            handler.client_address = ("127.0.0.1", 12345)
            handler.path = path

            if raw_body is not None:
                encoded = raw_body
            elif body is not None:
                encoded = json_mod.dumps(body).encode("utf-8")
            else:
                encoded = b""

            handler.rfile = io.BytesIO(encoded)
            handler.headers = {"Content-Length": str(len(encoded))}

            sent = []

            def fake_send_json(data: dict, status: int = 200) -> None:
                handler._run_status = status
                sent.append({"data": data, "status": status})

            handler._send_json = fake_send_json

            stderr_buf = io.StringIO()
            return handler, sent, stderr_buf

        # 1. ideas success
        handler, sent, buf = make_handler("POST", "/api/ideas", {"theme": "delirium"})
        with (
            patch.object(sys, "stderr", buf),
            patch.object(web, "generate_ideas", return_value=["Idea 1", "Idea 2"]),
        ):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("ideas success emits exactly 1 run line", len(lines) == 1)
        check("ideas kind == 'run'", lines[0]["kind"] == "run")
        check("ideas endpoint == '/api/ideas'", lines[0]["endpoint"] == "/api/ideas")
        check("ideas status == 200", lines[0]["status"] == 200)
        check("ideas n_ideas == 2", lines[0]["n_ideas"] == 2)
        check("theme text not in record", "delirium" not in json_mod.dumps(lines[0]))

        # 2. ideas missing theme (400)
        handler, sent, buf = make_handler("POST", "/api/ideas", {"theme": ""})
        with patch.object(sys, "stderr", buf):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("ideas missing theme emits 1 run line", len(lines) == 1)
        check("ideas missing theme status == 400", lines[0]["status"] == 400)
        check("ideas missing theme error == 'missing_theme'", lines[0].get("error") == "missing_theme")

        # 3. ideas raising exception (500)
        handler, sent, buf = make_handler("POST", "/api/ideas", {"theme": "delirium"})
        with (
            patch.object(sys, "stderr", buf),
            patch.object(web, "generate_ideas", side_effect=RuntimeError("Provider exploded")),
        ):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("ideas error emits 1 run line", len(lines) == 1)
        check("ideas error status == 500", lines[0]["status"] == 500)
        check("ideas error == 'RuntimeError'", lines[0].get("error") == "RuntimeError")

        # 4. draft success
        fake_draft = SimpleNamespace(
            papers=[{"title": "Paper 1"}],
            cited_refs=[1],
            curation={"counts": {"direct": 1, "related": 0, "tangential": 0}, "relevance": {1: "direct"}},
            provenance={
                "queries": ["query 1"],
                "named_sources": {"added": 0, "queries": []},
                "full_text_sources": [],
                "model": "openai/gpt-5.6-luna",
            },
            verification={"total": 0, "unverified": [], "misattributed": []},
            style_report={
                "stats": {
                    "sentences": 10,
                    "mean_sentence_words": 15,
                    "hedges_per_sentence": 0.3,
                    "passive_ratio": 0.1,
                },
                "issues": [],
            },
            article={
                "form": "briefing",
                "title": "Test Title",
                "question": "What is the evidence on seclusion?",
                "answer": "Answer here.",
                "keywords": ["seclusion"],
                "findings": ["Finding one [1]."],
                "unknowns": ["Unknown one."],
                "papers_to_open": [{"source": 1, "why": "Landmark trial"}],
            },
            topic="test topic",
            summary=lambda: "1 of 1 screened sources cited",
        )
        handler, sent, buf = make_handler("POST", "/api/draft", {"topic": "seclusion"})
        with (
            patch.object(sys, "stderr", buf),
            patch.object(web, "generate_draft", return_value=fake_draft),
            patch.object(
                gallery, "try_publish", return_value={"id": "g1", "title": "Test Title", "html_url": "u"}
            ),
        ):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("draft success emits 1 run line", len(lines) == 1)
        check("draft status == 200", lines[0]["status"] == 200)
        check("draft endpoint == '/api/draft'", lines[0]["endpoint"] == "/api/draft")
        check("draft screened == 1", lines[0]["screened"] == 1)
        check("draft topic not in json", "seclusion" not in json_mod.dumps(lines[0]))
        check(
            "draft response includes the gallery item", sent[0]["data"].get("gallery", {}).get("id") == "g1"
        )

        handler, sent, buf = make_handler("POST", "/api/draft", {"topic": "seclusion"})
        with (
            patch.object(sys, "stderr", buf),
            patch.object(web, "generate_draft", return_value=fake_draft),
            patch.object(gallery, "try_publish", return_value=None),
        ):
            handler.do_POST()
        check("gallery miss does not fail the draft", sent[0]["status"] == 200)
        check("gallery miss omits the gallery key", "gallery" not in sent[0]["data"])

        # 5. draft raising NoPapersFound (422)
        handler, sent, buf = make_handler("POST", "/api/draft", {"topic": "seclusion"})
        with (
            patch.object(sys, "stderr", buf),
            patch.object(web, "generate_draft", side_effect=NoPapersFound("No literature found")),
        ):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("draft NoPapersFound emits 1 run line", len(lines) == 1)
        check("draft NoPapersFound status == 422", lines[0]["status"] == 422)
        check("draft error == 'NoPapersFound'", lines[0].get("error") == "NoPapersFound")

        # 6. gallery publish success
        handler, sent, buf = make_handler(
            "POST", "/api/gallery", {"html": "<h1>Test</h1><p>content</p>", "title": "Title"}
        )
        with (
            patch.object(sys, "stderr", buf),
            patch.object(gallery, "publish", return_value={"id": "g1", "title": "Title", "html_url": "url"}),
        ):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("gallery publish emits 1 run line", len(lines) == 1)
        check("gallery publish status == 200", lines[0]["status"] == 200)
        check("gallery publish endpoint == '/api/gallery'", lines[0]["endpoint"] == "/api/gallery")

        # 7. gallery publish GalleryError (503)
        handler, sent, buf = make_handler("POST", "/api/gallery", {"html": "<h1>Test</h1><p>content</p>"})
        with (
            patch.object(sys, "stderr", buf),
            patch.object(gallery, "publish", side_effect=gallery.GalleryError("Gist store unavailable")),
        ):
            handler.do_POST()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("gallery error emits 1 run line", len(lines) == 1)
        check("gallery error status == 503", lines[0]["status"] == 503)
        check("gallery error == 'GalleryError'", lines[0].get("error") == "GalleryError")

        # 8. gallery GET list
        handler, sent, buf = make_handler("GET", "/api/gallery")
        with (
            patch.object(sys, "stderr", buf),
            patch.object(gallery, "list_items", return_value=[{"id": "1"}, {"id": "2"}]),
        ):
            handler.do_GET()
        lines = [json_mod.loads(entry) for entry in buf.getvalue().splitlines() if entry.startswith("{")]
        check("gallery GET emits 1 run line", len(lines) == 1)
        check("gallery GET status == 200", lines[0]["status"] == 200)
        check("gallery GET method == 'GET'", lines[0]["method"] == "GET")
        check("gallery GET items == 2", lines[0]["items"] == 2)
    finally:
        shutil.rmtree(web.DRAFTS_DIR, ignore_errors=True)
        web.DRAFTS_DIR = saved_drafts_dir
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
