"""Public gallery publishing and optional gist analytics log."""

from __future__ import annotations

import json
import os

from _offline_helpers import check, run_web_server


def test_visitor_gallery() -> None:
    """Curated showcase reads & unlisted visitor share links via Cloudflare Worker + R2.

    Generating stores an unlisted copy in R2 via the dedicated gallery Worker
    and never auto-adds it to `/index.json`. The front end fetches `/index.json`
    and `/b/<id>` directly from the Worker edge cache without waiting on Render.
    """
    import tempfile
    from unittest.mock import patch

    import requests

    from articlegen import gallery, web

    check("empty html is refused", gallery.validate_html("") is not None)
    check("a script tag is refused", gallery.validate_html("<h1>Hi</h1><script>x</script>") is not None)
    check(
        "an iframe tag is refused",
        gallery.validate_html("<h1>Hi</h1><iframe src='https://x'></iframe>") is not None,
    )
    check(
        "javascript url is refused",
        gallery.validate_html("<h1>Hi</h1><a href='javascript:alert(1)'>x</a>") is not None,
    )
    check("html without a heading is refused", gallery.validate_html("<p>no heading</p>") is not None)
    check(
        "a normal briefing html is accepted",
        gallery.validate_html("<h1>A question</h1><p>findings</p>") is None,
    )
    too_big = "<h1>x</h1>" + ("a" * (gallery.GALLERY_MAX_HTML + 10))
    check("oversize html is refused", gallery.validate_html(too_big) is not None)

    env_keys = (
        "ARTICLEGEN_GALLERY_URL",
        "ARTICLEGEN_GALLERY_WRITE_TOKEN",
        "ARTICLEGEN_STATELESS",
    )
    saved = {k: os.environ.get(k) for k in env_keys}
    original_dir = gallery.GALLERY_DIR
    original_max = gallery.GALLERY_MAX
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        check("a local server can accept shares", gallery.gallery_enabled())
        check("local backend is selected by default", gallery._backend() == "local")

        os.environ["ARTICLEGEN_STATELESS"] = "1"
        check("stateless without gallery url/token cannot publish", not gallery.gallery_enabled())
        check("stateless without gallery url/token is off", gallery._backend() == "off")

        os.environ["ARTICLEGEN_GALLERY_URL"] = "https://gallery.example.workers.dev"
        check("stateless with url only (no write token) stays off for writes", not gallery.gallery_enabled())

        os.environ["ARTICLEGEN_GALLERY_WRITE_TOKEN"] = "ebg_w_test"
        check(
            "url + write token enables the R2 Worker gallery",
            gallery.gallery_enabled() and gallery._backend() == "r2",
        )

        for k in env_keys:
            os.environ.pop(k, None)
        tmp = tempfile.mkdtemp()
        gallery.GALLERY_DIR = tmp
        gallery.GALLERY_MAX = 2
        first = gallery.publish("First question", "<h1>First</h1><p>a</p>")
        second = gallery.publish("Second question", "<h1>Second</h1><p>b</p>")
        third = gallery.publish("Third question", "<h1>Third</h1><p>c</p>")
        items = gallery.list_items()
        check("newest shared briefing is first", items[0]["id"] == third["id"])
        check("the gallery is capped", len(items) == 2)
        check("the oldest dropped off the index", first["id"] not in {i["id"] for i in items})
        check(
            "the dropped file is gone",
            not os.path.exists(os.path.join(tmp, os.path.basename(first["html_url"]))),
        )
        check("local html_url is a gallery path", second["html_url"].startswith("/gallery/"))

        os.environ["ARTICLEGEN_STATELESS"] = "1"
        os.environ.pop("ARTICLEGEN_GALLERY_URL", None)
        os.environ.pop("ARTICLEGEN_GALLERY_WRITE_TOKEN", None)
        check(
            "try_publish is a no-op when the gallery is off",
            gallery.try_publish("T", "<h1>T</h1><p>a</p>") is None,
        )
        os.environ["ARTICLEGEN_GALLERY_URL"] = "https://gallery.example.workers.dev"
        os.environ["ARTICLEGEN_GALLERY_WRITE_TOKEN"] = "ebg_w_test"
        with patch.object(gallery, "publish", return_value={"id": "x"}):
            check(
                "try_publish returns the item when the gallery is on",
                gallery.try_publish("T", "<h1>T</h1><p>a</p>")["id"] == "x",
            )
        with patch.object(gallery, "publish", side_effect=gallery.GalleryError("no")):
            check("try_publish swallows GalleryError", gallery.try_publish("T", "<h1>T</h1><p>a</p>") is None)
        with patch.object(gallery, "publish", side_effect=RuntimeError("boom")):
            check(
                "try_publish swallows unexpected errors",
                gallery.try_publish("T", "<h1>T</h1><p>a</p>") is None,
            )
    finally:
        gallery.GALLERY_DIR = original_dir
        gallery.GALLERY_MAX = original_max
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Cloudflare R2 Worker publish & curated index read
    class _Resp:
        def __init__(self, payload, status=200):
            self.status_code = status
            self._payload = payload
            self.content = b"{}" if payload is not None else b""

        def json(self):
            return self._payload

    calls = []

    def fake_request(method, url, headers=None, json=None, timeout=None):
        calls.append(
            {
                "method": method,
                "url": url,
                "json": json,
                "auth": (headers or {}).get("Authorization"),
            }
        )
        if method == "POST" and url == "https://gallery.example.workers.dev/api/briefings":
            return _Resp(
                {
                    "ok": True,
                    "item": {
                        "id": "abcdef0123456789abcdef0123456789",
                        "title": "R2 title",
                        "date": "2026-12-15T00:00:00Z",
                        "html_url": "https://gallery.example.workers.dev/b/abcdef0123456789abcdef0123456789",
                        "unlisted": True,
                    },
                },
                status=201,
            )
        if method == "GET" and url == "https://gallery.example.workers.dev/index.json":
            return _Resp(
                {
                    "version": 1,
                    "items": [
                        {
                            "id": "curated1",
                            "title": "Curated",
                            "html_url": "https://gallery.example.workers.dev/b/curated1",
                        },
                    ],
                }
            )
        return _Resp({}, status=500)

    saved_r2 = {k: os.environ.get(k) for k in ("ARTICLEGEN_GALLERY_URL", "ARTICLEGEN_GALLERY_WRITE_TOKEN")}
    try:
        os.environ["ARTICLEGEN_GALLERY_URL"] = "https://gallery.example.workers.dev/"
        os.environ["ARTICLEGEN_GALLERY_WRITE_TOKEN"] = "ebg_w_secret"
        with patch.object(requests, "request", fake_request):
            item = gallery.publish("R2 title", "<h1>R2</h1><p>ok</p>")
            curated = gallery.list_items()
        check("worker publish returns the unlisted id", item["id"] == "abcdef0123456789abcdef0123456789")
        check(
            "worker html_url points to /b/<id>",
            item["html_url"].endswith("/b/abcdef0123456789abcdef0123456789"),
        )
        check("worker publish marks item unlisted", item.get("unlisted") is True)
        check(
            "worker publish sends single POST to /api/briefings without touching index",
            len([c for c in calls if c["method"] == "POST"]) == 1
            and calls[0]["url"].endswith("/api/briefings"),
        )
        check(
            "write token is sent as Bearer header, never in URL",
            calls[0]["auth"] == "Bearer ebg_w_secret"
            and all("ebg_w_secret" not in (c["url"] or "") for c in calls),
        )
        check(
            "worker list_items reads /index.json without auth header",
            len(curated) == 1
            and curated[0]["id"] == "curated1"
            and calls[1]["method"] == "GET"
            and calls[1]["auth"] is None,
        )
    finally:
        for k, v in saved_r2.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = open(os.path.join(root, "index.html"), encoding="utf-8").read()
    check(
        "front end gallery base matches the server", f"GALLERY_BASE = '{gallery.DEFAULT_GALLERY_URL}'" in page
    )
    check("front end fetches curated /index.json from Worker", "GALLERY_BASE + '/index.json'" in page)
    check("front end loads /b/<id> from Worker", "GALLERY_BASE + '/b/'" in page)
    check(
        "front end has no personal GitHub gist gallery reads",
        "api.github.com/gists" not in page and "gist.githubusercontent.com" not in page,
    )

    render_yaml = open(os.path.join(root, "render.yaml"), encoding="utf-8").read()
    check("render.yaml declares ARTICLEGEN_GALLERY_URL", "ARTICLEGEN_GALLERY_URL" in render_yaml)
    check(
        "render.yaml declares ARTICLEGEN_GALLERY_WRITE_TOKEN", "ARTICLEGEN_GALLERY_WRITE_TOKEN" in render_yaml
    )

    # Behavioural checks on draft auto-publish + /api/health + /api/gallery endpoints.
    import urllib.error
    import urllib.request

    from articlegen import pipeline as _pipe
    from articlegen.sources import Paper as _Paper

    try_publish_calls: list[tuple[str, str]] = []
    manual_post_called = False
    saved_web_state = (
        web.generate_draft,
        web.STATELESS,
        gallery.try_publish,
        gallery.list_items,
        gallery.publish,
        gallery.gallery_enabled,
        web.ArticleGenHandler._handle_publish_gallery,
    )
    try:
        web.STATELESS = True
        sample_draft = _pipe.Draft(
            topic="Sleep",
            article={
                "title": "Sleep?",
                "answer": "Yes [1].",
                "findings": ["F [1]."],
                "unknowns": [],
                "references": [1],
            },
            papers=[_Paper(title="S1", abstract="a", year=2025)],
            curation={"relevance": {1: "direct"}, "counts": {"direct": 1}},
            verification={"unverified": []},
            provenance={"queries": ["sleep"], "databases": ["OpenAlex"]},
        )
        web.generate_draft = lambda *a, **kw: sample_draft

        def _spy_try_publish(title, html):
            try_publish_calls.append((title, html))
            return {"id": "auto1", "title": title, "url": "https://g/b/auto1"}

        gallery.try_publish = _spy_try_publish
        gallery.list_items = lambda: [{"id": "g1", "title": "Briefing 1"}]
        gallery.publish = lambda title, html: {"id": "pub1", "title": title, "url": "https://g/b/pub1"}
        gallery.gallery_enabled = lambda: True

        orig_manual = web.ArticleGenHandler._handle_publish_gallery

        def _spy_manual(self, payload):
            nonlocal manual_post_called
            manual_post_called = True
            return orig_manual(self, payload)

        web.ArticleGenHandler._handle_publish_gallery = _spy_manual

        status, body, _ = web.produce_draft(
            {
                "topic": "Sleep",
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
            "generating publishes to the gallery",
            status == 200 and len(try_publish_calls) == 1 and body.get("gallery", {}).get("id") == "auto1",
        )
        check("generate does not go through the manual gallery POST", not manual_post_called)
        check(
            "the share-to-gallery button is gone",
            "shareGalleryBtn" not in page and "shareToGallery" not in page,
        )
        select = page[page.index("async function selectDraft") :]
        select = select[: select.index("\n  }\n")]
        check("a finished draft refreshes the public list", "loadPublicPreview" in select)
        check("the page does not POST /api/gallery from generate", "/api/gallery" not in select)

        with run_web_server() as base:
            with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                health_data = json.loads(r.read().decode("utf-8"))
            check("health reports whether the gallery is on", health_data.get("gallery") is True)

            with urllib.request.urlopen(f"{base}/api/gallery", timeout=5) as r:
                gal_data = json.loads(r.read().decode("utf-8"))
            check(
                "GET /api/gallery is served",
                gal_data.get("enabled") is True and len(gal_data.get("items", [])) == 1,
            )

            valid_html = "<!DOCTYPE html><html><head><title>T</title></head><body><article><h1>T</h1><p>ok</p></article></body></html>"
            req = urllib.request.Request(
                f"{base}/api/gallery",
                data=json.dumps({"title": "T", "html": valid_html}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                pub_data = json.loads(r.read().decode("utf-8"))
            check(
                "POST /api/gallery is the publish path",
                pub_data.get("ok") is True and pub_data.get("item", {}).get("id") == "pub1",
            )

            saved_rl = web.RATE_LIMIT_MAX
            web._rate_hits.clear()
            web._rate_hits_all.clear()
            try:
                web.RATE_LIMIT_MAX = 1
                # First hit consumes the quota, second must return 429.
                req1 = urllib.request.Request(
                    f"{base}/api/gallery",
                    data=json.dumps({"title": "T", "html": valid_html}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req1, timeout=5):
                    pass
                req2 = urllib.request.Request(
                    f"{base}/api/gallery",
                    data=json.dumps({"title": "T", "html": valid_html}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                got_429 = False
                try:
                    urllib.request.urlopen(req2, timeout=5)
                except urllib.error.HTTPError as exc:
                    got_429 = exc.code == 429
                check("publish is rate-limited", got_429)
            finally:
                web.RATE_LIMIT_MAX = saved_rl
                web._rate_hits.clear()
                web._rate_hits_all.clear()
    finally:
        (
            web.generate_draft,
            web.STATELESS,
            gallery.try_publish,
            gallery.list_items,
            gallery.publish,
            gallery.gallery_enabled,
            web.ArticleGenHandler._handle_publish_gallery,
        ) = saved_web_state


def test_run_log_gist_is_optional_and_gist_scoped() -> None:
    """Run log private gist sink is opt-in, capped, and never raises."""
    import json as json_mod
    from unittest.mock import patch

    from articlegen import gallery

    saved_env = {k: os.environ.get(k) for k in ("ARTICLEGEN_ANALYTICS_GIST", "ARTICLEGEN_GALLERY_TOKEN")}
    try:
        # 1. Unset: analytics_enabled is False, append_run makes 0 calls
        os.environ.pop("ARTICLEGEN_ANALYTICS_GIST", None)
        os.environ["ARTICLEGEN_GALLERY_TOKEN"] = "ghp_fake"
        check("analytics_enabled is False when gist id is unset", not gallery.analytics_enabled())
        github_calls = []
        with patch.object(gallery, "_github", side_effect=lambda *args, **kwargs: github_calls.append(args)):
            gallery.append_run({"kind": "run", "status": 200})
        check("append_run makes zero calls when gist is unset", len(github_calls) == 0)

        # 2. Set: calls GET then PATCH on /gists/<id>
        os.environ["ARTICLEGEN_ANALYTICS_GIST"] = "secret_gist_123"
        os.environ["ARTICLEGEN_GALLERY_TOKEN"] = "ghp_fake"
        check("analytics_enabled is True when gist and token are set", gallery.analytics_enabled())

        calls = []

        def fake_github(method: str, path: str, body: dict | None = None) -> dict:
            calls.append({"method": method, "path": path, "body": body})
            if method == "GET":
                return {
                    "files": {
                        gallery.ANALYTICS_FILE: {
                            "content": json_mod.dumps({"kind": "run", "t": "2026-08-23T01:00:00Z", "id": 1})
                            + "\n"
                        }
                    }
                }
            if method == "PATCH":
                return {}
            return {}

        with patch.object(gallery, "_github", fake_github):
            gallery.append_run({"kind": "run", "t": "2026-08-23T02:00:00Z", "id": 2})

        check("append_run called GET then PATCH", [c["method"] for c in calls] == ["GET", "PATCH"])
        check(
            "append_run called the right gist id", all(c["path"] == "/gists/secret_gist_123" for c in calls)
        )
        patch_body = calls[1]["body"]
        content = patch_body["files"][gallery.ANALYTICS_FILE]["content"]
        lines = [json_mod.loads(entry) for entry in content.splitlines() if entry.strip()]
        check("written file has 2 lines", len(lines) == 2)
        check("newest record is last", lines[-1]["id"] == 2)

        # 3. Max lines capping
        calls.clear()
        seed_lines = [
            json_mod.dumps({"kind": "run", "id": i}) for i in range(gallery.ANALYTICS_MAX_LINES + 5)
        ]

        def fake_github_overflow(method: str, path: str, body: dict | None = None) -> dict:
            calls.append({"method": method, "path": path, "body": body})
            if method == "GET":
                return {"files": {gallery.ANALYTICS_FILE: {"content": "\n".join(seed_lines) + "\n"}}}
            return {}

        with patch.object(gallery, "_github", fake_github_overflow):
            gallery.append_run({"kind": "run", "id": "latest"})

        content = calls[1]["body"]["files"][gallery.ANALYTICS_FILE]["content"]
        capped_lines = [json_mod.loads(entry) for entry in content.splitlines() if entry.strip()]
        check("capped to ANALYTICS_MAX_LINES", len(capped_lines) == gallery.ANALYTICS_MAX_LINES)
        check("latest line is at the end", capped_lines[-1]["id"] == "latest")

        # 4. Errors in _github are swallowed (GalleryError and RuntimeError)
        with patch.object(gallery, "_github", side_effect=gallery.GalleryError("API 500")):
            gallery.append_run({"kind": "run"})  # must not raise
        check("append_run swallows GalleryError", True)

        with patch.object(gallery, "_github", side_effect=RuntimeError("unexpected network error")):
            gallery.append_run({"kind": "run"})  # must not raise
        check("append_run swallows RuntimeError", True)

        # 5. File name and isolation
        check("append_run targets ANALYTICS_FILE", gallery.ANALYTICS_FILE == "articlegen-runs.jsonl")
        check(
            "append_run does not target GALLERY_INDEX_NAME",
            gallery.ANALYTICS_FILE != gallery.GALLERY_INDEX_NAME,
        )
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
