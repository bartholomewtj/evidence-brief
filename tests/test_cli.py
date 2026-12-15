"""CLI commands (demo, index, queue, rerun, refresh) and documentation invariants."""

from __future__ import annotations

import json
import os

from _offline_helpers import check


def test_demo_and_index() -> None:
    import tempfile

    from articlegen import demo
    from articlegen.render import build_index, render_article, render_markdown

    h = render_article(
        demo.SAMPLE_BRIEFING,
        demo.SAMPLE_PAPERS,
        "Sample topic",
        demo.SAMPLE_CURATION,
        None,
        demo.SAMPLE_PROVENANCE,
    )
    md = render_markdown(
        demo.SAMPLE_BRIEFING,
        demo.SAMPLE_PAPERS,
        "Sample topic",
        demo.SAMPLE_CURATION,
        None,
        demo.SAMPLE_PROVENANCE,
    )
    check("demo briefing html names the artefact", "Evidence briefing" in h)
    check(
        "demo briefing has findings and unknowns", "What the evidence shows" in h and "What remains open" in h
    )
    check("demo briefing has papers to open", "Papers to open first" in h)
    check("demo briefing has no journal Box 1", "Box 1 |" not in h)
    check("demo markdown renders as a briefing", md.startswith("**EVIDENCE BRIEFING**"))
    review = render_article(
        demo.SAMPLE_ARTICLE,
        demo.SAMPLE_PAPERS,
        "Sample topic",
        demo.SAMPLE_CURATION,
        None,
        demo.SAMPLE_PROVENANCE,
    )
    check(
        "the parked Review sample still renders display items",
        all(k in review for k in ("Box 1 |", "Fig. 1 |", "Table 1 |", "Evidence Review")),
    )
    check(
        "demo Review sections run Introduction -> Conclusions",
        demo.SAMPLE_ARTICLE["sections"][0]["heading"] == "Introduction"
        and demo.SAMPLE_ARTICLE["sections"][-1]["heading"].startswith("Conclusions"),
    )
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "2026-01-01-x.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(h)
        idx = build_index(d)
        check("index builds", os.path.exists(idx))
        idx_html = open(idx, encoding="utf-8").read()
        import datetime as _dt

        mtime = _dt.datetime.fromtimestamp(os.path.getmtime(path))
        check("drafts index uses day-month-year", mtime.strftime("%d %b %Y").lstrip("0") in idx_html)
        check("drafts index is not month-first American", mtime.strftime("%b %d, %Y") not in idx_html)


def test_library_queue_loop() -> None:
    """draft --queue-library uses `papers queue`; rerun skips search and sees ingest."""
    import tempfile

    from articlegen import cli, paperfetch, pipeline, sources, web
    from articlegen.pipeline import Draft
    from articlegen.sources import Paper

    class FakeProc:
        def __init__(self, stdout="", returncode=0):
            self.stdout = stdout
            self.stderr = ""
            self.returncode = returncode

    real_run = paperfetch.subprocess.run
    real_which = paperfetch.shutil.which

    def reset():
        paperfetch._AVAILABLE = None
        paperfetch._ARGV = []
        paperfetch._WARNED = False
        paperfetch._BATCH_OK = None
        paperfetch._BATCH_CACHE = {}
        paperfetch._TRIED = {}
        sources.clear_search_cache()

    check(
        "get still suppresses auto-queueing",
        all(paperfetch._child_env().get(v) == "1" for v in paperfetch._NO_QUEUE_ENV_VARS),
    )

    paywalled = Paper(
        title="Closed landmark",
        abstract="a",
        doi="10.9999/paywalled",
        venue="JAMA",
        year=2018,
        full_text_not_oa=True,
        oa_tried="europepmc,unpaywall",
    )
    article = {
        "title": "t",
        "abstract": "x",
        "keywords": [],
        "sections": [],
        "key_points": [],
        "glossary": [],
        "references": [1],
        "findings": ["a finding [1]"],
    }
    original = Draft(
        topic="topic",
        article=article,
        papers=[paywalled],
        curation={"relevance": {1: "direct"}, "counts": {"direct": 1}},
        provenance={
            "queries": ["q"],
            "databases": ["OpenAlex"],
            "full_text_sources": [],
            "date": "1 September 2026",
        },
    )

    try:
        reset()
        paperfetch.shutil.which = lambda cmd: "papers" if cmd == "papers" else None
        queue_calls = []

        def queue_runner(argv, **kw):
            queue_calls.append(list(argv))
            return FakeProc(stdout=json.dumps({"status": "queued", "doi": "10.9999/paywalled"}))

        paperfetch.subprocess.run = queue_runner
        n = paperfetch.queue_paywalled(original.paywalled_cited())
        check("queue_paywalled queues one DOI", n == 1)
        check(
            "queue_paywalled uses papers queue, not get",
            "queue" in queue_calls[0] and "get" not in queue_calls[0],
        )
        check("queue_paywalled passes title", "--title" in queue_calls[0])
        check("queue_paywalled passes tried from the first run", "europepmc,unpaywall" in queue_calls[0])

        saved_generate = cli.generate_draft
        gen_calls: list[str] = []
        cli.generate_draft = lambda topic, **kw: gen_calls.append(topic) or original
        with tempfile.TemporaryDirectory() as d:
            saved_cwd = os.getcwd()
            os.chdir(d)
            try:
                queue_calls.clear()
                check(
                    "draft without the flag does not queue", cli.main(["draft", "topic", "--name", "x"]) == 0
                )
                check("cmd_draft still goes through generate_draft", gen_calls == ["topic"])
                check("cmd_draft does not call papers queue itself", queue_calls == [])
                queue_calls.clear()
                check(
                    "draft --queue-library exits 0",
                    cli.main(["draft", "topic", "--name", "y", "--queue-library"]) == 0,
                )
                check("draft --queue-library called papers queue", any("queue" in c for c in queue_calls))
            finally:
                os.chdir(saved_cwd)
        cli.generate_draft = saved_generate

        # Hosted web path never queues for library pickup even on paywalled drafts.
        from articlegen import gallery as _gal

        queue_calls.clear()
        saved_web_q = (web.generate_draft, web.STATELESS, _gal.try_publish)
        try:
            web.STATELESS = True
            web.generate_draft = lambda *a, **kw: original
            _gal.try_publish = lambda *a, **kw: None
            web.produce_draft(
                {
                    "topic": "topic",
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
            web.generate_draft, web.STATELESS, _gal.try_publish = saved_web_q
        check("the hosted app never queues for library pickup", queue_calls == [])

        # rerun: first-run paper was paywalled; ingest now returns full text.
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as tf:
            tf.write("Ingested full text: 41.7% responded.")
            tf_path = tf.name
        reset()
        paperfetch.shutil.which = lambda cmd: "papers" if cmd == "papers" else None

        def ingest_runner(argv, **kw):
            argv = list(argv)
            if "status" in argv:
                return FakeProc(stdout=json.dumps({"mailto_set": True, "s2_key_set": True}))
            return FakeProc(
                stdout=json.dumps(
                    {
                        "status": "ok",
                        "doi": "10.9999/paywalled",
                        "read": tf_path,
                    }
                )
            )

        paperfetch.subprocess.run = ingest_runner
        saved = (
            pipeline.write_briefing,
            pipeline.write_article,
            pipeline.enforce_style,
            pipeline.enforce_statistics,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.plan_queries,
        )
        rewritten = []

        def fake_compose(topic, papers, **kw):
            rewritten.append([p.full_text for p in papers])
            out = dict(article)
            out["findings"] = ["41.7% responded [1]"]
            return out

        def _poison_stage(stage_name):
            def _boom(*a, **kw):
                raise AssertionError(f"rerun must skip {stage_name}")

            return _boom

        pipeline.write_briefing = fake_compose
        pipeline.write_article = fake_compose
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
        pipeline.enforce_statistics = lambda a, papers, **kw: (
            a,
            {"unverified": []},
            kw.get("style_report") or {},
        )
        pipeline.gather_evidence = _poison_stage("gather_evidence")
        pipeline.curate_sources = _poison_stage("curate_sources")
        pipeline.plan_queries = _poison_stage("plan_queries")
        try:
            with tempfile.TemporaryDirectory() as d:
                saved_cwd = os.getcwd()
                os.chdir(d)
                try:
                    os.makedirs("drafts")
                    man = os.path.join("drafts", "first.json")
                    with open(man, "w", encoding="utf-8") as f:
                        json.dump(original.to_dict(), f)
                    check(
                        "rerun exits 0 (skipping search, curation, and plan_queries)",
                        cli.main(["rerun", man]) == 0,
                    )
                    rerun_path = os.path.join("drafts", "first-rerun.json")
                    check("rerun writes a new manifest", os.path.isfile(rerun_path))
                    with open(rerun_path, encoding="utf-8") as f:
                        second = Draft.from_dict(json.load(f))
                    check("rerun attached ingested full text", "41.7%" in (second.papers[0].full_text or ""))
                    check(
                        "Methods records the second run's full-text sources",
                        second.provenance.get("full_text_sources") == [1],
                    )
                    check(
                        "the writer saw the ingested text", rewritten and "41.7%" in (rewritten[0][0] or "")
                    )
                    check("rerun kept the first run's queries", second.provenance.get("queries") == ["q"])
                finally:
                    os.chdir(saved_cwd)
        finally:
            (
                pipeline.write_briefing,
                pipeline.write_article,
                pipeline.enforce_style,
                pipeline.enforce_statistics,
                pipeline.gather_evidence,
                pipeline.curate_sources,
                pipeline.plan_queries,
            ) = saved
            os.unlink(tf_path)
    finally:
        paperfetch.subprocess.run = real_run
        paperfetch.shutil.which = real_which
        reset()


def test_refresh_reports_new_direct() -> None:
    """`refresh` re-runs a manifest's queries, labels only what's new, and
    prints the new direct records without writing anything unless --rewrite."""
    import contextlib
    import io
    import tempfile

    from articlegen import cli, paperfetch, pipeline, sources
    from articlegen.pipeline import Draft
    from articlegen.sources import Paper

    known = Paper(title="Known study", abstract="a", doi="10.1111/known", venue="JAMA", year=2020)
    article = {
        "title": "t",
        "abstract": "x",
        "keywords": [],
        "sections": [],
        "key_points": [],
        "glossary": [],
        "references": [1],
        "findings": ["a finding [1]"],
    }
    original = Draft(
        topic="topic",
        article=article,
        papers=[known],
        curation={"relevance": {1: "direct"}, "counts": {"direct": 1}},
        provenance={
            "queries": ["seclusion reduction"],
            "databases": ["OpenAlex"],
            "full_text_sources": [],
            "date": "1 September 2026",
        },
    )

    dup = Paper(title="Known study", abstract="a", doi="10.1111/known", venue="JAMA", year=2020)
    new = Paper(title="Brand new trial", abstract="b", doi="10.2222/new", venue="BMJ", year=2026)

    saved_plan = pipeline.plan_queries
    saved_gather = pipeline.gather_evidence
    saved_curate = pipeline.curate_sources
    saved_compose = (pipeline.write_briefing, pipeline.write_article)
    saved_enforce = (pipeline.enforce_style, pipeline.enforce_statistics)
    saved_ft = (pipeline.resolve_pmcid, pipeline.fetch_full_text, paperfetch.available)

    gather_calls = []
    curate_calls = []
    compose_calls = []

    def _no_plan(*a, **kw):
        raise AssertionError("refresh_draft must never call plan_queries")

    def fake_gather(queries, **kw):
        gather_calls.append(list(queries))
        return [dup, new]

    def fake_curate(topic, papers, **kw):
        curate_calls.append(list(papers))
        return {"relevance": {1: "direct"}, "counts": {"direct": 1}}

    def fake_compose(topic, papers, **kw):
        compose_calls.append(topic)
        out = dict(article)
        out["references"] = [1, 2]
        out["findings"] = ["a finding [1]", "a new finding [2]"]
        return out

    pipeline.plan_queries = _no_plan
    pipeline.gather_evidence = fake_gather
    pipeline.curate_sources = fake_curate
    pipeline.write_briefing = fake_compose
    pipeline.write_article = fake_compose
    pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
    pipeline.enforce_statistics = lambda a, papers, **kw: (
        a,
        {"unverified": []},
        kw.get("style_report") or {},
    )
    pipeline.resolve_pmcid = lambda *a, **kw: False
    pipeline.fetch_full_text = lambda *a, **kw: ""
    paperfetch.available = lambda log=None: False

    try:
        sources.clear_search_cache()
        with tempfile.TemporaryDirectory() as d:
            saved_cwd = os.getcwd()
            os.chdir(d)
            try:
                os.makedirs("drafts")
                man = os.path.join("drafts", "first.json")
                with open(man, "w", encoding="utf-8") as f:
                    json.dump(original.to_dict(), f)
                with open(man, "rb") as f:
                    before = f.read()
                before_listing = sorted(os.listdir("drafts"))

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    check("refresh exits 0", cli.main(["refresh", man]) == 0)
                out = buf.getvalue()

                check(
                    "refresh re-ran the manifest's queries",
                    gather_calls and gather_calls[0] == ["seclusion reduction"],
                )
                check(
                    "only the new record was labelled",
                    len(curate_calls) == 1
                    and len(curate_calls[0]) == 1
                    and curate_calls[0][0].doi == "10.2222/new",
                )
                check("stdout names the new record", "Brand new trial" in out)
                check("stdout shows the manifest's date", "1 September 2026" in out)
                check("stdout carries the refresh summary", "REFRESH_SUMMARY: 1 new direct record" in out)
                check("stdout does not report the already-screened record as new", "Known study" not in out)

                with open(man, "rb") as f:
                    after = f.read()
                check("the manifest is untouched", before == after)
                check(
                    "no refresh files were written",
                    not os.path.isfile(os.path.join("drafts", "first-refresh.json"))
                    and not os.path.isfile(os.path.join("drafts", "first-refresh.html"))
                    and not os.path.isfile(os.path.join("drafts", "first-refresh.md"))
                    and not os.path.isfile(os.path.join("drafts", "index.html")),
                )
                check(
                    "drafts/ directory listing is unchanged", sorted(os.listdir("drafts")) == before_listing
                )
                check("no compose call happened without --rewrite", compose_calls == [])

                compose_calls.clear()
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    check("refresh --rewrite exits 0", cli.main(["refresh", man, "--rewrite"]) == 0)
                refresh_path = os.path.join("drafts", "first-refresh.json")
                check("--rewrite wrote a new manifest", os.path.isfile(refresh_path))
                with open(refresh_path, encoding="utf-8") as f:
                    rewritten = Draft.from_dict(json.load(f))
                check("the rewritten draft has both papers", len(rewritten.papers) == 2)
                check("the second paper is the new record", rewritten.papers[1].doi == "10.2222/new")
                check(
                    "the new record is labelled direct",
                    rewritten.curation.get("relevance", {}).get(2) == "direct",
                )
                check(
                    "provenance records what it was refreshed from",
                    rewritten.provenance.get("refreshed_from", {}).get("date") == "1 September 2026",
                )
            finally:
                os.chdir(saved_cwd)
    finally:
        pipeline.plan_queries = saved_plan
        pipeline.gather_evidence = saved_gather
        pipeline.curate_sources = saved_curate
        pipeline.write_briefing, pipeline.write_article = saved_compose
        pipeline.enforce_style, pipeline.enforce_statistics = saved_enforce
        pipeline.resolve_pmcid, pipeline.fetch_full_text, paperfetch.available = saved_ft
        sources.clear_search_cache()


def test_claude_md_still_describes_this_code() -> None:
    """Every file, test and constant CLAUDE.md names must still exist.

    The doc says "Read this first" and is loaded into every session, so it is
    trusted on sight — which makes a wrong line worse than a missing one. By
    the audit on 12 August it named `.github/workflows/pages.yml` (the file is
    `deploy-pages.yml`), documented three FULLTEXT constants that no longer
    matched the code, listed `SUBSTANCE_RULES` without `under-length`, and
    described Groq as the default provider after Groq had been removed in the
    same session (issue #114).

    The CI gate makes someone *think* about the doc on every code PR. This
    catches the drift that survives thinking about it: a rename lands, the doc
    still names the old thing, and nobody re-reads the paragraph around it.
    """
    import re as _re

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Both halves of the split (#99). CLAUDE.md holds the invariants,
    # docs/decisions.md the settled history — and drift is as bad in the
    # second: a post-mortem naming a function that no longer exists sends the
    # next reader looking for it.
    # Those optional local notes are not in the public tree; skip when absent.
    names = ("CLAUDE.md", "docs/decisions.md")
    if not all(os.path.isfile(os.path.join(root, name)) for name in names):
        print("SKIP test_claude_md_still_describes_this_code (docs not in this checkout)")
        return
    doc = "\n".join(open(os.path.join(root, name), encoding="utf-8").read() for name in names)

    # 1. Paths. Anything backticked that looks like a repo file must be one.
    #    This is the check that would have caught `pages.yml`.
    #
    #    ...except where the docs are *quoting* the wrong name, which is what
    #    the #114 post-mortem does: "it named `pages.yml` (the file is
    #    `deploy-pages.yml`)". Same shape as the Groq rule below — a
    #    retrospective marker on the line is what separates a record of the
    #    error from a claim about the code.
    searched = ("", "articlegen", "tests", "docs", ".github/workflows", "deploy")
    retrospective = ("the file is", "no longer", "used to", "was renamed", "renamed", "it named", "removed")
    lines_for = {}
    for line in doc.splitlines():
        for path in _re.findall(r"`([\w./-]+\.(?:py|md|yml|yaml|html|json|txt|sh))`", line):
            lines_for.setdefault(path, []).append(line.lower())

    for path, lines in sorted(lines_for.items()):
        if path.startswith(("http", "~")):
            continue
        if all(any(m in ln for m in retrospective) for ln in lines):
            continue  # only ever mentioned as a thing that changed
        found = any(os.path.exists(os.path.join(root, d, path)) for d in searched)
        check(f"the docs name a file that exists: {path}", found)

    # 2. Test names. The doc cites guard tests by name; a renamed test leaves
    #    the sentence pointing at nothing, and prose that points at nothing
    #    stops being a pointer and becomes folklore.
    import pathlib as _pathlib

    tests_dir = _pathlib.Path(root) / "tests"
    suites = "\n".join(p.read_text(encoding="utf-8") for p in sorted(tests_dir.glob("test_*.py")))
    for test_name in sorted(set(_re.findall(r"`(test_\w+)`", doc))):
        check(f"CLAUDE.md cites a test that exists: {test_name}", f"def {test_name}(" in suites)

    # 3. Named constants. Same argument, and the FULLTEXT trio is the case that
    #    actually drifted while the paragraph around it read as authoritative.
    from articlegen import gallery, llm, paperfetch, pipeline, render, sources, style, verify, web, writer

    modules = (gallery, llm, paperfetch, pipeline, render, sources, style, verify, web, writer)
    pkg_dir = _pathlib.Path(root) / "articlegen"
    haystack = "".join(p.read_text(encoding="utf-8") for p in sorted(pkg_dir.rglob("*.py")))
    haystack += (_pathlib.Path(root) / "index.html").read_text(encoding="utf-8")
    for const in sorted(set(_re.findall(r"`([A-Z][A-Z0-9_]{4,})`", doc))):
        if const in ("CLAUDE", "README", "SOURCE", "HTTP", "TODO", "JATS"):
            continue
        check(
            f"CLAUDE.md names a constant that exists: {const}",
            any(hasattr(m, const) for m in modules) or const in haystack,
        )

    # 4. A removed provider must not read as *current*. Groq was described as
    #    the default provider throughout the doc for a whole session after it
    #    was deleted from the code. Explaining why it went is exactly what the
    #    doc is for, so only present-tense currency is banned.
    from articlegen.llm import _PROVIDER_DEFAULT_MODELS

    check("groq really is gone from the code", "groq" not in _PROVIDER_DEFAULT_MODELS)
    currency = ("is the default", "default provider", "currently the default", "we use groq", "runs on groq")
    # Recounting the error is legitimate — "Groq described as the default after
    # it was deleted" is a sentence this file should contain. A retrospective
    # marker anywhere on the line is what separates the history from a claim.
    retrospective = (
        "was",
        "were",
        "had",
        "after",
        "until",
        "used to",
        "removed",
        "gone",
        "no longer",
        "era",
        "reinstate",
        "old",
    )
    for line in doc.splitlines():
        lowered = line.lower()
        if "groq" in lowered and any(m in lowered for m in currency):
            check(
                f"CLAUDE.md does not call groq current: {line.strip()[:56]!r}",
                any(m in lowered for m in retrospective),
            )
    check("and the doc says outright that it was removed", "groq was removed" in doc.lower())
