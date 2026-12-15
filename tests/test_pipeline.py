"""End-to-end draft pipeline orchestration, manifests, citation expansion, and eval harness."""

from __future__ import annotations

import json
import os
import sys

from _offline_helpers import check, run_web_server


def test_pipeline_is_shared() -> None:
    """Both entry points must run the same pipeline.

    The web handler used to have its own copy that skipped the prose-style gate
    and never built provenance, so web-generated articles came out without the
    enforced hedging and with an incomplete Methods section.
    """
    import tempfile as _tf

    from articlegen import cli, gallery, pipeline, web, writer
    from articlegen.sources import Paper as _Paper

    sample_draft = pipeline.Draft(
        topic="Topic",
        article={
            "title": "Q?",
            "answer": "A [1].",
            "findings": ["F [1]."],
            "unknowns": [],
            "references": [1],
        },
        papers=[_Paper(title="P1", abstract="a", year=2025)],
        curation={"relevance": {1: "direct"}, "counts": {"direct": 1}},
        verification={"unverified": []},
        provenance={"queries": ["q1"], "databases": ["OpenAlex"]},
    )

    # 1. Both CLI and web dispatch through generate_draft without re-running stages.
    def _poison(name):
        def _boom(*a, **kw):
            raise AssertionError(f"entry point bypassed generate_draft and called {name}")

        return _boom

    cli_calls: list[str] = []
    web_calls: list[str] = []
    saved_entry = (
        cli.generate_draft,
        web.generate_draft,
        web.STATELESS,
        gallery.try_publish,
        writer.plan_queries,
        writer.curate_sources,
        writer.write_article,
        writer.write_briefing,
    )
    try:
        writer.plan_queries = _poison("plan_queries")
        writer.curate_sources = _poison("curate_sources")
        writer.write_article = _poison("write_article")
        writer.write_briefing = _poison("write_briefing")
        gallery.try_publish = lambda *a, **kw: None
        web.STATELESS = True

        cli.generate_draft = lambda topic, **kw: cli_calls.append(topic) or sample_draft
        web.generate_draft = lambda topic, **kw: web_calls.append(topic) or sample_draft

        with _tf.TemporaryDirectory() as d:
            saved_cwd = os.getcwd()
            os.chdir(d)
            try:
                cli.main(["draft", "Topic", "--name", "shared"])
            finally:
                os.chdir(saved_cwd)

        status, _, _ = web.produce_draft(
            {
                "topic": "Topic",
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
        (
            cli.generate_draft,
            web.generate_draft,
            web.STATELESS,
            gallery.try_publish,
            writer.plan_queries,
            writer.curate_sources,
            writer.write_article,
            writer.write_briefing,
        ) = saved_entry

    check("cli.cmd_draft calls generate_draft without bypassing stages", cli_calls == ["Topic"])
    check(
        "web.produce_draft calls generate_draft without bypassing stages",
        status == 200 and web_calls == ["Topic"],
    )

    # 2. pipeline.generate_draft writes a briefing by default, a Review with long=True,
    #    enforces style, and builds provenance with the executed queries.
    called_stages: list[str] = []
    saved_pipe = (
        pipeline._preflight_sources,
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_briefing,
        pipeline.write_article,
        pipeline.enforce_style,
        pipeline.enforce_statistics,
        pipeline._retrieve_full_texts,
        pipeline._named_source_pass,
        pipeline._referenced_source_pass,
        pipeline.label_designs,
    )
    try:
        pipeline._preflight_sources = lambda *a, **kw: None
        pipeline.plan_queries = lambda *a, **kw: (["q1", "q2"], "c")
        pipeline.gather_evidence = lambda *a, **kw: [_Paper(title="P1", abstract="a", year=2025)]
        pipeline.curate_sources = lambda *a, **kw: {"relevance": {1: "direct"}, "counts": {"direct": 1}}
        pipeline.write_briefing = lambda *a, **kw: (
            called_stages.append("write_briefing")
            or {"title": "Q?", "answer": "A.", "findings": ["F [1]."], "unknowns": [], "references": [1]}
        )
        pipeline.write_article = lambda *a, **kw: (
            called_stages.append("write_article")
            or {"title": "R", "abstract": "A.", "sections": [], "key_points": [], "references": [1]}
        )
        pipeline.enforce_style = lambda a, **kw: (
            called_stages.append("enforce_style") or (a, {"issues": [], "stats": {}})
        )
        pipeline.enforce_statistics = lambda a, p, **kw: (a, {"unverified": []}, {})
        pipeline._retrieve_full_texts = lambda *a, **kw: ([], 0, 0, 0, 0, "")
        pipeline._named_source_pass = lambda *a, **kw: {"queries": [], "added": 0}
        pipeline._referenced_source_pass = lambda *a, **kw: {"seeds": [], "cited_seed": "", "added": 0}
        pipeline.label_designs = lambda *a, **kw: {}

        d_brief = pipeline.generate_draft("Q?")
        d_long = pipeline.generate_draft("Q?", long=True)
    finally:
        (
            pipeline._preflight_sources,
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_briefing,
            pipeline.write_article,
            pipeline.enforce_style,
            pipeline.enforce_statistics,
            pipeline._retrieve_full_texts,
            pipeline._named_source_pass,
            pipeline._referenced_source_pass,
            pipeline.label_designs,
        ) = saved_pipe

    check("pipeline writes a briefing by default", "write_briefing" in called_stages)
    check("pipeline keeps the Review writer for --long", "write_article" in called_stages)
    check("pipeline enforces style", called_stages.count("enforce_style") == 2)
    check(
        "pipeline builds provenance",
        d_brief.provenance.get("queries") == ["q1", "q2"]
        and d_long.provenance.get("queries") == ["q1", "q2"],
    )


def test_dead_sources_fail_before_the_caller_is_billed() -> None:
    """A doomed run must not spend an LLM call first.

    `plan_queries` is paid and runs before anything touches a scholarly API, so
    on a day when every API refuses, the caller paid for a run that could never
    have worked (issue #96). The pre-flight probe can only refuse on the same
    condition `generate_draft` already raises on afterwards — *every* source
    errored, not merely no results — so it cannot block a draft that would have
    succeeded.
    """
    import time

    from articlegen import pipeline

    def reset(ok=0.0, fail=(0.0, "")):
        pipeline._sources_last_ok = ok
        pipeline._sources_last_fail = fail

    real_gather = pipeline.gather_evidence
    real_plan = pipeline.plan_queries
    calls = []

    def all_sources_down(queries, **kwargs):
        calls.append(queries)
        outcomes = kwargs.get("outcomes")
        if outcomes is not None:
            for name in ("semantic_scholar", "openalex", "europe_pmc"):
                outcomes.append(
                    {
                        "source": name,
                        "query": queries[0],
                        "count": 0,
                        "error": "429 Too Many Requests",
                        "cached": False,
                    }
                )
        return []

    try:
        pipeline.gather_evidence = all_sources_down
        plan_called = [0]
        pipeline.plan_queries = lambda *a, **kw: (
            plan_called.__setitem__(0, plan_called[0] + 1) or (["q"], "c")
        )
        reset()
        try:
            pipeline.generate_draft("light therapy")
        except pipeline.NoPapersFound:
            pass
        check("the probe runs before the first paid call", plan_called[0] == 0)
        pipeline.plan_queries = real_plan

        reset()
        raised = None
        try:
            pipeline._preflight_sources("light therapy", lambda m: None)
        except pipeline.NoPapersFound as exc:
            raised = exc
        check("every source failing refuses the run", raised is not None)
        check(
            "and names it as the sources' problem, not the topic's",
            raised is not None and raised.sources_failed and "not a problem with the topic" in str(raised),
        )
        check("and says nothing was charged", "nothing has been charged" in str(raised))

        # A second request must not re-probe dead sources — it reuses the verdict.
        before = len(calls)
        try:
            pipeline._preflight_sources("light therapy", lambda m: None)
        except pipeline.NoPapersFound:
            pass
        check("a recent failure is reused rather than re-probed", len(calls) == before)

        # And a server that heard from a source recently skips the probe, so
        # this is not a tax on every request of a healthy deployment.
        reset(ok=time.time())
        before = len(calls)
        pipeline._preflight_sources("light therapy", lambda m: None)
        check("a recently healthy server does not probe at all", len(calls) == before)

        # Sources answering with no results is a topic problem, not an outage:
        # the probe must let that through to the real gather.
        def answered_but_empty(queries, **kwargs):
            calls.append(queries)
            outcomes = kwargs.get("outcomes")
            if outcomes is not None:
                outcomes.append(
                    {"source": "europe_pmc", "query": queries[0], "count": 0, "error": "", "cached": False}
                )
            return []

        pipeline.gather_evidence = answered_but_empty
        reset()
        pipeline._preflight_sources("a topic with no literature", lambda m: None)
        check("a source that answered with nothing does not refuse the run", True)
    finally:
        pipeline.gather_evidence = real_gather
        pipeline.plan_queries = real_plan
        reset()


def test_draft_summary() -> None:
    from articlegen.pipeline import Draft
    from articlegen.sources import Paper

    papers = [Paper(title=f"P{i}", abstract="a", year=2020) for i in range(1, 6)]
    clean = Draft(
        topic="t",
        article={"references": [1, 2, 3]},
        papers=papers,
        curation={"relevance": {1: "direct", 2: "direct", 3: "related"}},
        verification={"unverified": []},
        style_report={"issues": [], "stats": {}},
    )
    check("counts cited sources", clean.summary().startswith("3 of 5 screened sources cited"))
    check("counts direct sources", "2 directly on-topic" in clean.summary())
    check("clean prose reported", "prose style clean" in clean.summary())

    messy = Draft(
        topic="t",
        article={"references": [1, 2]},
        papers=papers,
        curation={"relevance": {1: "related", 2: "tangential"}},
        verification={"unverified": ["42%"]},
        style_report={
            "issues": [{"severity": "error", "rule": "boosters", "detail": "clearly"}],
            "stats": {},
        },
    )
    summary = messy.summary()
    check("unverified figures flagged", "1 figure(s) not found" in summary)
    check("no direct source flagged", "no directly on-topic source found" in summary)
    check("style issues flagged", "prose-style issue(s)" in summary)

    out_of_range = Draft(topic="t", article={"references": [1, 99, "x"]}, papers=papers)
    check(
        "ignores out-of-range references", out_of_range.summary().startswith("1 of 5 screened sources cited")
    )


def test_run_manifest_round_trips() -> None:
    """A draft survives the trip to JSON and back, and renders the same page.

    `articlegen draft` used to write HTML and Markdown and nothing else, so
    the paper pool, labels, excerpts and verification were gone when the
    process ended. The manifest keeps them; this pins that nothing is lost on
    the way through JSON (int keys, tuples, full text) and that `render`
    rebuilds the exact page the run wrote.
    """
    import copy
    import tempfile

    from articlegen import cli, demo, pipeline, render, style, verify, web
    from articlegen.pipeline import Draft
    from articlegen.sources import full_text_excerpts

    papers = copy.deepcopy(demo.SAMPLE_PAPERS)
    papers[0].full_text = "Replay was seen in 61% of trials. " * 600
    papers[0].full_text_via = "papers"
    papers[1].publication_types = ("journal article", "review")
    article = copy.deepcopy(demo.SAMPLE_BRIEFING)
    article["findings"] = list(article["findings"]) + [
        "Replay was seen in 61% of trials, and 23% elsewhere [1]."
    ]
    original = Draft(
        topic="the functions of sleep in the brain",
        article=article,
        papers=papers,
        curation=copy.deepcopy(demo.SAMPLE_CURATION),
        verification=verify.check_statistics(article, papers),
        provenance=dict(
            demo.SAMPLE_PROVENANCE,
            date="1 September 2026",
            full_text_sources=[1],
            full_text_via={"papers": 1, "europe_pmc": 0},
        ),
        style_report=style.check_style(article, direct_sources=3),
        excerpts=full_text_excerpts(papers),
    )
    check("the fixture has an excerpt to carry", original.excerpts.get(1, "").startswith("Replay"))
    check("the fixture has a flagged figure to carry", "23%" in original.verification["unverified"])

    manifest = original.to_dict()
    check("manifest carries its version", manifest.get("manifest_version") == pipeline.MANIFEST_VERSION)
    check(
        "manifest has the expected top-level keys",
        set(manifest)
        == {
            "manifest_version",
            "topic",
            "article",
            "papers",
            "curation",
            "verification",
            "provenance",
            "style_report",
            "excerpts",
        },
    )
    text = json.dumps(manifest, ensure_ascii=False, indent=2)
    restored = Draft.from_dict(json.loads(text))
    check("from_dict(to_dict(d)) == d", restored == original)
    check("relevance keys come back as ints", all(isinstance(k, int) for k in restored.curation["relevance"]))
    check("excerpt keys come back as ints", list(restored.excerpts) == [1])
    check(
        "publication types come back as a tuple",
        restored.papers[1].publication_types == ("journal article", "review"),
    )
    check(
        "full text and its route survive",
        restored.papers[0].full_text == papers[0].full_text and restored.papers[0].full_text_via == "papers",
    )

    def render_args(d):
        return (d.article, d.papers, d.topic, d.curation, d.verification, d.provenance, d.style_report)

    html_a, html_b = (
        render.render_article(*render_args(original)),
        render.render_article(*render_args(restored)),
    )
    md_a, md_b = (
        render.render_markdown(*render_args(original)),
        render.render_markdown(*render_args(restored)),
    )
    check("restored draft renders identical HTML", html_a == html_b)
    check("restored draft renders identical Markdown", md_a == md_b)
    check("the page is stamped with the run's date, not today's", "Generated 1 September 2026" in html_a)
    check(
        "re-verifying against the stored excerpts reproduces the result",
        verify.check_statistics(restored.article, restored.papers) == original.verification,
    )

    # The CLI writes the manifest beside the HTML, `render` rebuilds the
    # same bytes from it with no pipeline call, and the web server never writes a manifest.
    saved_generate, saved_cwd = cli.generate_draft, os.getcwd()
    try:
        cli.generate_draft = lambda *a, **kw: original
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            check("draft exits 0", cli.main(["draft", original.topic, "--name", "x"]) == 0)
            html_path, json_path = os.path.join("drafts", "x.html"), os.path.join("drafts", "x.json")
            check(
                "draft still writes HTML and Markdown",
                os.path.isfile(html_path) and os.path.isfile(os.path.join("drafts", "x.md")),
            )
            check("draft writes the manifest beside them", os.path.isfile(json_path))
            with open(json_path, encoding="utf-8") as f:
                on_disk = json.load(f)
            check("the manifest on disk is version 1", on_disk.get("manifest_version") == 1)
            run_html = open(html_path, encoding="utf-8").read()
            run_md = open(os.path.join("drafts", "x.md"), encoding="utf-8").read()
            os.remove(html_path)
            os.remove(os.path.join("drafts", "x.md"))

            # Poison cli.generate_draft so calling the pipeline during `render` fails loudly.
            def _no_pipeline(*a, **kw):
                raise AssertionError("render must never invoke generate_draft")

            cli.generate_draft = _no_pipeline
            check("render exits 0 without running the pipeline", cli.main(["render", json_path]) == 0)
            check("render rebuilds the same HTML", open(html_path, encoding="utf-8").read() == run_html)
            check(
                "render rebuilds the same Markdown",
                open(os.path.join("drafts", "x.md"), encoding="utf-8").read() == run_md,
            )

            on_disk["manifest_version"] = 99
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(on_disk, f)
            check("an unsupported manifest version is refused", cli.main(["render", json_path]) == 1)

            # Local web mode writes HTML/MD/index but never a .json manifest.
            from articlegen import gallery as _gal

            web_dir = os.path.join(d, "web_drafts")
            saved_web_m = (web.generate_draft, web.STATELESS, web.DRAFTS_DIR, _gal.try_publish)
            try:
                web.STATELESS = False
                web.DRAFTS_DIR = web_dir
                web.generate_draft = lambda *a, **kw: original
                _gal.try_publish = lambda *a, **kw: None
                web.produce_draft(
                    {
                        "topic": original.topic,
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
                web.generate_draft, web.STATELESS, web.DRAFTS_DIR, _gal.try_publish = saved_web_m
            json_files = [f for f in os.listdir(web_dir) if f.endswith(".json")]
            check("the web server never writes a manifest", json_files == [])
            os.chdir(saved_cwd)
    finally:
        cli.generate_draft = saved_generate
        os.chdir(saved_cwd)

    # The pipeline captures the excerpt map itself once papers have full text.
    from articlegen.sources import Paper as _Paper

    ft_paper = _Paper(title="Full paper", abstract="abs", year=2025)
    saved_pipe = (
        pipeline._preflight_sources,
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_briefing,
        pipeline.enforce_style,
        pipeline.enforce_statistics,
        pipeline._retrieve_full_texts,
        pipeline._named_source_pass,
        pipeline._referenced_source_pass,
        pipeline.label_designs,
    )
    try:
        pipeline._preflight_sources = lambda *a, **kw: None
        pipeline.plan_queries = lambda *a, **kw: (["q"], "c")
        pipeline.gather_evidence = lambda *a, **kw: [ft_paper]
        pipeline.curate_sources = lambda *a, **kw: {"relevance": {1: "direct"}, "counts": {"direct": 1}}
        pipeline.write_briefing = lambda *a, **kw: {
            "title": "Q?",
            "answer": "A.",
            "findings": ["F [1]."],
            "unknowns": [],
            "references": [1],
        }

        def _fake_ft(ps, order, log, **kw):
            ps[0].full_text = "## Results\n\nEffect size 0.42 across 100 patients."
            return ([1], 1, 0, 0, 0, "ran out")

        pipeline._retrieve_full_texts = _fake_ft
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
        pipeline.enforce_statistics = lambda a, p, **kw: (a, {"unverified": []}, {})
        pipeline._named_source_pass = lambda *a, **kw: {"queries": [], "added": 0}
        pipeline._referenced_source_pass = lambda *a, **kw: {"seeds": [], "cited_seed": "", "added": 0}
        pipeline.label_designs = lambda *a, **kw: {}
        built = pipeline.generate_draft("Q?")
    finally:
        (
            pipeline._preflight_sources,
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_briefing,
            pipeline.enforce_style,
            pipeline.enforce_statistics,
            pipeline._retrieve_full_texts,
            pipeline._named_source_pass,
            pipeline._referenced_source_pass,
            pipeline.label_designs,
        ) = saved_pipe
    check(
        "the pipeline records the excerpts it showed",
        built.excerpts == full_text_excerpts(built.papers) and "0.42" in built.excerpts.get(1, ""),
    )


def test_pipeline_fetches_full_text() -> None:
    """The pipeline stage itself: fetch only cited direct/related sources,
    then rewrite with those texts.

    Fetch used to run *before* the writer chose citations, so FULLTEXT_TARGET
    filled with uncited OA while cited Cochrane reviews stayed unread. Groq
    used to skip the step entirely; that path is gone. Tangential sources are
    still never fetched, even if cited.
    """
    from articlegen import pipeline
    from articlegen.sources import Paper

    papers = [Paper(title=f"p{i}", abstract="a", pmcid=f"PMC{i}", is_open_access=True) for i in range(1, 5)]
    article = {
        "title": "t",
        "abstract": "x",
        "keywords": [],
        "sections": [],
        "key_points": [],
        "glossary": [],
        "references": [1],
    }
    curation = {
        "relevance": {1: "direct", 2: "tangential", 3: "related", 4: "direct"},
        "most_relevant_index": 1,
        "counts": {"direct": 2, "related": 1, "tangential": 1},
    }
    fetched_pmcids: list[str] = []
    writes: list[list[int]] = []

    saved = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_article,
        pipeline.write_briefing,
        pipeline.fetch_full_text,
        pipeline.enforce_style,
    )
    try:
        pipeline.plan_queries = lambda topic, **kw: (["q"], "core")

        def fake_gather(queries, **kw):
            kw.get("outcomes", []).append(
                {"source": "europe_pmc", "query": "q", "count": 4, "error": "", "cached": False}
            )
            return papers

        pipeline.gather_evidence = fake_gather
        pipeline.curate_sources = lambda topic, p, **kw: curation

        def fake_write(topic, p, **kw):
            writes.append([i for i, x in enumerate(p, 1) if x.full_text])
            return dict(article)

        pipeline.write_article = fake_write
        pipeline.write_briefing = fake_write
        pipeline.fetch_full_text = lambda p, use_cache=True: (fetched_pmcids.append(p.pmcid), "body text")[1]
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})

        draft = pipeline.generate_draft("topic")
        check("only cited sources are fetched (uncited direct OA is skipped)", fetched_pmcids == ["PMC1"])
        check("first draft is abstracts-only, rewrite sees the cited full text", writes == [[], [1]])
        check("papers carry their full text", draft.papers[0].full_text == "body text")
        check(
            "provenance records which cited sources were read in full",
            draft.provenance["full_text_sources"] == [1],
        )

        fetched_pmcids.clear()
        writes.clear()
        for p in papers:
            p.full_text = ""
            p.full_text_via = ""
        article["references"] = [1, 3, 4]
        draft = pipeline.generate_draft("topic")
        check("cited direct before related, tangential never", fetched_pmcids == ["PMC1", "PMC4", "PMC3"])
        check("rewrite sees all three cited full texts", writes[0] == [] and writes[1] == [1, 3, 4])
        check(
            "provenance lists the cited full texts in index order",
            draft.provenance["full_text_sources"] == [1, 3, 4],
        )

        # Unlabelled sources are never fetched. Reaching this through
        # generate_draft is no longer possible — an empty curation is a hard
        # stop (#168) — but the ordering function is where the rule lives, so
        # it is asserted here directly.
        from articlegen.sources import full_text_order

        check(
            "no relevance labels means nothing is eligible for full text", full_text_order(papers, {}) == []
        )
    finally:
        (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_article,
            pipeline.write_briefing,
            pipeline.fetch_full_text,
            pipeline.enforce_style,
        ) = saved


def test_unlabelled_sources_stop_the_run() -> None:
    """Curation swallows every exception and returns empty labels; the pipeline
    used to log a warning and write anyway, which turned a failed relevance
    gate into a normal-looking briefing with no topic-drift protection and no
    full text (#168). An unlabelled pool now raises CurationFailed before the
    writer or the named-source pass run.
    """
    from articlegen import pipeline, writer
    from articlegen.sources import Paper

    papers = [
        Paper(title=f"p{i}", abstract="abstract text", pmcid=f"PMC{i}", is_open_access=True)
        for i in range(1, 4)
    ]
    logged: list[str] = []

    def _boom(*a, **kw):
        raise AssertionError("the writer must not run")

    saved_pipeline = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_article,
        pipeline.write_briefing,
        pipeline.enforce_style,
        pipeline._named_source_pass,
    )
    saved_writer = (writer.generate_json,)
    try:
        pipeline.plan_queries = lambda topic, **kw: (["q"], "core")

        def fake_gather(queries, **kw):
            kw.get("outcomes", []).append(
                {"source": "europe_pmc", "query": "q", "count": 3, "error": "", "cached": False}
            )
            return papers

        pipeline.gather_evidence = fake_gather
        pipeline.curate_sources = lambda topic, p, **kw: {
            "relevance": {},
            "most_relevant_index": None,
            "counts": {},
            "error": "RuntimeError: provider exploded",
        }
        pipeline.write_briefing = pipeline.write_article = _boom
        pipeline.enforce_style = _boom
        named_called = [0]

        def fake_named(*a, **kw):
            named_called[0] += 1
            return {"queries": [], "added": 0}

        pipeline._named_source_pass = fake_named

        raised = None
        try:
            pipeline.generate_draft("topic", log=logged.append)
        except pipeline.CurationFailed as exc:
            raised = exc

        check("empty labelling stops the run", raised is not None)
        check(
            "and is caught by every existing NoPapersFound handler",
            isinstance(raised, pipeline.NoPapersFound),
        )
        check(
            "and is not blamed on the scholarly APIs", raised is not None and raised.sources_failed is False
        )
        check("the message names the reason", raised is not None and "provider exploded" in str(raised))
        check(
            "the message says the write was not charged",
            raised is not None and "charged" in str(raised).lower(),
        )
        check("the writer is never called", True)
        check("the named-source pass is never reached", named_called[0] == 0)
        check("the WARNING log line survives", any("no usable labels" in line for line in logged))

        # curate_sources still degrades soft and now says why
        def _raise_nope(*a, **kw):
            raise RuntimeError("nope")

        writer.generate_json = _raise_nope
        res_exc = writer.curate_sources("topic", papers)
        check("curate_sources returns a dict on provider error", isinstance(res_exc, dict))
        check("curate_sources relevance is empty on provider error", res_exc.get("relevance") == {})
        check("curate_sources error names the exception", "nope" in res_exc.get("error", ""))

        writer.generate_json = lambda *a, **kw: {"assessments": []}
        res_empty = writer.curate_sources("topic", papers)
        check("curate_sources returns a dict on empty assessments", isinstance(res_empty, dict))
        check("curate_sources relevance is empty on empty assessments", res_empty.get("relevance") == {})
        check(
            "curate_sources error describes empty assessments",
            bool(res_empty.get("error")) and isinstance(res_empty.get("error"), str),
        )

        # Exercise the real _named_source_pass when re-curation returns empty labels:
        # it must degrade soft rather than raising CurationFailed.
        real_named = saved_pipeline[6]
        pipeline.curate_sources = lambda *a, **kw: {"relevance": {}, "error": "empty"}
        pipeline.gather_evidence = lambda *a, **kw: [
            Paper(title="Safewards trial outcomes", abstract="trial results", year=2024)
        ]
        seed_pool = [
            Paper(title="Review", abstract="Includes the Safewards trial for acute wards.", year=2025)
        ]
        named_out = real_named(
            "topic", seed_pool, {"relevance": {1: "direct"}, "most_relevant_index": 1}, set()
        )
        check(
            "the named-source pass still degrades soft",
            isinstance(named_out, dict) and named_out.get("added") == 1,
        )
    finally:
        (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_article,
            pipeline.write_briefing,
            pipeline.enforce_style,
            pipeline._named_source_pass,
        ) = saved_pipeline
        (writer.generate_json,) = saved_writer


def test_named_papers_in_abstracts_are_looked_up() -> None:
    """Papers named in the top abstracts are looked up in a second gather pass.

    Pinned by issue #165: after curation, abstracts are scanned for DOIs and study
    names, an extra gather runs (capped), new records are appended and re-curated,
    and provenance records the pass.
    """
    from articlegen import pipeline, sources
    from articlegen.sources import Paper

    # Setup papers: top abstracts contain names and DOIs
    p1 = Paper(
        title="Review of containment methods",
        abstract="The Safewards trial (doi: 10.1001/jama.2015.1234) showed substantial reduction.",
        year=2024,
        doi="10.1000/review1",
    )
    p2 = Paper(
        title="Early psychosis interventions",
        abstract="In the RAISE-ETP study, comprehensive care improved outcomes.",
        year=2023,
        doi="10.1000/review2",
    )
    p3 = Paper(
        title="Third relevant paper",
        abstract="A standard abstract with no named trials or DOIs.",
        year=2022,
        doi="10.1000/review3",
    )
    p4 = Paper(
        title="Fourth paper",
        abstract="Mentions 10.9999/fourth.abstract in a 4th-ranked abstract.",
        year=2021,
        doi="10.1000/review4",
    )
    p5 = Paper(
        title="Fifth paper",
        abstract="Fifth abstract background.",
        year=2020,
        doi="10.1000/review5",
    )
    initial_papers = [p1, p2, p3, p4, p5]

    initial_curation = {
        "relevance": {1: "direct", 2: "direct", 3: "related", 4: "related", 5: "tangential"},
        "most_relevant_index": 1,
        "counts": {"direct": 2, "related": 2, "tangential": 1},
    }
    article = {
        "title": "Topic",
        "abstract": "Summary",
        "keywords": [],
        "sections": [],
        "key_points": [],
        "glossary": [],
        "references": [1],
    }

    safewards_matched = Paper(
        title="The Safewards cluster randomised controlled trial in acute psychiatric wards",
        abstract="Original Safewards trial abstract text.",
        year=2015,
        doi="10.1001/jama.2015.1234",
    )

    gather_calls: list[dict] = []
    curate_calls: list[list[Paper]] = []

    saved = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_briefing,
        pipeline.write_article,
        pipeline.fetch_full_text,
        pipeline.enforce_style,
        pipeline.resolve_pmcid,
    )
    try:
        pipeline.plan_queries = lambda topic, **kw: (["query 1"], "core")

        def fake_gather(queries, **kw):
            gather_calls.append(
                {
                    "queries": list(queries),
                    "patient": kw.get("patient", True),
                    "exhausted": kw.get("exhausted"),
                    "max_papers": kw.get("max_papers"),
                }
            )
            if len(gather_calls) == 1:
                # Main search returns initial papers
                outcomes = kw.get("outcomes")
                if outcomes is not None:
                    outcomes.append(
                        {
                            "source": "europe_pmc",
                            "query": queries[0],
                            "count": 5,
                            "error": "",
                            "cached": False,
                        }
                    )
                return list(initial_papers)
            else:
                # Named pass returns matched paper
                return [safewards_matched]

        pipeline.gather_evidence = fake_gather

        def fake_curate(topic, papers, **kw):
            curate_calls.append(list(papers))
            if len(curate_calls) == 1:
                return dict(initial_curation)
            # Second call for new papers: 1-based index
            return {"relevance": {1: "direct"}, "most_relevant_index": 1, "counts": {"direct": 1}}

        pipeline.curate_sources = fake_curate
        pipeline.write_briefing = lambda topic, p, **kw: dict(article)
        pipeline.write_article = pipeline.write_briefing
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
        pipeline.resolve_pmcid = lambda p, **kw: False
        pipeline.fetch_full_text = lambda p, **kw: ""

        draft = pipeline.generate_draft("topic")

        # 1. Second gather_evidence call happened
        check("second gather_evidence call happened", len(gather_calls) == 2)
        second_queries = gather_calls[1]["queries"]
        check(
            "second gather includes the DOI printed in top abstract",
            "10.1001/jama.2015.1234" in second_queries,
        )
        check("second gather includes the trial name", "Safewards trial" in second_queries)
        check(
            "second gather includes study name from second top abstract", "RAISE-ETP study" in second_queries
        )
        check(
            "only top NAMED_SOURCE_SCAN abstracts were scanned (4th abstract not scanned)",
            "10.9999/fourth.abstract" not in second_queries,
        )

        # 2. Second call shares exhausted set and has patient=False
        check("second call receives patient=False", gather_calls[1]["patient"] is False)
        check(
            "second call receives the same exhausted set object as the first",
            gather_calls[0]["exhausted"] is gather_calls[1]["exhausted"]
            and isinstance(gather_calls[1]["exhausted"], set),
        )

        # 3. New paper is appended at N+1 without moving existing papers
        check("first paper identity is preserved at index 0", draft.papers[0] is p1)
        check("second paper identity is preserved at index 1", draft.papers[1] is p2)
        check(
            "new paper is appended at index 5 (1-based index 6)",
            len(draft.papers) == 6 and draft.papers[5] is safewards_matched,
        )

        # 4. Curate_sources was called a second time with only new papers
        check(
            "second curate_sources received exactly the new papers",
            len(curate_calls) == 2 and curate_calls[1] == [safewards_matched],
        )
        check(
            "merged relevance holds label for new paper at index 6",
            draft.curation["relevance"].get(6) == "direct",
        )
        check(
            "merged relevance retains existing labels 1..5",
            all(draft.curation["relevance"].get(i) == initial_curation["relevance"][i] for i in range(1, 6)),
        )
        check(
            "curation counts are recomputed",
            draft.curation["counts"] == {"direct": 3, "related": 2, "tangential": 1},
        )

        # 5. Provenance records named_sources
        check("provenance contains named_sources", "named_sources" in draft.provenance)
        check(
            "provenance records queries and added count",
            draft.provenance["named_sources"]["added"] == 1
            and "10.1001/jama.2015.1234" in draft.provenance["named_sources"]["queries"],
        )

        # 6. Caps check: abstract with 20 DOIs requests at most NAMED_SOURCE_LIMIT
        gather_calls.clear()
        curate_calls.clear()
        many_dois_abstract = " ".join(f"10.1000/doi{i}" for i in range(20))
        p_many = Paper(title="Many DOIs", abstract=many_dois_abstract, year=2024, doi="10.1000/many")

        def fake_gather_caps(queries, **kw):
            gather_calls.append({"queries": list(queries)})
            if len(gather_calls) == 1:
                return [p_many]
            # Return 20 matching papers
            return [Paper(title=f"Paper {q}", abstract="a", doi=q) for q in queries] * 4

        pipeline.gather_evidence = fake_gather_caps
        pipeline.curate_sources = lambda topic, p, **kw: {
            "relevance": {i: "direct" for i in range(1, len(p) + 1)},
            "most_relevant_index": 1,
            "counts": {"direct": len(p)},
        }

        draft_caps = pipeline.generate_draft("topic")
        check(
            "queries requested is capped at NAMED_SOURCE_LIMIT",
            len(gather_calls[1]["queries"]) <= sources.NAMED_SOURCE_LIMIT,
        )
        check(
            "new records added is capped at NAMED_SOURCE_LIMIT",
            len(draft_caps.papers) <= 1 + sources.NAMED_SOURCE_LIMIT,
        )

        # 7. Nothing named -> no second gather and no named_sources key
        gather_calls.clear()
        plain_paper = Paper(title="Plain", abstract="No names or DOIs here.", year=2024, doi="10.1000/plain")
        pipeline.gather_evidence = lambda queries, **kw: (gather_calls.append(queries), [plain_paper])[1]
        pipeline.curate_sources = lambda topic, p, **kw: {
            "relevance": {1: "direct"},
            "most_relevant_index": 1,
            "counts": {"direct": 1},
        }

        draft_none = pipeline.generate_draft("topic")
        check("nothing named -> gather_evidence called only once", len(gather_calls) == 1)
        check("nothing named -> no named_sources in provenance", "named_sources" not in draft_none.provenance)
    finally:
        (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_briefing,
            pipeline.write_article,
            pipeline.fetch_full_text,
            pipeline.enforce_style,
            pipeline.resolve_pmcid,
        ) = saved


def test_referenced_works_merge_without_renumbering() -> None:
    """One-hop citation follow-up (issue #243) merges without renumbering, capped, shared exhausted.

    Pinned by the "Done means" of issue #243: a referenced work merges into the
    pool without moving any existing record, only the new records are
    re-curated, and the pass shares the run's exhausted set.
    """
    from articlegen import pipeline, sources
    from articlegen.sources import Paper

    p1 = Paper(
        title="A systematic review and meta-analysis of seclusion reduction",
        abstract="review abstract",
        year=2023,
        doi="10.1000/synthesis1",
        publication_types=["systematic review"],
    )
    p2 = Paper(
        title="A randomised controlled trial of seclusion reduction",
        abstract="trial abstract",
        year=2022,
        doi="10.1000/trial1",
        publication_types=["randomized controlled trial"],
    )
    p3 = Paper(title="Related background paper", abstract="related", year=2021, doi="10.1000/related1")
    p4 = Paper(title="Direct but neither design", abstract="direct other", year=2020, doi="10.1000/other1")
    p5 = Paper(title="Tangential paper", abstract="tangential", year=2019, doi="10.1000/tangential1")
    papers = [p1, p2, p3, p4, p5]

    curation = {
        "relevance": {1: "direct", 2: "direct", 3: "related", 4: "direct", 5: "tangential"},
        "most_relevant_index": 1,
        "counts": {"direct": 3, "related": 1, "tangential": 1},
    }

    work_calls: list[Paper] = []
    citing_calls: list[str] = []
    curate_calls: list[list[Paper]] = []

    known_referenced = Paper(
        title="A known referenced record",
        abstract="ref abstract",
        year=2010,
        doi="10.1000/known-referenced",
        citation_count=500,
    )
    new_papers_offered = [known_referenced] + [
        Paper(title=f"New referenced record {i}", abstract="a", doi=f"10.1000/new{i}", citation_count=i)
        for i in range(11)
    ]
    check("twelve distinct new papers are offered", len(new_papers_offered) == 12)

    saved = (
        pipeline.openalex_work,
        pipeline.openalex_records,
        pipeline.openalex_citing_works,
        pipeline.curate_sources,
    )
    try:

        def fake_openalex_work(paper):
            work_calls.append(paper)
            return (f"W-{paper.doi}", [f"ref-{paper.doi}-{i}" for i in range(3)])

        def fake_openalex_records(ids):
            return list(new_papers_offered)

        def fake_openalex_citing_works(work_id, limit=sources.REFERENCED_CITED_LIMIT):
            citing_calls.append(work_id)
            return []

        def fake_curate_sources(topic, new_papers, **kw):
            curate_calls.append(list(new_papers))
            return {
                "relevance": {i + 1: "direct" for i in range(len(new_papers))},
                "counts": {"direct": len(new_papers)},
            }

        pipeline.openalex_work = fake_openalex_work
        pipeline.openalex_records = fake_openalex_records
        pipeline.openalex_citing_works = fake_openalex_citing_works
        pipeline.curate_sources = fake_curate_sources

        exhausted: set[str] = set()
        result = pipeline._referenced_source_pass(
            "seclusion",
            papers,
            curation,
            exhausted,
            log=lambda m: None,
        )

        check(
            "existing pool entries keep their positions and titles",
            papers[0] is p1 and papers[1] is p2 and papers[2] is p3 and papers[3] is p4 and papers[4] is p5,
        )
        check(
            "existing relevance labels unchanged",
            all(
                curation["relevance"][i]
                == {1: "direct", 2: "direct", 3: "related", 4: "direct", 5: "tangential"}[i]
                for i in range(1, 6)
            ),
        )
        check(
            "a known referenced record is present in the pool after the call",
            any(p.doi == "10.1000/known-referenced" for p in papers),
        )
        check("twelve offered, eight kept", len(papers) == 5 + sources.NAMED_SOURCE_LIMIT)
        check(
            "curate_sources called exactly once with only the new records",
            len(curate_calls) == 1
            and len(curate_calls[0]) == sources.NAMED_SOURCE_LIMIT
            and all(p not in (p1, p2, p3, p4, p5) for p in curate_calls[0]),
        )
        check("new relevance keys start at 6", min(k for k in curation["relevance"] if k > 5) == 6)
        merged_rel = curation["relevance"]
        expected_counts = {
            level: sum(1 for v in merged_rel.values() if v == level)
            for level in ("direct", "related", "tangential")
        }
        check("curation counts match the merged relevance map", curation["counts"] == expected_counts)
        check("only direct syntheses become seeds (tangential paper never a seed)", p5 not in work_calls)
        check("only direct syntheses become seeds (related paper never a seed)", p3 not in work_calls)
        check(
            "at most REFERENCED_SEEDS syntheses are seeds",
            sum(1 for p in work_calls if p is p1) <= sources.REFERENCED_SEEDS,
        )
        check("the direct trial is followed forward via citing works", citing_calls == [f"W-{p2.doi}"])
        check("result reports added count", result["added"] == sources.NAMED_SOURCE_LIMIT)

        # Shared exhausted set: already-exhausted skips every call.
        work_calls.clear()
        citing_calls.clear()
        curate_calls.clear()
        papers2 = [
            Paper(
                title=p.title,
                abstract=p.abstract,
                year=p.year,
                doi=p.doi,
                publication_types=list(p.publication_types),
            )
            for p in papers[:5]
        ]
        curation2 = {
            "relevance": {1: "direct", 2: "direct", 3: "related", 4: "direct", 5: "tangential"},
            "most_relevant_index": 1,
            "counts": {"direct": 3, "related": 1, "tangential": 1},
        }
        pre_exhausted = {"openalex"}
        result2 = pipeline._referenced_source_pass(
            "seclusion",
            papers2,
            curation2,
            pre_exhausted,
            log=lambda m: None,
        )
        check(
            "already-exhausted openalex makes no calls",
            work_calls == [] and citing_calls == [] and curate_calls == [],
        )
        check("already-exhausted openalex returns added == 0", result2["added"] == 0)

        # A SearchFailure from openalex_work is swallowed and marks exhausted.
        papers3 = [
            Paper(
                title=p.title,
                abstract=p.abstract,
                year=p.year,
                doi=p.doi,
                publication_types=list(p.publication_types),
            )
            for p in papers[:5]
        ]
        curation3 = {
            "relevance": {1: "direct", 2: "direct", 3: "related", 4: "direct", 5: "tangential"},
            "most_relevant_index": 1,
            "counts": {"direct": 3, "related": 1, "tangential": 1},
        }
        exhausted3: set[str] = set()

        def raising_openalex_work(paper):
            raise sources.SearchFailure("OpenAlex refused")

        pipeline.openalex_work = raising_openalex_work
        result3 = pipeline._referenced_source_pass(
            "seclusion",
            papers3,
            curation3,
            exhausted3,
            log=lambda m: None,
        )
        check("a SearchFailure does not raise (call returned)", result3 is not None)
        check("a SearchFailure marks openalex exhausted", "openalex" in exhausted3)
    finally:
        (
            pipeline.openalex_work,
            pipeline.openalex_records,
            pipeline.openalex_citing_works,
            pipeline.curate_sources,
        ) = saved


def test_hosted_curator_is_haiku() -> None:
    """The hosted path plans with Luna, curates with Haiku 5.5 and writes with
    Sonnet 5.5. Haiku agreed with the reference on 85% of relevance labels to
    Luna's 69%, at the same price (experiments/JEV_REPORT.md)."""
    import inspect
    import urllib.request

    from articlegen import llm, pipeline, render, web
    from articlegen.sources import Paper as _Paper

    check("curator constant", llm.OPENROUTER_PUBLIC_CURATOR_MODEL == "anthropic/claude-haiku-5.5")
    check(
        "generate_draft takes curator_model",
        "curator_model" in inspect.signature(pipeline.generate_draft).parameters
        and inspect.signature(pipeline.generate_draft).parameters["curator_model"].default is None,
    )

    # 1. Hosted web draft passes curator_model=OPENROUTER_PUBLIC_CURATOR_MODEL,
    #    and /api/health reports public_curator_model.
    captured_curator: list[str | None] = []
    saved_web = (web.generate_draft, web.STATELESS, web._hosted_openrouter_key)
    try:
        web.STATELESS = True
        web._hosted_openrouter_key = lambda: "sk-or-v1-hosted"

        def _spy_hosted(topic, **kw):
            captured_curator.append(kw.get("curator_model"))
            raise pipeline.NoPapersFound("stop", sources_failed=False)

        web.generate_draft = _spy_hosted
        web.produce_draft(
            {
                "topic": "Q?",
                "style": "",
                "search_terms": None,
                "pico": None,
                "api_key": "sk-or-v1-hosted",
                "model": llm.OPENROUTER_PUBLIC_MODEL,
                "resolved": "m",
            },
            log=lambda m: None,
        )
        with run_web_server() as base:
            with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
                health_data = json.loads(resp.read().decode("utf-8"))
    finally:
        web.generate_draft, web.STATELESS, web._hosted_openrouter_key = saved_web
    check("the hosted draft passes the curator", captured_curator == [llm.OPENROUTER_PUBLIC_CURATOR_MODEL])
    check(
        "health reports the curator",
        health_data.get("public_curator_model") == llm.OPENROUTER_PUBLIC_CURATOR_MODEL,
    )

    # 2. pipeline.generate_draft passes curator_model to main curation, citation
    #    passes, and records provenance["curation_model"].
    curate_models: list[str | None] = []
    pass_models: list[str | None] = []
    saved_pipe = (
        pipeline._preflight_sources,
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_briefing,
        pipeline.enforce_style,
        pipeline.enforce_statistics,
        pipeline._retrieve_full_texts,
        pipeline._named_source_pass,
        pipeline._referenced_source_pass,
        pipeline.label_designs,
    )
    try:
        pipeline._preflight_sources = lambda *a, **kw: None
        pipeline.plan_queries = lambda *a, **kw: (["q"], "c")
        pipeline.gather_evidence = lambda *a, **kw: [_Paper(title="P1", abstract="a", year=2025)]
        pipeline.curate_sources = lambda topic, ps, **kw: (
            curate_models.append(kw.get("model")) or {"relevance": {1: "direct"}, "counts": {"direct": 1}}
        )
        pipeline._named_source_pass = lambda *a, **kw: (
            pass_models.append(kw.get("model")) or {"queries": [], "added": 0}
        )
        pipeline._referenced_source_pass = lambda *a, **kw: (
            pass_models.append(kw.get("model")) or {"seeds": [], "cited_seed": "", "added": 0}
        )
        pipeline.write_briefing = lambda *a, **kw: {
            "title": "Q?",
            "answer": "A.",
            "findings": ["F [1]."],
            "unknowns": [],
            "references": [1],
        }
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
        pipeline.enforce_statistics = lambda a, p, **kw: (a, {"unverified": []}, {})
        pipeline._retrieve_full_texts = lambda *a, **kw: ([], 0, 0, 0, 0, "")
        pipeline.label_designs = lambda *a, **kw: {}
        draft = pipeline.generate_draft("Q?", model="luna", curator_model="haiku")
    finally:
        (
            pipeline._preflight_sources,
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_briefing,
            pipeline.enforce_style,
            pipeline.enforce_statistics,
            pipeline._retrieve_full_texts,
            pipeline._named_source_pass,
            pipeline._referenced_source_pass,
            pipeline.label_designs,
        ) = saved_pipe
    check("main curation uses the curator", curate_models == ["haiku"])
    check("both citation passes curate with the curator", pass_models == ["haiku", "haiku"])
    check("provenance records a separate curator", draft.provenance.get("curation_model") == "haiku")

    lead = render._methods_paragraphs(
        {"model": "sonnet", "planning_model": "luna", "curation_model": "haiku"},
        10,
        2,
        "Q?",
    )["generation"]
    check(
        "Methods names all three models",
        "Search planning was performed by a large language model (luna), source curation by "
        "another (haiku), and drafting by a third (sonnet)." in lead,
    )


def test_model_comparison_harness() -> None:
    """The default costs 2.5x the alternative, and that trade was taken on purpose.

    `anthropic/claude-opus-5` is $5/$25 per Mtok; `anthropic/claude-sonnet-5` is
    $2/$10. #85 asked whether the cheaper model was good enough and was settled
    by decision, not by measurement: Opus stays, because prose quality is the
    product. The harness survives as a general cost/quality probe for a future
    pair, so the arithmetic it reports still has to be right.
    """
    sys.path.insert(
        0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
    )
    import compare_models

    # The prices are the reason the issue exists, so the arithmetic is worth
    # pinning: same tokens, 2.5x the cost.
    opus = compare_models.cost("anthropic/claude-opus-5", 100_000, 20_000)
    sonnet = compare_models.cost("anthropic/claude-sonnet-5", 100_000, 20_000)
    check("the estimate matches the published prices", opus == "$1.000" and sonnet == "$0.400")
    check("and reproduces the 2.5x gap the issue is about", float(opus[1:]) / float(sonnet[1:]) == 2.5)
    # A wrong dollar figure is worse than none: list prices go stale, and an
    # unknown model must not be silently priced as a known one.
    check("an unknown model is not priced", compare_models.cost("x/y", 1, 1) == "n/a")
    check(
        "and neither is a run whose tokens were not captured",
        compare_models.cost("anthropic/claude-opus-5", 0, 0) == "n/a",
    )

    # It must read the provider's own accounting, not guess.
    line = "[articlegen] openrouter anthropic/claude-opus-5 in=1234 cached=99 out=567"
    m = compare_models._USAGE.search(line)
    check(
        "token counts are read from the provider log",
        m is not None and m.group(1) == "1234" and m.group(3) == "567",
    )

    # The report has to say what it cannot measure. The whole value of the
    # pipeline is adjudication, and a contrast-marker count is not that.
    rendered = []
    fake = [
        {
            "model": f"m{i}",
            "cited": 10,
            "papers": 20,
            "counts": {},
            "sections": 6,
            "words": 1400,
            "figures": 12,
            "unverified": 1,
            "misattributed": 0,
            "style_errors": [],
            "contrast": 9,
            "contrast_per_sentence": 0.1,
            "tokens_in": 0,
            "tokens_out": 0,
        }
        for i in (1, 2)
    ]
    compare_models.print = lambda *a, **k: rendered.append(" ".join(map(str, a)))
    try:
        compare_models.report(fake)
    finally:
        del compare_models.print
    out = "\n".join(rendered)
    check("the report names what it cannot measure", "ADJUDICATE" in out)
    check("and labels the contrast count as a hint, not a score", "not a score" in out and "hint only" in out)
    check("and says the activity log is the authority on cost", "activity log is the authority" in out)
    check(
        "it reports the checks the pipeline already runs",
        "style errors" in out and "unverified figures" in out and "misattributed figures" in out,
    )
