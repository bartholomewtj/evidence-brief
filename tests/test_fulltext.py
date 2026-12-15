"""Open-access full-text fetching, paperfetch CLI integration, PMCID/Unpaywall resolution, and excerpts."""

from __future__ import annotations

import json
import os

from _offline_helpers import check, run_web_server


def test_full_text_dependencies_fail_loudly_enough_to_diagnose() -> None:
    """Soft failure is right for the reader and useless for the operator.

    The full-text path depends on four keyless services — Europe PMC search,
    Europe PMC fetch, DOI resolution and Unpaywall — each rate-limited against
    Render's shared egress IP, each failing soft. When Unpaywall blocks the
    contact address, every article silently drops to abstracts-only, Methods
    correctly reports fewer full texts, and nothing anywhere points at the
    cause (issue #104).
    """
    import inspect
    import urllib.request

    from articlegen import paperfetch as _pf
    from articlegen import pipeline as articlegen_pipeline
    from articlegen import sources, web
    from articlegen.sources import Paper

    # 1. Exercise resolve_pmcid with both Europe PMC and Unpaywall refusing;
    #    both failures must be logged with the service name and the DOI.
    check("resolve_pmcid takes a logger", "log" in inspect.signature(sources.resolve_pmcid).parameters)
    real_get = sources._get_with_retry
    real_ttl = sources._CACHE_TTL
    try:
        sources._CACHE_TTL = 0

        def _fail_all(*a, **kw):
            raise sources.SearchFailure("HTTP 503")

        sources._get_with_retry = _fail_all
        logs: list[str] = []
        p = Paper(title="Diag paper", abstract="abs", doi="10.1000/diag-fail", source="OpenAlex")
        sources.resolve_pmcid(p, use_cache=False, log=logs.append)
        joined = "\n".join(logs)
        check("no failure is swallowed in silence", len(logs) >= 2)
        for service in ("europe_pmc DOI lookup failed", "unpaywall lookup failed"):
            check(f"the log names the service: {service!r}", service in joined)
        check("and names the DOI", joined.count("failed for 10.1000/diag-fail") >= 2)
    finally:
        sources._get_with_retry = real_get
        sources._CACHE_TTL = real_ttl

    # The pipeline must pass its logger through to resolve_pmcid.
    received_logs: list = []
    saved_resolve = articlegen_pipeline.resolve_pmcid
    saved_fetch = articlegen_pipeline.fetch_full_text
    saved_avail = _pf.available
    try:
        _pf.available = lambda log=None: False

        def _spy_resolve(paper, use_cache=True, log=lambda m: None):
            received_logs.append(log)
            return False

        articlegen_pipeline.resolve_pmcid = _spy_resolve
        articlegen_pipeline.fetch_full_text = lambda *a, **kw: ""
        my_log = lambda msg: None
        articlegen_pipeline._retrieve_full_texts(
            [Paper(title="P", abstract="a", doi="10.1000/x")],
            [1],
            log=my_log,
        )
        check("the pipeline passes its logger through", received_logs == [my_log])
    finally:
        articlegen_pipeline.resolve_pmcid = saved_resolve
        articlegen_pipeline.fetch_full_text = saved_fetch
        _pf.available = saved_avail

    # 2. /api/diag probes Unpaywall and reports it under "full_text".
    saved_web_gather = web.gather_evidence
    saved_web_probe = web.probe_unpaywall
    try:
        web.gather_evidence = lambda *a, **kw: []
        web.probe_unpaywall = lambda: {"source": "unpaywall", "is_oa": True, "error": ""}
        with run_web_server() as base:
            with urllib.request.urlopen(f"{base}/api/diag", timeout=5) as resp:
                diag_data = json.loads(resp.read().decode("utf-8"))
        check("/api/diag probes the full-text dependency too", "full_text" in diag_data)
        check(
            "and reports it under its own key",
            diag_data.get("full_text", {}).get("source") == "unpaywall"
            and diag_data.get("full_text", {}).get("is_oa") is True,
        )
    finally:
        web.gather_evidence = saved_web_gather
        web.probe_unpaywall = saved_web_probe

    # The probe reports rather than raises: a diagnostic endpoint that 500s
    # when the thing it diagnoses is down answers nothing.
    real = sources._get_with_retry
    try:

        def refuse(*a, **kw):
            raise sources.SearchFailure("HTTP 403 (blocked contact address)")

        sources._get_with_retry = refuse
        out = sources.probe_unpaywall()
        check(
            "a blocked probe reports instead of raising",
            out["source"] == "unpaywall" and "403" in out["error"],
        )

        class FakeResp:
            @staticmethod
            def json():
                return {"doi": "x"}  # no is_oa field

        sources._get_with_retry = lambda *a, **kw: FakeResp()
        out = sources.probe_unpaywall()
        check(
            "a changed response shape is caught, not read as a miss",
            "unexpected response shape" in out["error"],
        )

        class ClosedResp:
            @staticmethod
            def json():
                return {"is_oa": False}

        sources._get_with_retry = lambda *a, **kw: ClosedResp()
        out = sources.probe_unpaywall()
        check(
            "a known open-access DOI reported closed is an error",
            "reports this known open-access DOI as closed" in out["error"],
        )

        class OkResp:
            @staticmethod
            def json():
                return {"is_oa": True, "best_oa_location": {"url": "http://x"}}

        sources._get_with_retry = lambda *a, **kw: OkResp()
        out = sources.probe_unpaywall()
        check("a healthy Unpaywall reports no error", out["error"] == "" and out["is_oa"] is True)
    finally:
        sources._get_with_retry = real


def test_full_text_grounding() -> None:
    """Full-text mode: fetch only what is truly open access, show a bounded
    excerpt, tell the model the truth about its inputs, and verify statistics
    against exactly what was shown — never against text the writer did not see.
    """
    from articlegen import render, sources, verify, writer
    from articlegen.sources import Paper, full_text_excerpts

    # -- search carries the fetchability facts ------------------------------
    payload = {
        "resultList": {
            "result": [
                {
                    "id": "1",
                    "source": "MED",
                    "title": "OA paper",
                    "abstractText": "An abstract.",
                    "pubYear": "2026",
                    "pmcid": "PMC123",
                    "isOpenAccess": "Y",
                    "inEPMC": "Y",
                },
                {
                    "id": "2",
                    "source": "MED",
                    "title": "OA elsewhere only",
                    "abstractText": "A.",
                    "pubYear": "2026",
                    "pmcid": "PMC124",
                    "isOpenAccess": "Y",
                    "inEPMC": "N",
                },
            ]
        }
    }

    class FakeResp:
        def __init__(self, data=None, text=""):
            self._data, self.text = data, text

        def json(self):
            return self._data

    real = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: FakeResp(payload)
        papers = sources.search_europe_pmc("q", limit=2)
    finally:
        sources._get_with_retry = real
    check("pmcid captured from the search", papers[0].pmcid == "PMC123")
    check("in-EPMC open access marks fetchable", papers[0].is_open_access)
    check("OA hosted elsewhere is not fetchable", not papers[1].is_open_access)

    # -- JATS parsing -------------------------------------------------------
    jats = """<article><body>
      <sec><title>Methods</title><p>We enrolled 441 participants [ 3 ] over two years.</p></sec>
      <sec><title>Results</title><p>Readmission fell (OR 0.66) [2, 5].</p></sec>
      <sec><title>Acknowledgements</title><p>We thank everyone.</p></sec>
    </body></article>"""
    text = sources._parse_fulltext_xml(jats)
    check("sections flattened in order", text.index("enrolled") < text.index("Readmission"))
    check("back matter dropped", "thank" not in text)
    check("the paper's own citation brackets are stripped", "[ 3 ]" not in text and "[2, 5]" not in text)
    check("statistics survive the stripping", "OR 0.66" in text)
    check(
        "recognised JATS sections get paperfetch marker lines", "## Methods" in text and "## Results" in text
    )
    check("the marker precedes the section body", text.index("## Methods") < text.index("enrolled"))

    # -- fetch gating and cache --------------------------------------------
    calls = []
    try:
        sources._get_with_retry = lambda url, params, headers: (calls.append(url), FakeResp(text=jats))[1]
        sources.clear_search_cache()
        no_pmcid = Paper(title="n", abstract="a")
        check("no PMCID -> no fetch", sources.fetch_full_text(no_pmcid) == "")
        oa = Paper(title="o", abstract="a", pmcid="PMC9", is_open_access=True)
        first = sources.fetch_full_text(oa)
        again = sources.fetch_full_text(oa)
        check("OA paper fetches and parses", "enrolled 441" in first)
        check("second fetch is served from cache", again == first and len(calls) == 1)
    finally:
        sources._get_with_retry = real
        sources.clear_search_cache()

    # -- dedupe enrichment: the kept copy learns the duplicate's PMCID ------
    dup_title = "The same study twice"
    oa_copy = Paper(title=dup_title, abstract="a", pmcid="PMC77", is_open_access=True)
    plain_copy = Paper(title=dup_title, abstract="a")
    reals = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    try:
        sources.search_semantic_scholar = lambda q, limit=15: []
        sources.search_openalex = lambda q, limit=15: [plain_copy]
        sources.search_europe_pmc = lambda q, limit=15: [oa_copy]
        sources.search_arxiv = lambda q, limit=15: []
        merged = sources.gather_evidence(["q"], use_cache=False)
    finally:
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = reals
    check("dedupe keeps one copy", len(merged) == 1)
    check("which inherits the duplicate's PMCID", merged[0].pmcid == "PMC77" and merged[0].is_open_access)

    # -- excerpt budgeting: the shared writer/verifier contract -------------
    big = "x" * (sources.FULLTEXT_PER_PAPER_CHARS + 5000)
    ranked = [Paper(title=f"t{i}", abstract="a", full_text=big) for i in range(7)]
    ranked.insert(1, Paper(title="no ft", abstract="a"))
    ex = full_text_excerpts(ranked)
    check("papers without full text are skipped", 2 not in ex)
    check("per-paper cap applies", len(ex[1]) == sources.FULLTEXT_PER_PAPER_CHARS)
    check("total budget bounds the set", sum(len(v) for v in ex.values()) <= sources.FULLTEXT_TOTAL_CHARS)
    check("rank order decides who is left abstract-only", 1 in ex and max(ex) < len(ranked))

    # -- payload formatting -------------------------------------------------
    two = [
        Paper(title="ft", abstract="A1.", full_text="Full body text 12.5% here."),
        Paper(title="ab", abstract="A2."),
    ]
    shown = full_text_excerpts(two)
    block = writer._format_sources(two, None, shown)
    check(
        "full text rides along under its source",
        "Full text (open access" in block and "Full body text 12.5% here." in block,
    )
    check("abstract-only sources say so", "no open-access full text" in block)
    check(
        "no excerpts means no full-text notes at all",
        "Full text (open access" not in writer._format_sources(two),
    )

    # -- the system prompt tells the truth about its inputs -----------------
    for old, new in writer._FULLTEXT_SUBSTITUTIONS:
        check(f"substitution target still present: {old[:40]}…", old in writer._WRITER_SYSTEM)
        check(
            f"and replaced in the full-text variant: {new[:40]}…",
            new in writer._WRITER_SYSTEM_FULLTEXT and old not in writer._WRITER_SYSTEM_FULLTEXT,
        )
        check(f"briefing prompt still has the target: {old[:40]}…", old in writer._BRIEFING_SYSTEM)
        check(
            f"and the briefing full-text variant is substituted: {new[:40]}…",
            new in writer._BRIEFING_SYSTEM_FULLTEXT and old not in writer._BRIEFING_SYSTEM_FULLTEXT,
        )

    # -- verification checks the shown excerpt, not the unseen tail ---------
    tail_figure = "the unseen tail says 77.7%"
    paper = Paper(
        title="t",
        abstract="Abstract only.",
        full_text="Shown text reports 12.5% improvement. "
        + "y" * sources.FULLTEXT_PER_PAPER_CHARS
        + tail_figure,
    )
    art = {
        "abstract": "It improved by 12.5% but also 77.7%.",
        "sections": [],
        "key_points": [],
        "references": [],
    }
    result = verify.check_statistics(art, [paper])
    check("figure in the shown excerpt verifies", "12.5%" not in result["unverified"])
    check("figure only in the unseen tail stays unverified", "77.7%" in result["unverified"])

    # -- Methods and Table 1 report what happened ---------------------------
    prov_ft = {"queries": ["q"], "databases": ["Europe PMC"], "model": "m", "full_text_sources": [1, 3]}
    parts = render._methods_paragraphs(prov_ft, 10, 2, "topic")
    check(
        "Methods reports full texts read",
        "full texts of 2 sources were retrieved" in parts["handling"]
        and "read alongside them" in parts["handling"],
    )
    parts_abs = render._methods_paragraphs({"queries": ["q"], "databases": ["Europe PMC"]}, 10, 2, "topic")
    check(
        "abstracts-only Methods wording unchanged", "full texts were not retrieved" in parts_abs["handling"]
    )

    # -- Methods describes the check that actually runs (issue #101) ---------
    for name, handling in (("full-text", parts["handling"]), ("abstracts-only", parts_abs["handling"])):
        check(
            f"{name} Methods does not overclaim the statistical check",
            "Every numerical value" not in handling
            and "quantities carrying a clinical unit" in handling
            and "its own sentence cites" in handling
            and "other than the one cited" in handling,
        )

    # The retraction must name what was searched: on a full-text draft the
    # check read more than the abstracts, and saying otherwise understates it.
    check(
        "unverified wording follows what was read",
        "abstracts of the cited sources" in render._unverified_sentence(["9.9"], False)
        and "open-access full text where one was retrieved" in render._unverified_sentence(["9.9"], True),
    )
    ft_cited = [
        Paper(title="a", abstract="x", full_text="body", year=2020),
        Paper(title="b", abstract="x", year=2021),
    ]
    table = render._table_html(ft_cited, {1: "direct", 2: "related"})
    check(
        "Table 1 grows a Read column in full-text mode",
        "<th>Read</th>" in table and "Full text" in table and "Abstract" in table,
    )
    plain_table = render._table_html([Paper(title="a", abstract="x", year=2020)], {1: "direct"})
    check(
        "Read column is always present in Table 1",
        "<th>Read</th>" in plain_table and "Abstract" in plain_table,
    )
    md = render._table_markdown(ft_cited, {1: "direct", 2: "related"})
    check("markdown table matches", "Read |" in md and "Full text |" in md)

    # -- every provenance statement agrees with Table 1 (issue #75) ----------
    # A shipped article said "full texts of 7 sources were retrieved" in Methods
    # and "prepared from abstracts alone" in Limitations, plus an
    # "Abstract-derived synthesis" masthead and a "(not full texts)" colophon:
    # Methods read provenance, the other four were hardcoded. The contradiction
    # is what these assert against, so keep them keyed to the *wording* a reader
    # sees rather than to the helpers that produce it.
    # `references` is load-bearing: `cited` is resolved from it, and an empty
    # list means nothing is cited, so every count below would be 0.
    art_ft = {
        "title": "T",
        "abstract": "A.",
        "sections": [],
        "key_points": [],
        "references": [1, 2],
        "keywords": [],
    }
    html_ft = render.render_article(
        art_ft, ft_cited, "night shift work", curation={1: "direct", 2: "related"}, provenance=prov_ft
    )
    md_ft = render.render_markdown(
        art_ft, ft_cited, "night shift work", curation={1: "direct", 2: "related"}, provenance=prov_ft
    )
    for name, out in (("HTML", html_ft), ("Markdown", md_ft)):
        check(
            f"{name} never claims abstracts-only when a full text was read",
            "abstracts alone" not in out
            and "not full texts" not in out
            and "not the full texts" not in out
            and "Abstract-derived synthesis" not in out,
        )
        check(f"{name} states the mixed grounding instead", "Full text read for 1 of 2 sources" in out)

    # The abstracts-only wording must survive untouched — it is the truthful one
    # whenever nothing was read in full, which is any topic with no open-access
    # literature.
    abs_cited = [Paper(title="a", abstract="x", year=2020)]
    art_abs = dict(art_ft, references=[1])
    html_abs = render.render_article(
        art_abs, abs_cited, "night shift work", curation={1: "direct"}, provenance={}
    )
    check(
        "abstracts-only article still says so",
        "abstracts alone" in html_abs and "Abstract-derived synthesis" in html_abs,
    )


def test_section_aware_excerpts() -> None:
    """Results and discussion are shown even when they sit past a head-slice.

    The first 12,000 characters of a paper are the title, intro and methods.
    A figure that only appears in Results used to be unseen by the writer and
    unverifiable. With paperfetch-style ``## Results`` markers, the excerpt
    spends its budget on abstract, results, discussion/conclusions, methods,
    introduction — so that figure verifies. References never enter, so a
    volume number in the list cannot falsely verify a figure.
    """
    from articlegen import sources, verify
    from articlegen.sources import Paper, full_text_excerpts

    figure = "41.7%"
    intro = "Background on seclusion. " * 500
    check("the intro padding does not itself contain the figure", figure not in intro)

    marked = (
        "## Abstract\n\n"
        "A cluster trial of seclusion reduction.\n\n"
        "## Introduction\n\n"
        f"{intro}\n\n"
        "## Methods\n\n"
        "We randomised 12 wards.\n\n"
        "## Results\n\n"
        f"Seclusion episodes fell {figure} in the intervention wards.\n\n"
        "## Discussion\n\n"
        "The reduction held at six months.\n\n"
        "References\n\n"
        "Smith J. J Hosp 2020;12:99.9.\n"
    )
    check(
        "the results figure sits past a head-slice", figure not in marked[: sources.FULLTEXT_PER_PAPER_CHARS]
    )

    paper = Paper(
        title="Seclusion reduction trial",
        abstract="A cluster trial of seclusion reduction.",
        full_text=marked,
    )
    shown = full_text_excerpts([paper])[1]
    check("the excerpt contains the results figure", figure in shown)
    check(
        "sections appear in excerpt-priority order, not document order",
        shown.index("## Abstract")
        < shown.index("## Results")
        < shown.index("## Discussion")
        < shown.index("## Methods"),
    )
    check(
        "the long introduction is not taken first",
        shown.index("## Results")
        < (shown.find("## Introduction") if "## Introduction" in shown else len(shown)),
    )
    check("references stay out of the excerpt", "99.9" not in shown and "Smith J" not in shown)
    check("marked text still fills the per-paper cap", len(shown) == sources.FULLTEXT_PER_PAPER_CHARS)

    art = {"abstract": f"Seclusion fell {figure} [1].", "sections": [], "key_points": [], "references": []}
    result = verify.check_statistics(art, [paper])
    check(
        "a results-section figure verifies where a head-slice would miss it",
        figure not in result["unverified"],
    )

    head = Paper(
        title=paper.title, abstract=paper.abstract, full_text=marked[: sources.FULLTEXT_PER_PAPER_CHARS]
    )
    head_result = verify.check_statistics(art, [head])
    check(
        "the same figure is unverified against a head-slice of the same text",
        figure in head_result["unverified"],
    )

    # Europe PMC JATS is mapped the same way as paperfetch: markers, no
    # reference list, heading not repeated in the body.
    jats = (
        "<article>"
        "<front><article-meta><abstract><p>A cluster trial of seclusion "
        "reduction.</p></abstract></article-meta></front>"
        "<body>"
        f"<sec><title>Introduction</title><p>{intro}</p></sec>"
        "<sec><title>Materials and Methods</title><p>We randomised 12 wards.</p></sec>"
        f"<sec><title>Results</title><p>Seclusion episodes fell {figure} "
        "in the intervention wards.</p></sec>"
        "<sec><title>Discussion</title><p>The reduction held at six months.</p></sec>"
        "<sec><title>References</title><p>Smith J. J Hosp 2020;12:99.9.</p></sec>"
        "</body></article>"
    )
    parsed = sources._parse_fulltext_xml(jats)
    check("JATS parse emits Results and Methods markers", "## Results" in parsed and "## Methods" in parsed)
    check(
        "JATS Materials and Methods maps to ## Methods",
        "## Methods" in parsed and "Materials and Methods" not in parsed,
    )
    check("JATS parse drops the reference list", "99.9" not in parsed)
    check("JATS abstract is marked", "## Abstract" in parsed)
    jats_shown = full_text_excerpts([Paper(title="t", abstract="a", full_text=parsed)])[1]
    check("JATS results figure reaches the excerpt", figure in jats_shown)

    both = "## Discussion\n\nThe finding held.\n\n## Conclusions\n\nWe conclude nothing new.\n"
    either = full_text_excerpts([Paper(title="t", abstract="a", full_text=both)])[1]
    check(
        "discussion wins the discussion-or-conclusions slot",
        "## Discussion" in either and "## Conclusions" not in either,
    )

    conclusions_only = "## Methods\n\nWe did a thing.\n\n## Conclusions\n\nThe rate was 8.8%.\n"
    conc = full_text_excerpts([Paper(title="t", abstract="a", full_text=conclusions_only)])[1]
    check(
        "conclusions fill the slot when there is no discussion", "## Conclusions" in conc and "8.8%" in conc
    )

    unmarked = "Intro text. Results: seclusion fell 41.7%.\nReferences\nSmith J. J Hosp 2020;12:99.9.\n"
    plain = full_text_excerpts([Paper(title="t", abstract="a", full_text=unmarked)])[1]
    check("unmarked text still drops the reference list", "99.9" not in plain)
    check("unmarked text keeps the results figure", "41.7%" in plain)


def test_full_text_comes_from_the_papers_cli_when_it_is_there() -> None:
    """The papers CLI (paperfetch) is tried first for open-access full text,
    falling back to Europe PMC when absent or failing soft.
    """
    import json
    import tempfile
    from dataclasses import dataclass

    from articlegen import paperfetch, pipeline, sources
    from articlegen.sources import Paper

    @dataclass
    class FakeProc:
        stdout: str = ""
        stderr: str = ""
        returncode: int = 0

    class FakeResp:
        def __init__(self, data=None, text=""):
            self._data, self.text = data, text

        def json(self):
            return self._data if self._data is not None else {}

    real_run = paperfetch.subprocess.run
    real_which = paperfetch.shutil.which
    real_get_with_retry = sources._get_with_retry

    def reset_paperfetch():
        paperfetch._AVAILABLE = None
        paperfetch._ARGV = []
        paperfetch._WARNED = False
        paperfetch._BATCH_OK = None
        paperfetch._BATCH_CACHE = {}
        sources.clear_search_cache()

    try:
        # 1. `ok` -> text returned, [3] stripped, full_text_via set to "papers"
        reset_paperfetch()
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as tf:
            tf.write("Body text with 441 participants [3].")
            tf_path = tf.name

        try:
            ok_record = json.dumps(
                {
                    "status": "ok",
                    "doi": "10.1234/sample",
                    "read": tf_path,
                }
            )
            run_calls = []
            paperfetch.subprocess.run = lambda argv, **kw: (
                run_calls.append((argv, kw)),
                FakeProc(stdout=ok_record, returncode=0),
            )[1]
            paperfetch.shutil.which = lambda cmd: "papers" if cmd == "papers" else None

            p1 = Paper(title="p1", abstract="abs", doi="10.1234/sample")
            text1 = sources.fetch_full_text(p1)
            check("ok record returns text", "Body text with 441 participants" in text1)
            check("brackets stripped from papers text", "[3]" not in text1)
            check("paper.full_text_via is papers", p1.full_text_via == "papers")
            check("subprocess.run was called once", len(run_calls) == 1)

            # 2. Cached by DOI (different spelling: https://doi.org/10.1234/sample)
            p2 = Paper(title="p2", abstract="abs", doi="https://doi.org/10.1234/sample")
            text2 = sources.fetch_full_text(p2)
            check("second fetch with equivalent DOI served from cache", text2 == text1)
            check("cached hit sets full_text_via", p2.full_text_via == "papers")
            check("subprocess was not called a second time", len(run_calls) == 1)
        finally:
            if os.path.exists(tf_path):
                try:
                    os.remove(tf_path)
                except OSError:
                    pass

        # 3. Every non-ok status falls through to Europe PMC
        fake_xml = "<article><body><sec><title>Body</title><p>Europe PMC body text</p></sec></body></article>"
        epmc_calls = []
        sources._get_with_retry = lambda url, params, headers: (
            epmc_calls.append(url),
            FakeResp(text=fake_xml),
        )[1]

        def raise_timeout(argv):
            raise paperfetch.subprocess.TimeoutExpired(argv, 120)

        non_ok_cases = [
            ("no_oa", lambda argv, **kw: FakeProc(stdout=json.dumps({"status": "no_oa"}), returncode=2)),
            (
                "queued_library",
                lambda argv, **kw: FakeProc(stdout=json.dumps({"status": "queued_library"}), returncode=2),
            ),
            ("no_doi", lambda argv, **kw: FakeProc(stdout=json.dumps({"status": "no_doi"}), returncode=1)),
            ("exit 1 empty stdout", lambda argv, **kw: FakeProc(stdout="", returncode=1)),
            ("TimeoutExpired", lambda argv, **kw: raise_timeout(argv)),
            ("bad JSON", lambda argv, **kw: FakeProc(stdout="not json", returncode=0)),
            (
                "missing file",
                lambda argv, **kw: FakeProc(
                    stdout=json.dumps({"status": "ok", "read": "C:\\nonexistent\\missing_12345.txt"}),
                    returncode=0,
                ),
            ),
        ]

        for case_name, runner in non_ok_cases:
            reset_paperfetch()
            epmc_calls.clear()
            paperfetch.shutil.which = lambda cmd: "papers"
            paperfetch.subprocess.run = runner

            # Test paper with both DOI and PMCID/is_open_access
            p = Paper(title="p", abstract="a", doi="10.9999/x", pmcid="PMC123", is_open_access=True)
            res = sources.fetch_full_text(p)
            check(f"non-ok case '{case_name}' falls through to Europe PMC", "Europe PMC body text" in res)
            check(
                f"non-ok case '{case_name}' sets full_text_via to europe_pmc", p.full_text_via == "europe_pmc"
            )
            check(f"non-ok case '{case_name}' made Europe PMC request", len(epmc_calls) == 1)

        # 4. Not on PATH -> today's behaviour
        reset_paperfetch()
        epmc_calls.clear()
        run_called = []
        paperfetch.shutil.which = lambda cmd: None
        os.environ.pop("ARTICLEGEN_PAPERS_CMD", None)
        paperfetch.subprocess.run = lambda argv, **kw: (run_called.append(argv), FakeProc())[1]

        p_no_papers = Paper(title="p", abstract="a", doi="10.8888/y", pmcid="PMC456", is_open_access=True)
        res_no_papers = sources.fetch_full_text(p_no_papers)
        check("papers not on PATH -> available is False", not paperfetch.available())
        check("papers not on PATH -> subprocess.run never called", len(run_called) == 0)
        check("papers not on PATH -> Europe PMC produces text", "Europe PMC body text" in res_no_papers)
        check("papers not on PATH -> full_text_via is europe_pmc", p_no_papers.full_text_via == "europe_pmc")

        # 5. ARTICLEGEN_PAPERS_CMD="python -m papers"
        reset_paperfetch()
        cmd_calls = []
        os.environ["ARTICLEGEN_PAPERS_CMD"] = "python -m papers"
        try:
            paperfetch.subprocess.run = lambda argv, **kw: (
                cmd_calls.append((argv, kw)),
                FakeProc(stdout=json.dumps({"status": "no_doi"}), returncode=1),
            )[1]
            paperfetch.fetch_via_papers("10.5555/cmd")
            check("ARTICLEGEN_PAPERS_CMD was split into argv list", len(cmd_calls) == 1)
            argv_used, kw_used = cmd_calls[0]
            check("argv is list", isinstance(argv_used, list))
            check(
                "argv matches expected split command + get + doi",
                argv_used == ["python", "-m", "papers", "get", "10.5555/cmd"],
            )
            check("shell=True is absent from kwargs", "shell" not in kw_used or not kw_used["shell"])
        finally:
            os.environ.pop("ARTICLEGEN_PAPERS_CMD", None)

        # 6. Pipeline loop: DOI-only paper fetched when papers available, skipped when not
        reset_paperfetch()
        doi_paper = Paper(title="doi only", abstract="a", doi="10.7777/doionly")
        article = {
            "title": "t",
            "abstract": "x",
            "keywords": [],
            "sections": [],
            "key_points": [],
            "glossary": [],
            "references": [1],
        }
        curation = {"relevance": {1: "direct"}, "most_relevant_index": 1, "counts": {"direct": 1}}

        saved_pipe = (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_article,
            pipeline.fetch_full_text,
            pipeline.enforce_style,
        )
        try:
            pipeline.plan_queries = lambda topic, **kw: (["q"], "core")
            pipeline.gather_evidence = lambda queries, **kw: (
                kw.get("outcomes", []).append(
                    {"source": "openalex", "query": "q", "count": 1, "error": "", "cached": False}
                ),
                [doi_paper],
            )[1]
            pipeline.curate_sources = lambda topic, p, **kw: curation
            pipeline.write_article = lambda topic, p, **kw: dict(article)
            pipeline.write_briefing = pipeline.write_article
            pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})

            # With papers available:
            logs_with = []
            paperfetch.shutil.which = lambda cmd: "papers"
            paperfetch.subprocess.run = lambda argv, **kw: FakeProc(
                stdout=json.dumps({"mailto_set": True, "s2_key_set": True}), returncode=0
            )

            def fake_fetch_ft_papers(p, **kw):
                p.full_text_via = "papers"
                return "text from papers"

            pipeline.fetch_full_text = fake_fetch_ft_papers

            reset_paperfetch()
            draft_with = pipeline.generate_draft("topic", log=logs_with.append)
            check(
                "pipeline fetches DOI-only paper when papers available",
                draft_with.provenance["full_text_sources"] == [1],
            )
            check("pipeline log contains 'via papers'", any("via papers" in ln for ln in logs_with))
            check(
                "provenance records full_text_via breakdown",
                draft_with.provenance.get("full_text_via") == {"papers": 1, "europe_pmc": 0},
            )

            # With papers unavailable:
            logs_without = []
            paperfetch.shutil.which = lambda cmd: None
            doi_paper.full_text = ""
            doi_paper.full_text_via = ""
            reset_paperfetch()
            draft_without = pipeline.generate_draft("topic", log=logs_without.append)
            check(
                "pipeline skips DOI-only paper when papers unavailable",
                draft_without.provenance["full_text_sources"] == [],
            )
            check(
                "pipeline stopped because names no open-access copy",
                any("1 had no open-access copy" in ln for ln in logs_without),
            )
        finally:
            (
                pipeline.plan_queries,
                pipeline.gather_evidence,
                pipeline.curate_sources,
                pipeline.write_article,
                pipeline.fetch_full_text,
                pipeline.enforce_style,
            ) = saved_pipe

        # 7. No env leak & PAPERS_MAILTO derivation
        reset_paperfetch()
        env_calls = []
        paperfetch.shutil.which = lambda cmd: "papers"
        paperfetch.subprocess.run = lambda argv, **kw: (
            env_calls.append((argv, kw)),
            FakeProc(stdout=json.dumps({"status": "no_doi"}), returncode=1),
        )[1]
        os.environ["OPENALEX_MAILTO"] = "test@example.com"
        os.environ.pop("PAPERS_MAILTO", None)
        before_env = dict(os.environ)
        try:
            paperfetch.fetch_via_papers("10.1111/envtest")
            after_env = dict(os.environ)
            check("fetch_via_papers does not leak into os.environ", before_env == after_env)
            check(
                "subprocess received PAPERS_MAILTO from OPENALEX_MAILTO",
                env_calls[0][1].get("env", {}).get("PAPERS_MAILTO") == "test@example.com",
            )
            check(
                "subprocess suppresses auto-queueing so drafts do not fill the pickup list",
                all(env_calls[0][1].get("env", {}).get(v) == "1" for v in paperfetch._NO_QUEUE_ENV_VARS),
            )
        finally:
            os.environ.pop("OPENALEX_MAILTO", None)
    finally:
        paperfetch.subprocess.run = real_run
        paperfetch.shutil.which = real_which
        sources._get_with_retry = real_get_with_retry
        reset_paperfetch()


def test_scholarly_keys_reach_articlegen_and_papers() -> None:
    """Process env wins; Windows User env fills a gap; papers child gets both.

    Local paperfetch and articlegen share SEMANTIC_SCHOLAR_API_KEY /
    NCBI_API_KEY / CORE_API_KEY. A Grok or IDE session started before setx
    has an empty process env even when the User env is set. env_get reads
    User env without writing os.environ (LLM keys stay per-call).
    """
    from articlegen import paperfetch, sources

    saved = {k: os.environ.get(k) for k in ("SEMANTIC_SCHOLAR_API_KEY", "NCBI_API_KEY", "CORE_API_KEY")}
    saved_user = paperfetch._user_env
    try:
        os.environ["SEMANTIC_SCHOLAR_API_KEY"] = "process-s2"
        paperfetch._user_env = lambda name: "user-s2" if name == "SEMANTIC_SCHOLAR_API_KEY" else ""
        check(
            "env_get prefers process env over User env",
            paperfetch.env_get("SEMANTIC_SCHOLAR_API_KEY") == "process-s2",
        )

        os.environ.pop("SEMANTIC_SCHOLAR_API_KEY", None)
        os.environ.pop("NCBI_API_KEY", None)
        os.environ.pop("CORE_API_KEY", None)
        paperfetch._user_env = lambda name: {
            "SEMANTIC_SCHOLAR_API_KEY": "user-s2",
            "NCBI_API_KEY": "user-ncbi",
            "CORE_API_KEY": "user-core",
        }.get(name, "")
        check(
            "env_get falls back to User env when process unset",
            paperfetch.env_get("SEMANTIC_SCHOLAR_API_KEY") == "user-s2",
        )
        child = paperfetch._child_env()
        check("papers subprocess gets S2 from User env", child.get("SEMANTIC_SCHOLAR_API_KEY") == "user-s2")
        check("papers subprocess gets NCBI from User env", child.get("NCBI_API_KEY") == "user-ncbi")
        check("papers subprocess gets CORE from User env", child.get("CORE_API_KEY") == "user-core")
        seen_s2_headers: list[dict] = []
        saved_get = sources._get_with_retry
        try:

            class _EmptyResp:
                @staticmethod
                def json():
                    return {"data": []}

            def _capture_s2(url, params, headers, tries=3):
                seen_s2_headers.append(dict(headers))
                return _EmptyResp()

            sources._get_with_retry = _capture_s2
            sources.search_semantic_scholar("sleep")
        finally:
            sources._get_with_retry = saved_get
        check(
            "search_semantic_scholar uses env_get for the header",
            bool(seen_s2_headers) and seen_s2_headers[0].get("x-api-key") == "user-s2",
        )
    finally:
        paperfetch._user_env = saved_user
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_render_blueprint_declares_scholarly_secrets() -> None:
    """Hosted articlegen needs the same keys in the Render dashboard."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "render.yaml"), encoding="utf-8").read()
    for key in ("SEMANTIC_SCHOLAR_API_KEY", "NCBI_API_KEY", "CORE_API_KEY"):
        check(f"render.yaml declares {key}", f"key: {key}" in text)
    check("scholarly secrets are dashboard-only (sync: false)", text.count("sync: false") >= 6)
    check(
        "LIBKEY_API_KEY stays off the public host",
        "LIBKEY_API_KEY" not in text or "Do not set LIBKEY_API_KEY" in text,
    )


def test_not_oa_status_counts_as_no_open_access() -> None:
    """`queued_library` and `no_oa` are both paywalled, not "OA but returned no text".

    Four Grok 4.6 runs (21 Aug 2026) stopped on target of 5, and paywalled
    landmarks (Tesnières 2026) were logged as OA failures because `papers`
    returning a queued-library status produced empty text, which the loop
    counted as `fetch_failed` (#191). `no_oa` is the public `paperfetch-oa`
    package's own name for the same outcome (#173) and is covered by the same
    checks. A timeout or unreadable PDF still is a failed OA fetch. The
    stop-reason and read-subset-skew lines still print.
    """
    import json
    from dataclasses import dataclass

    from articlegen import paperfetch, pipeline, sources
    from articlegen.sources import Paper

    @dataclass
    class FakeProc:
        stdout: str = ""
        stderr: str = ""
        returncode: int = 0

    real_run = paperfetch.subprocess.run
    real_which = paperfetch.shutil.which

    def reset_paperfetch():
        paperfetch._AVAILABLE = None
        paperfetch._ARGV = []
        paperfetch._WARNED = False
        paperfetch._BATCH_OK = None
        paperfetch._BATCH_CACHE = {}
        sources.clear_search_cache()

    def draft_logs(papers, runner):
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
            "relevance": {i: "direct" for i in range(1, len(papers) + 1)},
            "most_relevant_index": 1,
            "counts": {"direct": len(papers)},
        }
        lines = []
        saved = (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_article,
            pipeline.write_briefing,
            pipeline.enforce_style,
            pipeline._named_source_pass,
            pipeline.resolve_pmcid,
        )
        try:
            pipeline.plan_queries = lambda topic, **kw: (["q"], "core")

            def gather(queries, **kw):
                kw.get("outcomes", []).append(
                    {"source": "openalex", "query": "q", "count": len(papers), "error": "", "cached": False}
                )
                return papers

            pipeline.gather_evidence = gather
            pipeline.curate_sources = lambda t, p, **kw: curation
            pipeline.write_article = lambda t, p, **kw: dict(article)
            pipeline.write_briefing = pipeline.write_article
            pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
            pipeline._named_source_pass = lambda *a, **kw: {"queries": [], "added": 0}
            pipeline.resolve_pmcid = lambda *a, **kw: False
            paperfetch.shutil.which = lambda cmd: "papers" if cmd == "papers" else None
            paperfetch.subprocess.run = runner
            reset_paperfetch()
            pipeline.generate_draft("topic", log=lines.append)
        finally:
            (
                pipeline.plan_queries,
                pipeline.gather_evidence,
                pipeline.curate_sources,
                pipeline.write_article,
                pipeline.write_briefing,
                pipeline.enforce_style,
                pipeline._named_source_pass,
                pipeline.resolve_pmcid,
            ) = saved
            reset_paperfetch()
        return "\n".join(lines)

    try:
        # Status travels back; the string helper stays a string.
        reset_paperfetch()
        paperfetch.shutil.which = lambda cmd: "papers"
        paperfetch.subprocess.run = lambda argv, **kw: FakeProc(
            stdout=json.dumps({"status": "queued_library"}), returncode=2
        )
        text, status = paperfetch.fetch_via_papers_with_status("10.9999/paywalled")
        check("queued_library returns empty text", text == "")
        check("queued_library status is queued_library", status == "queued_library")
        check(
            "fetch_via_papers still returns a string",
            isinstance(paperfetch.fetch_via_papers("10.9999/paywalled"), str),
        )
        check("queued_library is in NOT_OA_STATUSES", "queued_library" in paperfetch.NOT_OA_STATUSES)
        check(
            "legacy queued status remains in NOT_OA_STATUSES",
            paperfetch._LEGACY_QUEUED_STATUS in paperfetch.NOT_OA_STATUSES,
        )

        # DOI-only paper: no Europe PMC fallthrough, flag set, empty text.
        reset_paperfetch()
        paperfetch.shutil.which = lambda cmd: "papers"
        paperfetch.subprocess.run = lambda argv, **kw: FakeProc(
            stdout=json.dumps({"status": "queued_library"}), returncode=2
        )
        paywalled = Paper(title="paywalled landmark", abstract="a", doi="10.9999/paywalled")
        body = sources.fetch_full_text(paywalled)
        check("queued_library DOI-only fetch is empty", body == "")
        check("queued_library sets full_text_not_oa", paywalled.full_text_not_oa is True)
        check("queued_library does not set full_text_via", paywalled.full_text_via == "")

        # Pipeline log: paywalled landmark is no-open-access, not an OA miss.
        paywalled_for_draft = Paper(title="paywalled landmark", abstract="a", doi="10.9999/paywalled")
        queued = draft_logs(
            [paywalled_for_draft],
            lambda argv, **kw: FakeProc(stdout=json.dumps({"status": "queued_library"}), returncode=2),
        )
        check("queued_library run still prints the stop-reason line", "stopped because:" in queued)
        check("queued_library run still prints the read-subset-skew line", "read-subset skew:" in queued)
        check("queued_library increments no-open-access", "1 had no open-access copy" in queued)
        check(
            "queued_library does not count as OA-but-empty",
            "0 were open access but returned no text" in queued,
        )

        # `no_oa` is the public paperfetch-oa package's equivalent status (#173) —
        # same meaning as queued_library, with no local pickup queue behind it.
        reset_paperfetch()
        paperfetch.shutil.which = lambda cmd: "papers"
        paperfetch.subprocess.run = lambda argv, **kw: FakeProc(
            stdout=json.dumps({"status": "no_oa"}), returncode=2
        )
        text, status = paperfetch.fetch_via_papers_with_status("10.9999/paywalled")
        check("no_oa returns empty text", text == "")
        check("no_oa status is no_oa", status == "no_oa")
        check("no_oa is in NOT_OA_STATUSES", "no_oa" in paperfetch.NOT_OA_STATUSES)

        # Negative controls: a fetch failure is not a confirmed absence of OA.
        check("unreadable_pdf is not in NOT_OA_STATUSES", "unreadable_pdf" not in paperfetch.NOT_OA_STATUSES)
        check("retry is not in NOT_OA_STATUSES", "retry" not in paperfetch.NOT_OA_STATUSES)
        check("no_doi is not in NOT_OA_STATUSES", "no_doi" not in paperfetch.NOT_OA_STATUSES)

        reset_paperfetch()
        paperfetch.shutil.which = lambda cmd: "papers"
        paperfetch.subprocess.run = lambda argv, **kw: FakeProc(
            stdout=json.dumps({"status": "no_oa"}), returncode=2
        )
        no_oa_paper = Paper(title="paywalled landmark", abstract="a", doi="10.9999/paywalled")
        body = sources.fetch_full_text(no_oa_paper)
        check("no_oa DOI-only fetch is empty", body == "")
        check("no_oa sets full_text_not_oa", no_oa_paper.full_text_not_oa is True)
        check("no_oa does not set full_text_via", no_oa_paper.full_text_via == "")

        no_oa_for_draft = Paper(title="paywalled landmark", abstract="a", doi="10.9999/paywalled")
        no_oa_run = draft_logs(
            [no_oa_for_draft],
            lambda argv, **kw: FakeProc(stdout=json.dumps({"status": "no_oa"}), returncode=2),
        )
        check("no_oa increments no-open-access", "1 had no open-access copy" in no_oa_run)
        check("no_oa does not count as OA-but-empty", "0 were open access but returned no text" in no_oa_run)

        # Contrast: a timeout on a DOI-only paper is still a failed OA fetch.
        timed_out = Paper(title="timeout paper", abstract="a", doi="10.9999/timeout")

        def raise_timeout(argv, **kw):
            raise paperfetch.subprocess.TimeoutExpired(argv, 120)

        timed = draft_logs([timed_out], raise_timeout)
        check("timeout increments fetch_failed", "1 were open access but returned no text" in timed)
        check("timeout does not increment no-open-access", "0 had no open-access copy" in timed)

        check(
            "paywalled cited sources are listed under one heading",
            "Paywalled cited sources (library download needed):" in queued,
        )
        check("the paywalled DOI is on the list", "10.9999/paywalled" in queued)
    finally:
        paperfetch.subprocess.run = real_run
        paperfetch.shutil.which = real_which
        reset_paperfetch()


def test_one_papers_process_per_run() -> None:
    """18 eligible DOIs make one `papers get` process, and a missing mailto
    is named once before that get.

    Per-DOI `papers get` was up to 18 processes, each with a 120s timeout,
    so paperfetch's Semantic Scholar 429 memo died with every process. Batch
    mode (paperfetch PR #36) takes the ordered list on stdin (`papers get -`)
    and prints one JSON line per DOI. An older CLI that treats `-` as a query
    still falls back to one process per DOI.
    """
    import json
    import tempfile
    from dataclasses import dataclass

    from articlegen import paperfetch, pipeline, sources
    from articlegen.sources import Paper

    @dataclass
    class FakeProc:
        stdout: str = ""
        stderr: str = ""
        returncode: int = 0

    real_run = paperfetch.subprocess.run
    real_which = paperfetch.shutil.which
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "PAPERS_MAILTO",
            "OPENALEX_MAILTO",
            "UNPAYWALL_EMAIL",
            "SEMANTIC_SCHOLAR_API_KEY",
            "ARTICLEGEN_PAPERS_CMD",
            # The assertions below assume the local prefetch limit
            # (`MAX_FULLTEXT_REQUESTS`), not the hosted one
            # (`FULLTEXT_TARGET`) — this test must not depend on
            # whatever the ambient shell happens to have set.
            "ARTICLEGEN_STATELESS",
        )
    }

    def reset_paperfetch():
        paperfetch._AVAILABLE = None
        paperfetch._ARGV = []
        paperfetch._WARNED = False
        paperfetch._BATCH_OK = None
        paperfetch._BATCH_CACHE = {}
        sources.clear_search_cache()

    def argv_cmd(argv):
        argv = list(argv)
        if "status" in argv:
            return "status"
        if "get" in argv and argv[-1] == "-":
            return "get-batch"
        if "get" in argv:
            return "get-one"
        return "other"

    n = pipeline.MAX_FULLTEXT_REQUESTS
    dois = [f"10.9999/batch-{i}" for i in range(1, n + 1)]
    papers = [Paper(title=f"p{i}", abstract="a", doi=doi) for i, doi in enumerate(dois, start=1)]
    order = list(range(1, n + 1))
    text_path = ""

    try:
        for key in saved_env:
            os.environ.pop(key, None)
        paperfetch.shutil.which = lambda cmd: "papers" if cmd == "papers" else None

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as tf:
            tf.write("Batch full text body.")
            text_path = tf.name

        def run_retrieve(runner):
            reset_paperfetch()
            paperfetch.subprocess.run = runner
            lines = []
            fetched, eligible, no_oa, failed, spent, stopped = pipeline._retrieve_full_texts(
                papers, order, lines.append
            )
            return fetched, eligible, no_oa, failed, spent, stopped, lines

        # 1. Batch CLI: one status, one get -, 18 stdin lines, target of 5 kept.
        calls = []

        def batch_runner(argv, **kw):
            calls.append((list(argv), kw.get("input") or "", argv_cmd(argv)))
            kind = argv_cmd(argv)
            if kind == "status":
                return FakeProc(
                    stdout=json.dumps(
                        {
                            "mailto_set": False,
                            "s2_key_set": False,
                        }
                    )
                )
            if kind == "get-batch":
                stdin_dois = [ln.strip() for ln in (kw.get("input") or "").splitlines() if ln.strip()]
                lines = [
                    json.dumps(
                        {
                            "status": "ok",
                            "doi": d,
                            "read": text_path,
                        }
                    )
                    for d in stdin_dois
                ]
                return FakeProc(stdout="\n".join(lines) + "\n", returncode=0)
            doi = argv[-1]
            return FakeProc(
                stdout=json.dumps(
                    {
                        "status": "ok",
                        "doi": doi,
                        "read": text_path,
                    }
                )
            )

        fetched, eligible, no_oa, failed, spent, stopped, logs = run_retrieve(batch_runner)
        kinds = [c[2] for c in calls]
        batch_calls = [c for c in calls if c[2] == "get-batch"]
        status_calls = [c for c in calls if c[2] == "status"]
        stdin_dois = (
            [ln.strip() for ln in batch_calls[0][1].splitlines() if ln.strip()] if batch_calls else []
        )
        log_text = "\n".join(logs)

        check(
            "18 eligible DOIs make one papers get process",
            kinds.count("get-batch") == 1 and kinds.count("get-one") == 0,
        )
        check("the batch process is papers get -", batch_calls[0][0][-2:] == ["get", "-"])
        check("stdin carries every eligible DOI, in order", stdin_dois == dois)
        check("papers status ran once", len(status_calls) == 1)
        check("status ran before the get", kinds.index("status") < kinds.index("get-batch"))
        check("a run with no mailto says so in one line", sum(1 for ln in logs if "mailto_set" in ln) == 1)
        check(
            "the missing line names mailto_set and s2_key_set",
            "papers: missing mailto_set, s2_key_set" in log_text,
        )
        check(
            "preflight log is the first papers line",
            next(ln for ln in logs if "papers:" in ln).startswith("  papers: missing"),
        )
        check(
            "the loop still stops at FULLTEXT_TARGET",
            len(fetched) == pipeline.FULLTEXT_TARGET
            and stopped == f"target of {pipeline.FULLTEXT_TARGET} reached",
        )
        check(
            "the first FULLTEXT_TARGET papers were attached",
            fetched == list(range(1, pipeline.FULLTEXT_TARGET + 1)),
        )
        check(
            "attached text came from the batch read path",
            all(papers[i - 1].full_text == "Batch full text body." for i in fetched),
        )

        # 2. Older CLI: one JSON object for `get -` (treats `-` as the query).
        for paper in papers:
            paper.full_text = ""
            paper.full_text_via = ""
            paper.full_text_not_oa = False
        calls.clear()

        def old_cli_runner(argv, **kw):
            calls.append((list(argv), kw.get("input") or "", argv_cmd(argv)))
            kind = argv_cmd(argv)
            if kind == "status":
                return FakeProc(
                    stdout=json.dumps(
                        {
                            "mailto_set": True,
                            "s2_key_set": True,
                        }
                    )
                )
            if kind == "get-batch":
                return FakeProc(
                    stdout=json.dumps(
                        {
                            "status": "no_doi",
                            "agent_next": "notify_human",
                        }
                    ),
                    returncode=1,
                )
            doi = argv[-1]
            return FakeProc(
                stdout=json.dumps(
                    {
                        "status": "ok",
                        "doi": doi,
                        "read": text_path,
                    }
                )
            )

        fetched_old, *_rest, logs_old = run_retrieve(old_cli_runner)
        kinds_old = [c[2] for c in calls]
        check(
            "older papers falls back to one process per DOI",
            kinds_old.count("get-batch") == 1 and kinds_old.count("get-one") == n,
        )
        check("the fallback log names batch/stdin", any("no batch/stdin" in ln for ln in logs_old))
        check("fallback still fills FULLTEXT_TARGET", len(fetched_old) == pipeline.FULLTEXT_TARGET)
        check(
            "a configured mailto is not reported as missing", not any("mailto_set" in ln for ln in logs_old)
        )
    finally:
        paperfetch.subprocess.run = real_run
        paperfetch.shutil.which = real_which
        reset_paperfetch()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if os.path.exists(text_path):
            try:
                os.remove(text_path)
            except OSError:
                pass


def test_hosted_fulltext_prefetch_is_the_target() -> None:
    """Hosted drafts send the floor (2) OA-first DOIs to papers, not the request cap."""
    from articlegen import pipeline

    saved = os.environ.get("ARTICLEGEN_STATELESS")
    try:
        os.environ.pop("ARTICLEGEN_STATELESS", None)
        check(
            "local prefetch is the request cap",
            pipeline._fulltext_prefetch_limit() == pipeline.MAX_FULLTEXT_REQUESTS,
        )
        check(
            "local papers timeout is the CLI default",
            pipeline._papers_get_timeout() == pipeline.paperfetch.DEFAULT_TIMEOUT,
        )
        os.environ["ARTICLEGEN_STATELESS"] = "1"
        check(
            "hosted prefetch is the floor",
            pipeline._fulltext_prefetch_limit() == pipeline.HOSTED_FULLTEXT_FLOOR,
        )
        check(
            "hosted papers timeout is 20s per DOI",
            pipeline._papers_get_timeout() == pipeline.HOSTED_PAPERS_TIMEOUT_SEC,
        )
    finally:
        if saved is None:
            os.environ.pop("ARTICLEGEN_STATELESS", None)
        else:
            os.environ["ARTICLEGEN_STATELESS"] = saved


def test_papers_batch_keeps_partial_results_on_timeout() -> None:
    """A killed `papers get -` still yields the JSON lines it already printed."""
    import subprocess
    import tempfile

    from articlegen import paperfetch

    real_run = paperfetch.subprocess.run
    real_which = paperfetch.shutil.which
    paperfetch._AVAILABLE = True
    paperfetch._ARGV = ["papers"]
    paperfetch._BATCH_OK = None
    paperfetch._BATCH_CACHE = {}
    text_path = ""
    try:
        paperfetch.shutil.which = lambda cmd: "papers" if cmd == "papers" else None
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as tf:
            tf.write("Kept from the timed-out batch.")
            text_path = tf.name

        def runner(argv, **kw):
            raise subprocess.TimeoutExpired(
                cmd=argv,
                timeout=1,
                output=(
                    json.dumps(
                        {
                            "status": "ok",
                            "doi": "10.1/a",
                            "read": text_path,
                        }
                    )
                    + '\n{"status": "ok", "doi": "10.1/b", "read": "'
                ),
            )

        paperfetch.subprocess.run = runner
        results = paperfetch.fetch_many_via_papers(["10.1/a", "10.1/b", "10.1/c"], timeout=1)
        check("completed JSON line is kept", results[0][0] == "Kept from the timed-out batch.")
        check(
            "truncated and unreached DOIs are empty, not a fallback to per-DOI",
            results[1] == ("", "") and results[2] == ("", "") and len(results) == 3,
        )

        paperfetch._BATCH_OK = None
        paperfetch._BATCH_CACHE = {}
        per_doi = []

        def timeout_then_one(argv, **kw):
            if argv[-1] == "-":
                raise subprocess.TimeoutExpired(cmd=argv, timeout=1, output="")
            per_doi.append(argv[-1])
            return type(
                "P",
                (),
                {
                    "stdout": json.dumps(
                        {
                            "status": "ok",
                            "doi": argv[-1],
                            "read": text_path,
                        }
                    ),
                    "stderr": "",
                    "returncode": 0,
                },
            )()

        paperfetch.subprocess.run = timeout_then_one
        empty_timeout = paperfetch.fetch_many_via_papers(["10.1/a", "10.1/b"], timeout=1)
        check("a batch timeout with no JSON falls back to per-DOI", per_doi == ["10.1/a", "10.1/b"])
        check(
            "per-DOI fallback still returns text",
            empty_timeout[0][0] == "Kept from the timed-out batch."
            and empty_timeout[1][0] == "Kept from the timed-out batch.",
        )
    finally:
        paperfetch.subprocess.run = real_run
        paperfetch.shutil.which = real_which
        paperfetch._AVAILABLE = None
        paperfetch._ARGV = []
        paperfetch._BATCH_OK = None
        paperfetch._BATCH_CACHE = {}
        if text_path and os.path.exists(text_path):
            try:
                os.remove(text_path)
            except OSError:
                pass


def test_full_text_order_favours_reviews_and_trials() -> None:
    """Deep reads go to direct systematic reviews and trials first, not the newest papers.

    #143 fixed 'deep reads went to old, heavily-cited work' by sorting on recency
    within relevance. That created the opposite skew: in the seclusion draft,
    Gaynes 2017 (the only systematic appraisal of adult acute settings) was
    abstract-only while newer primary pilots and child reviews were read in full
    (#166). Relevance tier first, then study design (reviews -> trials -> other),
    then year, then search rank.

    The negative controls in paper_design are the specification.
    """
    from articlegen.sources import Paper, full_text_order

    # 1. Full ordering: direct review (2016) beats newer direct trial (2019)
    # and newer direct primary (2024); related review follows all directs.
    papers = [
        Paper(
            title="Study 1: a systematic review and meta-analysis", abstract="a", year=2016
        ),  # 1: direct synthesis (2016)
        Paper(title="Study 2: observational cohort study", abstract="a", year=2024),  # 2: direct other (2024)
        Paper(
            title="Study 3: a randomised controlled trial", abstract="a", year=2019
        ),  # 3: direct trial (2019)
        Paper(title="Study 4: an umbrella review", abstract="a", year=2025),  # 4: related synthesis (2025)
        Paper(
            title="Study 5: systematic review of tangential topic", abstract="a", year=2025
        ),  # 5: tangential synthesis (2025)
        Paper(title="Study 6: unlabelled paper", abstract="a", year=2026),  # 6: unlabelled
        Paper(title="Study 7: direct undated primary study", abstract="a"),  # 7: direct undated other
    ]
    relevance = {1: "direct", 2: "direct", 3: "direct", 4: "related", 5: "tangential", 7: "direct"}

    order = full_text_order(papers, relevance)
    check(
        "direct review, direct trial, direct primary, direct undated, then related review",
        order == [1, 3, 2, 7, 4],
    )
    check("relevance outranks design: direct other precedes related review", order.index(2) < order.index(4))
    check("tangential sources are never offered for fetch", 5 not in order)
    check("an unlabelled source is never offered either", 6 not in order)

    # 2. Recency inside a design tier: newer trial beats older trial (#143 behaviour survives)
    trials = [
        Paper(title="Trial A: a randomised controlled trial", abstract="a", year=2019),
        Paper(title="Trial B: a randomised controlled trial", abstract="a", year=2024),
    ]
    check(
        "recency decides within a design tier (newer first)",
        full_text_order(trials, {1: "direct", 2: "direct"}) == [2, 1],
    )

    # 3. Ties fall back to incoming search rank
    same = [Paper(title=f"p{i}", abstract="a", year=2020) for i in range(1, 5)]
    check(
        "equal tier, design, and year keeps the incoming rank order",
        full_text_order(same, {i: "direct" for i in range(1, 5)}) == [1, 2, 3, 4],
    )
    check("no labels means nothing is fetched", full_text_order(same, {}) == [])


def test_full_text_order_tries_oa_copies_first() -> None:
    """Among direct cites, a likely-OA DOI is fetched before a paywalled review.

    Hosted papers only has time for one or two gets. Spending them on Wiley
    or Cochrane first left JAMA Network Open (OA) unfetched.
    """
    from articlegen.sources import Paper, full_text_order, likely_open_access, paper_design

    paywalled_review = Paper(
        title="A systematic review and meta-analysis",
        abstract="a",
        year=2022,
        doi="10.1002/14651858.cd009353.pub3",
    )
    oa_trial = Paper(
        title="A randomised controlled trial",
        abstract="a",
        year=2019,
        doi="10.1001/jamanetworkopen.2019.5463",
    )
    related_oa = Paper(title="PLOS paper", abstract="a", year=2018, doi="10.1371/journal.pone.0000308")
    check("JAMA Network Open counts as likely OA", likely_open_access(oa_trial))
    check("a Cochrane DOI does not", not likely_open_access(paywalled_review))
    order = full_text_order(
        [paywalled_review, oa_trial, related_oa],
        {1: "direct", 2: "direct", 3: "related"},
    )
    check("direct OA trial is fetched before the direct paywalled review", order[0] == 2)
    check(
        "direct still outranks related OA",
        order.index(2) < order.index(3) and order.index(1) < order.index(3),
    )

    # 4. paper_design directly: positives and negative controls
    # synthesis positives
    check(
        "paper_design identifies systematic review and meta-analysis in title",
        paper_design(
            Paper(title="Efficacy of light therapy: a systematic review and meta-analysis", abstract="a")
        )
        == "synthesis",
    )
    check(
        "paper_design identifies Cochrane Database of Systematic Reviews venue",
        paper_design(
            Paper(
                title="Interventions for seclusion",
                venue="Cochrane Database of Systematic Reviews",
                abstract="a",
            )
        )
        == "synthesis",
    )
    check(
        "paper_design identifies systematic review in publication_types",
        paper_design(
            Paper(title="Seclusion reduction", abstract="a", publication_types=("systematic review",))
        )
        == "synthesis",
    )

    # trial positives
    check(
        "paper_design identifies randomised controlled trial in title",
        paper_design(Paper(title="Containment in acute wards: a randomised controlled trial", abstract="a"))
        == "trial",
    )
    check(
        "paper_design identifies cluster-randomized trial in title",
        paper_design(Paper(title="Safety planning: a cluster-randomized trial", abstract="a")) == "trial",
    )
    check(
        "paper_design identifies Randomized Controlled Trial in publication_types",
        paper_design(
            Paper(title="Crisis planning", abstract="a", publication_types=("randomized controlled trial",))
        )
        == "trial",
    )
    check(
        "paper_design identifies RCT acronym in title",
        paper_design(Paper(title="Safewards: an RCT in acute psychiatric wards", abstract="a")) == "trial",
    )

    # other (the negative controls that are the specification)
    check(
        "paper_design demotes study protocol of an RCT to other",
        paper_design(
            Paper(title="Protocol for a randomised controlled trial of seclusion reduction", abstract="a")
        )
        == "other",
    )
    check(
        "paper_design demotes narrative review to other",
        paper_design(Paper(title="Seclusion in acute wards: a narrative review", abstract="a")) == "other",
    )
    check(
        "paper_design ignores bare 'review' in publication_types",
        paper_design(Paper(title="Care models in psychiatry", abstract="a", publication_types=("review",)))
        == "other",
    )
    check(
        "paper_design ignores bare 'trials' in title",
        paper_design(Paper(title="The trials of implementing a new model of care", abstract="a")) == "other",
    )
    check(
        "paper_design treats plain cohort study as other",
        paper_design(Paper(title="A cohort study of seclusion in mental health wards", abstract="a"))
        == "other",
    )
    check(
        "paper_design treats scoping review without systematic as other",
        paper_design(Paper(title="A scoping review of restraint reduction", abstract="a")) == "other",
    )

    # 5. Preprints are never down-ranked
    check(
        "a preprint of a trial still ranks as a trial",
        paper_design(Paper(title="Intervention: a randomised trial", abstract="a", is_preprint=True))
        == "trial",
    )


def test_pmcid_is_resolved_by_doi() -> None:
    """A paper found via OpenAlex can still reach its open-access full text.

    Only the Europe PMC *search* returns pmcid/inEPMC, so before `resolve_pmcid`
    a paper was fetchable only if that search happened to be the one that found
    it. Everything from OpenAlex was abstract-only regardless of licence — on a
    real run, 9 of 11 available full texts were lost that way.
    """
    from articlegen import pipeline, sources
    from articlegen.sources import Paper

    class FakeResp:
        def __init__(self, data=None, text=""):
            self._data, self.text = data, text

        def json(self):
            return self._data

    def record(item):
        return {"resultList": {"result": ([item] if item else [])}}

    known = {
        "10.3389/fpsyt.2017.00156": {"pmcid": "PMC5572353", "isOpenAccess": "Y", "inEPMC": "Y"},
        "10.1002/ams2.182": {"pmcid": "PMC5667234", "isOpenAccess": "N", "inEPMC": "Y"},
    }
    calls: list[str] = []

    def fake_get(url, params, headers):
        # `resolve_pmcid` now also runs `check_record_status` (#242), which
        # calls OpenAlex and Crossref by DOI. This test is about the Europe
        # PMC lookup specifically, so only that call is tracked in `calls`;
        # the retraction/correction checks get an empty, harmless answer.
        if url == sources.OPENALEX_URL:
            return FakeResp({"results": []})
        if url.startswith("https://api.crossref.org"):
            return FakeResp({"message": {}})
        query = (params or {}).get("query", "")
        calls.append(query)
        doi = query.removeprefix('DOI:"').removesuffix('"')
        return FakeResp(record(known.get(doi)))

    real = sources._get_with_retry
    try:
        sources._get_with_retry = fake_get
        sources.clear_search_cache()

        oa = Paper(title="t", abstract="a", doi="https://doi.org/10.3389/fpsyt.2017.00156")
        check("a DOI lookup finds the open-access record", sources.resolve_pmcid(oa))
        check("the pmcid is written back onto the paper", oa.pmcid == "PMC5572353")

        sources.resolve_pmcid(oa)
        check("an already-resolved paper costs no second request", len(calls) == 1)

        cached = Paper(title="t2", abstract="a", doi="10.3389/fpsyt.2017.00156")
        check(
            "a second paper with the same DOI is served from cache",
            sources.resolve_pmcid(cached) and len(calls) == 1,
        )

        not_oa = Paper(title="t3", abstract="a", doi="10.1002/ams2.182")
        check("a PMCID without open access is not fetchable", not sources.resolve_pmcid(not_oa))

        unknown = Paper(title="t4", abstract="a", doi="10.9999/nope")
        check(
            "a DOI Europe PMC does not hold stays abstract-only",
            not sources.resolve_pmcid(unknown) and unknown.pmcid == "",
        )

        no_doi = Paper(title="t5", abstract="a")
        before = len(calls)
        check("no DOI means no lookup", not sources.resolve_pmcid(no_doi) and len(calls) == before)
    finally:
        sources._get_with_retry = real
        sources.clear_search_cache()

    # -- the pipeline stops at the target, not at the end of the list --------
    papers = [Paper(title=f"p{i}", abstract="a", doi=f"10.1/{i}") for i in range(1, 11)]
    curation = {
        "relevance": {i: "direct" for i in range(1, 11)},
        "most_relevant_index": 1,
        "counts": {"direct": 10},
    }
    article = {
        "title": "t",
        "abstract": "x",
        "keywords": [],
        "sections": [],
        "key_points": [],
        "glossary": [],
        "references": list(range(1, 11)),
    }
    resolved: list[str] = []

    saved = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_article,
        pipeline.write_briefing,
        pipeline.fetch_full_text,
        pipeline.resolve_pmcid,
        pipeline.enforce_style,
    )
    try:
        pipeline.plan_queries = lambda topic, **kw: (["q"], "core")

        def fake_gather(queries, **kw):
            kw.get("outcomes", []).append(
                {"source": "europe_pmc", "query": "q", "count": 10, "error": "", "cached": False}
            )
            return papers

        pipeline.gather_evidence = fake_gather
        pipeline.curate_sources = lambda topic, p, **kw: curation
        pipeline.write_article = lambda topic, p, **kw: dict(article)
        pipeline.write_briefing = pipeline.write_article
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})

        def fake_resolve(paper, use_cache=True, log=None):
            resolved.append(paper.doi)
            paper.pmcid, paper.is_open_access = "PMC" + paper.doi[-1], True
            return True

        pipeline.resolve_pmcid = fake_resolve
        pipeline.fetch_full_text = lambda p, use_cache=True: "body text"

        draft = pipeline.generate_draft("topic")
        check(
            "the pipeline stops at the full-text target",
            draft.provenance["full_text_sources"] == [1, 2, 3, 4, 5],
        )
        check("it does not resolve DOIs it will never fetch", len(resolved) == 5)
        check(
            "the target matches what the excerpt budget can show",
            pipeline.FULLTEXT_TARGET * sources.FULLTEXT_PER_PAPER_CHARS <= sources.FULLTEXT_TOTAL_CHARS,
        )

        # -- a topic with no open-access literature must not spend a request
        #    per paper against the one API that reliably answers -------------
        for p in papers:
            p.pmcid, p.is_open_access, p.full_text = "", False, ""
        resolved.clear()
        pipeline.resolve_pmcid = lambda paper, use_cache=True, log=None: (resolved.append(paper.doi), False)[
            1
        ]
        draft = pipeline.generate_draft("topic")
        check("no open access means no full text", draft.provenance["full_text_sources"] == [])
        check(
            "lookups are bounded when nothing is fetchable", len(resolved) <= pipeline.MAX_FULLTEXT_REQUESTS
        )
    finally:
        (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_article,
            pipeline.write_briefing,
            pipeline.fetch_full_text,
            pipeline.resolve_pmcid,
            pipeline.enforce_style,
        ) = saved


def test_unpaywall_fallback_in_resolve_pmcid() -> None:
    """When Europe PMC does not yield an open-access PMCID copy, Unpaywall is queried."""
    from articlegen import sources
    from articlegen.sources import Paper

    class FakeResp:
        def __init__(self, data=None):
            self._data = data

        def json(self):
            return self._data

    calls: list[str] = []

    def fake_get(url, params, headers):
        calls.append(url)
        if "api.unpaywall.org" in url:
            if "10.1000/unpaywall-pmcid" in url:
                return FakeResp(
                    {
                        "is_oa": True,
                        "best_oa_location": {
                            "pmcid": "PMC9876543",
                            "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9876543",
                        },
                    }
                )
            elif "10.1000/unpaywall-oa-no-pmcid" in url:
                return FakeResp(
                    {
                        "is_oa": True,
                        "best_oa_location": {
                            "url": "https://journal.org/paper.pdf",
                        },
                    }
                )
            elif "10.1000/unpaywall-closed" in url:
                return FakeResp({"is_oa": False, "best_oa_location": None})
        return FakeResp({"resultList": {"result": []}})

    real = sources._get_with_retry
    try:
        sources._get_with_retry = fake_get
        sources.clear_search_cache()

        p1 = Paper(title="t1", abstract="a", doi="10.1000/unpaywall-pmcid")
        check("Unpaywall fallback resolves open-access paper with PMCID", sources.resolve_pmcid(p1))
        check("PMCID extracted from Unpaywall", p1.pmcid == "PMC9876543")
        check("is_open_access set to True", p1.is_open_access is True)

        p2 = Paper(title="t2", abstract="a", doi="10.1000/unpaywall-oa-no-pmcid")
        check("Unpaywall without PMCID returns False for fetchable fulltext", not sources.resolve_pmcid(p2))
        check("is_open_access set to True for OA paper without PMCID", p2.is_open_access is True)
        check("PMCID remains empty", p2.pmcid == "")

        p3 = Paper(title="t3", abstract="a", doi="10.1000/unpaywall-closed")
        check("Closed access paper returns False", not sources.resolve_pmcid(p3))
        check("is_open_access remains False", p3.is_open_access is False)
    finally:
        sources._get_with_retry = real
        sources.clear_search_cache()


def test_full_text_run_says_why_it_stopped() -> None:
    """ "4 of 19" is not an answer until you know which limit bound.

    On the best article so far, 4 of 19 cited sources had retrievable
    open-access full text. Whether the pipeline stopped early on its own
    request cap or whether only 4 sources were actually available needs
    completely different fixes — and the old log reported the count and then
    *asserted* availability ("the remaining cited sources have no open-access
    copy"), so the two were indistinguishable (issue #84).
    """
    from articlegen import pipeline
    from articlegen.sources import Paper

    def run(n_papers, open_access_upto, target=None, cap=None):
        papers = [
            Paper(
                title=f"p{i}",
                abstract="a",
                year=2000 + i,
                citation_count=i * 10,
                pmcid=f"PMC{i}" if i <= open_access_upto else "",
                is_open_access=i <= open_access_upto,
            )
            for i in range(1, n_papers + 1)
        ]
        curation = {
            "relevance": {i: "direct" for i in range(1, n_papers + 1)},
            "most_relevant_index": 1,
            "counts": {"direct": n_papers},
        }
        lines = []
        saved = (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_article,
            pipeline.write_briefing,
            pipeline.fetch_full_text,
            pipeline.enforce_style,
            pipeline.FULLTEXT_TARGET,
            pipeline.MAX_FULLTEXT_REQUESTS,
        )
        try:
            if target is not None:
                pipeline.FULLTEXT_TARGET = target
            if cap is not None:
                pipeline.MAX_FULLTEXT_REQUESTS = cap
            pipeline.plan_queries = lambda topic, **kw: (["q"], "c")

            def gather(queries, **kw):
                kw.get("outcomes", []).append(
                    {"source": "europe_pmc", "query": "q", "count": n_papers, "error": "", "cached": False}
                )
                return papers

            pipeline.gather_evidence = gather
            pipeline.curate_sources = lambda t, p, **kw: curation
            pipeline.write_article = lambda t, p, **kw: {
                "title": "t",
                "abstract": "x",
                "keywords": [],
                "sections": [],
                "key_points": [],
                "glossary": [],
                "references": list(range(1, n_papers + 1)),
            }
            pipeline.write_briefing = pipeline.write_article
            pipeline.fetch_full_text = lambda p, use_cache=True: "body"
            pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
            pipeline.generate_draft("topic", log=lines.append)
        finally:
            (
                pipeline.plan_queries,
                pipeline.gather_evidence,
                pipeline.curate_sources,
                pipeline.write_article,
                pipeline.write_briefing,
                pipeline.fetch_full_text,
                pipeline.enforce_style,
                pipeline.FULLTEXT_TARGET,
                pipeline.MAX_FULLTEXT_REQUESTS,
            ) = saved
        return "\n".join(lines)

    # Availability bound it: plenty of budget, only two open-access sources.
    scarce = run(8, open_access_upto=2)
    check("a run short of the target says why", "stopped because:" in scarce)
    check(
        "and names availability when that is the reason",
        "ran out of eligible sources" in scarce and "had no open-access copy" in scarce,
    )
    check(
        "it no longer asserts availability it did not check",
        "the remaining cited sources have no open-access copy" not in scarce,
    )

    # The request cap bound it: everything is open access, cap set below need.
    capped = run(8, open_access_upto=8, target=8, cap=3)
    check("a capped run says the cap bound", "request cap of 3 reached" in capped)
    check(
        "and flags that the code, not the literature, is the constraint",
        "MAX_FULLTEXT_REQUESTS" in capped and "NOTE:" in capped,
    )

    # The target bound it: the ordinary healthy case.
    satisfied = run(8, open_access_upto=8, target=2)
    check("a satisfied run says the target was reached", "target of 2 reached" in satisfied)
    check("and does not warn about a cap that never bit", "NOTE:" not in satisfied)

    # The skew, measured rather than asserted. Limitations already tells the
    # reader the deeply-read subset skews open access; nobody had checked how.
    check("every run reports the read-subset skew", "read-subset skew:" in scarce)
    check("with both axes the concern is about", "median year" in scarce and "median citations" in scarce)
    check(
        "and says so plainly when there is nothing to compare",
        "not comparable" in pipeline._read_subset_skew([Paper(title="p", abstract="a", year=2020)], []),
    )
