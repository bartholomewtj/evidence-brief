"""HTML and Markdown rendering, citations, display items, Methods, and disclosure."""

from __future__ import annotations

import os

from _offline_helpers import _sample_draft, check, html_escaped


def test_table_one_reports_sample_size_registration_and_funding() -> None:
    """Table 1 prints three facts read off metadata and abstracts, not a grade (#244).

    Sample size, trial registration and funding-statement presence are text
    reads, never a model call and never an appraisal — the pipeline still
    grades nothing.
    """
    from articlegen import render, sources
    from articlegen.sources import Paper

    # 1. Derivation lives in __post_init__, so every source inherits it with
    # nothing passed in explicitly.
    p = Paper(title="A trial", abstract="We enrolled n = 240 adults. Registered NCT01234567.")
    check("sample_size derived from the abstract", p.sample_size == 240)
    check("registration derived from the abstract", p.registration == "NCT01234567")

    # 2. Europe PMC parser reads grantsList and (title+abstract+keywords) for a
    # registration id.
    payload = {
        "resultList": {
            "result": [
                {
                    "id": "39000001",
                    "source": "MED",
                    "title": "A funded trial",
                    "abstractText": "We randomised 120 patients.",
                    "pubYear": "2024",
                    "grantsList": {"grant": [{"grantId": "G1", "agency": "NHMRC"}]},
                    "keywordList": {"keyword": ["NCT02222222", "depression"]},
                },
                {
                    "id": "39000002",
                    "source": "MED",
                    "title": "An unfunded record",
                    "abstractText": "We randomised 80 patients.",
                    "pubYear": "2024",
                },
            ]
        }
    }

    class FakeResp:
        def json(self):
            return payload

    real = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: FakeResp()
        funded, unfunded = sources.search_europe_pmc("depression", limit=2)
    finally:
        sources._get_with_retry = real

    check("grantsList presence sets has_funding_statement", funded.has_funding_statement is True)
    check("registration id picked up from keywordList", funded.registration == "NCT02222222")
    check("no grantsList means no funding statement", unfunded.has_funding_statement is False)

    # 3. Round-trip through to_dict/from_dict.
    rt = Paper.from_dict(p.to_dict())
    check("sample_size round-trips", rt.sample_size == p.sample_size)
    check("registration round-trips", rt.registration == p.registration)
    check("has_funding_statement round-trips", rt.has_funding_statement == p.has_funding_statement)

    # 4. _merge_duplicate: enrichment, not overwrite.
    kept = Paper(title="Same study", abstract="No numbers here.", sample_size=999)
    dup = Paper(
        title="Same study",
        abstract="No numbers here.",
        sample_size=50,
        registration="NCT03333333",
        has_funding_statement=True,
    )
    sources._merge_duplicate(kept, dup)
    check("a kept sample_size is never overwritten by a duplicate's", kept.sample_size == 999)
    check(
        "registration fills in from the duplicate when the kept copy has none",
        kept.registration == "NCT03333333",
    )
    check("funding is OR'd across the merge", kept.has_funding_statement is True)

    kept2 = Paper(title="Other study", abstract="No numbers here.")
    dup2 = Paper(title="Other study", abstract="No numbers here.", sample_size=42)
    sources._merge_duplicate(kept2, dup2)
    check("a kept copy with no sample_size takes the duplicate's", kept2.sample_size == 42)

    # 5. Rendered output.
    paper = Paper(
        title="A randomised controlled trial of X",
        abstract="We randomised 364 patients. Registered NCT04655638.",
        year=2024,
        authors=["A Smith"],
        venue="BMJ",
        has_funding_statement=True,
    )
    html = render._table_html([paper], {})
    check("HTML header gains n", "<th>n</th>" in html)
    check("HTML header gains Registered", "<th>Registered</th>" in html)
    check("HTML header gains Funding", "<th>Funding</th>" in html)
    check("formatted sample size printed", "364" in html)
    check("registration id printed", "NCT04655638" in html)
    check("funding cell printed", "Grant listed" in html)
    check("no empty cell anywhere", "<td></td>" not in html)

    md = render._table_markdown([paper], {})
    header_cols = md.splitlines()[2].count("|")
    sep_cols = md.splitlines()[3].count("|")
    check("markdown separator matches header column count", header_cols == sep_cols)
    check(
        "markdown carries the same three facts", "364" in md and "NCT04655638" in md and "Grant listed" in md
    )

    for banned in ("GRADE", "risk of bias", "quality score"):
        check(f"HTML never says {banned!r}", banned not in html)
        check(f"Markdown never says {banned!r}", banned not in md)


def test_methods_names_only_sources_that_answered() -> None:
    """The Methods section must not claim a database that returned nothing.

    `_DATABASES` was a hardcoded constant, so every article stated that both
    Semantic Scholar and OpenAlex had been searched — including while one of
    them was 429ing every call. That made the claim false in every article the
    pipeline produced, in the one section that exists to state what was actually
    done. It survived the first fix as a fallback for drafts whose provenance
    carried no `databases`, which reintroduced exactly the same false claim on
    that path, so there is now no fallback at all: an unrecorded search says so.
    """
    from articlegen import sources
    from articlegen.render import render_article, render_markdown
    from articlegen.sources import DATABASE_NAMES, Paper

    papers = [Paper(title="P", abstract="a", year=2024, source="OpenAlex")]
    article = {
        "title": "T",
        "abstract": "A" * 200,
        "keywords": [],
        "evidence_note": "",
        "featured_study": {"source_index": 1, "why": "w", "method": "m", "results": "r"},
        "sections": [
            {"heading": "Introduction", "paragraphs": ["Prose [1]."]},
            {"heading": "Conclusions", "paragraphs": ["More [1]."]},
        ],
        "key_points": [],
        "glossary": [],
        "references": [1],
    }

    only_openalex = render_article(
        article, papers, "t", None, {}, {"databases": ["OpenAlex"], "queries": ["q"]}
    )
    check("names the source that answered", "OpenAlex" in only_openalex)
    check("does not name the silent source", "Semantic Scholar" not in only_openalex)

    # Three databases must read "A, B and C", not "A and B and C" — the join
    # was only ever exercised with two until Europe PMC was added.
    from articlegen.render import _join_list

    check("one name joins to itself", _join_list(["A"]) == "A")
    check("two names join with 'and'", _join_list(["A", "B"]) == "A and B")
    check("three names join as a list", _join_list(["A", "B", "C"]) == "A, B and C")

    three = render_article(article, papers, "t", None, {}, {"databases": ["A", "B", "C"], "queries": ["q"]})
    check(
        "Methods lists three databases grammatically",
        "from A, B and C" in three and "A and B and C" not in three,
    )

    both = render_article(
        article, papers, "t", None, {}, {"databases": list(DATABASE_NAMES.values()), "queries": ["q"]}
    )
    check("names both when both answered", "OpenAlex" in both and "Semantic Scholar" in both)

    # Drafts written before provenance carried `databases` must still render —
    # and must name no database at all rather than guessing at a plausible pair.
    legacy = render_article(article, papers, "t", None, {}, {"queries": ["q"]})
    check("legacy drafts without `databases` still render", "Candidate records" in legacy)
    check(
        "an unrecorded search names no database",
        "OpenAlex" not in legacy and "Semantic Scholar" not in legacy and "Europe PMC" not in legacy,
    )
    check("and says so instead of guessing", "databases searched were not recorded" in legacy)

    legacy_md = render_markdown(article, papers, "t", None, {}, {"queries": ["q"]})
    check(
        "markdown makes the same admission",
        "databases searched were not recorded" in legacy_md and "OpenAlex" not in legacy_md,
    )

    # A source that refuses once is not retried for the remaining queries:
    # three tries with backoff is ~10s, and the limits are per-minute.
    real = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    calls = {"ss": 0, "oa": 0, "ep": 0, "ax": 0}
    try:
        sources.clear_search_cache()

        def failing_ss(q, limit=15):
            calls["ss"] += 1
            raise sources.SearchFailure("HTTP 429 after 3 attempts")

        def working_oa(q, limit=15):
            calls["oa"] += 1
            return [Paper(title=f"{q}-{calls['oa']}", abstract="a", year=2024)]

        def failing_ep(q, limit=15):
            calls["ep"] += 1
            raise sources.SearchFailure("HTTP 503 after 3 attempts")

        def failing_ax(q, limit=15):
            calls["ax"] += 1
            raise sources.SearchFailure("HTTP 503 after 3 attempts")

        sources.search_semantic_scholar = failing_ss
        sources.search_openalex = working_oa
        sources.search_europe_pmc = failing_ep
        sources.search_arxiv = failing_ax
        outcomes: list[dict] = []
        got = sources.gather_evidence(["q1", "q2", "q3"], outcomes=outcomes)

        check(
            "each failing source is tried once, not per query",
            calls["ss"] == 1 and calls["ep"] == 1 and calls["ax"] == 1,
        )
        check("the working source is still tried every query", calls["oa"] == 3)
        check("the run still succeeds on one source", len(got) == 3)
        # Three sources fail on q1 and are skipped for q2 and q3: 3 x 2.
        check("skips are recorded, not silent", sum(1 for o in outcomes if "skipped" in o["error"]) == 6)
        answered = {o["source"] for o in outcomes if o["count"]}
        check("only the answering source counts as answered", answered == {"openalex"})
    finally:
        sources.clear_search_cache()
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = real


def test_citation_renumbering() -> None:
    from articlegen.render import _citation_map, _remap_citations
    from articlegen.sources import Paper

    papers = [Paper(title=f"P{i}", abstract="a", year=2000 + i) for i in range(1, 21)]
    article = {"references": [6, 7, 18, 8, 15]}
    cited, m = _citation_map(article, papers)
    check("cited papers in references order", [p.title for p in cited] == ["P6", "P7", "P18", "P8", "P15"])
    check("map renumbers source indices", m == {6: 1, 7: 2, 18: 3, 8: 4, 15: 5})
    check("remap single marker", _remap_citations("x [18] y", m) == "x [3] y")
    check("remap combined marker", _remap_citations("a [7, 8] b", m) == "a [2, 4] b")
    # The dropped marker takes its leading space with it — leaving it produced
    # "z  w" here and a stranded full stop ("…the market .") in a real article.
    check("remap drops unknown marker without leaving a gap", _remap_citations("z [99] w", m) == "z w")


def test_journal_citation_style() -> None:
    """Superscript markers after the punctuation, runs of 3+ collapsed to a range."""
    from articlegen.render import (
        _link_citations,
        _plain_citations,
        _shift_markers_after_punctuation,
    )

    check(
        "marker moves after the full stop", _shift_markers_after_punctuation("a claim [1].") == "a claim.[1]"
    )
    check(
        "marker moves after a semicolon",
        _shift_markers_after_punctuation("first [2]; second") == "first;[2] second",
    )
    check(
        "marker hugs the preceding word",
        _shift_markers_after_punctuation("evidence [3] is thin") == "evidence[3] is thin",
    )

    valid = set(range(1, 8))
    single = _link_citations("x.[3]", valid)
    check(
        "single marker becomes a superscript link",
        '<sup class="cite">' in single and 'href="#ref-3"' in single,
    )
    pair = _link_citations("x.[1, 3]", valid)
    check("pair is comma-joined, not ranged", ">1</a>,<a" in pair)
    run = _link_citations("x.[2, 3, 4]", valid)
    check("run of three collapses to a range", ">2</a>–<a" in run and ">4</a>" in run)
    check(
        "unsorted markers are ordered",
        _link_citations("x.[5, 2]", valid).index(">2<") < _link_citations("x.[5, 2]", valid).index(">5<"),
    )
    check("marker with no matching source is left alone", _link_citations("x.[99]", valid) == "x.[99]")
    check("markdown collapses runs too", _plain_citations("x.[2, 3, 4]") == "x.[2–4]")


def test_reference_formatting() -> None:
    from articlegen.render import _format_author, _reference_authors, _short_author
    from articlegen.sources import Paper

    check("author -> surname, initial", _format_author("Susanne Diekelmann") == "Diekelmann, S.")
    check("particle stays with the surname", _format_author("Hans Van Dongen") == "Van Dongen, H.")
    check("middle name becomes a second initial", _format_author("Hans P Van Dongen") == "Van Dongen, H. P.")
    check("mononym survives", _format_author("Aristotle") == "Aristotle")

    two = Paper(title="T", abstract="a", authors=["Susanne Diekelmann", "Jan Born"])
    many = Paper(title="T", abstract="a", authors=["Lulu Xie", "Hongyi Kang", "Qiwu Xu", "et al."])
    four = Paper(title="T", abstract="a", authors=["A One", "B Two", "C Three", "D Four"])
    check("two authors joined with an ampersand", _reference_authors(two) == "Diekelmann, S. & Born, J.")
    check("trailing 'et al.' collapses the list", _reference_authors(many) == "Xie, L. et al.")
    check(
        "author line always closes with a stop",
        _reference_authors(Paper(title="T", abstract="a", authors=["Borelli"])) == "Borelli."
        and _reference_authors(Paper(title="T", abstract="a", authors=[])) == "Unknown authors.",
    )
    check("more than three authors collapses too", _reference_authors(four) == "One, A. et al.")
    check("short form for tables", _short_author(two) == "Diekelmann & Born")
    check("short form collapses many", _short_author(many) == "Xie et al.")

    # Corporate/consortium authors pass through whole (issue #62): a digit or an
    # organisational word marks a name no initials should be invented from.
    check(
        "consortium with a digit is not split",
        _format_author("GBD 2019 Collaborators") == "GBD 2019 Collaborators",
    )
    check(
        "organisational word is not split", _format_author("WHO Expert Committee") == "WHO Expert Committee"
    )
    check(
        "a person named after none of the org words still splits",
        _format_author("Sofia Network") == "Sofia Network"
        and _format_author("Sofia Networks") == "Networks, S.",
    )
    corporate = Paper(title="T", abstract="a", authors=["GBD 2019 Collaborators"])
    check(
        "corporate reference line survives intact", _reference_authors(corporate) == "GBD 2019 Collaborators."
    )
    check("corporate short form survives intact", _short_author(corporate) == "GBD 2019 Collaborators")


def test_disclosure_is_above_the_fold_and_derived() -> None:
    """Issue #91: six published pages carried no AI disclosure at all, and the
    masthead's only hint was "Not peer reviewed" in the smallest grey type on
    the page — which to a non-academic reads as *preprint*, a far higher trust
    category than "a language model wrote this". The banner has to sit under
    the <h1>, at full contrast, in both output formats and on the index.

    Its grounding half is *derived* from the cited papers, never hardcoded —
    the same no-fallback rule that issue #75 was filed over.
    """
    from articlegen import render
    from articlegen.sources import Paper

    art = {
        "title": "T",
        "abstract": "A.",
        "sections": [],
        "key_points": [],
        "references": [1, 2],
        "keywords": [],
    }
    abstracts = [Paper(title="a", abstract="x", year=2020), Paper(title="b", abstract="x", year=2021)]
    mixed = [
        Paper(title="a", abstract="x", full_text="body", year=2020),
        Paper(title="b", abstract="x", year=2021),
    ]
    full = [
        Paper(title="a", abstract="x", full_text="body", year=2020),
        Paper(title="b", abstract="x", full_text="body", year=2021),
    ]

    check(
        "banner names the author when nothing is read in full",
        render._disclosure_banner(abstracts)
        == "Written by a language model from the cited research, from their "
        "abstracts alone. No human author wrote or checked this text. "
        "Not peer reviewed.",
    )
    check(
        "banner counts full texts, and counts them like Table 1",
        "from 1 full text and the abstracts of the other 1" in render._disclosure_banner(mixed),
    )
    check(
        "banner drops the abstract clause when every source was read in full",
        "from their full texts" in render._disclosure_banner(full)
        and "abstracts" not in render._disclosure_banner(full),
    )

    html_out = render.render_article(art, mixed, "night shift work", curation={1: "direct", 2: "related"})
    md_out = render.render_markdown(art, mixed, "night shift work", curation={1: "direct", 2: "related"})
    check(
        "html banner sits directly under the h1",
        html_out.index("</h1>")
        < html_out.index('class="ai-disclosure"')
        < html_out.index('class="meta-line"'),
    )
    check(
        "html banner is full contrast, not muted",
        ".ai-disclosure {\n    font-family" in html_out
        and "color: var(--ink); \n" not in html_out
        and "font-size: 0.92rem; font-weight: 600" in html_out,
    )
    check(
        "md banner is the second line of the header block",
        md_out.index("# T") < md_out.index("No human author wrote or checked") < md_out.index("Generated "),
    )
    for name, out in (("HTML", html_out), ("Markdown", md_out)):
        check(
            f"{name} disclosure says a model wrote it, not that it was assisted",
            "Written by a language model" in out and "AI assistance" not in out,
        )

    index_html = render._INDEX_TEMPLATE.format(count=0, items="")
    check(
        "index warns before the list, not after",
        index_html.index("idx-disclosure") < index_html.index("<ul>"),
    )
    check(
        "index says no human checked any of them",
        "No human author wrote or checked any of them" in index_html,
    )


def test_display_items_are_selected_once_for_both_formats() -> None:
    """HTML and Markdown must not each decide what a display item contains.

    Box 1, Fig. 1 and Table 1 are the parts a model cannot fabricate, so both
    renderers have to show the same facts. They used to compute those facts
    independently — the same index validation, field picking, relevance
    labelling and year bucketing written twice — which is a correctness risk,
    not just duplication: the two could disagree and nothing would notice
    (issue #46). Selection now lives in one place; the renderers only format.
    """

    from articlegen import demo, render

    cited, cite_map = render._citation_map(demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS)
    labels = render._display_relevance(cite_map, demo.SAMPLE_CURATION)

    # Both renderers must go through the shared selectors. Wrap each selector in
    # articlegen.render.display and verify both HTML and Markdown invoke it.
    from articlegen.render import display as _display

    called: dict[str, int] = {"_box_parts": 0, "_table_rows": 0, "_figure_series": 0}
    orig_box = _display._box_parts
    orig_table = _display._table_rows
    orig_fig = _display._figure_series

    def _wrap(name, fn):
        def _inner(*a, **kw):
            called[name] += 1
            return fn(*a, **kw)

        return _inner

    _display._box_parts = _wrap("_box_parts", orig_box)
    _display._table_rows = _wrap("_table_rows", orig_table)
    _display._figure_series = _wrap("_figure_series", orig_fig)
    try:
        for fn, selector, call_args in (
            (render._box_html, "_box_parts", (demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, cite_map)),
            (render._box_markdown, "_box_parts", (demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, cite_map)),
            (render._table_html, "_table_rows", (cited, labels)),
            (render._table_markdown, "_table_rows", (cited, labels)),
            (render._figure_html, "_figure_series", (cited, labels)),
            (render._figure_markdown, "_figure_series", (cited, labels)),
        ):
            before = called[selector]
            fn(*call_args)
            check(f"{fn.__name__} uses {selector}", called[selector] == before + 1)
    finally:
        _display._box_parts = orig_box
        _display._table_rows = orig_table
        _display._figure_series = orig_fig

    # And the facts they carry must actually agree.
    rows = render._table_rows(cited, labels)
    check("a row per cited source", len(rows) == len(cited))
    table_html = render._table_html(cited, labels)
    table_md = render._table_markdown(cited, labels)
    for row in rows:
        for value in (str(row["year"]), row["study"], row["design"]):
            if value == "—":
                continue
            check(
                f"both tables carry {value[:26]!r}",
                value in table_md and (value in table_html or html_escaped(value, table_html)),
            )

    series = render._figure_series(cited, labels)
    check("the figure has data to plot", series is not None)
    fig_md = render._figure_markdown(cited, labels)
    for (label, _), tally in zip(series["buckets"], series["counts"], strict=True):
        check(f"markdown figure reports bucket {label}", f"- {label}: {sum(tally.values())}" in fig_md)

    box = render._box_parts(demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, cite_map)
    check("the featured study resolves", box is not None)
    box_html, box_md = (
        render._box_html(demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, cite_map),
        render._box_markdown(demo.SAMPLE_ARTICLE, demo.SAMPLE_PAPERS, cite_map),
    )
    check(
        "both boxes name the same study",
        box["paper"].title in box_md and html_escaped(box["paper"].title, box_html),
    )
    check("both boxes carry the method", box["method"][:40] in box_md)

    # A bad index must fail the same way in both, not render half a box.
    broken = dict(demo.SAMPLE_ARTICLE, featured_study={"source_index": 999})
    check(
        "an out-of-range featured study yields nothing",
        render._box_parts(broken, demo.SAMPLE_PAPERS, cite_map) is None
        and render._box_html(broken, demo.SAMPLE_PAPERS, cite_map) == ""
        and render._box_markdown(broken, demo.SAMPLE_PAPERS, cite_map) == "",
    )


def test_figure_one_counts_study_designs() -> None:
    """Fig. 1 counts cited sources by study design with fallback to year histogram.

    Table 1 drops 'Cited by' and adds 'Design'. Citation counts stay on the reference list.
    """
    from articlegen import render, sources
    from articlegen.sources import Paper, classify_design, paper_design

    # 1. Design mode fires with distinct recognisable designs
    papers = [
        Paper(
            title="Efficacy of light therapy: a systematic review and meta-analysis",
            abstract="a",
            year=2020,
            citation_count=50,
        ),
        Paper(
            title="Safety planning for self-harm: a randomized controlled trial",
            abstract="a",
            year=2021,
            citation_count=30,
        ),
        Paper(
            title="Containment in psychiatric wards: a cluster-randomised trial",
            abstract="a",
            year=2022,
            citation_count=20,
        ),
        Paper(
            title="Incidence of depression: a prospective cohort study",
            abstract="a",
            year=2023,
            citation_count=15,
        ),
        Paper(
            title="Staff experiences of seclusion: a qualitative interview study",
            abstract="a",
            year=2024,
            citation_count=10,
        ),
        Paper(title="General overview of clinical services", abstract="a", year=2025, citation_count=5),
    ]
    labels = {1: "direct", 2: "direct", 3: "related", 4: "related", 5: "related", 6: "tangential"}
    series = render._figure_series(papers, labels)
    check("design mode fires when metadata supports it", series is not None and series["mode"] == "design")
    valid_labels = set(sources.DESIGN_LABELS.values())
    bucket_labels = [label for label, _ in series["buckets"]]
    check("bucket labels drawn from DESIGN_LABELS", all(b in valid_labels for b in bucket_labels))
    total_in_buckets = sum(sum(t.values()) for t in series["counts"])
    check("per-bucket totals sum to number of cited sources", total_in_buckets == len(papers))

    # 2. HTML says which axis it is & caption disclaims quality appraisal
    html_fig = render._figure_html(papers, labels)
    check("HTML figure contains Study design", "Study design" in html_fig)
    check("HTML figure does not contain Year of publication", "Year of publication" not in html_fig)
    check(
        "HTML figure caption disclaims quality appraisal",
        "it is not a quality appraisal" in html_fig or "not a quality appraisal" in html_fig,
    )

    # 3. Markdown agrees with HTML
    md_fig = render._figure_markdown(papers, labels)
    check("Markdown figure contains study design", "study design" in md_fig)
    for (label, _), tally in zip(series["buckets"], series["counts"], strict=True):
        check(f"Markdown figure reports bucket {label}", f"- {label}: {sum(tally.values())}" in md_fig)

    # 4. Fallback: mostly unlabelled (demo.SAMPLE_PAPERS shape)
    sample_cited = [Paper(title=f"Study {i}", abstract="a", year=2020 + i) for i in range(1, 7)]
    sample_labels = {i: "direct" for i in range(1, 7)}
    fb_series = render._figure_series(sample_cited, sample_labels)
    check("mostly unlabelled falls back to year mode", fb_series is not None and fb_series["mode"] == "year")
    fb_html = render._figure_html(sample_cited, sample_labels)
    check("fallback HTML contains Year of publication", "Year of publication" in fb_html)

    # 5. Fallback: single category
    all_trials = [
        Paper(title=f"Treatment {i}: a randomised controlled trial", abstract="a", year=2020 + i)
        for i in range(1, 7)
    ]
    single_series = render._figure_series(all_trials, sample_labels)
    check(
        "single category falls back to year mode",
        single_series is not None and single_series["mode"] == "year",
    )

    # 6. Table 1 demotes citation counts, adds Design, references keep Cited by
    t_html = render._table_html(papers, labels)
    t_md = render._table_markdown(papers, labels)
    check("Table 1 HTML drops Cited by header", "<th>Cited by</th>" not in t_html)
    check("Table 1 HTML has Design header", "<th>Design</th>" in t_html)
    check("Table 1 Markdown drops Cited by header", "Cited by |" not in t_md)
    check("Table 1 Markdown has Design header", "| Design |" in t_md)

    article = {
        "title": "A Review",
        "abstract": "Abstract [1].",
        "sections": [{"heading": "Introduction", "paragraphs": ["Text [1]."]}],
        "key_points": ["Point [1]."],
        "references": [1, 2, 3, 4, 5, 6],
    }
    rendered = render.render_article(article, papers, "A topic", curation={"relevance": labels})
    rendered_md = render.render_markdown(article, papers, "A topic", curation={"relevance": labels})
    check(
        "render_article HTML reference list keeps Cited by",
        "ref-cites" in rendered and "Cited by" in rendered,
    )
    check("render_markdown reference list keeps Cited by", "Cited by" in rendered_md)

    # 7. classify_design and paper_design negative controls
    p_proto = Paper(title="Protocol for a prospective cohort study of outcomes", abstract="a")
    check("study protocol classifies as other", classify_design(p_proto) == "other")
    p_survey = Paper(title="Survey of national policy and practice", abstract="a")
    check("plain survey without design keywords classifies as other", classify_design(p_survey) == "other")
    p_rct = Paper(title="A randomised controlled trial of intervention", abstract="a")
    check("randomised controlled trial classifies as trial", classify_design(p_rct) == "trial")
    p_qual = Paper(title="A qualitative interview study", abstract="a")
    check("qualitative study classifies as qualitative", classify_design(p_qual) == "qualitative")
    p_obs = Paper(title="A prospective cohort study", abstract="a")
    check("cohort study classifies as observational", classify_design(p_obs) == "observational")

    # Invariants on label mappings
    check(
        "DESIGN_LABELS and DESIGN_DISPLAY_ORDER keys match",
        set(sources.DESIGN_LABELS) == set(sources.DESIGN_DISPLAY_ORDER),
    )
    for p in (p_proto, p_survey, p_rct, p_qual, p_obs, papers[0]):
        check(
            f"classify_design returns valid label for {p.title[:20]}",
            classify_design(p) in sources.DESIGN_LABELS,
        )

    # Positives from title
    p_scoping = Paper(title="Coercive practice in acute care: a scoping review", abstract="a")
    check("scoping review classifies as scoping", classify_design(p_scoping) == "scoping")
    p_narrative = Paper(title="A narrative review of interventions", abstract="a")
    check("narrative review classifies as narrative", classify_design(p_narrative) == "narrative")
    p_consensus = Paper(title="Consensus statement on safety planning", abstract="a")
    check("consensus statement classifies as consensus", classify_design(p_consensus) == "consensus")
    p_case_rep = Paper(title="Clozapine toxicity: a case report", abstract="a")
    check("case report classifies as case", classify_design(p_case_rep) == "case")
    p_case_ser = Paper(title="Adverse events in inpatient wards: a case series", abstract="a")
    check("case series classifies as case", classify_design(p_case_ser) == "case")

    # Positives from publication_types alone (with plain titles)
    check(
        "meta-analysis pubType classifies as synthesis",
        classify_design(Paper(title="Study on outcomes", abstract="a", publication_types=("meta-analysis",)))
        == "synthesis",
    )
    check(
        "systematic review pubType classifies as synthesis",
        classify_design(
            Paper(title="Study on outcomes", abstract="a", publication_types=("systematic review",))
        )
        == "synthesis",
    )
    check(
        "scoping review pubType classifies as scoping",
        classify_design(Paper(title="Study on outcomes", abstract="a", publication_types=("scoping review",)))
        == "scoping",
    )
    check(
        "case reports pubType classifies as case",
        classify_design(Paper(title="Study on outcomes", abstract="a", publication_types=("case reports",)))
        == "case",
    )
    check(
        "randomized controlled trial pubType classifies as trial",
        classify_design(
            Paper(title="Study on outcomes", abstract="a", publication_types=("randomized controlled trial",))
        )
        == "trial",
    )
    # Hyphenated spellings
    check(
        "hyphenated case-report pubType classifies as case",
        classify_design(Paper(title="Study on outcomes", abstract="a", publication_types=("case-report",)))
        == "case",
    )
    check(
        "hyphenated systematic-review pubType classifies as synthesis",
        classify_design(
            Paper(title="Study on outcomes", abstract="a", publication_types=("systematic-review",))
        )
        == "synthesis",
    )

    # Negative controls
    p_case_ctrl = Paper(title="A case-control study of risk factors", abstract="a")
    check("case-control study classifies as observational", classify_design(p_case_ctrl) == "observational")
    p_sys_scoping = Paper(title="A systematic scoping review of care", abstract="a")
    check("systematic scoping review classifies as synthesis", classify_design(p_sys_scoping) == "synthesis")
    p_sys_lit = Paper(title="A systematic literature review of care", abstract="a")
    check("systematic literature review classifies as synthesis", classify_design(p_sys_lit) == "synthesis")
    p_proto_narr = Paper(title="Protocol for a narrative review of care", abstract="a")
    check("protocol for narrative review classifies as other", classify_design(p_proto_narr) == "other")
    p_bare_rev = Paper(title="Care models in psychiatry", abstract="a", publication_types=("review",))
    check("bare review pubType classifies as other", classify_design(p_bare_rev) == "other")

    # Fetch order (paper_design returns 'other' for scoping, narrative, consensus, case)
    for p in (p_scoping, p_narrative, p_consensus, p_case_rep, p_case_ser):
        check(f"paper_design demotes {classify_design(p)} to other", paper_design(p) == "other")
        check(
            f"paper_design maps {classify_design(p)} to DESIGN_ORDER", paper_design(p) in sources.DESIGN_ORDER
        )

    for p in (p_proto, p_survey, p_rct, p_qual, p_obs, papers[0]):
        check(
            f"paper_design maps {classify_design(p)} to DESIGN_ORDER",
            paper_design(p) in ("synthesis", "trial", "other"),
        )

    # Table 1 prints 'Other' instead of '—'
    survey_rows = render._table_rows([p_survey], {1: "direct"})
    check(
        "Table 1 prints Other instead of dash for unclassifiable paper", survey_rows[0]["design"] == "Other"
    )
    all_rows = render._table_rows(papers, labels)
    check("Table 1 dash not in design column for mixed set", all(r["design"] != "—" for r in all_rows))
    check(
        "Table 1 HTML contains Other cell", "<td>Other</td>" in render._table_html([p_survey], {1: "direct"})
    )

    # Fig. 1 width scaling
    nine_papers = [
        Paper(title="Systematic review of care", abstract="a", year=2020),
        Paper(title="Randomised controlled trial of care", abstract="a", year=2021),
        Paper(title="Prospective cohort study of care", abstract="a", year=2022),
        Paper(title="Qualitative interview study of care", abstract="a", year=2023),
        Paper(title="Adverse events: a case report", abstract="a", year=2024),
        Paper(title="Scoping review of care", abstract="a", year=2025),
        Paper(title="Narrative review of care", abstract="a", year=2026),
        Paper(title="Consensus statement on care", abstract="a", year=2026),
        Paper(title="General overview of services", abstract="a", year=2026),
    ]
    nine_labels = {i: "direct" for i in range(1, 10)}
    nine_fig = render._figure_html(nine_papers, nine_labels)
    check("nine-bucket figure widens viewBox to 860", 'viewBox="0 0 860 250"' in nine_fig)
    check("five-bucket figure keeps viewBox at 660", 'viewBox="0 0 660 250"' in html_fig)


def test_failed_style_gate_is_visible_in_the_article() -> None:
    """A draft that failed the prose check must not look like one that passed.

    The gate ran, the revision was attempted, and if it did not clear the errors
    the article shipped with no sign of it — a reader had no way to tell a clean
    draft from one carrying five unfixed errors (issue #53). The house style puts
    warnings in the Limitations paragraph rather than in callout boxes, so that
    is where this goes, next to the unverified-figure warning.
    """
    from articlegen import render
    from articlegen.sources import Paper

    papers = [Paper(title="P1", abstract="a", year=2024, doi="10.1/a")]
    counts = {"direct": 1, "related": 0, "tangential": 0}
    clean = {"issues": [], "stats": {}}
    failed = {
        "issues": [
            {
                "rule": "echoed-abstract",
                "severity": "error",
                "where": "Introduction",
                "detail": "d",
                "excerpt": "",
            },
            {
                "rule": "echoed-abstract",
                "severity": "error",
                "where": "key points",
                "detail": "d",
                "excerpt": "",
            },
            {
                "rule": "bundled-citations",
                "severity": "error",
                "where": "whole article",
                "detail": "d",
                "excerpt": "",
            },
            {
                "rule": "under-length",
                "severity": "warning",
                "where": "whole article",
                "detail": "d",
                "excerpt": "",
            },
        ],
        "stats": {},
    }

    ok = render._assessment_html(papers, counts, {"unverified": []}, clean)
    check("a clean draft says nothing about the check", "automated check of the writing" not in ok)

    bad = render._assessment_html(papers, counts, {"unverified": []}, failed)
    check("a failed draft says so", "automated check of the writing" in bad)
    check(
        "in the reader's terms, not the rule's",
        "repeats the abstract rather than adding to it" in bad and "echoed-abstract" not in bad,
    )
    check("the same rule twice is one fault to a reader", bad.count("repeats the abstract") == 1)
    check("faults are joined readably", " and " in bad)
    check("warnings do not trigger it", "under-length" not in bad and "under length" not in bad)
    check("it says the revision was tried", "revision was attempted" in bad)
    check("and lands in Limitations, not a callout box", "Limitations." in bad and "⚠" not in bad)

    md = "\n".join(render._assessment_markdown(papers, counts, {"unverified": []}, failed))
    check("markdown carries the same warning", "automated check of the writing" in md)

    # An absent report is not the same as a clean one, but it must not crash or
    # invent a warning — legacy drafts have no style report at all.
    legacy = render._assessment_html(papers, counts, {"unverified": []}, None)
    check("a missing report warns about nothing", "automated check of the writing" not in legacy)

    # Both CLI and web must hand draft.style_report to the renderer so the
    # warning actually appears in the rendered HTML.
    import tempfile as _tf

    from articlegen import cli, gallery, pipeline, web

    draft = pipeline.Draft(
        topic="Topic",
        article={
            "title": "Title",
            "answer": "Answer [1].",
            "findings": ["Finding [1]."],
            "unknowns": [],
            "references": [1],
        },
        papers=papers,
        curation={"relevance": {1: "direct"}, "counts": counts},
        verification={"unverified": []},
        provenance={"queries": ["q"], "databases": ["OpenAlex"]},
        style_report=failed,
    )
    with _tf.TemporaryDirectory() as d:
        saved_cwd = os.getcwd()
        os.chdir(d)
        try:
            os.makedirs("drafts", exist_ok=True)
            cli._write_draft_files(draft, "drafts", "styled", open_html=False, queue_library=False)
            cli_html = open(os.path.join("drafts", "styled.html"), encoding="utf-8").read()
        finally:
            os.chdir(saved_cwd)
    check(
        "cli passes the style report to the renderer",
        "automated check of the writing" in cli_html,
    )

    saved_web = (web.generate_draft, web.STATELESS, gallery.try_publish)
    try:
        web.STATELESS = True
        web.generate_draft = lambda *a, **kw: draft
        gallery.try_publish = lambda *a, **kw: None
        status, body, _ = web.produce_draft(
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
        web.generate_draft, web.STATELESS, gallery.try_publish = saved_web
    check(
        "web passes the style report to the renderer",
        status == 200 and "automated check of the writing" in body.get("html", ""),
    )


def test_only_sendable_defects_brand_the_page() -> None:
    """The working-draft Limitations line prints only for sendable-blocking defects.

    Prose nits (recycled-phrasing, repeated-opener) and warnings (under-length)
    stay in the CLI log and in style_report; they do not brand the page (#169).
    Clinical directives, surviving substance rules, and residual unverified/misattributed
    figures do brand the page.
    """
    from articlegen import render, style
    from articlegen.sources import Paper

    papers = [Paper(title="P1", abstract="a", year=2024, doi="10.1/a")]
    counts = {"direct": 1, "related": 0, "tangential": 0}
    clean_report = {"issues": [], "stats": {}}
    clean_verification = {"unverified": [], "misattributed": []}

    def limitations_for(style_report=None, verification=None):
        return " ".join(
            render._assessment_paragraphs(
                papers, counts, verification or clean_verification, style_report or clean_report
            )["limitations"]
        )

    # 1. Nits do not brand. A style_report whose only errors are recycled-phrasing
    # and repeated-opener produces limitations containing neither "working draft"
    # nor "journal prose conventions".
    nits_report = {
        "issues": [
            {
                "rule": "recycled-phrasing",
                "severity": "error",
                "where": "whole article",
                "detail": "recycled text",
                "excerpt": "sample text",
            },
            {
                "rule": "repeated-opener",
                "severity": "error",
                "where": "whole article",
                "detail": "repeated opener",
                "excerpt": "The study found",
            },
        ],
        "stats": {},
    }
    nits_limitations = limitations_for(style_report=nits_report)
    check("nits do not brand the page with working draft", "working draft" not in nits_limitations)
    check(
        "nits do not print the journal prose conventions sentence",
        "journal prose conventions" not in nits_limitations,
    )

    # 2. A clinical directive brands. A report with a clinical-directive error produces
    # both the prose-check sentence ("instructs the reader on treatment") and
    # "working draft rather than a finished review".
    directive_report = {
        "issues": [
            {
                "rule": "clinical-directive",
                "severity": "error",
                "where": "Introduction",
                "detail": "clinical directive detail",
                "excerpt": "titrate upward",
            },
        ],
        "stats": {},
    }
    directive_limitations = limitations_for(style_report=directive_report)
    check(
        "clinical directive prints prose-check sentence",
        "instructs the reader on treatment" in directive_limitations,
    )
    check(
        "clinical directive brands as working draft",
        "working draft rather than a finished review" in directive_limitations,
    )

    # 3. A surviving substance failure brands. Same with too-few-sections.
    substance_report = {
        "issues": [
            {
                "rule": "too-few-sections",
                "severity": "error",
                "where": "whole article",
                "detail": "too few sections",
                "excerpt": "",
            },
        ],
        "stats": {},
    }
    substance_limitations = limitations_for(style_report=substance_report)
    check(
        "surviving substance failure prints prose-check sentence",
        "covers the topic in fewer sections" in substance_limitations,
    )
    check(
        "surviving substance failure brands as working draft",
        "working draft rather than a finished review" in substance_limitations,
    )

    # 4. A mixed report names only the blocking fault. clinical-directive +
    # recycled-phrasing together -> the sentence names the directive and does not
    # contain "reuses phrasing between sections".
    mixed_report = {
        "issues": [
            {
                "rule": "clinical-directive",
                "severity": "error",
                "where": "Introduction",
                "detail": "d",
                "excerpt": "",
            },
            {
                "rule": "recycled-phrasing",
                "severity": "error",
                "where": "whole article",
                "detail": "d",
                "excerpt": "",
            },
        ],
        "stats": {},
    }
    mixed_limitations = limitations_for(style_report=mixed_report)
    check("mixed report names the blocking fault", "instructs the reader on treatment" in mixed_limitations)
    check("mixed report does not name the nit", "reuses phrasing between sections" not in mixed_limitations)
    check(
        "mixed report brands as working draft",
        "working draft rather than a finished review" in mixed_limitations,
    )

    # 5. Residual figures brand, with no style errors at all. style_report with no
    # errors, verification={"unverified": ["42%"]} -> the unverified sentence is
    # still there and the working-draft sentence prints. Same for {"misattributed": ["18%"]}.
    unverified_limitations = limitations_for(
        style_report=clean_report, verification={"unverified": ["42%"], "misattributed": []}
    )
    check(
        "unverified figures produce the unverified sentence",
        "could not be located" in unverified_limitations and "42%" in unverified_limitations,
    )
    check(
        "unverified figures brand as working draft",
        "working draft rather than a finished review" in unverified_limitations,
    )

    misattributed_limitations = limitations_for(
        style_report=clean_report, verification={"unverified": [], "misattributed": ["18%"]}
    )
    check(
        "misattributed figures produce the misattributed sentence",
        "other than the one its sentence credits" in misattributed_limitations
        and "18%" in misattributed_limitations,
    )
    check(
        "misattributed figures brand as working draft",
        "working draft rather than a finished review" in misattributed_limitations,
    )

    # 6. A clean draft says nothing. No style errors, verification={"unverified": [], "misattributed": []}
    # -> neither string appears anywhere in the limitations.
    clean_limitations = limitations_for(style_report=clean_report, verification=clean_verification)
    check("clean draft produces no working draft branding", "working draft" not in clean_limitations)
    check(
        "clean draft produces no prose check sentence", "journal prose conventions" not in clean_limitations
    )

    # 7. under-length stays out. It is severity "warning", so a report carrying it
    # as a warning brands nothing — assert that, and assert "under-length" in style.SUBSTANCE_RULES
    # so the exemption in SENDABLE_BLOCKING_RULES is still subtracting a name that exists.
    under_length_report = {
        "issues": [
            {
                "rule": "under-length",
                "severity": "warning",
                "where": "whole article",
                "detail": "short",
                "excerpt": "",
            },
        ],
        "stats": {},
    }
    under_length_limitations = limitations_for(style_report=under_length_report)
    check(
        "under-length warning does not brand as working draft",
        "working draft" not in under_length_limitations,
    )
    check(
        "under-length warning does not print prose check sentence",
        "journal prose conventions" not in under_length_limitations,
    )
    check("under-length is in style.SUBSTANCE_RULES", "under-length" in style.SUBSTANCE_RULES)

    # 8. The exemptions are still real names. {"recycled-phrasing", "repeated-opener",
    # "under-length"} <= style.SUBSTANCE_RULES, and neither of the first two is in
    # render.SENDABLE_BLOCKING_RULES.
    exemptions = {"recycled-phrasing", "repeated-opener", "under-length"}
    check("exemptions are all in style.SUBSTANCE_RULES", exemptions <= style.SUBSTANCE_RULES)
    check(
        "recycled-phrasing is not in render.SENDABLE_BLOCKING_RULES",
        "recycled-phrasing" not in render.SENDABLE_BLOCKING_RULES,
    )
    check(
        "repeated-opener is not in render.SENDABLE_BLOCKING_RULES",
        "repeated-opener" not in render.SENDABLE_BLOCKING_RULES,
    )

    # 9. The rules still fire and still buy a revision. Nothing in style.py changed:
    # assert "recycled-phrasing" in style.SUBSTANCE_RULES and that style.revision_brief
    # on a recycled-phrasing report still asks for the fix (the brief text contains the rule's detail).
    check("recycled-phrasing remains in style.SUBSTANCE_RULES", "recycled-phrasing" in style.SUBSTANCE_RULES)
    brief = style.revision_brief(
        {
            "issues": [
                {
                    "rule": "recycled-phrasing",
                    "severity": "error",
                    "where": "whole article",
                    "detail": "reused sentence across sections",
                    "excerpt": "verbatim text repeated here",
                },
            ],
            "stats": {},
        }
    )
    check("style.revision_brief asks for recycled-phrasing fix", "reused sentence across sections" in brief)
    check(
        "style.revision_brief inverts to request source material for substance rules",
        "SOURCES below" in brief,
    )


def test_evidence_assessment_is_wholly_deterministic() -> None:
    """Nothing countable in the Evidence assessment may be model-written.

    The section exists to state honestly how good the evidence is, and the
    model's `evidence_note` repeatedly contradicted the counts printed two lines
    above it: one article claimed "13 out of 20 sources" beside a computed 9;
    another claimed "5 sources", "the majority is related" and "some are
    tangential" against a computed 3 cited, all direct, none related, none
    background. The field is gone from the schema (issue #54).

    Legacy drafts that still carry one must render without it rather than
    reprinting a tally that may be wrong.
    """
    from articlegen import render, writer
    from articlegen.sources import Paper

    check("evidence_note is out of the schema", "evidence_note" not in writer._ARTICLE_SCHEMA["properties"])
    check("and is not required", "evidence_note" not in writer._ARTICLE_SCHEMA["required"])
    check("the writer is told not to state counts", "Do NOT state counts or tallies" in writer._WRITER_SYSTEM)

    papers = [Paper(title="P1", abstract="a", year=2024, doi="10.1/a")]
    counts = {"direct": 1, "related": 0, "tangential": 0}
    legacy = render._assessment_html(papers, counts, {"unverified": []})
    check("a legacy note is not rendered", "13 out of 20" not in legacy)
    check("the deterministic opening survives", "Of the 1 source cited" in legacy)

    # Number agreement: the section that exists to be precise printed
    # "1 address the review question directly".
    check("singular subject takes a singular verb", "1 addresses the review question" in legacy)
    check("singular 'source', not 'sources'", "1 sources cited" not in legacy)
    check("singular related reads 'is related'", "0 are related" in legacy)

    one_each = render._assessment_html(
        papers, {"direct": 0, "related": 1, "tangential": 1}, {"unverified": []}
    )
    check("one related reads 'is related'", "1 is related" in one_each)
    check("one background reads 'provides'", "1 provides background only" in one_each)

    plural = render._assessment_html(
        papers * 3, {"direct": 2, "related": 3, "tangential": 0}, {"unverified": []}
    )
    check(
        "plurals still read correctly",
        "Of the 3 sources cited, 2 address" in plural and "3 are related" in plural,
    )

    md = "\n".join(render._assessment_markdown(papers, counts, {"unverified": []}))
    check("markdown agrees with the html", "Of the 1 source cited, 1 addresses" in md)


def test_render_blocks() -> None:
    from articlegen.render import _is_clinical, render_article, render_markdown

    article, papers, curation, verification, provenance = _sample_draft()
    topic = "sunlight for schizophrenia"
    h = render_article(article, papers, topic, curation, verification, provenance)
    md = render_markdown(article, papers, topic, curation, verification, provenance)

    check("html article-type label", "Evidence Review" in h)
    check("html abstract run-in head", 'class="run-in-head">Abstract' in h)
    check("html keywords printed", 'class="keywords"' in h and "schizophrenia" in h)
    check("html key points box", 'class="key-points"' in h and "Key points" in h)
    check("html Box 1 for the featured study", "Box 1 |" in h and "Study 2" in h)
    check("html Table 1 of cited evidence", "Table 1 |" in h and "<table>" in h)
    check("html Fig. 1 of the evidence base", "Fig. 1 |" in h and "<svg" in h)
    check("html methods states the search", "Methods" in h and "light therapy schizophrenia" in h)
    check("html names the databases", "OpenAlex" in h and "Semantic Scholar" in h)
    check(
        "html limitations replace warning boxes",
        "Limitations." in h and "could not be located" in h and "-0.90" in h,
    )
    check(
        "html limitations name misattributed figures separately",
        "1.24" in h and "other than the one its sentence credits" in h,
    )
    check("html no emoji warnings", "⚠" not in h)
    check("html glossary", "Glossary" in h and "Lux" in h)
    check("html back matter", "Competing interests" in h and "Data availability" in h)
    check(
        "html references are Vancouver-style",
        '<span class="ref-authors">Ab, A.</span>' in h and ">Study 1.</a> <em>Journal 1</em> (2001)." in h,
    )
    check("html clinical disclaimer", "Not medical or clinical advice" in h)
    check("html has no magazine furniture", "pull" not in h and "kicker" not in h and "standfirst" not in h)

    check("md abstract", "**Abstract.**" in md)
    check("md key points", "## Key points" in md)
    check("md Box 1", "**Box 1 | Most relevant source:" in md)
    check("md Box 1 disclaims the appraisal it is not making", "no quality appraisal was performed" in md)
    check("md Table 1", "**Table 1 |" in md and "| Ref. | Study |" in md)
    check("md Fig. 1", "**Fig. 1 |" in md)
    check("md methods", "## Methods" in md and "**Search strategy.**" in md)
    check("md evidence assessment", "## Evidence assessment" in md and "**Limitations.**" in md)
    check("md additional information", "## Additional information" in md)
    check("md clinical disclaimer", "Not medical or clinical advice" in md)
    check("clinical detection on", _is_clinical(topic, article))
    check(
        "clinical detection off", not _is_clinical("gravity batteries", {"title": "Storage", "abstract": "x"})
    )


def test_display_item_placement() -> None:
    """Display items interleave with the body and every one is emitted exactly once."""
    from articlegen.render import render_article

    article, papers, curation, verification, provenance = _sample_draft()
    h = render_article(article, papers, "sunlight for schizophrenia", curation, verification, provenance)
    check(
        "each display item appears once",
        h.count("Box 1 |") == 1 and h.count("Fig. 1 |") == 1 and h.count("Table 1 |") == 1,
    )
    check("figure precedes box in the body", h.index("Fig. 1 |") < h.index("Box 1 |"))
    check("table sits in the back matter, after Methods", h.index("Table 1 |") > h.index("<h2>Methods"))
    check(
        "table precedes the reference list",
        h.index("Table 1 |") < h.index('<h2 id="references">References</h2>'),
    )
    check(
        "key points sit before the conclusions",
        h.index("<h2>Introduction") < h.index("Key points") < h.index("<h2>Conclusions"),
    )

    # A one-section article still gets all three, appended rather than interleaved.
    short = dict(article, sections=[{"heading": "Introduction", "paragraphs": ["Only [1]."]}])
    h_short = render_article(short, papers, "topic", curation, None, provenance)
    check(
        "short articles keep every display item",
        all(k in h_short for k in ("Box 1 |", "Fig. 1 |", "Table 1 |")),
    )


def test_legacy_draft_fields() -> None:
    """Drafts written against the pre-journal schema still render."""
    from articlegen.render import render_article
    from articlegen.sources import Paper

    papers = [Paper(title="Old study", abstract="a", year=2011, authors=["Ann Old"])]
    legacy = {
        "title": "An older draft",
        "standfirst": "The old deck line.",
        "evidence_note": "",
        "featured_study": {},
        "sections": [{"heading": "H", "paragraphs": ["Text [1]."], "pull_quote": "quote"}],
        "key_takeaways": ["Old point [1]."],
        "references": [1],
    }
    h = render_article(legacy, papers, "legacy topic")
    check("standfirst is used as the abstract", "The old deck line." in h)
    check("key_takeaways render as key points", "Old point" in h and "Key points" in h)
    check("pull quote is dropped", "quote" not in h)


def test_structured_briefing() -> None:
    """A briefing finding is a claim, its evidence and a GRADE-style grade.

    Measured on five frozen evidence pools (experiments/brief_eval.py), the old
    one-study-per-bullet findings scored 3.6/10 for synthesis with a blind
    judge; synthesised, graded findings scored 6.0 and won 10 of 10 pairwise
    votes. The page leads with the verdict and shows how sure each claim is.
    Old manifests hold string findings and int `open_these`; they still render.
    """
    from articlegen import briefing, demo
    from articlegen.render import render_article, render_markdown
    from articlegen.style import check_style
    from articlegen.verify import _article_text

    article = dict(demo.SAMPLE_BRIEFING)
    h = render_article(article, demo.SAMPLE_PAPERS, "t", demo.SAMPLE_CURATION, None, demo.SAMPLE_PROVENANCE)
    md = render_markdown(article, demo.SAMPLE_PAPERS, "t", demo.SAMPLE_CURATION, None, demo.SAMPLE_PROVENANCE)
    check("the verdict sentence is bold", '<strong class="verdict">Sleep supports' in h)
    check(
        "the overall grade is shown with its reason",
        'class="certainty c-moderate"' in h and "rests on rodent imaging alone" in h,
    )
    check(
        "each finding leads with its claim",
        'class="finding-claim"' in h and h.count('<li class="finding">') == len(article["findings"]),
    )
    check("a low grade is marked low", 'class="certainty c-low"' in h)
    check("papers to open carry a reason", 'class="paper-why"' in h and "limits of a mouse model" in h)
    check(
        "the briefing now draws the Fig. 1 its assessment cites", "Fig. 1 |" in h and "shown in Fig. 1" in h
    )
    check(
        "markdown keeps the claim, the grade and the reason",
        "**Sleep after learning improves retention" in md
        and "*(Moderate certainty)*" in md
        and "limits of a mouse model" in md,
    )
    check(
        "the gates read claim and evidence as prose",
        "leading mechanism. A review of hippocampal replay" in _article_text(article),
    )

    legacy = dict(article, findings=["A trial found a thing [1]."], open_these=[1, 3], certainty=None)
    hl = render_article(legacy, demo.SAMPLE_PAPERS, "t", demo.SAMPLE_CURATION, None, demo.SAMPLE_PROVENANCE)
    check(
        "legacy string findings still render",
        "A trial found a thing" in hl and 'class="finding-claim"' not in hl,
    )
    check("legacy int open_these still render", hl.count('class="paper-num"') == 2)
    check("no grade, no badge", 'class="certainty-row"' not in hl)

    check(
        "a restated grade is cut from the evidence",
        briefing.finding_parts({"claim": "c", "evidence": "x [1]. Certainty: low.", "certainty": "low"})[1]
        == "x [1].",
    )
    merged = briefing.revised_findings(
        [{"claim": "Old.", "evidence": "e", "certainty": "low"}], ["New claim. New evidence [1]."]
    )
    check(
        "a prose revision keeps the grade and splits the claim",
        merged == [{"claim": "New claim.", "evidence": "New evidence [1].", "certainty": "low"}],
    )

    # The grade is the hedge: a graded briefing is not failed as under-hedged
    # for stating each study's result plainly.
    plain = dict(
        article,
        findings=[
            {
                "claim": f"Claim {i} holds.",
                "evidence": f"A trial reported a result [{i}]. Another reported the same [{i}].",
                "certainty": "moderate",
            }
            for i in range(1, 6)
        ],
    )
    rules = {i["rule"] for i in check_style(plain)["issues"]}
    check("graded findings count as hedges", "under-hedged" not in rules)

    # A result with no citation of its own is an error the revision must fix
    # with the sources in hand; a synthesis sentence across cited studies is not.
    uncited = dict(
        article,
        findings=[
            {
                "claim": "Bans did not raise attainment.",
                "evidence": "A trial of 30 schools found no difference [1]. A conference "
                "abstract of the same trial reported significantly fewer admissions. "
                "Both studies tested packages, not bans alone. Taken together, these "
                "results showed no benefit.",
                "certainty": "low",
            }
        ],
    )
    issues = [i for i in check_style(uncited)["issues"] if i["rule"] == "uncited-evidence"]
    check("an uncited result is flagged", len(issues) == 1 and "conference abstract" in issues[0]["excerpt"])
    check(
        "but not a synthesis sentence",
        "Taken together" not in issues[0]["excerpt"] and "Both studies" not in issues[0]["excerpt"],
    )
    from articlegen.style import SOURCED_RULES, SUBSTANCE_RULES

    check(
        "its revision gets the sources but is not a thinness fix",
        "uncited-evidence" in SOURCED_RULES and "uncited-evidence" not in SUBSTANCE_RULES,
    )


def test_dates_are_australian() -> None:
    """Every printed date is day-month-year. American month-first was the
    drafts-index format (`Aug 24, 2026`) and the browser default on this
    machine (`toLocaleDateString()` with no locale).
    """
    import datetime as _dt

    from articlegen import pipeline, render, writer
    from articlegen.sources import Paper as _Paper

    check("article dates are day month year", render._au_date(_dt.date(2026, 8, 4)) == "4 August 2026")
    check(
        "datetime dates are day month year",
        render._au_datetime(_dt.datetime(2026, 8, 24, 18, 2)) == "24 Aug 2026 18:02",
    )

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
        pipeline.gather_evidence = lambda *a, **kw: [_Paper(title="P", abstract="a", year=2025)]
        pipeline.curate_sources = lambda *a, **kw: {"relevance": {1: "direct"}, "counts": {"direct": 1}}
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
        pipeline._named_source_pass = lambda *a, **kw: {"queries": [], "added": 0}
        pipeline._referenced_source_pass = lambda *a, **kw: {"seeds": [], "cited_seed": "", "added": 0}
        pipeline.label_designs = lambda *a, **kw: {}
        d = pipeline.generate_draft("Q?")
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
    check("pipeline Methods date uses the same helper", d.provenance.get("date") == render._au_date())

    check("date rule in briefing system prompt", writer._DATE_RULE in writer._BRIEFING_SYSTEM)
    check("date rule in writer system prompt", writer._DATE_RULE in writer._WRITER_SYSTEM)
    check(
        "date rule survives in full-text briefing prompt",
        writer._DATE_RULE in writer._BRIEFING_SYSTEM_FULLTEXT,
    )
    check(
        "date rule survives in full-text writer prompt", writer._DATE_RULE in writer._WRITER_SYSTEM_FULLTEXT
    )

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = open(os.path.join(root, "index.html"), encoding="utf-8").read()
    check("gallery dates pin Australian locale", "toLocaleDateString('en-AU'" in page)
    check("gallery dates go through formatAuDate", "formatAuDate(" in page)
    check("bare toLocaleDateString() is gone", "toLocaleDateString()" not in page)


def test_ungrounded_citations_leave_no_trace() -> None:
    """A model does cite SOURCE numbers it was never given. The marker is
    dropped — but it used to leave its leading space behind, stranding the
    sentence's full stop as "…the market ." in a shipped article."""
    from articlegen.render import _remap_citations, _shift_markers_after_punctuation

    def rendered(text, mapping):
        return _shift_markers_after_punctuation(_remap_citations(text, mapping))

    check(
        "a dropped marker takes its space with it",
        rendered("ahead of the market [15].", {1: 1}) == "ahead of the market.",
    )
    check("kept markers still hug their word", rendered("a claim [1].", {1: 1}) == "a claim.[1]")
    check(
        "dropping one of a bundle keeps the rest", rendered("both agree [1, 9].", {1: 1}) == "both agree.[1]"
    )
    check(
        "a dropped marker mid-sentence closes up",
        rendered("dropped [9] here [2].", {2: 2}) == "dropped here.[2]",
    )


def test_methods_names_the_named_source_pass() -> None:
    """Methods describes the targeted named-source pass when present, and omits it otherwise."""
    from articlegen import render

    prov_with_named = {
        "queries": ["main query"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
        "model": "claude-opus-5",
        "named_sources": {
            "queries": ["10.1001/jama.2015.1234", "Safewards <trial>"],
            "added": 1,
        },
    }

    html_out = render._methods_html(prov_with_named, screened=10, n_cited=3, topic="seclusion")
    md_out = "\n".join(render._methods_markdown(prov_with_named, screened=10, n_cited=3, topic="seclusion"))

    check(
        "html contains named sources sentence",
        "A second, targeted search then looked up 2 works named in the most relevant abstracts" in html_out,
    )
    check("html contains added count sentence", "which added 1 further record to the pool." in html_out)
    check("html escapes special characters in queries", "Safewards &lt;trial&gt;" in html_out)

    check(
        "markdown contains named sources sentence",
        "A second, targeted search then looked up 2 works named in the most relevant abstracts" in md_out,
    )
    check("markdown contains added count sentence", "which added 1 further record to the pool." in md_out)

    prov_zero_added = {
        "queries": ["main query"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
        "named_sources": {
            "queries": ["Safewards trial"],
            "added": 0,
        },
    }
    html_zero = render._methods_html(prov_zero_added, screened=10, n_cited=3, topic="seclusion")
    check(
        "zero added reports 'no further records to the pool.'",
        "which added no further records to the pool." in html_zero,
    )

    prov_none = {
        "queries": ["main query"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
    }
    html_none = render._methods_html(prov_none, screened=10, n_cited=3, topic="seclusion")
    md_none = "\n".join(render._methods_markdown(prov_none, screened=10, n_cited=3, topic="seclusion"))

    check("absent named_sources leaves HTML methods unchanged", "second, targeted search" not in html_none)
    check("absent named_sources leaves Markdown methods unchanged", "second, targeted search" not in md_none)


def test_methods_names_the_referenced_works_pass() -> None:
    """Methods describes the one-hop citation follow-up pass (issue #243) when present."""
    from articlegen import render

    prov_with_referenced = {
        "queries": ["main query"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
        "model": "claude-opus-5",
        "referenced_sources": {
            "seeds": ["A systematic review of seclusion <trial>"],
            "cited_seed": "The landmark trial",
            "added": 2,
        },
    }

    html_out = render._methods_html(prov_with_referenced, screened=10, n_cited=3, topic="seclusion")
    md_out = "\n".join(
        render._methods_markdown(prov_with_referenced, screened=10, n_cited=3, topic="seclusion")
    )

    check(
        "html contains the citation follow-up sentence",
        "Citations were then followed one step through OpenAlex" in html_out,
    )
    check("html contains the added count", "which added 2 further records to the pool." in html_out)
    check("html escapes special characters in seed titles", "seclusion &lt;trial&gt;" in html_out)

    check(
        "markdown contains the citation follow-up sentence",
        "Citations were then followed one step through OpenAlex" in md_out,
    )
    check("markdown contains the added count", "which added 2 further records to the pool." in md_out)

    prov_zero_added = {
        "queries": ["main query"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
        "referenced_sources": {
            "seeds": [],
            "cited_seed": "The landmark trial",
            "added": 0,
        },
    }
    html_zero = render._methods_html(prov_zero_added, screened=10, n_cited=3, topic="seclusion")
    check(
        "zero added reports 'no further records to the pool.'",
        "which added no further records to the pool." in html_zero,
    )

    prov_none = {
        "queries": ["main query"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
    }
    html_none = render._methods_html(prov_none, screened=10, n_cited=3, topic="seclusion")
    md_none = "\n".join(render._methods_markdown(prov_none, screened=10, n_cited=3, topic="seclusion"))

    check(
        "absent referenced_sources leaves HTML methods unchanged",
        "Citations were then followed" not in html_none,
    )
    check(
        "absent referenced_sources leaves Markdown methods unchanged",
        "Citations were then followed" not in md_none,
    )
