"""Deterministic statistic grounding, inline flagging, and figure-revision loop."""

from __future__ import annotations

from _offline_helpers import check


def test_unverified_figures_are_marked_inline() -> None:
    """The flag has to travel with the number, not sit 90 lines below it.

    A draft's first Key point stated an odds ratio of 0.66 (95% CI 0.43-0.99);
    the fact that those figures could not be located appeared about ninety
    lines later, with no way to tell which figure it meant — while the number
    carried a superscript citation, the strongest "this came from that paper"
    signal on the page. Someone copies the Key points into a team email, the
    numbers travel and every qualification stays behind (issue #92).
    """
    from articlegen import render
    from articlegen.render import render_article, render_markdown
    from articlegen.sources import Paper

    papers = [
        Paper(title="S1", abstract="a", year=2020, authors=["Ann Ab"]),
        Paper(title="S2", abstract="b", year=2021, authors=["Bo Cd"]),
    ]
    article = {
        "title": "T",
        "abstract": "The odds ratio was 0.66 [1].",
        "sections": [
            {
                "heading": "Introduction",
                "paragraphs": ["An effect of 0.66 was seen [1]. Also 112% of baseline [1]."],
            },
            {"heading": "Conclusions", "paragraphs": ["Unresolved [1]."]},
        ],
        "key_points": ["Odds ratio 0.66 favours the intervention [1].", "A separate trial found 1.24 [2]."],
        "featured_study": {"source_index": 1, "method": "m", "results": "RR 1.24 overall"},
        "references": [1, 2],
        "keywords": [],
    }
    verification = {"unverified": ["0.66"], "misattributed": ["1.24"], "total": 6}
    provenance = {"queries": ["q"], "databases": ["Europe PMC"], "model": "m"}

    h = render_article(article, papers, "topic", None, verification, provenance)
    md = render_markdown(article, papers, "topic", None, verification, provenance)

    # Every quotable unit: abstract, body prose, key points, Box 1.
    check(
        "html flags the figure inside the key points",
        '0.66<sup class="flag"' in h[h.index('<aside class="key-points"') :],
    )
    check(
        "html flags the figure inside Box 1",
        '1.24<sup class="flag"' in h[h.index('<aside class="display box"') :],
    )
    check("html flags the abstract's figure", '0.66<sup class="flag"' in h[: h.index("<h2>Introduction")])
    check("markdown flags key points and Box 1", "0.66†" in md and "1.24‡" in md and "RR 1.24‡" in md)

    # Two categories, two marks, and the mark links to the paragraph that
    # explains it.
    check(
        "unverified and misattributed are distinguishable",
        '0.66<sup class="flag" title="This figure could not be located' in h
        and '1.24<sup class="flag" title="This figure was found only' in h,
    )
    check(
        "the mark links to the Limitations paragraph", 'href="#limitations"' in h and 'id="limitations"' in h
    )
    check("and Limitations names the mark", "marked †" in h and "marked ‡" in h)

    # A number that was never flagged must not pick up a mark, and a flagged
    # figure must not be found inside a longer number or inside a citation
    # marker — "12" would otherwise match inside "[12]".
    check("unflagged numbers are untouched", "112%" in h and '112%<sup class="flag"' not in h)
    cited_only = dict(article, key_points=["Twelve sources [12]."])
    h12 = render_article(cited_only, papers, "topic", None, {"unverified": ["12"], "total": 1}, provenance)
    check("a flagged figure is not found inside a citation marker", '12<sup class="flag"' not in h12)

    # The grounding line under Key points, so the copied block carries it.
    note_at = h.index('class="key-points-note"')
    check("the grounding note sits above the points", note_at < h.index("<ul>", note_at))
    check("and names both marks", "† marks" in h and "‡ marks" in h)
    check(
        "markdown carries the note too",
        md.index("Every figure in this review was checked") < md.index("- Odds ratio"),
    )

    # Derived, never assumed — the same rule as every other provenance
    # statement. No verification means no claim that anything was checked.
    check(
        "a clean check says so",
        "Every figure in this review was located in"
        in render._grounding_note({"unverified": [], "misattributed": [], "total": 4}, False),
    )
    check(
        "no verification means no grounding claim",
        render._grounding_note(None, False) == ""
        and render._grounding_note({"unverified": [], "total": 0}, False) == "",
    )
    check(
        "and the wording follows what was read",
        "open-access full text" in render._grounding_note({"unverified": [], "total": 2}, True),
    )


def test_statistic_verification() -> None:
    from articlegen.sources import Paper
    from articlegen.verify import check_statistics

    papers = [Paper(title="P1", abstract="the effect was 0.53 overall and 12% responded", year=2010)]
    article = {
        "abstract": "s",
        "evidence_note": "",
        "featured_study": {"source_index": 1, "why": "", "method": "", "results": "RR 4.91"},
        "sections": [{"heading": "H", "paragraphs": ["fell 0.53 [1] but SMD -0.90 [1]"]}],
        "key_points": ["12% responded [1]"],
        "references": [1],
    }
    v = check_statistics(article, papers)
    check("flags absent figure 4.91", "4.91" in v["unverified"])
    check("flags absent figure -0.90", "-0.90" in v["unverified"])
    check("passes present figure 0.53", "0.53" not in v["unverified"])
    check("passes present figure 12%", "12%" not in v["unverified"])

    legacy = {
        "standfirst": "SMD -0.77 headline",
        "evidence_note": "",
        "sections": [{"heading": "H", "paragraphs": ["x"], "pull_quote": "and 8.88 more"}],
        "key_takeaways": ["12% responded [1]"],
        "references": [1],
    }
    v_legacy = check_statistics(legacy, papers)
    check(
        "pre-journal-format drafts are still checked",
        "-0.77" in v_legacy["unverified"] and "8.88" in v_legacy["unverified"],
    )

    # -- attribution: a cited sentence is checked against its own sources, and
    #    a hit in some other source is a distinct failure, not a pass (#101) --
    two = [
        Paper(title="P1", abstract="light therapy was tested; the effect was 0.53", year=2010),
        Paper(title="P2", abstract="a separate trial reported SMD 2.71", year=2012),
    ]
    swapped = {
        "abstract": "",
        "evidence_note": "",
        "sections": [
            {
                "heading": "H",
                "paragraphs": [
                    "The trial found SMD 2.71 [1].",
                    "A related trial found 0.53 [2].",
                    "Neither reported 6.66 [1].",
                ],
            }
        ],
        "key_points": [],
        "references": [1, 2],
    }
    v_swap = check_statistics(swapped, two)
    check(
        "a figure real in another source is not a pass",
        "2.71" not in v_swap["unverified"] and "0.53" not in v_swap["unverified"],
    )
    check(
        "it is reported as misattributed instead",
        "2.71" in v_swap["misattributed"] and "0.53" in v_swap["misattributed"],
    )
    check(
        "a figure in no source at all stays unverified",
        "6.66" in v_swap["unverified"] and "6.66" not in v_swap["misattributed"],
    )

    uncited = {
        "abstract": "An overall effect of 2.71 was reported.",
        "evidence_note": "",
        "sections": [],
        "key_points": [],
        "references": [],
    }
    v_uncited = check_statistics(uncited, two)
    check(
        "a sentence citing nothing has no attribution to break",
        not v_uncited["misattributed"] and not v_uncited["unverified"],
    )

    # -- integers carrying a clinical unit are checked; bare ones are not ----
    clinical = [
        Paper(
            title="P",
            abstract="Participants (n = 441) received 7,000 lux for "
            "30 minutes; serum was 50 ng/mL in 109 cases.",
        )
    ]
    quantities = {
        "abstract": "",
        "evidence_note": "",
        "sections": [
            {
                "heading": "H",
                "paragraphs": [
                    "Light at 7,000 lux for 30 minutes reached 50 ng/mL in 109 cases among "
                    "441 participants [1].",
                    "A second protocol used 9,500 lux for 90 minutes [1].",
                ],
            }
        ],
        "key_points": [],
        "references": [1],
    }
    v_q = check_statistics(quantities, clinical)
    for grounded in ("7,000 lux", "30 minutes", "50 ng/mL", "109 cases", "441 participants"):
        check(
            f"clinical quantity is checked and passes: {grounded}",
            grounded not in v_q["unverified"] and v_q["total"] >= 5,
        )
    check(
        "absent clinical quantities are flagged",
        "9,500 lux" in v_q["unverified"] and "90 minutes" in v_q["unverified"],
    )

    bare = {
        "abstract": "The protocol had 3 stages and ran in 2019.",
        "evidence_note": "",
        "sections": [],
        "key_points": [],
        "references": [],
    }
    check("an integer with no clinical unit is not a figure", check_statistics(bare, clinical)["total"] == 0)

    # -- title-only figure is grounded (#189) -------------------------------
    title_only_papers = [
        Paper(title="Seclusion fell 37% after the intervention", abstract="No numbers here.", year=2021)
    ]
    title_art = {
        "abstract": "",
        "evidence_note": "",
        "sections": [{"heading": "H", "paragraphs": ["Seclusion fell 37% [1]."]}],
        "key_points": [],
        "references": [1],
    }
    v_title = check_statistics(title_art, title_only_papers)
    check(
        "a figure stated in a paper's title is grounded",
        "37%" not in v_title["unverified"] and "37%" not in v_title["misattributed"],
    )

    # -- hyphenated range is ONE figure, not two (#189) ---------------------
    range_papers = [
        Paper(title="P1", abstract="the interval was 4.4-5.2 and another was from 4.4 to 5.2", year=2020),
        Paper(title="P2", abstract="the reduction was from -0.38 to -0.12", year=2022),
    ]
    grounded_range_art = {
        "abstract": "",
        "evidence_note": "",
        "sections": [
            {
                "heading": "H",
                "paragraphs": [
                    "The interval was 4.4-5.2 [1].",
                    "A second interval was 4.4–5.2 [1].",
                    "The negative reduction was -0.38--0.12 [2].",
                ],
            }
        ],
        "key_points": [],
        "references": [1, 2],
    }
    v_gr = check_statistics(grounded_range_art, range_papers)
    check("grounded hyphenated range passes", "4.4-5.2" not in v_gr["unverified"])
    check("en-dash range against hyphenated source passes", "4.4–5.2" not in v_gr["unverified"])
    check("negative range against 'from to' source passes", "-0.38--0.12" not in v_gr["unverified"])
    check(
        "single sentence with range has total == 1",
        check_statistics(
            {
                "abstract": "",
                "evidence_note": "",
                "sections": [{"heading": "H", "paragraphs": ["the interval was 4.4-5.2 [1]"]}],
                "key_points": [],
                "references": [1],
            },
            range_papers,
        )["total"]
        == 1,
    )

    absent_range_art = {
        "abstract": "",
        "evidence_note": "",
        "sections": [{"heading": "H", "paragraphs": ["The interval was 9.1-9.8 [1]."]}],
        "key_points": [],
        "references": [1],
    }
    v_ar = check_statistics(absent_range_art, range_papers)
    check("absent hyphenated range is flagged as one figure", "9.1-9.8" in v_ar["unverified"])
    check(
        "hyphenated range is not split into a negative number",
        "-9.8" not in v_ar["unverified"] and "9.8" not in v_ar["unverified"],
    )


def test_flagged_figures_buy_one_revision() -> None:
    """A draft with unverified figures buys one revision pass, a clean draft buys none.

    `enforce_statistics` runs `check_statistics` and, if any figures are unverified
    or misattributed, asks the model once (`MAX_STATISTIC_PASSES = 1`) to drop the
    figure, state it in words, or move the citation. The model is forbidden from
    inventing numbers or sources, enforced deterministically: a revision that
    increases `total` is refused (#189).
    """
    from articlegen import pipeline, verify
    from articlegen.sources import Paper

    papers = [Paper(title="P1", abstract="the effect was 0.53", year=2020)]
    article = {
        "form": "briefing",
        "question": "Q?",
        "answer": "A.",
        "findings": ["Finding one with 4.91 [1]."],
        "unknowns": ["Unknown."],
        "references": [1],
    }

    # 1. Clean first write buys nothing (no LLM call, original article object returned).
    calls = {"check": 0, "revise": 0}

    def fake_check_clean(a, p):
        calls["check"] += 1
        return {"unverified": [], "misattributed": [], "total": 4, "details": []}

    def fake_revise_never(a, brief, **kwargs):
        calls["revise"] += 1
        return dict(a)

    saved_check = pipeline.check_statistics
    saved_revise = pipeline.revise_statistics
    saved_style = pipeline.check_style
    try:
        pipeline.check_statistics = fake_check_clean
        pipeline.revise_statistics = fake_revise_never
        out_art, out_v, out_st = pipeline.enforce_statistics(article, papers)
        check("clean first write costs zero revision calls", calls["revise"] == 0)
        check("clean first write returns original article", out_art is article)
        check("clean first write returns clean verification", not out_v["unverified"])
    finally:
        pipeline.check_statistics = saved_check
        pipeline.revise_statistics = saved_revise
        pipeline.check_style = saved_style

    # 2. Flags buy exactly one call (MAX_STATISTIC_PASSES == 1).
    check("MAX_STATISTIC_PASSES is 1", pipeline.MAX_STATISTIC_PASSES == 1)

    calls = {"check": 0, "revise": 0}

    def fake_check_flags(a, p):
        calls["check"] += 1
        return {
            "unverified": ["4.91"],
            "misattributed": ["2.71"],
            "total": 2,
            "details": [
                {
                    "figure": "4.91",
                    "kind": "unverified",
                    "sentence": "Finding one with 4.91 [1].",
                    "cited": [1],
                }
            ],
        }

    def fake_revise_once(a, brief, **kwargs):
        calls["revise"] += 1
        return dict(a)

    try:
        pipeline.check_statistics = fake_check_flags
        pipeline.revise_statistics = fake_revise_once
        pipeline.enforce_statistics(article, papers)
        check("flags buy exactly one revision call", calls["revise"] == 1)
    finally:
        pipeline.check_statistics = saved_check
        pipeline.revise_statistics = saved_revise
        pipeline.check_style = saved_style

    # 3. A revision that adds a number is refused (total increases).
    calls = {"check": 0, "revise": 0}
    logs = []

    def fake_check_seq_increase(a, p):
        calls["check"] += 1
        if calls["check"] == 1:
            return {
                "unverified": ["4.91"],
                "misattributed": [],
                "total": 1,
                "details": [
                    {
                        "figure": "4.91",
                        "kind": "unverified",
                        "sentence": "Finding one with 4.91 [1].",
                        "cited": [1],
                    }
                ],
            }
        # Revision fixed 4.91, but added 2 new numbers: total is now 2 > 1
        return {"unverified": [], "misattributed": [], "total": 2, "details": []}

    try:
        pipeline.check_statistics = fake_check_seq_increase
        pipeline.revise_statistics = fake_revise_once
        out_art, out_v, _ = pipeline.enforce_statistics(article, papers, log=logs.append)
        check("a revision that introduces new numbers is rejected", out_art is article)
        check("rejection log mentions new numbers", any("introduced new numbers" in m for m in logs))
    finally:
        pipeline.check_statistics = saved_check
        pipeline.revise_statistics = saved_revise
        pipeline.check_style = saved_style

    # 4. A revision that fixes flags is accepted, and style report is recomputed.
    calls = {"check": 0, "revise": 0, "style": 0}

    revised_art = dict(article, findings=["Finding one [1]."])

    def fake_check_seq_success(a, p):
        calls["check"] += 1
        if calls["check"] == 1:
            return {
                "unverified": ["4.91"],
                "misattributed": [],
                "total": 1,
                "details": [
                    {
                        "figure": "4.91",
                        "kind": "unverified",
                        "sentence": "Finding one with 4.91 [1].",
                        "cited": [1],
                    }
                ],
            }
        return {"unverified": [], "misattributed": [], "total": 0, "details": []}

    def fake_revise_success(a, brief, **kwargs):
        calls["revise"] += 1
        return revised_art

    def fake_check_style(a, **kw):
        calls["style"] += 1
        return {"issues": [], "stats": {"recomputed": True}}

    try:
        pipeline.check_statistics = fake_check_seq_success
        pipeline.revise_statistics = fake_revise_success
        pipeline.check_style = fake_check_style
        out_art, out_v, out_st = pipeline.enforce_statistics(article, papers)
        check("revision is accepted", out_art == revised_art)
        check("verification is updated to clean", len(out_v["unverified"]) == 0)
        check("check_style was called to recompute style report", calls["style"] == 1)
        check("style report is recomputed one", out_st.get("stats", {}).get("recomputed") is True)
    finally:
        pipeline.check_statistics = saved_check
        pipeline.revise_statistics = saved_revise
        pipeline.check_style = saved_style

    # 5. A raising revise_statistics keeps the draft and returns original verification.
    def fake_revise_raise(a, brief, **kwargs):
        raise RuntimeError("LLM failure")

    try:
        pipeline.check_statistics = fake_check_flags
        pipeline.revise_statistics = fake_revise_raise
        out_art, out_v, _ = pipeline.enforce_statistics(article, papers)
        check("raising revision keeps the original draft", out_art is article)
        check("raising revision keeps original verification", "4.91" in out_v["unverified"])
    finally:
        pipeline.check_statistics = saved_check
        pipeline.revise_statistics = saved_revise
        pipeline.check_style = saved_style

    # 6. The brief names the three fixes and forbids new numbers.
    sample_v = {
        "unverified": ["4.91"],
        "misattributed": ["2.71"],
        "total": 2,
        "details": [
            {"figure": "4.91", "kind": "unverified", "sentence": "Trial found RR 4.91 [1].", "cited": [1]},
            {
                "figure": "2.71",
                "kind": "misattributed",
                "sentence": "Trial found SMD 2.71 [2].",
                "cited": [2],
            },
        ],
    }
    brief = verify.revision_brief(sample_v)
    check("brief contains unverified figure", "4.91" in brief)
    check("brief contains misattributed figure", "2.71" in brief)
    check("brief contains unverified sentence", "Trial found RR 4.91 [1]." in brief)
    check("brief contains misattributed sentence", "Trial found SMD 2.71 [2]." in brief)
    check("brief mentions deleting figure", "Delete the figure" in brief or "delete" in brief.lower())
    check(
        "brief explicitly forbids new numbers",
        "MUST NOT introduce any" in brief or "no new number" in brief.lower(),
    )


def test_second_hand_figures_are_a_last_resort() -> None:
    """A draft opened its Introduction on three figures the writer never saw at
    first hand (e.g. "A meta-analysis cited within a Canadian pilot study estimated
    ... 14.4%"). The number is real in the quoting paper, so verify.check_statistics
    confirms the quotation, but nobody checked whether the original paper reported it.

    The writer is instructed to avoid second-hand figures in load-bearing slots
    (title, abstract, key_points, opening claim of Introduction) when first-hand
    alternatives exist, and to keep "cited within"-style attribution when they are
    unavoidable. This test pins that the rule survives every system-prompt derivation
    and does not duplicate substitution targets.
    """
    from articlegen import writer

    # 1. Rule is in _WRITER_SYSTEM
    check("second-hand figure rule is in writer system prompt", "SECOND-HAND" in writer._WRITER_SYSTEM)

    # 2. Names the slots it protects
    for slot in ("`title`", "`abstract`", "`key_points`", "Introduction"):
        check(f"second-hand figure rule protects slot: {slot}", slot in writer._WRITER_SYSTEM)

    # 3. Survives every derivation
    derivations = (
        ("_WRITER_SYSTEM_FULLTEXT", writer._WRITER_SYSTEM_FULLTEXT),
        ("_REVISE_SYSTEM", writer._REVISE_SYSTEM),
        ("_REVISE_SYSTEM_FULLTEXT", writer._REVISE_SYSTEM_FULLTEXT),
        ("_REVISE_PATCH_SYSTEM", writer._REVISE_PATCH_SYSTEM),
        ("_REVISE_PATCH_SYSTEM_FULLTEXT", writer._REVISE_PATCH_SYSTEM_FULLTEXT),
        ("_BRIEFING_SYSTEM", writer._BRIEFING_SYSTEM),
        ("_BRIEFING_SYSTEM_FULLTEXT", writer._BRIEFING_SYSTEM_FULLTEXT),
        ("_REVISE_BRIEFING_SYSTEM", writer._REVISE_BRIEFING_SYSTEM),
        ("_REVISE_BRIEFING_SYSTEM_FULLTEXT", writer._REVISE_BRIEFING_SYSTEM_FULLTEXT),
        ("_REVISE_BRIEFING_PATCH_SYSTEM", writer._REVISE_BRIEFING_PATCH_SYSTEM),
        ("_REVISE_BRIEFING_PATCH_SYSTEM_FULLTEXT", writer._REVISE_BRIEFING_PATCH_SYSTEM_FULLTEXT),
    )
    for name, prompt in derivations:
        check(f"second-hand figure rule survives into {name}", "SECOND-HAND" in prompt)

    # 4. No substitution target appears twice in _WRITER_SYSTEM
    for old, _ in writer._FULLTEXT_SUBSTITUTIONS:
        check(f"substitution target appears exactly once: {old[:40]}…", writer._WRITER_SYSTEM.count(old) == 1)

    # 5. Preserves honest attribution phrasing
    for name, prompt in (("_WRITER_SYSTEM", writer._WRITER_SYSTEM),) + derivations:
        check(f"'cited within' attribution phrasing preserved in {name}", "cited within" in prompt)


def test_figures_survive_typography() -> None:
    """A figure the source prints in another typography is the same figure.

    The Lancet family writes decimals with a middle dot ("26·5%", "−0·7 to
    14·5"), and typeset abstracts use the Unicode minus and thin spaces. Each
    of those used to be flagged as unverified or misattributed and bought a
    paid revision: 31 of 34 pre-revision flags on the Oct 2026 eval writes
    (experiments/JEV_REPORT.md). A figure that is genuinely absent must still flag.
    """
    from articlegen.sources import Paper
    from articlegen.verify import check_statistics

    papers = [
        Paper(
            title="Open-door trial",
            year=2024,
            abstract=(
                "Coercion was 65 (26·5%) versus 104 (33·4%) "
                "(risk difference 6·9%; 95% CI −0·7 to 14·5); "
                "violence 0·15 per stay; not significant (P = 0.696); "
                "n = 245."
            ),
        ),
        Paper(title="Other trial", year=2020, abstract="Attrition was 26.5% in another trial."),
    ]
    article = {
        "form": "briefing",
        "answer": "x",
        "findings": [
            "Coercion was 26.5% versus 33.4% (95% CI -0.7 to 14.5) [1].",
            "Violence was 0.15 per stay (p=0.696) with n = 245 [1].",
            "Restraint fell 27.5% [1].",
        ],
        "references": [1, 2],
    }
    v = check_statistics(article, papers)
    flagged = set(v["unverified"]) | set(v["misattributed"])
    for fig in ("26.5%", "33.4%", "0.15", "p=0.696", "n = 245"):
        check(f"{fig} matches its typeset spelling", fig not in flagged)
    check("26.5% is not misattributed to the plain-typed source", "26.5%" not in v["misattributed"])
    check("a range with a Unicode minus verifies", not any("14.5" in f for f in flagged))
    check("a figure absent from every source still flags", "27.5%" in v["unverified"])


def test_figures_survive_spaced_thousands() -> None:
    """A source printing "28 431" supports an article's "28,431".

    Many journals group thousands with a thin or ordinary space. A Dec 2026
    replay told the reader that two correct cohort sizes "may be unreliable"
    because the checker saw 28 and 431.
    """
    from articlegen.sources import Paper
    from articlegen.verify import check_statistics

    papers = [
        Paper(
            title="Cohorts",
            year=2019,
            abstract=(
                "We analysed 28\u2009431 unique participants. We followed 100 149 night workers and "
                "153 882 day workers. As shown in Table 3 120 patients withdrew."
            ),
        )
    ]
    article = {
        "form": "briefing",
        "answer": "x",
        "findings": [
            "It pooled 28,431 participants [1].",
            "It followed 153,882 day workers [1].",
            "In all, 120 patients withdrew [1].",
            "A further 28,432 participants declined [1].",
            "Only 431,153 participants replied [1].",
        ],
        "references": [1],
    }
    flagged = check_statistics(article, papers)["unverified"]
    check("a thin-spaced thousand verifies", "28,431 participants" not in flagged)
    check("a plain-spaced thousand verifies", "153,882 day" not in flagged)
    check("a number after another number still verifies alone", "120 patients" not in flagged)
    check("a near miss still flags", "28,432 participants" in flagged)
    check("so does one assembled from two numbers", "431,153 participants" in flagged)
