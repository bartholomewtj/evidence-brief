"""Query planning, curation, briefing/review drafting, revisions, and design labelling."""

from __future__ import annotations

import os
import sys

from _offline_helpers import _validate, check


def test_idea_search_terms_reach_the_draft() -> None:
    """When idea search terms are supplied they start the plan and are never replaced (#172)."""
    from articlegen import cli, pipeline, web, writer
    from articlegen.sources import Paper

    # 1. clean_search_terms normalisation
    cleaned = writer.clean_search_terms(["  a ", "", "A", "b", "c", "d", None, 7])
    check(
        "clean_search_terms strips, drops blanks/dups/non-strings and caps count", cleaned == ["a", "b", "c"]
    )
    check("clean_search_terms on None returns empty list", writer.clean_search_terms(None) == [])
    check("clean_search_terms on non-list returns empty list", writer.clean_search_terms("not a list") == [])

    # 2-6. plan_queries with fake generate_json
    captured_prompts: list[str] = []
    saved_generate_json = writer.generate_json
    try:

        def fake_generate(prompt, schema, **kw):
            captured_prompts.append(prompt)
            return {"queries": ["totally different one", "and another"], "core_entity": "x"}

        writer.generate_json = fake_generate

        # 2. Terms supplied -> supplied first in order, at most one addition, core_entity preserved
        queries, core = writer.plan_queries("test topic", search_terms=["term one", "term two"])
        check(
            "supplied terms are preserved first in order with at most one addition",
            queries == ["term one", "term two", "totally different one"],
        )
        check("core_entity is returned from the planner", core == "x")

        # 3. Captured prompt contains supplied terms and instructions
        check(
            "planner prompt contains supplied terms",
            "term one" in captured_prompts[0] and "term two" in captured_prompts[0],
        )
        check(
            "planner prompt instructs against rewriting and asks for at most one addition",
            "Do not rewrite them" in captured_prompts[0]
            and (
                "at most ONE additional" in captured_prompts[0]
                or "at most one" in captured_prompts[0].lower()
            ),
        )

        # 4. A duplicate of a supplied term adds nothing
        writer.generate_json = lambda prompt, schema, **kw: {
            "queries": ["TERM ONE", "other"],
            "core_entity": "y",
        }
        q_dup, _ = writer.plan_queries("test topic", search_terms=["term one", "term two"])
        check("duplicate of supplied query adds nothing further", q_dup == ["term one", "term two", "other"])

        writer.generate_json = lambda prompt, schema, **kw: {"queries": ["TERM ONE"], "core_entity": "y"}
        q_dup_only, _ = writer.plan_queries("test topic", search_terms=["term one", "term two"])
        check("case-insensitive duplicate only keeps length at 2", len(q_dup_only) == 2)

        # 5. Cap at MAX_PLANNED_QUERIES
        writer.generate_json = lambda prompt, schema, **kw: {
            "queries": ["q1", "q2", "q3", "q4"],
            "core_entity": "z",
        }
        q_max, _ = writer.plan_queries("test topic", search_terms=["s1", "s2", "s3"])
        check(
            "result is capped at MAX_PLANNED_QUERIES",
            len(q_max) <= writer.MAX_PLANNED_QUERIES and q_max == ["s1", "s2", "s3", "q1"],
        )

        # 6. No terms supplied -> today's behaviour
        captured_prompts.clear()
        writer.generate_json = lambda prompt, schema, **kw: (
            captured_prompts.append(prompt)
            or {
                "queries": ["q1", "q2", "q3", "q4", "q5", "q6"],
                "core_entity": "core_ent",
            }
        )
        q_none, core_none = writer.plan_queries("test topic", search_terms=None)
        check(
            "no terms supplied returns first MAX_PLANNED_QUERIES",
            q_none == ["q1", "q2", "q3", "q4"] and core_none == "core_ent",
        )
        check(
            "no terms prompt does not contain supplied-terms preamble",
            "were already chosen" not in captured_prompts[0],
        )

    finally:
        writer.generate_json = saved_generate_json

    # 7. pipeline.generate_draft passes search_terms through
    captured_plan_kw: dict = {}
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

    saved_pipeline = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_article,
        pipeline.write_briefing,
        pipeline.fetch_full_text,
        pipeline.enforce_style,
    )
    try:
        pipeline.plan_queries = lambda topic, **kw: captured_plan_kw.update(kw) or (["q"], "core")

        def fake_gather(queries, **kw):
            kw.get("outcomes", []).append(
                {"source": "europe_pmc", "query": "q", "count": 4, "error": "", "cached": False}
            )
            return papers

        pipeline.gather_evidence = fake_gather
        pipeline.curate_sources = lambda topic, p, **kw: curation
        pipeline.write_article = lambda topic, p, **kw: dict(article)
        pipeline.write_briefing = pipeline.write_article
        pipeline.fetch_full_text = lambda p, use_cache=True: "body text"
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})

        pipeline.generate_draft("topic", search_terms=["a", "b"])
        check(
            "pipeline passes search_terms through to plan_queries",
            captured_plan_kw.get("search_terms") == ["a", "b"],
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
        ) = saved_pipeline

    # 8-9. CLI
    import tempfile as _tf

    parser = cli.build_parser()
    check(
        "cli parser accepts --queries",
        parser.parse_args(["draft", "t", "--queries", "a, b"]).queries == "a, b",
    )
    cli_seen: list[dict] = []
    saved_cli_gen = cli.generate_draft
    try:

        def _spy_cli_gen(topic, **kw):
            cli_seen.append(dict(kw))
            return pipeline.Draft(
                topic=topic,
                article=dict(article),
                papers=papers,
                curation=curation,
                verification={"unverified": []},
                provenance={"queries": ["a", "b"], "databases": ["OpenAlex"]},
            )

        cli.generate_draft = _spy_cli_gen
        with _tf.TemporaryDirectory() as d:
            saved_cwd = os.getcwd()
            os.chdir(d)
            try:
                cli.main(["draft", "t", "--queries", "a, b", "--name", "qtest"])
            finally:
                os.chdir(saved_cwd)
    finally:
        cli.generate_draft = saved_cli_gen
    check("cmd_draft passes search_terms", bool(cli_seen) and cli_seen[0].get("search_terms") == ["a", "b"])

    # 10. Web
    web_seen: list[dict] = []
    saved_web = (web.generate_draft, web.STATELESS, web._credentials)
    try:
        web.STATELESS = True
        web._credentials = lambda payload: ("sk-or-v1-test", "openai/gpt-5.6-luna")

        def _spy_web_gen(topic, **kw):
            web_seen.append(dict(kw))
            raise pipeline.NoPapersFound("stop", sources_failed=False)

        web.generate_draft = _spy_web_gen
        handler = object.__new__(web.ArticleGenHandler)
        params = handler._draft_params({"topic": "t", "search_terms": ["q1", "q2"]})
        check(
            "web handler reads search_terms from payload",
            params is not None and params.get("search_terms") == ["q1", "q2"],
        )
        web.produce_draft(params, log=lambda m: None)
        check(
            "web handler forwards search_terms to generate_draft",
            bool(web_seen) and web_seen[0].get("search_terms") == ["q1", "q2"],
        )
    finally:
        web.generate_draft, web.STATELESS, web._credentials = saved_web

    # 11-12. Front end index.html
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    index_html = open(os.path.join(root, "index.html"), encoding="utf-8").read()
    check(
        "index.html sends search_terms in /api/draft body",
        "search_terms: terms" in index_html or "search_terms:" in index_html,
    )
    check(
        "index.html passes terms to selectDraft in renderDraftCards",
        "selectDraft(idea.title, terms, pico)" in index_html,
    )


def test_idea_pico_reaches_the_curator() -> None:
    """A card's population/intervention/comparator/outcome reach the planner and the curator (#247)."""
    from articlegen import ideas, pipeline, web, writer
    from articlegen.sources import Paper

    # 1-5. writer.clean_pico / format_pico
    check(
        "clean_pico strips, drops blanks/non-strings/unknown keys",
        writer.clean_pico(
            {"population": "  adults ", "outcome": "", "intervention": None, "comparator": 7, "junk": "x"}
        )
        == {"population": "adults"},
    )
    check("clean_pico(None) is empty", writer.clean_pico(None) == {})
    check("clean_pico on non-dict is empty", writer.clean_pico("not a dict") == {})
    long_value = "x" * (writer.MAX_PICO_CHARS + 50)
    capped = writer.clean_pico({"population": long_value})
    check("clean_pico caps a value at MAX_PICO_CHARS", len(capped["population"]) == writer.MAX_PICO_CHARS)
    check("format_pico({}) is empty string", writer.format_pico({}) == "")
    only_pop = writer.format_pico({"population": "adults"})
    check("format_pico contains the named field", "Population: adults" in only_pop)
    check("format_pico omits an unnamed field", "Outcome" not in only_pop)
    out_of_order = writer.clean_pico({"outcome": "o", "population": "p"})
    check("clean_pico key order follows PICO_FIELDS", list(out_of_order.keys()) == ["population", "outcome"])

    # 6-9. curate_sources prompt
    saved_generate_json = writer.generate_json
    captured_prompts: list[str] = []
    try:

        def fake_generate(prompt, schema, **kw):
            captured_prompts.append(prompt)
            return {"assessments": [{"index": 1, "relevance": "direct"}], "most_relevant_index": 1}

        writer.generate_json = fake_generate
        paper = Paper(title="p1", abstract="a", pmcid="PMC1", is_open_access=True)

        writer.curate_sources("topic", [paper], pico={"population": "PICO-POP", "outcome": "PICO-OUT"})
        check("curation prompt contains the supplied population", "PICO-POP" in captured_prompts[-1])
        check("curation prompt contains the supplied outcome", "PICO-OUT" in captured_prompts[-1])
        check("curation prompt labels the population", "Population:" in captured_prompts[-1])
        check("curation prompt labels the outcome", "Outcome:" in captured_prompts[-1])

        writer.curate_sources("topic", [paper])
        check(
            "curation prompt with no pico has no Population label", "Population:" not in captured_prompts[-1]
        )
        check(
            "curation prompt with no pico has no pico opening sentence",
            "as named at the ideas stage" not in captured_prompts[-1],
        )

        writer.curate_sources("topic", [paper], pico={"population": "PICO-POP", "outcome": "PICO-OUT"})
        check(
            "curation prompt with population+outcome only has no Comparator label",
            "Comparator" not in captured_prompts[-1],
        )

        check(
            "_CURATE_SYSTEM says an unnamed part does not narrow the topic",
            "does not narrow" in writer._CURATE_SYSTEM,
        )

        # 10-11. planner prompt
        captured_prompts.clear()
        writer.plan_queries("topic", search_terms=["a"], pico={"population": "PICO-POP"})
        check("planner prompt contains the supplied population", "PICO-POP" in captured_prompts[-1])

        captured_prompts.clear()
        writer.plan_queries("topic")
        check(
            "planner prompt with no pico has no Population label", "Population:" not in captured_prompts[-1]
        )
    finally:
        writer.generate_json = saved_generate_json

    # 12-13. pipeline.generate_draft forwards pico
    captured_plan_kw: dict = {}
    captured_curate_kw: dict = {}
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

    saved_pipeline = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_article,
        pipeline.write_briefing,
        pipeline.fetch_full_text,
        pipeline.enforce_style,
    )
    try:
        pipeline.plan_queries = lambda topic, **kw: captured_plan_kw.update(kw) or (["q"], "core")

        def fake_gather(queries, **kw):
            kw.get("outcomes", []).append(
                {"source": "europe_pmc", "query": "q", "count": 4, "error": "", "cached": False}
            )
            return papers

        pipeline.gather_evidence = fake_gather

        def fake_curate(topic, p, **kw):
            captured_curate_kw.update(kw)
            return curation

        pipeline.curate_sources = fake_curate
        pipeline.write_article = lambda topic, p, **kw: dict(article)
        pipeline.write_briefing = pipeline.write_article
        pipeline.fetch_full_text = lambda p, use_cache=True: "body text"
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})

        pipeline.generate_draft("topic", pico={"population": "adults", "junk": "x"})
        check(
            "pipeline passes cleaned pico to curate_sources",
            captured_curate_kw.get("pico") == {"population": "adults"},
        )
        check(
            "pipeline passes the same cleaned pico to plan_queries",
            captured_plan_kw.get("pico") == {"population": "adults"},
        )

        captured_curate_kw.clear()
        pipeline.generate_draft("topic")
        check(
            "draft with no card keeps working: curator called with pico absent or empty",
            not captured_curate_kw.get("pico"),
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
        ) = saved_pipeline

    # 14. web
    web_seen_pico: list[dict] = []
    saved_web = (web.generate_draft, web.STATELESS, web._credentials)
    try:
        web.STATELESS = True
        web._credentials = lambda payload: ("sk-or-v1-test", "openai/gpt-5.6-luna")

        def _spy_web_pico(topic, **kw):
            web_seen_pico.append(dict(kw))
            raise pipeline.NoPapersFound("stop", sources_failed=False)

        web.generate_draft = _spy_web_pico
        handler = object.__new__(web.ArticleGenHandler)
        params = handler._draft_params({"topic": "t", "pico": {"population": "adults"}})
        check(
            "web handler reads pico from payload",
            params is not None and params.get("pico") == {"population": "adults"},
        )
        web.produce_draft(params, log=lambda m: None)
        check(
            "web handler forwards pico to generate_draft",
            bool(web_seen_pico) and web_seen_pico[0].get("pico") == {"population": "adults"},
        )
    finally:
        web.generate_draft, web.STATELESS, web._credentials = saved_web

    # 15-17. front end
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    index_html = open(os.path.join(root, "index.html"), encoding="utf-8").read()
    check("index.html sends pico in /api/draft body", "pico: pico" in index_html)
    check(
        "index.html passes pico from renderDraftCards to selectDraft",
        "selectDraft(idea.title, terms, pico)" in index_html,
    )
    check(
        "index.html renders the PICO labels on the card",
        "Population" in index_html and "draft-pico" in index_html,
    )

    # 18-20. ideas
    item_props = ideas._IDEAS_SCHEMA["properties"]["ideas"]["items"]["properties"]
    item_required = ideas._IDEAS_SCHEMA["properties"]["ideas"]["items"]["required"]
    for field in ("population", "intervention", "comparator", "outcome"):
        check(f"_IDEAS_SCHEMA declares {field}", field in item_props)
        check(f"_IDEAS_SCHEMA requires {field} (strict-schema trap)", field in item_required)

    full_card = {
        "title": "t",
        "angle": "a",
        "search_terms": ["x"],
        "population": "adults",
        "intervention": "drug",
        "comparator": "",
        "outcome": "seclusion episodes",
    }
    md = ideas.ideas_to_markdown("theme", [full_card])
    check(
        "ideas_to_markdown renders a named PICO field",
        "*Population:* adults" in md and "seclusion episodes" in md,
    )
    check("ideas_to_markdown omits an empty PICO field", "*Comparator:*" not in md)

    bare_card = {"title": "t", "angle": "a", "search_terms": ["x"]}
    md_bare = ideas.ideas_to_markdown("theme", [bare_card])
    check(
        "ideas_to_markdown with no PICO keys does not raise and adds no PICO text",
        "Population" not in md_bare,
    )


def test_paraphrase_terms_buy_a_distinct_query() -> None:
    """When supplied or planned terms are near-duplicates, one distinct extra query is required (#190)."""
    from articlegen import writer
    from articlegen.writer import (
        queries_are_near_duplicates,
        query_routes,
    )

    # Unit checks for queries_are_near_duplicates
    check(
        "paraphrase pair is near-duplicate",
        queries_are_near_duplicates(
            "seclusion reduction acute mental health", "reducing seclusion in acute mental health wards"
        ),
    )
    check(
        "different intervention/setting pair is not near-duplicate",
        not queries_are_near_duplicates(
            "seclusion reduction acute mental health", "post-incident debriefing psychiatric wards"
        ),
    )
    check(
        "pair where one side has empty normalisation is not near-duplicate",
        not queries_are_near_duplicates("term one", ""),
    )
    check(
        "pair where both sides have empty normalisation is not near-duplicate",
        not queries_are_near_duplicates("", ""),
    )

    # Unit checks for query_routes
    check(
        "paraphrase terms have query_routes == 1",
        query_routes(
            ["seclusion reduction acute mental health", "reducing seclusion in acute mental health wards"]
        )
        == 1,
    )
    check(
        "distinct terms have query_routes == 2",
        query_routes(["seclusion reduction", "post-incident debriefing"]) == 2,
    )
    check("empty terms list has query_routes == 0", query_routes([]) == 0)
    check("single term has query_routes == 1", query_routes(["single term"]) == 1)

    captured_prompts: list[str] = []
    call_count = 0
    saved_generate_json = writer.generate_json
    try:
        # Supplied near-duplicate terms -> prompt contains "exactly ONE" demand, "Do not rewrite them", and appends distinct reply
        def fake_distinct(prompt, schema, **kw):
            captured_prompts.append(prompt)
            return {"queries": ["debriefing and sensory rooms"], "core_entity": "seclusion"}

        writer.generate_json = fake_distinct
        q, core = writer.plan_queries(
            "seclusion reduction",
            search_terms=["seclusion reduction acute wards", "reducing seclusion in acute wards"],
        )
        check(
            "supplied near-duplicate terms prompt contains 'exactly ONE' demand",
            "exactly ONE" in captured_prompts[0],
        )
        check(
            "supplied near-duplicate terms prompt contains 'Do not rewrite them'",
            "Do not rewrite them" in captured_prompts[0],
        )
        check(
            "distinct reply is appended after supplied terms in order",
            q
            == [
                "seclusion reduction acute wards",
                "reducing seclusion in acute wards",
                "debriefing and sensory rooms",
            ],
        )
        check("core_entity is preserved", core == "seclusion")

        # Supplied near-duplicate terms + paraphrase reply -> rejected, exactly 2 generate_json calls (1 retry), retry failure leaves supplied unchanged
        captured_prompts.clear()
        call_count = 0

        def fake_paraphrase_retry(prompt, schema, **kw):
            nonlocal call_count
            call_count += 1
            captured_prompts.append(prompt)
            if call_count == 1:
                return {"queries": ["acute ward seclusion reduction"], "core_entity": "seclusion"}
            # Retry also paraphrases
            return {"queries": ["reducing seclusion in psychiatric wards"], "core_entity": "seclusion"}

        writer.generate_json = fake_paraphrase_retry
        q_retry, _ = writer.plan_queries(
            "seclusion reduction",
            search_terms=["seclusion reduction acute wards", "reducing seclusion in acute wards"],
        )
        check("paraphrase reply causes exactly one retry (2 calls total)", call_count == 2)
        check(
            "retry prompt quotes rejected paraphrase or notes re-wording",
            "acute ward seclusion reduction" in captured_prompts[1] or "re-wording" in captured_prompts[1],
        )
        check(
            "double paraphrase failure returns supplied terms unchanged",
            q_retry == ["seclusion reduction acute wards", "reducing seclusion in acute wards"],
        )

        # Supplied terms that already take distinct routes -> 1 call only, prompt does not carry "exactly ONE", behaviour matches today
        captured_prompts.clear()
        call_count = 0

        def fake_distinct_supplied(prompt, schema, **kw):
            nonlocal call_count
            call_count += 1
            captured_prompts.append(prompt)
            return {"queries": ["sensory modulation"], "core_entity": "seclusion"}

        writer.generate_json = fake_distinct_supplied
        q_dist, _ = writer.plan_queries(
            "seclusion and sensory rooms", search_terms=["seclusion reduction", "sensory rooms psychiatric"]
        )
        check("distinct supplied terms makes exactly 1 call", call_count == 1)
        check(
            "distinct supplied prompt does not contain 'These terms all search the same route'",
            "These terms all search the same route" not in captured_prompts[0],
        )
        check(
            "distinct supplied returns supplied plus extra",
            q_dist == ["seclusion reduction", "sensory rooms psychiatric", "sensory modulation"],
        )

        # No-supplied path, planner returns 3 paraphrases -> exactly 1 follow-up call, distinct query appended, core_entity preserved
        captured_prompts.clear()
        call_count = 0

        def fake_nosupplied_paraphrases(prompt, schema, **kw):
            nonlocal call_count
            call_count += 1
            captured_prompts.append(prompt)
            if call_count == 1:
                return {
                    "queries": [
                        "seclusion reduction acute mental health",
                        "reducing seclusion in acute mental health wards",
                        "acute mental health seclusion reduction",
                    ],
                    "core_entity": "initial_core",
                }
            # Follow-up returns distinct query
            return {"queries": ["Safewards intervention restraint"], "core_entity": "ignored_core"}

        writer.generate_json = fake_nosupplied_paraphrases
        q_nosup, core_nosup = writer.plan_queries("seclusion reduction", search_terms=None)
        check(
            "no-supplied paraphrase plan triggers exactly 1 follow-up call (2 calls total)", call_count == 2
        )
        check(
            "follow-up appends distinct query",
            "Safewards intervention restraint" in q_nosup and len(q_nosup) == 4,
        )
        check("core_entity comes from first call", core_nosup == "initial_core")

        # No-supplied path, planner returns 4 paraphrases (at cap) -> last near-duplicate dropped to make room, result <= MAX_PLANNED_QUERIES
        captured_prompts.clear()
        call_count = 0

        def fake_nosupplied_four_paraphrases(prompt, schema, **kw):
            nonlocal call_count
            call_count += 1
            captured_prompts.append(prompt)
            if call_count == 1:
                return {
                    "queries": [
                        "seclusion reduction acute mental health",
                        "reducing seclusion in acute mental health wards",
                        "acute mental health seclusion reduction",
                        "reducing seclusion in acute mental health units",
                    ],
                    "core_entity": "core_four",
                }
            return {"queries": ["debriefing interventions"], "core_entity": "other"}

        writer.generate_json = fake_nosupplied_four_paraphrases
        q_four, core_four = writer.plan_queries("seclusion reduction", search_terms=None)
        check(
            "four paraphrases plan stays <= MAX_PLANNED_QUERIES after follow-up",
            len(q_four) <= writer.MAX_PLANNED_QUERIES and len(q_four) == 4,
        )
        check(
            "distinct query is added after dropping last duplicate", q_four[-1] == "debriefing interventions"
        )
        check("core_entity is core_four", core_four == "core_four")

        # No-supplied path, planner returns distinct queries -> no follow-up call
        captured_prompts.clear()
        call_count = 0

        def fake_nosupplied_distinct(prompt, schema, **kw):
            nonlocal call_count
            call_count += 1
            captured_prompts.append(prompt)
            return {
                "queries": ["seclusion reduction", "post-incident debriefing", "sensory modulation"],
                "core_entity": "core_distinct",
            }

        writer.generate_json = fake_nosupplied_distinct
        q_nodist, _ = writer.plan_queries("seclusion and alternatives", search_terms=None)
        check("no-supplied distinct plan makes no follow-up call (1 call total)", call_count == 1)
        check("queries returned as planned", len(q_nodist) == 3)

    finally:
        writer.generate_json = saved_generate_json


def test_revision_replaces_blocks_rather_than_the_article() -> None:
    """The style revision returns the blocks it changed, not a new article.

    Rewriting all 3,586 words to fix three sentences was the most expensive call
    in a measured run — 26,632 output tokens against the 24,191 that wrote the
    article, at 5x the price of input. It is also the riskier shape: every
    untouched paragraph that comes back regenerated is another chance to drop a
    citation marker.

    What has to hold is that a partial reply merges into a complete article, and
    that a reply naming blocks the draft does not have changes nothing.
    """
    from articlegen import writer

    article = {
        "title": "Old title",
        "abstract": "Old abstract.",
        "key_points": ["old point"],
        "featured_study": {
            "source_index": 1,
            "method": "old method",
            "results": "old results",
            "limitations": "old limits",
        },
        "sections": [
            {"heading": "Introduction", "paragraphs": ["intro one", "intro two"]},
            {"heading": "Boarding times", "paragraphs": ["boarding one"]},
            {"heading": "Conclusions", "paragraphs": ["conclusion one"]},
        ],
        "references": [1, 2, 3],
    }

    revised, applied = writer.apply_revisions(
        article,
        [
            {"where": "Boarding times", "replacement": ["fixed one", "fixed two"]},
            {"where": "key points", "replacement": ["fixed point"]},
            {"where": "featured study/method", "replacement": ["fixed method"]},
        ],
    )

    check(
        "a named section is replaced by its new paragraphs",
        revised["sections"][1]["paragraphs"] == ["fixed one", "fixed two"],
    )
    check("the checker's spelling of a block is understood", revised["key_points"] == ["fixed point"])
    check("a featured-study field is reachable", revised["featured_study"]["method"] == "fixed method")
    check(
        "untouched blocks survive verbatim",
        revised["sections"][0]["paragraphs"] == ["intro one", "intro two"]
        and revised["abstract"] == "Old abstract."
        and revised["featured_study"]["results"] == "old results",
    )
    check(
        "the structure the style gate counts is unchanged",
        len(revised["sections"]) == 3 and revised["references"] == [1, 2, 3],
    )
    check(
        "the original is not mutated",
        article["sections"][1]["paragraphs"] == ["boarding one"] and article["key_points"] == ["old point"],
    )
    check("every applied block is reported", len(applied) == 3)

    # A heading the model invented means it restructured the article, which is
    # not what a style revision may do. Appending it would let the revision add
    # sections the gate never asked for.
    _, applied = writer.apply_revisions(
        article,
        [
            {"where": "A section that does not exist", "replacement": ["text"]},
            {"where": "Boarding times", "replacement": []},
        ],
    )
    check("an unknown target is skipped, not appended", applied == [])

    # -- the call itself ------------------------------------------------
    captured = {}

    def fake_generate(prompt, schema, **kwargs):
        captured["schema"], captured["system"] = schema, kwargs.get("system")
        return {"edits": [{"where": "Introduction", "replacement": ["revised intro"]}]}

    real = writer.generate_json
    try:
        writer.generate_json = fake_generate
        out = writer.revise_prose(article, "BRIEF")
        check(
            "revise_prose still returns a whole article",
            out["title"] == "Old title" and len(out["sections"]) == 3,
        )
        check("with the edit merged in", out["sections"][0]["paragraphs"] == ["revised intro"])
        check("the patch schema is the one sent", "edits" in captured["schema"]["properties"])
        check("and the patch system prompt with it", "ONLY the blocks you changed" in captured["system"])

        # too-few-sections cannot be patched — the section is not there to
        # replace — so that one path still asks for the whole article.
        writer.generate_json = lambda p, s, **kw: (
            captured.update(schema=s, system=kw.get("system")) or dict(article)
        )
        writer.revise_prose(article, "BRIEF", rewrite_whole=True)
        check(
            "a whole rewrite still asks for the full article schema",
            "sections" in captured["schema"]["properties"]
            and "edits" not in captured["schema"]["properties"],
        )

        # A reply that changes nothing must not be logged as a revision.
        writer.generate_json = lambda p, s, **kw: {"edits": []}
        try:
            writer.revise_prose(article, "BRIEF")
            check("an empty patch raises rather than faking a revision", False)
        except RuntimeError as exc:
            check("an empty patch raises rather than faking a revision", "no edit that matched" in str(exc))
    finally:
        writer.generate_json = real

    # The one rule whose fix is a section that does not exist yet: exercise
    # pipeline.enforce_style on both a normal error and a too-few-sections error.
    from articlegen import pipeline

    saved_style = (pipeline.check_style, pipeline.revise_prose)
    seen_rewrite: list[bool] = []
    try:

        def _fake_revise(art, brief, **kw):
            seen_rewrite.append(bool(kw.get("rewrite_whole")))
            return dict(art)

        pipeline.revise_prose = _fake_revise

        empty_stats = {
            "sentences": 10,
            "mean_sentence_words": 14.0,
            "hedges": 4,
            "hedges_per_sentence": 0.4,
            "passive_ratio": 0.1,
        }

        # Pass 1: non-structural error -> rewrite_whole=False.
        normal_calls = [0]

        def _normal_style(art, **kw):
            normal_calls[0] += 1
            if normal_calls[0] == 1:
                return {
                    "issues": [
                        {
                            "rule": "contraction",
                            "severity": "error",
                            "where": "s",
                            "detail": "d",
                            "excerpt": "don't",
                        }
                    ],
                    "stats": empty_stats,
                }
            return {"issues": [], "stats": empty_stats}

        pipeline.check_style = _normal_style
        pipeline.enforce_style(article)

        # Pass 2: too-few-sections -> rewrite_whole=True.
        struct_calls = [0]

        def _struct_style(art, **kw):
            struct_calls[0] += 1
            if struct_calls[0] == 1:
                return {
                    "issues": [
                        {
                            "rule": "too-few-sections",
                            "severity": "error",
                            "where": "whole",
                            "detail": "d",
                            "excerpt": "",
                        }
                    ],
                    "stats": empty_stats,
                }
            return {"issues": [], "stats": empty_stats}

        pipeline.check_style = _struct_style
        pipeline.enforce_style(article)
    finally:
        pipeline.check_style, pipeline.revise_prose = saved_style
    check(
        "enforce_style asks for a whole rewrite only on too-few-sections",
        seen_rewrite == [False, True],
    )


def test_revision_carries_sources_only_when_they_can_be_used() -> None:
    """The sources ride along only for a failure that rewording cannot fix.

    `revision_brief` already splits the two cases: a substance failure is told to
    pull specific findings out of the sources, a register failure is told to
    reword and add nothing. Sending 20 abstracts and 60,000 characters of full
    text to fix a contraction is ~30,000 input tokens the model is forbidden to
    use.

    The pairing is the invariant: whenever the brief says "go back to the
    SOURCES", the sources must actually be there.
    """
    from articlegen import pipeline
    from articlegen.style import SUBSTANCE_RULES, revision_brief

    stats = {"sentences": 20, "mean_sentence_words": 22.0, "hedges_per_sentence": 0.3, "passive_ratio": 0.2}

    def report_with(rule, severity="error"):
        return {
            "issues": [
                {"rule": rule, "severity": severity, "where": "whole article", "detail": "d", "excerpt": ""}
            ],
            "stats": stats,
        }

    seen = {}

    def fake_revise(article, brief, **kwargs):
        seen["papers"], seen["brief"] = kwargs.get("papers"), brief
        raise RuntimeError("stop here — only the call matters")

    papers = ["paper-stand-in"]
    saved = pipeline.revise_prose, pipeline.check_style
    try:
        pipeline.revise_prose = fake_revise

        for rule in ("contraction", "second-person", "booster"):
            pipeline.check_style = lambda a, _r=rule, **kw: report_with(_r)
            pipeline.enforce_style({"sections": []}, papers=papers)
            check(f"{rule}: a rewording fix travels without the sources", seen["papers"] is None)
            check(
                f"{rule}: and the brief does not ask for them",
                "go back to the SOURCES" not in seen["brief"].lower()
                and "SOURCES below" not in seen["brief"],
            )

        for rule in sorted(SUBSTANCE_RULES - {"under-length"}):
            pipeline.check_style = lambda a, _r=rule, **kw: report_with(_r)
            pipeline.enforce_style({"sections": []}, papers=papers)
            check(f"{rule}: a thinness fix still gets the sources", seen["papers"] == papers)
            check(f"{rule}: and the brief tells the model to use them", "SOURCES below" in seen["brief"])

        # under-length is a warning, never an error, so it cannot reach here on
        # its own — but paired with one that can, the sources must still travel.
        pipeline.check_style = lambda a, **kw: {
            "issues": [
                {
                    "rule": "under-length",
                    "severity": "warning",
                    "where": "whole article",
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
            "stats": stats,
        }
        pipeline.enforce_style({"sections": []}, papers=papers)
        check("a mixed report with a substance error still gets the sources", seen["papers"] == papers)
    finally:
        pipeline.revise_prose, pipeline.check_style = saved

    # The brief's own wording is what the split is keyed on, so a change to one
    # without the other is the failure this catches.
    substance = revision_brief(report_with("recycled-phrasing"))
    register = revision_brief(report_with("contraction"))
    check("the substance brief still names the sources", "SOURCES below" in substance)
    check("the register brief still forbids new material", "do not introduce new claims" in register)


def test_warnings_ride_along_on_a_revision() -> None:
    """Warning-level style findings ride along only when errors triggered a revision.

    `check_style` flags long sentences, wordiness and passive voice as warnings.
    They never trigger a revision on their own — `enforce_style` returns early
    when there are no errors — but once the model is revising anyway, warnings
    in the same blocks ride along in `revision_brief()` as secondary items to fix
    (#145).

    The acceptance rule and source-passing split stay keyed strictly on errors.
    """
    from articlegen import demo, pipeline
    from articlegen.style import (
        LONG_SENTENCE_WORDS,
        check_style,
        errors,
        revision_brief,
    )

    # 1. Real prose, end to end: fixture trips a contraction error and a long-sentence warning.
    long_sentence = "This analysis indicates that " + " ".join(["evidence"] * (LONG_SENTENCE_WORDS + 5)) + "."
    article_1 = {
        "sections": [
            {"heading": "Introduction", "paragraphs": [f"It's clear that results matter. {long_sentence}"]}
        ]
    }
    rep_1 = check_style(article_1)
    rules_fired_1 = {i["rule"] for i in rep_1["issues"]}
    check("fixture produces a contraction error", "contraction" in rules_fired_1)
    check("fixture produces a long-sentence warning", "long-sentence" in rules_fired_1)
    brief_1 = revision_brief(rep_1)
    check("brief contains the contraction error first", "Contraction" in brief_1)
    check(
        "brief contains the secondary warning section",
        "Also fix these while you are in the same blocks" in brief_1,
    )
    check("long-sentence warning rides along in the brief", "word sentence; split it" in brief_1)

    # 2. Every long sentence rides along, not just the first.
    long_sentence_2 = (
        "A secondary review shows that " + " ".join(["finding"] * (LONG_SENTENCE_WORDS + 5)) + "."
    )
    article_2 = {
        "sections": [
            {
                "heading": "Introduction",
                "paragraphs": [
                    f"It's clear that results matter. {long_sentence}",
                    f"They're observing that {long_sentence_2}",
                ],
            }
        ]
    }
    rep_2 = check_style(article_2)
    brief_2 = revision_brief(rep_2)
    check("every long sentence rides along in the brief", brief_2.count("word sentence; split it") == 2)

    # 3. Warnings alone buy no revision.
    called = []

    def fake_revise(article, brief, **kwargs):
        called.append(True)
        raise RuntimeError("revise_prose should not be called for warnings alone")

    stats = {"sentences": 20, "mean_sentence_words": 22.0, "hedges_per_sentence": 0.3, "passive_ratio": 0.2}

    def report_with(rule, severity="error"):
        return {
            "issues": [
                {"rule": rule, "severity": severity, "where": "whole article", "detail": "d", "excerpt": ""}
            ],
            "stats": stats,
        }

    saved = pipeline.revise_prose, pipeline.check_style
    try:
        pipeline.revise_prose = fake_revise
        pipeline.check_style = lambda a, **kw: report_with("long-sentence", severity="warning")
        dummy_art = {"sections": [{"heading": "Introduction", "paragraphs": ["Prose."]}]}
        res_art, res_rep = pipeline.enforce_style(dummy_art)
        check("warnings alone do not trigger revise_prose", len(called) == 0)
        check("enforce_style returns original article unchanged when warnings-only", res_art == dummy_art)
    finally:
        pipeline.revise_prose, pipeline.check_style = saved

    # 4. under-length does not ride along.
    mixed_report = {
        "issues": [
            {
                "rule": "contraction",
                "severity": "error",
                "where": "Introduction",
                "detail": "Contraction 'it\\'s'",
                "excerpt": "it's",
            },
            {
                "rule": "under-length",
                "severity": "warning",
                "where": "whole article",
                "detail": "500 words of body prose",
                "excerpt": "",
            },
        ],
        "stats": stats,
    }
    mixed_brief = revision_brief(mixed_report)
    check(
        "under-length warning does not ride along in the brief",
        "under-length" not in mixed_brief and "words of body prose" not in mixed_brief,
    )
    check(
        "register brief with under-length warning still forbids new material",
        "do not introduce new claims or numbers" in mixed_brief,
    )
    check("and does not ask for sources", "SOURCES below" not in mixed_brief)

    # 5. The curated sample is untouched.
    sample_rep = check_style(demo.SAMPLE_ARTICLE)
    check("curated demo.SAMPLE_ARTICLE has zero style errors", errors(sample_rep) == [])
    sample_brief = revision_brief(sample_rep)
    check("warning-only sample brief has no 'Also fix these' section", "Also fix these" not in sample_brief)


def test_a_second_style_pass_runs_only_after_progress() -> None:
    """A second revision pass is allowed, and only after the first one worked.

    Two of three measured runs ended with exactly one residual style error after
    a productive revision (3 -> 1 and 2 -> 1), which is what a second pass is
    sized to clear. Whether an unfixed error reaches the page is
    `SENDABLE_BLOCKING_RULES`' business (#169). So `enforce_style` may go round
    twice — but the second pass is gated on the first having been accepted, and
    acceptance means strictly fewer errors. An error the model cannot fix costs
    one call, never a loop (#146).
    """
    from articlegen import pipeline

    stats = {"sentences": 20, "mean_sentence_words": 22.0, "hedges_per_sentence": 0.3, "passive_ratio": 0.2}

    def report_with(n_errors, rule="contraction"):
        return {
            "issues": [
                {"rule": rule, "severity": "error", "where": "whole article", "detail": "d", "excerpt": ""}
                for _ in range(n_errors)
            ],
            "stats": stats,
        }

    article = {"sections": [{"heading": "Introduction", "paragraphs": ["Prose."]}], "references": []}

    def run(error_counts):
        """Drive enforce_style with a scripted sequence of error counts.

        `error_counts[0]` is the initial check; each later entry is the check on
        the revision produced by that pass. Returns (passes_run, final_report).
        """
        seq = list(error_counts)
        calls = {"check": 0, "revise": 0, "sources": []}

        def fake_check(a, **kw):
            i = min(calls["check"], len(seq) - 1)
            calls["check"] += 1
            return report_with(seq[i])

        def fake_revise(a, brief, **kwargs):
            calls["revise"] += 1
            calls["sources"].append(kwargs.get("papers"))
            return dict(a)

        saved = pipeline.revise_prose, pipeline.check_style
        try:
            pipeline.revise_prose = fake_revise
            pipeline.check_style = fake_check
            out_article, out_report = pipeline.enforce_style(article)
        finally:
            pipeline.revise_prose, pipeline.check_style = saved
        return calls, out_report

    # 1. Improves, then clears: two passes run and the draft comes back clean.
    calls, report = run([3, 1, 0])
    check("a productive first pass buys a second", calls["revise"] == 2)
    check(
        "and a cleared draft is what comes back",
        not [i for i in report["issues"] if i["severity"] == "error"],
    )

    # 2. Improves, then stalls: the cap stops it at two.
    calls, report = run([3, 1, 1])
    check("progress then a stall stops at the two-pass cap", calls["revise"] == 2)
    check(
        "and the better of the two drafts is kept",
        len([i for i in report["issues"] if i["severity"] == "error"]) == 1,
    )

    # 3. No improvement on the first pass: no second pass at all.
    calls, _ = run([2, 2])
    check("a pass that did not improve buys no second pass", calls["revise"] == 1)

    # 4. A revision that gets worse is discarded and stops the loop.
    calls, report = run([2, 3])
    check("a worse revision buys no second pass", calls["revise"] == 1)
    check(
        "and the original draft is kept", len([i for i in report["issues"] if i["severity"] == "error"]) == 2
    )

    # 5. The cap is two, stated once.
    check("the pass cap is a named constant set to two", pipeline.MAX_STYLE_PASSES == 2)

    # 6. The substance split still applies on the second pass: if what is left
    #    is a thinness failure, the sources travel with that call too.
    seq = [("recycled-phrasing", 3), ("recycled-phrasing", 1), ("recycled-phrasing", 0)]
    calls = {"check": 0, "revise": 0, "sources": []}

    def fake_check(a, **kw):
        rule, n = seq[min(calls["check"], len(seq) - 1)]
        calls["check"] += 1
        return report_with(n, rule=rule)

    def fake_revise(a, brief, **kwargs):
        calls["revise"] += 1
        calls["sources"].append(kwargs.get("papers"))
        return dict(a)

    papers = ["paper-stand-in"]
    saved = pipeline.revise_prose, pipeline.check_style
    try:
        pipeline.revise_prose = fake_revise
        pipeline.check_style = fake_check
        pipeline.enforce_style(article, papers=papers)
    finally:
        pipeline.revise_prose, pipeline.check_style = saved
    check("the sources travel on both passes of a substance failure", calls["sources"] == [papers, papers])


def test_tangential_sources_stay_out_of_the_writer_prompt() -> None:
    """Background-only sources cost tokens the relevance gate exists to refuse.

    `curate_sources` defines "tangential" as good for background or framing
    only, and the pipeline already refuses to spend a full-text fetch on one.
    They were still arriving at `write_article` with a full abstract each.

    The trap is the numbering. The SOURCE index *is* the citation scheme —
    `render` maps the writer's markers back through it — so dropping a source
    must leave a gap, never re-pack the list.
    """
    from articlegen import writer
    from articlegen.sources import Paper

    papers = [Paper(title=f"P{i}", abstract=f"abstract of paper {i}", year=2024) for i in range(1, 6)]
    relevance = {1: "direct", 2: "tangential", 3: "related", 4: "tangential", 5: "direct"}

    rendered = writer._format_sources(
        papers, relevance, omit={i for i, r in relevance.items() if r == "tangential"}
    )
    check(
        "tangential abstracts are gone",
        "abstract of paper 2" not in rendered and "abstract of paper 4" not in rendered,
    )
    check(
        "the ones that earned their place stay", all(f"abstract of paper {i}" in rendered for i in (1, 3, 5))
    )
    check(
        "the surviving sources keep their original numbers",
        "SOURCE 3 [related to topic]" in rendered and "SOURCE 5 [direct to topic]" in rendered,
    )
    check(
        "and the numbering is not re-packed to close the gaps",
        "SOURCE 2" not in rendered and "SOURCE 4" not in rendered,
    )

    # -- what write_article actually sends -------------------------------
    captured = {}

    def fake_generate(prompt, schema, **kwargs):
        captured["prompt"] = prompt
        return {"title": "t", "sections": []}

    real = writer.generate_json
    try:
        writer.generate_json = fake_generate
        writer.write_article(
            "topic",
            papers,
            curation={
                "relevance": relevance,
                "counts": {"direct": 2, "related": 1, "tangential": 2},
                "most_relevant_index": 1,
            },
        )
    finally:
        writer.generate_json = real

    prompt = captured["prompt"]
    check("write_article drops them too", "abstract of paper 2" not in prompt)
    check(
        "the tally still counts them, so the prompt must say they are missing",
        "2 tangential" in prompt and "NOT reproduced below" in prompt,
    )
    check("and warn about the gaps it just created", "gaps" in prompt)

    # The degraded case: curation failed and labelled nothing. Dropping every
    # source because none is labelled "direct" would leave the writer with an
    # empty payload, which is worse than a bloated one.
    try:
        writer.generate_json = fake_generate
        writer.write_article("topic", papers, curation={})
    finally:
        writer.generate_json = real
    check(
        "an unlabelled run keeps every source",
        all(f"abstract of paper {i}" in captured["prompt"] for i in range(1, 6)),
    )


def test_the_writer_cites_a_working_set() -> None:
    """The candidate pool is 40 so the relevance gate has something to throw away
    (#141). The shipped drafts still cited almost everything: safety-planning 20/20,
    seclusion 17/20 (#167). The writer must cite a working set of about 12, while
    the candidate pool stays 40.
    """
    from articlegen import render, sources, writer
    from articlegen.sources import Paper

    # 1. The pool did not shrink.
    check("candidate pool default stays 40", sources.DEFAULT_MAX_PAPERS == 40)
    check("curation abstracts are not truncated", writer.CURATION_ABSTRACT_CHARS is None)

    # 2. The constant exists and is 12.
    check("TARGET_CITED_SOURCES is 12", writer.TARGET_CITED_SOURCES == 12)

    # 3. One rule string, in both prompts.
    check("working-set rule in briefing system prompt", writer._WORKING_SET_RULE in writer._BRIEFING_SYSTEM)
    check("working-set rule in writer system prompt", writer._WORKING_SET_RULE in writer._WRITER_SYSTEM)
    check(
        "working-set rule text contains target count",
        str(writer.TARGET_CITED_SOURCES) in writer._WORKING_SET_RULE,
    )

    # 4. The inclusion instruction is gone.
    check(
        "inclusion instruction removed from writer prompt",
        "cite the related and tangential sources too" not in writer._WRITER_SYSTEM,
    )
    check(
        "writer prompt notes tangential sources were withheld",
        "sources labelled tangential have already been withheld" in writer._WRITER_SYSTEM,
    )

    # 5. Full-text variants still carry the rule.
    check(
        "working-set rule survives in full-text writer prompt",
        writer._WORKING_SET_RULE in writer._WRITER_SYSTEM_FULLTEXT,
    )
    check(
        "working-set rule survives in full-text briefing prompt",
        writer._WORKING_SET_RULE in writer._BRIEFING_SYSTEM_FULLTEXT,
    )

    # 6. The run's own numbers reach the model.
    papers_40 = [Paper(title=f"P{i}", abstract=f"Abstract {i}", year=2024) for i in range(1, 41)]
    relevance_40 = {
        i: ("tangential" if i <= 4 else ("direct" if i <= 20 else "related")) for i in range(1, 41)
    }
    curation_40 = {
        "relevance": relevance_40,
        "counts": {"direct": 16, "related": 20, "tangential": 4},
        "most_relevant_index": 5,
    }
    captured = {}

    def fake_generate(prompt, schema, **kwargs):
        captured["prompt"] = prompt
        return {
            "title": "t",
            "sections": [],
            "question": "q",
            "answer": "a",
            "findings": [],
            "unknowns": [],
            "open_these": [],
        }

    real = writer.generate_json
    try:
        writer.generate_json = fake_generate
        writer.write_briefing("topic", papers_40, curation=curation_40)
        briefing_prompt = captured["prompt"]
        writer.write_article("topic", papers_40, curation=curation_40)
        article_prompt = captured["prompt"]
    finally:
        writer.generate_json = real

    for name, prompt in (("briefing", briefing_prompt), ("article", article_prompt)):
        check(f"{name} prompt includes WORKING SET", "WORKING SET" in prompt)
        check(f"{name} prompt reports screened count", "40 records were screened" in prompt)
        check(f"{name} prompt reports shown count", "36 are reproduced below" in prompt)
        check(
            f"{name} prompt specifies target cited count",
            f"AT MOST {writer.TARGET_CITED_SOURCES} of them" in prompt,
        )

    # 7. A thin pool is not asked for twelve.
    papers_6 = [Paper(title=f"P{i}", abstract=f"Abstract {i}", year=2024) for i in range(1, 7)]
    relevance_6 = {1: "tangential", 2: "direct", 3: "direct", 4: "related", 5: "related", 6: "related"}
    curation_6 = {
        "relevance": relevance_6,
        "counts": {"direct": 2, "related": 3, "tangential": 1},
        "most_relevant_index": 2,
    }
    try:
        writer.generate_json = fake_generate
        writer.write_briefing("topic", papers_6, curation=curation_6)
    finally:
        writer.generate_json = real
    thin_prompt = captured["prompt"]
    check("thin pool reports 5 reproduced below", "5 are reproduced below" in thin_prompt)
    check("thin pool does not ask for about 12", "about 12" not in thin_prompt)
    check("thin pool does not ask for at most 12", "at most 12" not in thin_prompt)

    # 8. Methods prints screened and cited as two different numbers.
    prov = {"queries": ["q"], "databases": ["Europe PMC"], "date": "21 August 2026"}
    m_html = render._methods_html(prov, screened=40, n_cited=12, topic="x")
    m_md = "\n".join(render._methods_markdown(prov, screened=40, n_cited=12, topic="x"))
    check(
        "methods HTML shows screened and cited as two different numbers",
        "leaving 40" in m_html and "12 were cited here" in m_html,
    )
    check(
        "methods markdown shows screened and cited as two different numbers",
        "leaving 40" in m_md and "12 were cited here" in m_md,
    )

    # 9. Methods does not over-claim the Read column.
    prov_ft = {
        "queries": ["q"],
        "databases": ["Europe PMC"],
        "date": "21 August 2026",
        "full_text_sources": [1, 2, 3, 4, 5],
    }
    m_ft_partial = render._methods_html(prov_ft, screened=40, n_cited=12, topic="x", n_full_cited=3)
    check(
        "methods HTML specifies cited count when full-text cited differs from fetched",
        "3 of which are cited here and marked in Table 1" in m_ft_partial,
    )
    check(
        "methods HTML omits bare marker when full-text cited differs",
        "(marked in Table 1)" not in m_ft_partial,
    )

    m_ft_all = render._methods_html(prov_ft, screened=40, n_cited=12, topic="x", n_full_cited=5)
    check(
        "methods HTML uses bare marker when all fetched full texts are cited",
        "(marked in Table 1)" in m_ft_all,
    )


def test_the_cite_ceiling_scales_with_the_direct_count() -> None:
    """The cite ceiling scales with the evidence that is actually on-topic (#188).

    Four Grok 4.6 briefings (21 Aug 2026) showed that a flat cite target of 12
    padded thin-direct pools with related sources and weak primary studies.
    The ask now scales to min(12, n_direct + 2) floored at MIN_CITED_SOURCES (5),
    pins question and title to the user's topic, and prefers read full texts over
    abstract-only case reports.
    """
    from articlegen import writer
    from articlegen.sources import Paper

    # 1. cite_target calculations
    check("n_direct=7, shown=30 scales to 9", writer.cite_target(7, 30) == 9)
    check("n_direct=21, shown=30 caps at 12", writer.cite_target(21, 30) == 12)
    check("n_direct=0, shown=30 floors at 5", writer.cite_target(0, 30) == 5)
    check("n_direct=None (unlabelled), shown=30 returns 12", writer.cite_target(None, 30) == 12)
    check("n_direct=3, shown=4 caps at shown 4", writer.cite_target(3, 4) == 4)

    # 2. Constants
    check("MIN_CITED_SOURCES is 5", writer.MIN_CITED_SOURCES == 5)
    check("TARGET_CITED_SOURCES is 12", writer.TARGET_CITED_SOURCES == 12)

    # 3. Prompt level cite targets
    papers_30 = [Paper(title=f"P{i}", abstract=f"Abstract {i}", year=2024) for i in range(1, 31)]
    relevance_thin = {
        i: ("direct" if i <= 7 else ("related" if i <= 27 else "tangential")) for i in range(1, 31)
    }
    curation_thin = {
        "relevance": relevance_thin,
        "counts": {"direct": 7, "related": 20, "tangential": 3},
        "most_relevant_index": 1,
    }
    captured = {}

    def fake_generate(prompt, schema, **kwargs):
        captured["prompt"] = prompt
        return {
            "title": "t",
            "sections": [],
            "question": "q",
            "answer": "a",
            "findings": [],
            "unknowns": [],
            "open_these": [],
        }

    real = writer.generate_json
    try:
        writer.generate_json = fake_generate
        writer.write_briefing("user topic", papers_30, curation=curation_thin)
        thin_prompt = captured["prompt"]
    finally:
        writer.generate_json = real

    check("thin-direct briefing asks for at most 9", "at most 9 of them" in thin_prompt.lower())
    check("thin-direct briefing does not ask for at most 12", "at most 12" not in thin_prompt.lower())
    check("thin-direct briefing does not ask for about 12", "about 12" not in thin_prompt.lower())

    # 4. Rich-direct pool asks for at most 12
    relevance_rich = {
        i: ("direct" if i <= 21 else ("related" if i <= 27 else "tangential")) for i in range(1, 31)
    }
    curation_rich = {
        "relevance": relevance_rich,
        "counts": {"direct": 21, "related": 6, "tangential": 3},
        "most_relevant_index": 1,
    }
    try:
        writer.generate_json = fake_generate
        writer.write_briefing("user topic", papers_30, curation=curation_rich)
        rich_prompt = captured["prompt"]
    finally:
        writer.generate_json = real

    check("rich-direct briefing asks for at most 12", "at most 12 of them" in rich_prompt.lower())

    # 5. Rule text in _WORKING_SET_RULE
    check("_WORKING_SET_RULE contains AT MOST", "AT MOST" in writer._WORKING_SET_RULE)
    check("_WORKING_SET_RULE contains two-related cap", "at most two" in writer._WORKING_SET_RULE.lower())
    check("_WORKING_SET_RULE no longer contains Cite about", "Cite about" not in writer._WORKING_SET_RULE)

    # 6. Full-text preference in prompt
    papers_with_ft = [
        Paper(
            title=f"P{i}",
            abstract=f"Abstract {i}",
            year=2024,
            full_text=f"Full text content for paper {i}" if i in (2, 5) else "",
        )
        for i in range(1, 7)
    ]
    curation_ft = {
        "relevance": {i: "direct" for i in range(1, 7)},
        "counts": {"direct": 6, "related": 0, "tangential": 0},
    }
    try:
        writer.generate_json = fake_generate
        writer.write_briefing("user topic", papers_with_ft, curation=curation_ft)
        ft_prompt = captured["prompt"]
        writer.write_briefing("user topic", papers_30, curation=curation_thin)
        no_ft_prompt = captured["prompt"]
    finally:
        writer.generate_json = real

    check("full text present: DEEP READS in prompt", "DEEP READS" in ft_prompt)
    check("full text present: names SOURCE 2, 5", "SOURCE 2, 5" in ft_prompt)
    check("full text present: contains preference sentence", "Prefer them:" in ft_prompt)
    check("no full text: DEEP READS not in prompt", "DEEP READS" not in no_ft_prompt)
    check("no full text: preference sentence not in prompt", "Prefer them:" not in no_ft_prompt)

    # 7. Topic fidelity
    check("topic fidelity rule in _BRIEFING_SYSTEM", writer._TOPIC_FIDELITY_RULE in writer._BRIEFING_SYSTEM)
    check("topic fidelity rule in _WRITER_SYSTEM", writer._TOPIC_FIDELITY_RULE in writer._WRITER_SYSTEM)
    check(
        "topic fidelity rule in _BRIEFING_SYSTEM_FULLTEXT",
        writer._TOPIC_FIDELITY_RULE in writer._BRIEFING_SYSTEM_FULLTEXT,
    )
    check(
        "topic fidelity rule in _WRITER_SYSTEM_FULLTEXT",
        writer._TOPIC_FIDELITY_RULE in writer._WRITER_SYSTEM_FULLTEXT,
    )
    check("narrow the population in _TITLE_RULE", "narrow the population" in writer._TITLE_RULE)
    check(
        "narrow the population in briefing schema question description",
        "narrowed population" in writer._BRIEFING_SCHEMA["properties"]["question"]["description"],
    )
    check("briefing prompt contains topic line guidance", "reader's question, as typed" in thin_prompt)

    # 8. Schema title rule sharing
    check(
        "both schemas share _TITLE_RULE",
        writer._ARTICLE_SCHEMA["properties"]["title"]["description"]
        == writer._BRIEFING_SCHEMA["properties"]["title"]["description"]
        == writer._TITLE_RULE,
    )


def test_curation_truncation_is_off_until_measured() -> None:
    """The token saving is real; the risk to the relevance gate is untested.

    Truncating the abstracts sent to curation would cut ~39,000 input tokens to
    roughly 15,000 for 20 papers (the default pool then; it is now
    `DEFAULT_MAX_PAPERS`). But curation *is* the relevance gate, and two
    things downstream read its labels: `style._required_sections` scales the
    section floor with the `direct` count, and `write_article` omits
    `tangential` sources from the prompt entirely (issue #117).

    The failure mode is not theoretical — curation at a cheaper reasoning tier
    agreed with the full tier on only 14 of 20 labels, and every disagreement
    collapsed toward "related".
    """

    from articlegen import pipeline, writer
    from articlegen.sources import Paper

    check("the pipeline still sends full abstracts to curation", writer.CURATION_ABSTRACT_CHARS is None)

    long_abstract = ("Bright light therapy was tested in schizophrenia. " * 40).strip()
    papers = [Paper(title="A study", abstract=long_abstract, year=2020)]

    full = writer._format_sources(papers)
    check("no limit means the abstract is untouched", long_abstract in full)

    short = writer._format_sources(papers, abstract_chars=400)
    check("a limit shortens the prompt", len(short) < len(full))
    check("the title survives truncation", "Title: A study" in short)
    check("and the cut is marked, so the model is not misled about completeness", "[…]" in short)
    kept = short.split("Abstract: ")[1].replace(" […]", "").strip()
    check("the kept text is a prefix of the original", long_abstract.startswith(kept))

    # An abstract already under the limit must come through whole — marking it
    # would say text was cut when none was.
    brief = [Paper(title="B", abstract="Short abstract.", year=2021)]
    check(
        "an abstract under the limit is left alone",
        "[…]" not in writer._format_sources(brief, abstract_chars=400),
    )

    # `curate_sources` must actually honour the parameter, or the harness
    # compares two identical runs and reports a confident false pass.
    sent = []
    real = writer.generate_json
    try:
        writer.generate_json = lambda prompt, schema, **kw: (sent.append(prompt), {"assessments": []})[1]
        writer.curate_sources("topic", papers)
        writer.curate_sources("topic", papers, abstract_chars=400)
    finally:
        writer.generate_json = real
    check("curate_sources honours abstract_chars", len(sent[1]) < len(sent[0]))
    check("and defaults to the module constant, which is off", "[…]" not in sent[0] and "[…]" in sent[1])
    # Exercise pipeline.generate_draft with a spy on curate_sources to confirm
    # it passes no abstract_chars override of its own.
    pipe_curate_kw: list[dict] = []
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
        pipeline.gather_evidence = lambda *a, **kw: list(papers)

        def _spy_curate(topic, ps, **kw):
            pipe_curate_kw.append(dict(kw))
            return {"relevance": {1: "direct"}, "counts": {"direct": 1}}

        pipeline.curate_sources = _spy_curate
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
        pipeline.generate_draft("Q?")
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
        "the pipeline passes no limit of its own",
        bool(pipe_curate_kw) and "abstract_chars" not in pipe_curate_kw[0],
    )

    # The harness that would settle it, and its acceptance rule. The rule is
    # the part worth pinning: overall agreement is the wrong measure, because a
    # run that collapsed every label to "related" would score well on it.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    harness = open(os.path.join(root, "experiments", "compare_curation.py"), encoding="utf-8").read()
    check("the comparison harness exists", "def compare(" in harness)
    check(
        "it runs both curations over the same fetched papers",
        harness.count("curate_sources(topic, papers") == 2,
    )
    check(
        "and only direct and tangential are treated as gating",
        'CRITICAL = ("direct", "tangential")' in harness,
    )
    check(
        "it says outright that agreement on 'related' is not enough",
        "'related' alone is not enough" in harness,
    )


def test_briefing_is_the_default_artefact() -> None:
    """The sendable page is a briefing. The Review is `--long`, not the default.

    The site already framed the job as a sourced evidence briefing. The artefact
    was still a ~3,000-word journal Review. This pins the cut: default render
    is the briefing, ideas are questions not magazine pitches, and the parked
    Review writer still exists.
    """
    from articlegen import demo, ideas
    from articlegen.cli import build_parser
    from articlegen.style import check_style
    from articlegen.style import errors as style_errors
    from articlegen.writer import _BRIEFING_SYSTEM, write_article, write_briefing

    check(
        "ideas are not an editor for a popular-science publication",
        "ideas editor for a popular-science publication" not in ideas._IDEAS_SYSTEM,
    )
    check("ideas prompt asks for briefing questions", "evidence-briefing" in ideas._IDEAS_SYSTEM)
    check("demo briefing passes the style check", not style_errors(check_style(demo.SAMPLE_BRIEFING)))
    check("demo Review still passes the style check", not style_errors(check_style(demo.SAMPLE_ARTICLE)))
    check(
        "the briefing prompt is not a magazine feature",
        "popular-science" in _BRIEFING_SYSTEM and "NOT writing a magazine feature" in _BRIEFING_SYSTEM,
    )

    parser = build_parser()
    check("draft defaults to a briefing", not parser.parse_args(["draft", "a topic"]).long)
    check("draft --long is the Review path", parser.parse_args(["draft", "a topic", "--long"]).long)
    check(
        "write_briefing and write_article are both still callable",
        callable(write_briefing) and callable(write_article),
    )


def test_titles_describe_the_question() -> None:
    """A `--long` title names the question. It does not answer it.

    The Review path asked for "the subject and the finding" and got
    "Brief hospital admission by self-referral reduces involuntary care and
    self-harm ... in borderline personality disorder" — a causal claim in the
    one field nothing downstream checks. `verify.check_statistics` never reads
    titles and `style.py` has no title rule, so the prompt is the only control
    there is (issue #170).

    The briefing schema already had the rule. This pins that both schemas now
    read it from one string, that the old wording is gone, and that both system
    prompts carry the prohibition. Deliberately no regex title-ban in style.py:
    "reduces" is a legitimate word in a descriptive title and a crude ban would
    fail good titles. Measure first, per the issue.
    """
    from articlegen.writer import (
        _ARTICLE_SCHEMA,
        _BRIEFING_SCHEMA,
        _BRIEFING_SYSTEM,
        _REVISE_PATCH_SYSTEM,
        _REVISE_SYSTEM,
        _TITLE_RULE,
        _WRITER_SYSTEM,
        _WRITER_SYSTEM_FULLTEXT,
    )

    article_title = _ARTICLE_SCHEMA["properties"]["title"]["description"]
    briefing_title = _BRIEFING_SCHEMA["properties"]["title"]["description"]

    check("the Review and the briefing share one title rule", article_title == briefing_title == _TITLE_RULE)
    check("the rule forbids claiming the result", "no result claimed" in _TITLE_RULE)
    check("and shows what that means", "reduces" in _TITLE_RULE and "Right:" in _TITLE_RULE)
    check(
        "the rule asks for population, intervention/exposure and outcome",
        all(word in _TITLE_RULE for word in ("population", "intervention or exposure", "outcome")),
    )
    check(
        "the old 'subject and the finding' wording is gone",
        "the subject and the finding" not in article_title,
    )

    line = "TITLE: descriptive. Names the question. Does not claim the result."
    check("the Review prompt carries the title rule", line in _WRITER_SYSTEM)
    check("the briefing prompt still does", line in _BRIEFING_SYSTEM)
    for name, prompt in (
        ("revise", _REVISE_SYSTEM),
        ("revise-patch", _REVISE_PATCH_SYSTEM),
        ("full-text", _WRITER_SYSTEM_FULLTEXT),
    ):
        check(f"the {name} prompt inherits it", line in prompt)


def test_real_articles_still_match_the_schema() -> None:
    """Every article the pipeline has to render must satisfy the writer's schema.

    Fixtures encode yesterday's payloads: each replays one observed shape, so a
    model that stops honouring `_ARTICLE_SCHEMA` is structurally undetectable
    (issue #98). Nothing validated any real article output against the schema
    it was generated from — so schema and renderer could drift apart silently,
    which is how a legacy field ends up load-bearing without anyone noticing.
    """
    from articlegen import demo
    from articlegen.writer import _ARTICLE_SCHEMA, _BRIEFING_SCHEMA

    articles = [("demo.SAMPLE_ARTICLE", demo.SAMPLE_ARTICLE)]
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import test_journal_conformance as conformance

        articles += [(name, article) for name, article, *_ in conformance.fixtures()]
    except Exception as exc:  # the conformance suite is a sibling, not a dep
        check(f"conformance fixtures are readable ({exc})", False)

    for name, article in articles:
        errors = _validate(article, _ARTICLE_SCHEMA)
        check(f"{name} matches the article schema", not errors)
        if errors:
            for e in errors[:5]:
                print("     " + e)

    # The legacy fields render but are gone from the schema. That is deliberate
    # and documented; this pins the direction so a future schema change does
    # not quietly resurrect one as required.
    required = set(_ARTICLE_SCHEMA.get("required", []))
    for legacy in ("standfirst", "key_takeaways", "pull_quote"):
        check(f"{legacy} is not required by the schema", legacy not in required)

    briefing = {k: v for k, v in demo.SAMPLE_BRIEFING.items() if k != "form"}
    briefing_errors = _validate(briefing, _BRIEFING_SCHEMA)
    check("demo.SAMPLE_BRIEFING matches the briefing schema", not briefing_errors)
    if briefing_errors:
        for e in briefing_errors[:5]:
            print("     " + e)


def test_writer_and_revisions_see_the_same_sources() -> None:
    """The writer's omissions hold for every revision of its draft.

    `revise_prose` used to reproduce the whole pool when a style rule needed
    sources, so a revision saw retracted records (#242) and background papers
    the writer never did, at nearly twice the writer's input.
    """
    import copy

    from articlegen import writer
    from articlegen.sources import Paper

    papers = [Paper(title=f"Title {i}", abstract=f"abstract {i}", year=2020) for i in range(1, 6)]
    papers[3].is_retracted = True
    curation = {
        "relevance": {1: "direct", 2: "related", 3: "tangential", 4: "direct", 5: "related"},
        "counts": {"direct": 2, "related": 2, "tangential": 1},
        "most_relevant_index": 1,
        "hidden": [5],
    }
    check("omitted set", writer.writer_omitted(curation, papers) == {3, 4, 5})
    ctx, _ = writer._writer_context("q", papers, "", curation, kind="briefing")
    check("writer sees direct and related", "Title 1" in ctx and "Title 2" in ctx)
    check(
        "writer does not see hidden, tangential or retracted", not any(f"Title {i}" in ctx for i in (3, 4, 5))
    )
    check("writer is told hidden sources exist", "1 related source(s) judged to report no results" in ctx)

    captured = []
    real = writer.generate_json

    def fake(prompt, schema, **kw):
        captured.append(prompt)
        return {"edits": []}

    writer.generate_json = fake
    try:
        article = {"form": "briefing", "answer": "a [1]", "findings": ["f [1]"], "references": [1]}
        try:
            writer.revise_prose(copy.deepcopy(article), "brief", papers=papers, curation=curation)
        except Exception:  # noqa: BLE001 - only the prompt matters here
            pass
    finally:
        writer.generate_json = real
    check("revision was asked", bool(captured))
    prompt = captured[0] if captured else ""
    check("revision sees the writer's sources", "Title 1" in prompt and "Title 2" in prompt)
    check("revision never sees a retracted record", "Title 4" not in prompt)
    check(
        "revision never sees tangential or hidden sources",
        "Title 3" not in prompt and "Title 5" not in prompt,
    )


def test_model_design_labels_replace_the_regex() -> None:
    """A design the curating model assigned wins over the metadata regex, in
    the writer's prompt, Table 1 and Fig. 1, and Methods says who chose it.

    The regex was right on 40% of the eval pools' papers (most observational
    studies came out "other"); a cheap model 92-94% (experiments/JEV_REPORT.md).
    """
    from articlegen import pipeline, render, sources, writer
    from articlegen.sources import Paper, classify_design

    p = Paper(title="Shift work and sleep", abstract="A cohort of 2,000 nurses was followed.")
    check("regex alone calls this other", classify_design(p) == "other")
    p.design_label = "observational"
    check("a model label wins", classify_design(p) == "observational")
    p.design_label = "not-a-design"
    check("an unknown label falls back to the regex", classify_design(p) == "other")
    p.design_label = "trial"
    check("the label survives the manifest", Paper.from_dict(p.to_dict()).design_label == "trial")
    check("the search cache does not keep a run's label", sources._paper_to_json(p)["design_label"] == "")

    papers = [Paper(title=f"T{i}", abstract=f"a{i}") for i in range(1, 46)]
    calls = []
    real = writer.generate_json

    def fake(prompt, schema, **kw):
        calls.append((prompt, kw.get("model")))
        n = prompt.count("PAPER ")
        return {"labels": [{"index": j, "design": "trial" if j % 2 else "bogus"} for j in range(1, n + 1)]}

    writer.generate_json = fake
    try:
        got = writer.label_designs(papers, list(range(3, 46)), model="m")
    finally:
        writer.generate_json = real
    check("batches of DESIGN_BATCH", len(calls) == 2 and calls[0][0].count("PAPER ") == writer.DESIGN_BATCH)
    check("the curating model is used", calls[0][1] == "m")
    check(
        "labels map back to SOURCE numbers", got.get(3) == "trial" and 4 not in got and got.get(43) == "trial"
    )

    writer.generate_json = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
    try:
        raised = False
        try:
            writer.label_designs(papers, [1, 2], model="m")
        except RuntimeError:
            raised = True
    finally:
        writer.generate_json = real
    check("every batch failing raises, for the caller's fallback", raised)

    labelled = Paper(title="X", abstract="y", design_label="observational")
    ctx = writer._format_sources([labelled], appraisal=True)
    check(
        "the writer is told the design came from the abstract",
        "Design (classified from the abstract): observational study" in ctx,
    )

    # Behavioural checks on pipeline.generate_draft design labelling:
    # (1) failure falls back with log line, (2) ARTICLEGEN_LLM_DESIGN=0 skips,
    # (3) only non-omitted sources are passed to label_designs.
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
    saved_env_design = os.environ.get("ARTICLEGEN_LLM_DESIGN")
    try:
        pool2 = [
            Paper(title="Direct paper", abstract="a1", year=2025),
            Paper(title="Tangential paper", abstract="a2", year=2025),
        ]
        pipeline._preflight_sources = lambda *a, **kw: None
        pipeline.plan_queries = lambda *a, **kw: (["q"], "c")
        pipeline.gather_evidence = lambda *a, **kw: list(pool2)
        pipeline.curate_sources = lambda *a, **kw: {
            "relevance": {1: "direct", 2: "tangential"},
            "counts": {"direct": 1, "tangential": 1},
        }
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

        # (a) Failure falls back with log message.
        os.environ.pop("ARTICLEGEN_LLM_DESIGN", None)
        fail_logs: list[str] = []

        def _boom_design(*a, **kw):
            raise RuntimeError("design model down")

        pipeline.label_designs = _boom_design
        pipeline.generate_draft("Q?", log=fail_logs.append)
        check(
            "design labelling falls back to the regex on failure",
            any("using index metadata" in line for line in fail_logs),
        )

        # (b) Only sources the writer will see are labelled (tangential #2 omitted).
        seen_indices: list[list[int]] = []

        def _spy_design(ps, indices, **kw):
            seen_indices.append(list(indices))
            return {i: "trial" for i in indices}

        pipeline.label_designs = _spy_design
        pipeline.generate_draft("Q?")
        check("only sources the writer will see are labelled", seen_indices == [[1]])

        # (c) ARTICLEGEN_LLM_DESIGN=0 switches it off.
        seen_indices.clear()
        os.environ["ARTICLEGEN_LLM_DESIGN"] = "0"
        pipeline.generate_draft("Q?")
        check("design labelling can be switched off", seen_indices == [])
    finally:
        if saved_env_design is None:
            os.environ.pop("ARTICLEGEN_LLM_DESIGN", None)
        else:
            os.environ["ARTICLEGEN_LLM_DESIGN"] = saved_env_design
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

    cited = [Paper(title="A", abstract="a", design_label="trial"), Paper(title="B", abstract="b")]
    check(
        "captions name the model when it labelled",
        "classified by a language model" in render._design_basis(cited),
    )
    check(
        "captions name the metadata when it did not",
        "index metadata" in render._design_basis([Paper(title="B", abstract="b")]),
    )
    gen = render._methods_paragraphs({"model": "w", "planning_model": "p", "design_model": "c"}, 10, 2, "Q?")[
        "generation"
    ]
    check(
        "Methods names the design model",
        "Study designs in Table 1 and Fig. 1 were classified by a language model (c)" in gen,
    )
    check("Methods no longer calls Table 1 deterministic", "Table 1, Fig. 1 and" not in gen)
