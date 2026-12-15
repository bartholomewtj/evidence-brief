"""Opt-in TypeSafe Jev prescreen, trim, and passage-cutting features."""

from __future__ import annotations

import os

from _offline_helpers import check


def test_jev_is_off_by_default() -> None:
    """Jev is an opt-in: nothing calls TypeSafe unless asked, and a request
    without the key or SDK degrades to the LLM path instead of failing."""
    import ast as _ast
    import inspect
    import pathlib as _pathlib

    from articlegen import jev, pipeline

    saved = os.environ.pop("ARTICLEGEN_JEV", None)
    try:
        check("no env, no features", jev.features() == frozenset())
        check("explicit list is parsed", jev.features("prescreen, trim") == {"prescreen", "trim"})
        check("unknown names are dropped", jev.features(["trim", "writer"]) == {"trim"})
        os.environ["ARTICLEGEN_JEV"] = "prescreen"
        check("env enables", jev.features() == {"prescreen"})
        check("explicit empty overrides env", jev.features("") == frozenset())
    finally:
        os.environ.pop("ARTICLEGEN_JEV", None)
        if saved is not None:
            os.environ["ARTICLEGEN_JEV"] = saved
    key = os.environ.pop("TYPESAFE_API_KEY", None)
    try:
        check("no key is reported, not raised", "TYPESAFE_API_KEY" in jev.unavailable_reason())
        check(
            "generate_draft takes jev=",
            "jev" in inspect.signature(pipeline.generate_draft).parameters
            and inspect.signature(pipeline.generate_draft).parameters["jev"].default is None,
        )
        # Exercise generate_draft with jev requested while TYPESAFE_API_KEY is unset.
        from articlegen.sources import Paper

        logs: list[str] = []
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
            pipeline.gather_evidence = lambda *a, **kw: [Paper(title="P1", abstract="abs", year=2025)]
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
            pipeline.generate_draft("Q?", jev="prescreen", log=logs.append)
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
            "an unavailable Jev degrades with a log line",
            any("running without it" in line for line in logs),
        )
    finally:
        if key is not None:
            os.environ["TYPESAFE_API_KEY"] = key

    tree = _ast.parse(_pathlib.Path(jev.__file__).read_text(encoding="utf-8"))
    top_imports = [node for node in tree.body if isinstance(node, (_ast.Import, _ast.ImportFrom))]
    imports_typesafe = any(
        (isinstance(n, _ast.Import) and any("typesafe" in a.name for a in n.names))
        or (isinstance(n, _ast.ImportFrom) and n.module and "typesafe" in n.module)
        for n in top_imports
    )
    check("articlegen.jev imports no TypeSafe at module level", not imports_typesafe)


def test_jev_prescreen_keeps_the_curation_contract() -> None:
    """Confident tangentials skip the LLM; everything else keeps the curator's
    label at its original SOURCE number."""
    from articlegen import jev
    from articlegen.sources import Paper

    papers = [Paper(title=f"P{i}", abstract="a") for i in range(1, 6)]
    judgments = {
        1: {"on_subject": 0.9, "answer_evidence": 0.8},
        2: {"on_subject": 0.05, "answer_evidence": 0.0},
        3: {"on_subject": 0.6, "answer_evidence": 0.05},
        4: {"on_subject": 0.1, "answer_evidence": 0.0},
        5: {"on_subject": 0.11, "answer_evidence": 0.7},
    }
    seen = []

    def curate(subset):
        seen.append([p.title for p in subset])
        return {
            "relevance": {1: "direct", 2: "related", 3: "tangential"},
            "most_relevant_index": 3,
            "counts": {},
        }

    cur, n = jev.prescreen_curate(papers, judgments, curate, log=lambda m: None)
    check("only the rest reach the curator", seen == [["P1", "P3", "P5"]])
    check("prescreened count", n == 2)
    check(
        "labels land on original numbers",
        cur["relevance"] == {1: "direct", 2: "tangential", 3: "related", 4: "tangential", 5: "tangential"},
    )
    check("most relevant index maps back", cur["most_relevant_index"] == 5)
    check("counts are recomputed", cur["counts"] == {"direct": 1, "related": 1, "tangential": 3})

    failed = jev.prescreen_curate(
        papers, judgments, lambda subset: {"relevance": {}, "error": "boom"}, log=lambda m: None
    )
    check(
        "a curator failure passes through for the stop", failed[0].get("error") == "boom" and failed[1] == 0
    )
    everything_off = {i: {"on_subject": 0.0, "answer_evidence": 0.0} for i in range(1, 6)}
    calls = []
    jev.prescreen_curate(
        papers,
        everything_off,
        lambda subset: calls.append(len(subset)) or {"relevance": {1: "direct"}},
        log=lambda m: None,
    )
    check("all-off-topic goes to the LLM whole, not shortcut", calls == [5])

    hidden = jev.hidden_related(
        {1: "direct", 3: "related", 5: "related", 2: "tangential"},
        {
            1: {"answer_evidence": 0.0},
            3: {"answer_evidence": 0.05},
            5: {"answer_evidence": 0.7},
            2: {"answer_evidence": 0.0},
        },
    )
    check("trim hides only related below the threshold, never direct", hidden == [3])


def test_methods_names_jev_when_it_ran() -> None:
    from articlegen.render import _methods_paragraphs

    base = {"queries": ["q"], "databases": ["OpenAlex"], "model": "m", "date": "1 Nov 2026"}
    off = _methods_paragraphs(base, 40, 8, "Does X work?")["search"]
    check("no Jev, no Jev sentence", "classification model" not in off)
    on = _methods_paragraphs(
        dict(base, jev={"model": "jev-1.14.0", "prescreened": 12, "hidden": 3}), 40, 8, "Does X work?"
    )["search"]
    check(
        "pre-screen is stated with its model", "classification model (jev-1.14.0) set aside 12 records" in on
    )
    check("trim is stated", "3 related records that model judged to report no results" in on)
    only_trim = _methods_paragraphs(
        dict(base, jev={"model": "jev-1.14.0", "prescreened": 0, "hidden": 1}), 40, 8, "Does X work?"
    )["search"]
    check(
        "trim alone names the model",
        "a classification model (jev-1.14.0) judged" in only_trim
        and "1 related record that" in only_trim
        and "was kept out" in only_trim,
    )


def test_jev_passage_cut_is_ordered_and_bounded() -> None:
    """The passage cut keeps the best passages inside the budget, in document
    order, and Methods says the cut text is what the check read."""
    from articlegen import jev
    from articlegen.render import _methods_paragraphs

    text = "## Results\n\n" + "\n\n".join(f"Para {i} " + "x" * 300 for i in range(6))
    parts = jev.split_passages(text)
    check("headings are dropped", all(not p.startswith("##") for p in parts) and len(parts) == 6)
    long = jev.split_passages("A sentence here. " * 200)
    check("long paragraphs are split", len(long) > 1 and all(len(p) <= 1200 for p in long))
    kept = jev.keep_passages(parts, [0.9, 0.1, 0.8, 0.95, 0.4, 0.7], min_p=0.5, budget=950)
    check("best three that fit, back in order", kept.split("\n\n") == [parts[0], parts[2], parts[3]])
    check("nothing above the floor keeps nothing", jev.keep_passages(parts, [0.1] * 6) == "")
    prov = {
        "model": "m",
        "full_text_sources": [2, 5],
        "full_text_via": {"papers": 0, "europe_pmc": 2},
        "jev": {"model": "jev-1.14.0", "passages_cut": 1},
    }
    handling = _methods_paragraphs(prov, 40, 8, "Q?")["handling"]
    check(
        "Methods states the passage cut",
        "full text of 1 of those sources was cut" in handling
        and "what both the model and the figure check read" in handling,
    )
    check("feature is known", jev.features("passages") == {"passages"})
