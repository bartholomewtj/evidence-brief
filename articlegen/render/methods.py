"""Methods, Evidence assessment, disclosure banners, disclaimers, glossary, and back matter."""

from __future__ import annotations

import html

from ..sources import Paper
from ..style import SUBSTANCE_RULES
from .citations import (
    MISATTRIBUTED_MARK,
    UNVERIFIED_MARK,
    _au_date,
    _full_text_count,
    _is_clinical,
    _year_range,
)


def _join_list(items: list[str]) -> str:
    """'A', 'A and B', 'A, B and C' — plain English, not 'A and B and C'.

    A two-source join read correctly by accident while there were only ever two
    databases to name; adding a third made the Methods sentence ungrammatical.
    """
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _searched_phrase(full_text_read: bool) -> str:
    """Name what the statistical check actually searched.

    `verify` searches the abstracts *plus* whatever full-text excerpts the
    writer was shown. Saying "the abstracts" on a draft that read full texts
    describes a weaker check than the one that ran (issue #101), so this is
    derived from the draft like every other provenance statement.
    """
    if full_text_read:
        return (
            "the material read for the cited sources — their abstracts, and the "
            "open-access full text where one was retrieved"
        )
    return "the abstracts of the cited sources"


def _unverified_sentence(unverified: list[str], full_text_read: bool = False) -> str:
    """The 'figures we could not find in the sources' limitation, in journal register."""
    shown = ", ".join(unverified[:6])
    more = "" if len(unverified) <= 6 else f" and {len(unverified) - 6} other(s)"
    where = _searched_phrase(full_text_read)
    if len(unverified) == 1:
        return (
            f"One numerical value reported above ({shown}), marked {UNVERIFIED_MARK} where "
            f"it appears, could not be located in {where}. It may originate in a part of a "
            "source that was not read, or may be unreliable, and should be verified before "
            "being quoted."
        )
    return (
        f"{len(unverified)} numerical values reported above ({shown}{more}), each marked "
        f"{UNVERIFIED_MARK} where it appears, could not be located in {where}. They may "
        "originate in a part of a source that was not read, or may be unreliable, and "
        "should be verified before being quoted."
    )


def _misattributed_sentence(misattributed: list[str]) -> str:
    """Figures that are real but credited to the wrong source.

    A separate limitation from the unverified ones because it is a different
    defect: the number is in the evidence base, but not in the source the
    sentence cites for it. Source numbers are deliberately not named — `verify`
    works in SOURCE indices while this section prints display numbers, and a
    wrong number here would be worse than none.
    """
    shown = ", ".join(misattributed[:6])
    more = "" if len(misattributed) <= 6 else f" and {len(misattributed) - 6} other(s)"
    if len(misattributed) == 1:
        return (
            f"One numerical value reported above ({shown}), marked {MISATTRIBUTED_MARK} "
            "where it appears, is found in a cited source other than the one its sentence "
            "credits. The figure is present in the evidence base, but the attribution does "
            "not hold and should be checked before it is quoted."
        )
    return (
        f"{len(misattributed)} numerical values reported above ({shown}{more}), each marked "
        f"{MISATTRIBUTED_MARK} where it appears, are found in cited sources other than the "
        "ones their sentences credit. The figures are present in the evidence base, but the "
        "attributions do not hold and should be checked before they are quoted."
    )


def _grounding_note(verification: dict | None, full_text_read: bool) -> str:
    """One line under the Key points, so no quotable unit travels uncaveated.

    The Key points are the part that gets copied into an email, and until this
    existed the numbers travelled while every qualification stayed behind in a
    Limitations paragraph ninety lines down (#92).

    Derived, never assumed, like every other provenance statement: no
    verification means no claim that anything was checked, and an article with
    no figures in it gets no line at all.
    """
    v = verification or {}
    if not v or not v.get("total"):
        return ""
    n_unverified = len(v.get("unverified") or [])
    n_misattributed = len(v.get("misattributed") or [])
    where = _searched_phrase(full_text_read)
    if not n_unverified and not n_misattributed:
        return f"Every figure in this review was located in {where}."
    clauses = []
    if n_unverified:
        clauses.append(f"{UNVERIFIED_MARK} marks a figure that could not be found there")
    if n_misattributed:
        clauses.append(f"{MISATTRIBUTED_MARK} marks one found only in a source other than the one cited")
    return (
        f"Every figure in this review was checked against {where}. "
        + "; ".join(clauses)
        + ". See Limitations."
    )


def _methods_paragraphs(
    provenance: dict | None,
    screened: int,
    n_cited: int,
    topic: str,
    esc=lambda s: s,
    n_full_cited: int | None = None,
    n_retracted: int = 0,
) -> dict[str, str]:
    """The three Methods paragraphs as sentences, before any markup.

    Both renderers build this section from the same text and differ only in how
    they label and wrap the paragraphs. `esc` escapes the values that come from
    outside the module — the topic, the queries, the model and database names;
    the HTML renderer passes `html.escape`, Markdown passes them through.

    Methods is the one section whose whole purpose is stating what was actually
    done, so nothing here may be guessed. In particular, the databases are named
    only when provenance records which ones answered — this used to fall back to
    a hardcoded pair, which made every article claim a search it had not run.
    """
    provenance = provenance or {}
    queries = [q for q in (provenance.get("queries") or []) if q]
    databases = [d for d in (provenance.get("databases") or []) if d]
    date = provenance.get("date") or _au_date()
    model = provenance.get("model")

    search = f"Candidate records were retrieved on {esc(date)}"
    pubmed_query = provenance.get("pubmed_query") if "PubMed" in databases else ""
    general = [d for d in databases if d != "PubMed" or not pubmed_query]
    if general:
        search += " from " + _join_list([esc(d) for d in general])
    if queries and (general or not pubmed_query):
        search += ", using the search strings " + "; ".join(f"‘{esc(q)}’" for q in queries)
    search += ". "
    if pubmed_query:
        search += f"PubMed contributed results for ‘{esc(pubmed_query)}’. "
    if not databases:
        search += "The databases searched were not recorded for this draft. "
    if screened:
        search += f"Records without a retrievable abstract were discarded, leaving {screened} for screening. "
    if n_retracted:
        search += (
            f"{n_retracted} of those record{'s' if n_retracted != 1 else ''} "
            f"{'are' if n_retracted != 1 else 'is'} recorded as retracted in the "
            "source index and "
            f"{'were' if n_retracted != 1 else 'was'} withheld from the drafting "
            "model, so none can be cited here; they remain in the screened count "
            "above. "
        )
    search += (
        f"Each remaining record was assessed for how directly it addresses the question "
        f"‘{esc(topic.strip().rstrip(chr(46)))}’ "
        f"and labelled direct, related or background; {n_cited} were cited here and are "
        "listed in Table 1."
    )
    # The opt-in Jev features (articlegen/jev.py) are model judgments, so they
    # are named here rather than folded into the deterministic list below.
    jev = (provenance.get("jev") or {}) if provenance else {}
    jev_model = esc(str(jev.get("model") or "TypeSafe Jev"))
    pre = int(jev.get("prescreened") or 0)
    hid = int(jev.get("hidden") or 0)
    if pre:
        search += (
            f" Before that assessment, a classification model ({jev_model}) set aside "
            f"{pre} record{'s' if pre != 1 else ''} it judged not to study the "
            "question's subject; they were labelled background without being sent "
            "to the language model."
        )
    if hid:
        search += (
            f" {hid} related record{'s' if hid != 1 else ''} that "
            f"{'model' if pre else f'a classification model ({jev_model})'} judged to "
            "report no results on the question "
            f"{'were' if hid != 1 else 'was'} kept out of the drafting model's material."
        )
    named = (provenance.get("named_sources") or {}) if provenance else {}
    named_queries = [q for q in (named.get("queries") or []) if q]
    if named_queries:
        added = int(named.get("added") or 0)
        search += (
            f" A second, targeted search then looked up {len(named_queries)} "
            f"work{'s' if len(named_queries) != 1 else ''} named in the most "
            f"relevant abstracts ("
            + "; ".join(f"‘{esc(q)}’" for q in named_queries)
            + "), which added "
            + (
                f"{added} further record{'s' if added != 1 else ''} to the pool."
                if added
                else "no further records to the pool."
            )
        )

    referenced = (provenance.get("referenced_sources") or {}) if provenance else {}
    ref_seeds = [s for s in (referenced.get("seeds") or []) if s]
    cited_seed = referenced.get("cited_seed") or ""
    if ref_seeds or cited_seed:
        ref_added = int(referenced.get("added") or 0)
        clauses = []
        if ref_seeds:
            clauses.append(
                f"the reference lists of {len(ref_seeds)} "
                f"synthes{'es' if len(ref_seeds) != 1 else 'is'} ("
                + "; ".join(f"‘{esc(s)}’" for s in ref_seeds)
                + ")"
            )
        if cited_seed:
            clauses.append(f"the papers citing ‘{esc(cited_seed)}’")
        search += (
            " Citations were then followed one step through OpenAlex, through "
            + _join_list(clauses)
            + ", which added "
            + (
                f"{ref_added} further record{'s' if ref_added != 1 else ''} to the pool."
                if ref_added
                else "no further records to the pool."
            )
        )

    # `full_text_sources` records which sources the model was actually shown
    # full text for. Like `databases` above, it is never guessed: absent or
    # empty means this draft was abstracts-only and Methods says exactly that.
    n_full = len(provenance.get("full_text_sources") or []) if provenance else 0
    if n_full:
        via = (provenance.get("full_text_via") or {}) if provenance else {}
        retrieved_from = (
            "retrieved from Europe PMC"
            if not via.get("papers")
            else "retrieved from their open-access copies"
        )
        marked = (
            "(marked in Table 1)"
            if n_full_cited is None or n_full_cited == n_full
            else f"({n_full_cited} of which are cited here and marked in Table 1)"
        )
        handling = (
            f"Titles and abstracts were read for every record, and the open-access "
            f"full text{'s' if n_full != 1 else ''} of {n_full} "
            f"source{'s were' if n_full != 1 else ' was'} {retrieved_from} "
            f"and read alongside them {marked}; claims resting on the "
            "remaining sources draw on no data beyond an abstract. Decimals, "
            "percentages, effect estimates and quantities carrying a clinical unit "
            "were then checked automatically, each against the sources its own "
            "sentence cites, within exactly the material shown to the model — the "
            "abstracts plus those full-text excerpts. A figure that could not be "
            "located, or that appears only in a source other than the one cited, is "
            "flagged under Limitations."
        )
        cut = int(((provenance.get("jev") or {}).get("passages_cut")) or 0)
        if cut:
            handling += (
                f" The full text{'s' if cut != 1 else ''} of {cut} of those "
                f"sources {'were' if cut != 1 else 'was'} cut to the passages a "
                f"classification model ({esc(str(provenance['jev'].get('model') or 'TypeSafe Jev'))}) "
                "judged to report results on the question, and that cut text is "
                "what both the model and the figure check read."
            )
    else:
        handling = (
            "Only titles and abstracts were read; full texts were not retrieved, so no claim "
            "in this review rests on data reported beyond an abstract. Decimals, percentages, "
            "effect estimates and quantities carrying a clinical unit were checked "
            "automatically, each against the abstracts of the sources its own sentence cites. "
            "A figure that could not be located, or that appears only in a source other than "
            "the one cited, is flagged under Limitations."
        )

    planner = provenance.get("planning_model")
    curator = provenance.get("curation_model")
    if model and curator:
        lead = (
            f"Search planning was performed by a large language model "
            f"({esc(planner or model)}), source curation by another ({esc(curator)}), "
            f"and drafting by {'a third' if planner else 'the first'} ({esc(model)})."
        )
    elif model and planner:
        lead = (
            f"Search planning and source curation were performed by a large language "
            f"model ({esc(planner)}), and drafting by another ({esc(model)})."
        )
    else:
        lead = "Search planning, source curation and drafting were performed by a large language " + (
            f"model ({esc(model)})." if model else "model."
        )
    design_model = provenance.get("design_model")
    if design_model:
        generation = (
            lead + f" Study designs in Table 1 and Fig. 1 were classified by a language model "
            f"({esc(design_model)}) from each record's abstract. Source retrieval, relevance "
            "tabulation, citation numbering, the other Table 1 columns and the statistical "
            "check are deterministic and were not model-generated."
        )
    else:
        generation = (
            lead + " Source retrieval, relevance tabulation, citation numbering, Table 1, Fig. 1 and "
            "the statistical check are deterministic and were not model-generated."
        )
    return {"search": search, "handling": handling, "generation": generation}


def _methods_html(
    provenance: dict | None,
    screened: int,
    n_cited: int,
    topic: str,
    n_full_cited: int | None = None,
    n_retracted: int = 0,
) -> str:
    parts = _methods_paragraphs(
        provenance,
        screened,
        n_cited,
        topic,
        html.escape,
        n_full_cited=n_full_cited,
        n_retracted=n_retracted,
    )
    return (
        '<section class="back-section" id="methods">\n<h2>Methods</h2>\n'
        f'<p><span class="run-in">Search strategy.</span> {parts["search"]}</p>\n'
        f'<p><span class="run-in">Evidence handling.</span> {parts["handling"]}</p>\n'
        f'<p><span class="run-in">Generation.</span> {parts["generation"]}</p>\n</section>'
    )


def _methods_markdown(
    provenance: dict | None,
    screened: int,
    n_cited: int,
    topic: str,
    n_full_cited: int | None = None,
    n_retracted: int = 0,
) -> list[str]:
    parts = _methods_paragraphs(
        provenance,
        screened,
        n_cited,
        topic,
        n_full_cited=n_full_cited,
        n_retracted=n_retracted,
    )
    return [
        "## Methods",
        "",
        f"**Search strategy.** {parts['search']}",
        "",
        f"**Evidence handling.** {parts['handling']}",
        "",
        f"**Generation.** {parts['generation']}",
        "",
    ]


# Style errors that change whether this page can be sent, as against prose nits
# a reader would never notice. Only these reach the article; every rule still
# fires, still buys a revision pass, and still prints in the CLI log and in
# `style_report` (#169).
#
# Derived from SUBSTANCE_RULES with the two exemptions named, so a *new*
# substance rule brands the page by default — the safe direction — while the
# two that were branding four of five shipped drafts are listed where the
# reason for exempting them is readable. `under-length` is severity 'warning',
# so it never reaches this code; it is named anyway so that a future promotion
# to error does not silently start branding pages on a length count.
SENDABLE_BLOCKING_RULES = frozenset({"clinical-directive"}) | (
    SUBSTANCE_RULES - {"recycled-phrasing", "repeated-opener", "under-length"}
)


# What each rule means to a reader, who has not read style.py. Phrased as the
# defect in the prose, not as the name of a check.
_STYLE_FAILURE_WORDING = {
    "clinical-directive": ("instructs the reader on treatment rather than reporting what the studies found"),
    "echoed-abstract": "repeats the abstract rather than adding to it",
    "bundled-citations": "cites sources in groups without describing them individually",
    "recycled-phrasing": "reuses phrasing between sections",
    "repeated-opener": "opens successive sentences the same way",
    "hedge-monotony": "leans on a single hedging phrase",
    "under-hedged": "states claims more firmly than the sources support",
    "too-few-sections": "covers the topic in fewer sections than the evidence allows",
    "first-person": "uses an author voice this synthesis has no claim to",
    "second-person": "addresses the reader directly",
    "booster": "uses intensifiers the sources do not carry",
    "overclaim": "claims proof the evidence cannot give",
    "contraction": "uses contractions",
    "rhetorical-question": "poses rhetorical questions",
    "exclamation": "uses exclamations",
}


def _style_failure_sentence(style_report: dict | None, esc=lambda s: s) -> str:
    """State, in the article, that the prose check still objected — when it matters.

    A draft that failed the style gate used to be indistinguishable from one that
    passed (issue #53). It then went too far the other way: four of five shipped
    drafts carried this line over a repeated sentence opener or a recycled
    six-word phrase (#169). Only SENDABLE_BLOCKING_RULES reach the reader now.
    """
    failures = [
        i
        for i in (style_report or {}).get("issues", [])
        if i.get("severity") == "error" and i.get("rule") in SENDABLE_BLOCKING_RULES
    ]
    if not failures:
        return ""
    # Deduplicate by rule: the same rule firing on two sections is one defect to
    # a reader, and the wording above is per-rule.
    seen, described = set(), []
    for issue in failures:
        rule = issue.get("rule", "")
        if rule in seen:
            continue
        seen.add(rule)
        described.append(_STYLE_FAILURE_WORDING.get(rule, rule.replace("-", " ")))
    if len(described) == 1:
        faults = described[0]
    elif len(described) == 2:
        faults = " and ".join(described)
    else:
        faults = ", ".join(described[:-1]) + ", and " + described[-1]
    return (
        "An automated check of the writing against journal prose conventions was "
        f"not satisfied by this draft: it {esc(faults)}. A revision was attempted "
        "and did not resolve this."
    )


def _working_draft_sentence(style_report: dict | None, verification: dict | None) -> str:
    """The one sentence that tells a reader not to send this page as it stands.

    Printed for defects that change whether the page can be sent: a surviving
    clinical directive, a substance failure a revision did not clear, or a
    figure the statistics check could not place. Never for a prose nit (#169).
    It always follows a sentence that has just named the defect, hence
    "therefore".
    """
    blocking = any(
        i.get("severity") == "error" and i.get("rule") in SENDABLE_BLOCKING_RULES
        for i in (style_report or {}).get("issues", [])
    )
    figures = bool((verification or {}).get("unverified") or (verification or {}).get("misattributed"))
    if not (blocking or figures):
        return ""
    return "The text below should therefore be read as a working draft rather than a finished review."


def _assessment_paragraphs(
    cited: list[Paper],
    counts: dict,
    verification: dict | None,
    style_report: dict | None = None,
    esc=lambda s: s,
) -> dict:
    """The Evidence assessment opening and its Limitations, before any markup.

    Shared by both renderers. The model used to add an `evidence_note` here; it
    is no longer part of the schema, because every tally it wrote could — and
    did — contradict the counts computed two lines above it. One article claimed
    "13 out of 20 sources" beside a line reading 9; another claimed "5 sources",
    "the majority is related" and "some are tangential" against a computed 3
    cited, all direct, none related, none background. Nothing countable in this
    section is model-written now (issue #54).
    """
    n = len(cited)
    if counts:
        direct, related, background = (
            counts.get("direct", 0),
            counts.get("related", 0),
            counts.get("tangential", 0),
        )
        # Agreement matters here: a one-source review printed "1 address the
        # review question directly" in the section that exists to be precise.
        opening = (
            f"Of the {n} source{'' if n == 1 else 's'} cited, "
            f"{direct} {'addresses' if direct == 1 else 'address'} the review question "
            f"directly, {related} {'is' if related == 1 else 'are'} related and "
            f"{background} {'provides' if background == 1 else 'provide'} background only"
        )
    else:
        opening = f"This review cites {n} source{'' if n == 1 else 's'}"
    span = _year_range(cited)
    if span:
        opening += f"; they were published in {span}"
    opening += ". The composition of the evidence base is shown in Fig. 1."

    # Abstracts-only used to be asserted here unconditionally, so an article
    # that had read seven full texts still told the reader none were available —
    # contradicting its own Methods section (issue #75). Both wordings are
    # derived, never assumed.
    n_full = _full_text_count(cited)
    n_abstract = n - n_full
    if n_full:
        limit = (
            f"This synthesis was prepared from the open-access full text"
            f"{'s' if n_full != 1 else ''} of {n_full} cited source"
            f"{'s' if n_full != 1 else ''}"
        )
        if n_abstract:
            limit += (
                f" and the abstract{'s' if n_abstract != 1 else ''} of the remaining "
                f"{n_abstract}. Where only an abstract was available, effect estimates, "
                "methodological detail, and the limitations that authors report only in "
                "a full text were unavailable, so the strength of those studies could "
                "not be appraised here."
            )
        else:
            limit += (
                ". The deeply read subset skews open-access, which is a selection the "
                "reader should weigh alongside the findings."
            )
        limitations = [limit]
    else:
        limitations = [
            "This synthesis was prepared from abstracts alone. Effect estimates, "
            "methodological detail, and the limitations that authors report only in a full "
            "text were unavailable, so the strength of individual studies could not be "
            "appraised here."
        ]
    if counts and not counts.get("direct"):
        limitations.append(
            "No cited source studies the review question directly. The claims made above "
            "are extrapolated from adjacent populations or mechanisms and should be "
            "treated as provisional until directly relevant work is identified."
        )
    unverified = (verification or {}).get("unverified") or []
    if unverified:
        limitations.append(_unverified_sentence([esc(u) for u in unverified], bool(n_full)))
    misattributed = (verification or {}).get("misattributed") or []
    if misattributed:
        limitations.append(_misattributed_sentence([esc(m) for m in misattributed]))
    surviving = _style_failure_sentence(style_report, esc)
    if surviving:
        limitations.append(surviving)
    verdict = _working_draft_sentence(style_report, verification)
    if verdict:
        limitations.append(verdict)
    return {"opening": opening, "limitations": limitations}


def _assessment_html(
    cited: list[Paper],
    counts: dict,
    verification: dict | None,
    style_report: dict | None = None,
) -> str:
    """Evidence assessment + Limitations — the journal-register replacement for the
    warning boxes: the same facts, stated in prose, in the back matter.

    Entirely deterministic. A legacy draft carrying `evidence_note` renders
    without it rather than reprinting a tally that may contradict the counts.
    """
    parts = _assessment_paragraphs(cited, counts, verification, style_report, html.escape)
    body = [
        "<p>" + parts["opening"] + "</p>",
        # The id is the target of every inline figure flag, so a reader who taps
        # a dagger lands on the paragraph that explains it.
        '<p id="limitations"><span class="run-in">Limitations.</span> '
        + " ".join(parts["limitations"])
        + "</p>",
    ]
    return '<section class="back-section">\n<h2>Evidence assessment</h2>\n' + "\n".join(body) + "\n</section>"


def _assessment_markdown(cited, counts, verification, style_report=None) -> list[str]:
    parts = _assessment_paragraphs(cited, counts, verification, style_report)
    lines = ["## Evidence assessment", "", parts["opening"], ""]
    lines += ["**Limitations.** " + " ".join(parts["limitations"]), ""]
    return lines


def _glossary_html(article: dict) -> str:
    entries = [
        e
        for e in (article.get("glossary") or [])
        if isinstance(e, dict) and e.get("term") and e.get("definition")
    ]
    if not entries:
        return ""
    items = "".join(
        f'<div class="gloss-row"><dt>{html.escape(e["term"])}</dt>'
        f"<dd>{html.escape(e['definition'])}</dd></div>"
        for e in entries
    )
    return f'<section class="back-section glossary">\n<h2>Glossary</h2>\n<dl>{items}</dl>\n</section>'


def _back_matter_html(cited: list[Paper], topic: str, article: dict, provenance: dict | None) -> str:
    linked = sum(1 for p in cited if p.link)
    model = (provenance or {}).get("model")
    contributions = (
        "Search planning, source curation and drafting were carried out by an automated "
        "pipeline (articlegen"
        + (f", {html.escape(model)}" if model else "")
        + "). No human author wrote or verified the text before publication of this draft."
    )
    return (
        '<section class="back-section">\n<h2>Additional information</h2>\n'
        f'<p><span class="run-in">Data availability.</span> No new data were generated. '
        f"All evidence cited is published and openly indexed; {linked} of the "
        f"{len(cited)} cited records resolve through the links in the reference list.</p>\n"
        f'<p><span class="run-in">Author contributions.</span> {contributions}</p>\n'
        '<p><span class="run-in">Competing interests.</span> None declared.</p>\n'
        '<p><span class="run-in">Peer review.</span> This article has not been peer '
        "reviewed and is not a publication of record.</p>\n</section>"
    )


def _synthesis_label(cited: list[Paper]) -> str:
    """The masthead's one-line statement of what this was built from."""
    n_full = _full_text_count(cited)
    if not n_full:
        return "Abstract-derived synthesis"
    if n_full == len(cited):
        return "Full-text synthesis"
    return f"Full text read for {n_full} of {len(cited)} sources"


def _source_depth_phrase(cited: list[Paper]) -> str:
    """How deeply the cited sources were read, as a clause for the banner.

    Same count as `_full_text_count`, for the same reason every other grounding
    statement uses it: the masthead banner and Table 1's Read column must never
    be able to disagree (issue #75). Never hardcode either wording here.
    """
    n_full = _full_text_count(cited)
    n = len(cited)
    if not n_full:
        return "from their abstracts alone"
    if n_full == n:
        return "from their full texts"
    texts = "full text" if n_full == 1 else "full texts"
    return f"from {n_full} {texts} and the abstracts of the other {n - n_full}"


def _disclosure_banner(cited: list[Paper]) -> str:
    """The masthead's plain-language statement that no human wrote this.

    Issue #91: "Not peer reviewed" in small grey type reads as *preprint* to a
    non-academic — real scholarship awaiting review, a far higher trust
    category than what this actually is. This says the quiet part at full
    contrast, directly under the title, before any of the prose.
    """
    return (
        "Written by a language model from the cited research, "
        f"{_source_depth_phrase(cited)}. No human author wrote or checked this "
        "text. Not peer reviewed."
    )


def _read_phrase(cited: list[Paper]) -> str:
    """A trailing clause describing how deeply the cited articles were read."""
    n_full = _full_text_count(cited)
    n = len(cited)
    if not n_full:
        return "written from their abstracts, not their full texts"
    if n_full == n:
        return "each read in full"
    return f"{n_full} of {n} read in full, the rest from their abstracts"


def _disclaimer_html(topic: str, article: dict, cited: list[Paper]) -> str:
    # "not the full texts" was stated unconditionally here, which understated
    # the grounding of any draft that had read some (issue #75).
    read = _read_phrase(cited)
    base = (
        f"Machine-generated evidence review of the journal articles listed in the "
        f"references, {read}. Follow the source links before relying on any "
        "specific claim."
    )
    if _is_clinical(topic, article):
        base = (
            "<strong>Not medical or clinical advice.</strong> This is a machine-generated "
            f"summary of the cited journal articles, {read}, for background only. "
            "It is not a substitute for professional judgement, primary sources, or "
            "clinical guidelines. Verify every claim, figure, and dose against the cited "
            "papers before acting on it."
        )
    return base


def _markdown_disclaimer(topic: str, article: dict, cited: list[Paper]) -> str:
    read = _read_phrase(cited)
    if _is_clinical(topic, article):
        return (
            "**Not medical or clinical advice.** Machine-generated summary of the cited "
            f"journal articles, {read}, for background only — not a substitute for "
            "professional judgement, primary sources, or clinical guidelines. Verify "
            "every claim, figure, and dose against the cited papers."
        )
    return (
        f"Machine-generated from the cited articles, {read}. "
        "Follow the source links before relying on any specific claim."
    )
