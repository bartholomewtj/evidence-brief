"""Plain-Markdown rendering for briefings and journal-format reviews."""

from __future__ import annotations

from ..briefing import (
    CERTAINTY_LABELS,
    finding_parts,
    open_these_items,
    overall_certainty,
    split_verdict,
)
from ..sources import Paper
from ..writer import is_briefing
from .citations import (
    _au_date,
    _citation_map,
    _display_relevance,
    _figure_flags,
    _full_text_count,
    _key_points,
    _mark_plain,
    _plain_citations,
    _reference_authors,
    _relevance_counts,
    _remap_citations,
    _retracted_count,
    _same_words,
    _shift_markers_after_punctuation,
    _short_author,
    _summary_text,
    _titled,
    _year_range,
)
from .display import _box_markdown, _figure_markdown, _table_markdown
from .methods import (
    _assessment_markdown,
    _disclosure_banner,
    _grounding_note,
    _markdown_disclaimer,
    _methods_markdown,
    _synthesis_label,
)


def render_markdown(
    article: dict,
    papers: list[Paper],
    topic: str,
    curation: dict | None = None,
    verification: dict | None = None,
    provenance: dict | None = None,
    style_report: dict | None = None,
) -> str:
    """Plain-Markdown version of the same journal-format article."""
    cited, cite_map = _citation_map(article, papers)
    labels = _display_relevance(cite_map, curation)
    counts = _relevance_counts(cite_map, curation)
    today = (provenance or {}).get("date") or _au_date()
    span = _year_range(cited)

    flags = _figure_flags(verification)

    def prose(text: str) -> str:
        # Flagging runs before citation collapsing, while the only brackets in
        # the string are still the literal [N] markers the pattern skips.
        return _plain_citations(
            _mark_plain(_shift_markers_after_punctuation(_remap_citations(text, cite_map)), flags)
        )

    briefing = is_briefing(article)
    lines = [
        "**EVIDENCE BRIEFING**" if briefing else "**EVIDENCE REVIEW**",
        "",
        f"# {article['title']}",
        "",
        f"**{_disclosure_banner(cited)}**",
        "",
        f"*Generated {today} · {len(cited)} sources cited"
        + (f", {span}" if span else "")
        + f" · {_synthesis_label(cited)}"
        + ("" if briefing else " · Not peer reviewed")
        + "*",
        "",
    ]
    if not (briefing and _same_words(topic, article.get("question") or "", article.get("title") or "")):
        lines += [f"**Subject:** {topic}", ""]
    if article.get("question"):
        lines += [f"**Question.** {prose(article['question'])}", ""]
    if briefing:
        verdict, rest = split_verdict(_summary_text(article))
        lines += [
            f"**Answer.** **{prose(verdict)}**" + (f" {prose(rest)}" if rest else ""),
            "",
        ]
        level, reason = overall_certainty(article)
        if level:
            lines += [
                f"*{CERTAINTY_LABELS[level]}*" + (f" — {reason}" if reason else ""),
                "",
            ]
    else:
        lines += [f"**Abstract.** {prose(_summary_text(article))}", ""]

    keywords = [k for k in (article.get("keywords") or []) if k]
    if keywords:
        lines += [f"**Keywords:** {'; '.join(keywords)}", ""]

    table_md = _table_markdown(cited, labels)
    note = _grounding_note(verification, bool(_full_text_count(cited)))

    if briefing:
        findings = article.get("findings") or []
        if findings:
            lines += ["## What the evidence shows", ""]
            if note:
                lines += [f"*{note}*", ""]
            for n, finding in enumerate(findings, start=1):
                claim, evidence, level = finding_parts(finding)
                if claim:
                    grade = f" *({CERTAINTY_LABELS[level]})*" if level else ""
                    lines.append(f"{n}. **{prose(claim)}**{grade} {prose(evidence)}".rstrip())
                elif evidence:
                    lines.append(f"- {prose(evidence)}")
            lines.append("")
        unknowns = article.get("unknowns") or []
        if unknowns:
            lines += ["## What remains open", ""]
            lines += [f"- {prose(p)}" for p in unknowns]
            lines.append("")
        opened = []
        for raw, why in open_these_items(article):
            if not 1 <= raw <= len(papers):
                continue
            paper = papers[raw - 1]
            ref_num = cite_map.get(raw)
            num = f"[{ref_num}] " if ref_num else ""
            link = f" <{paper.link}>" if paper.link else ""
            opened.append(
                f"- {num}{_short_author(paper)} ({paper.year or 'n.d.'}). "
                f"{_titled(paper.title)}{link}" + (f" — {why}" if why else "")
            )
            if len(opened) == 3:
                break
        if opened:
            lines += ["## Papers to open first", ""] + opened + [""]
    else:
        # Same layout as the HTML: figure after the introduction, box after the
        # first thematic section, key points directly before the conclusions.
        points = _key_points(article)
        key_points_md = (
            "\n".join(
                ["## Key points", ""]
                + ([f"*{note}*", ""] if note else [])
                + [f"- {prose(p)}" for p in points]
            )
            if points
            else ""
        )
        sections = article.get("sections", [])
        box_md = _box_markdown(article, papers, cite_map, flags)
        figure_md = _figure_markdown(cited, labels)
        positions = {1: figure_md, 2: box_md}
        pending = [item for item in (figure_md, box_md) if item]

        for i, section in enumerate(sections, start=1):
            if key_points_md and i == len(sections) and i > 1:
                lines += [key_points_md, ""]
            lines += [f"## {section['heading']}", ""]
            for para in section.get("paragraphs", []):
                lines += [prose(para), ""]
            item = positions.get(i)
            if item and item in pending:
                lines += [item, ""]
                pending.remove(item)
        for item in pending:
            lines += [item, ""]
        if key_points_md and len(sections) <= 1:
            lines += [key_points_md, ""]

    lines += _methods_markdown(
        provenance,
        len(papers),
        len(cited),
        topic,
        n_full_cited=_full_text_count(cited),
        n_retracted=_retracted_count(papers),
    )
    lines += _assessment_markdown(cited, counts, verification, style_report)
    if briefing:
        figure_md = _figure_markdown(cited, labels)
        if figure_md:
            lines += [figure_md, ""]
    if table_md:
        lines += [table_md, ""]

    glossary = [
        e
        for e in (article.get("glossary") or [])
        if isinstance(e, dict) and e.get("term") and e.get("definition")
    ]
    if glossary:
        lines += ["## Glossary", ""]
        lines += [f"- **{e['term']}** — {e['definition']}" for e in glossary]
        lines.append("")

    lines += ["## References", ""]
    for n, paper in enumerate(cited, start=1):
        venue = f" *{paper.venue}*" if paper.venue else ""
        link = f" <{paper.link}>" if paper.link else ""
        cites = f" Cited by {paper.citation_count:,}." if paper.citation_count else ""
        preprint = " (preprint, not peer reviewed)" if paper.is_preprint else ""
        correction = f" ({paper.correction_note})" if paper.correction_note else ""
        lines.append(
            f"{n}. {_reference_authors(paper)} {_titled(paper.title)}{venue} "
            f"({paper.year or 'n.d.'}).{preprint}{correction}{cites}{link}"
        )
    lines.append("")

    lines += ["## Additional information", ""]
    linked = sum(1 for p in cited if p.link)
    model = (provenance or {}).get("model")
    lines += [
        f"- **Data availability.** No new data were generated; {linked} of {len(cited)} "
        "cited records resolve through the reference links.",
        "- **Author contributions.** Drafted by an automated pipeline (articlegen"
        + (f", {model}" if model else "")
        + "); no human author verified the text.",
        "- **Competing interests.** None declared.",
        "- **Peer review.** Not peer reviewed; not a publication of record.",
        "",
        "---",
        "",
        _markdown_disclaimer(topic, article, cited),
        "",
    ]
    return "\n".join(lines)
