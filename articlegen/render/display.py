"""Deterministic display items (Box 1, Table 1, Fig. 1) for HTML and Markdown."""

from __future__ import annotations

import html

from .. import sources
from ..sources import Paper
from .citations import (
    RELEVANCE_LABELS,
    _mark_html,
    _mark_plain,
    _short_author,
    _source_link_html,
)

# Fig. 1 counts study designs only when the metadata actually supports it.
# Without a model label (`Paper.design_label`), `classify_design` reads titles,
# venues and index metadata only, so a pool of terse or badly indexed titles
# collapses into "other" — and a bar
# chart that is 80% "Other" says less than the year histogram it replaced.
DESIGN_FIGURE_MIN_SHARE = 0.5
FIGURE_WIDE_BUCKETS = 6

# The box used to be captioned "Key study", which claims an appraisal nobody in
# this pipeline performs. `curate_sources` picks `most_relevant_index` on topic
# fit alone — there is no quality assessment anywhere — so one draft boxed a
# scoping review as the "Key study" while an adequately powered RCT sat in the
# body. Table 1's "Cited by" column was the only quality-looking number on the
# page (removed in #171) and a busy reader reads it as authority. The caption now
# says what the selection actually is, and the note says what it is not (#102).
_BOX_SELECTION_NOTE = (
    "Selected for closeness to the review question, not for study quality; "
    "no quality appraisal was performed."
)


# --- display-item content -------------------------------------------------
#
# The three display items are the part a model cannot fabricate, so each is
# built from the fetched records. Both renderers need the same *selection* —
# which paper, which fields, which relevance label, which year buckets — and
# differ only in markup. These functions own the selection; the `_html` and
# `_markdown` pairs below own the formatting and nothing else (issue #46).


def _box_parts(article: dict, papers: list[Paper], cite_map: dict[int, int]) -> dict | None:
    """The featured study's content for Box 1, or None if the index is unusable."""
    fs = article.get("featured_study") or {}
    idx = fs.get("source_index")
    if not (isinstance(idx, int) and 1 <= idx <= len(papers)):
        return None
    paper = papers[idx - 1]
    return {
        "paper": paper,
        "reference": cite_map.get(idx),
        # `why` (the old schema's editorial justification) is deliberately not
        # read: the box states what the study did and found, and lets that
        # speak. `limitations` completes the method -> results -> caveat arc.
        "limitations": fs.get("limitations") or "",
        "method": fs.get("method") or "",
        "results": fs.get("results") or "",
    }


def _table_rows(cited: list[Paper], labels: dict[int, str]) -> list[dict]:
    """One row per cited source: the values Table 1 prints, before markup."""
    rows = []
    for n, paper in enumerate(cited, start=1):
        label = labels.get(n)
        # A preprint with no journal shows a blank Source cell, which was the
        # only tell the reader got (#144). Say it instead.
        venue = paper.venue or "—"
        if paper.is_preprint:
            venue = f"{paper.venue} (preprint)" if paper.venue else "Preprint"
        # Should never fire: a retracted record is omitted from what the writer
        # sees. But `_citation_map` accepts any index in range, so a model that
        # invents a source number can still land on one — and a cited retraction
        # printed silently is the failure this issue is about (#242).
        if paper.is_retracted:
            venue = f"Retracted — {paper.venue}" if paper.venue else "Retracted"
        d_label = sources.classify_design(paper)
        design_str = sources.DESIGN_LABELS[d_label]
        rows.append(
            {
                "n": n,
                "paper": paper,
                "study": _short_author(paper),
                "year": paper.year or "n.d.",
                "venue": venue,
                "preprint": bool(paper.is_preprint),
                "retracted": bool(paper.is_retracted),
                "design": design_str,
                "sample": f"{paper.sample_size:,}" if paper.sample_size else "—",
                "registered": paper.registration or "—",
                "funding": "Grant listed" if paper.has_funding_statement else "—",
                "label": label if label in RELEVANCE_LABELS else "",
                "relevance": RELEVANCE_LABELS.get(label, "—") if label else "—",
                "read": "Full text" if paper.full_text else "Abstract",
            }
        )
    return rows


def _year_buckets(years: list[int]) -> list[tuple[str, set[int]]]:
    """One bucket per year, or 5-year bins once there are more than ten distinct years."""
    distinct = sorted(set(years))
    if not distinct:
        return []
    if len(distinct) <= 10:
        return [(str(y), {y}) for y in distinct]
    start = (min(distinct) // 5) * 5
    buckets = []
    while start <= max(distinct):
        members = {y for y in distinct if start <= y < start + 5}
        if members:
            buckets.append((f"{start}–{str(start + 4)[-2:]}", members))
        start += 5
    return buckets


def _figure_series(cited: list[Paper], labels: dict[int, str]) -> dict | None:
    """Fig. 1's data: study design (or year fallback) buckets and relevance tallies.

    Returns None when there is too little to plot. Segmenting is all-or-nothing:
    with any source unlabelled the stack would silently drop it, so the figure
    falls back to a single undifferentiated series.
    """
    if len(cited) < 2:
        return None

    designs = {n: sources.classify_design(p) for n, p in enumerate(cited, start=1)}
    labelled_share = sum(1 for d in designs.values() if d != "other") / len(cited)
    distinct_categories = len({d for d in designs.values() if d})

    if labelled_share > DESIGN_FIGURE_MIN_SHARE and distinct_categories >= 2:
        mode = "design"
        buckets = [
            (sources.DESIGN_LABELS[cat], {n for n, d in designs.items() if d == cat})
            for cat in sources.DESIGN_DISPLAY_ORDER
            if any(d == cat for d in designs.values())
        ]
        segmented = all(labels.get(n) in RELEVANCE_LABELS for n in range(1, len(cited) + 1))
        series = (
            [
                lvl
                for lvl in ("direct", "related", "tangential")
                if any(labels.get(n) == lvl for n in range(1, len(cited) + 1))
            ]
            if segmented
            else ["cited"]
        )
        counts = []
        for _, members in buckets:
            tally = {lvl: 0 for lvl in series}
            for n in members:
                tally[labels[n] if segmented else "cited"] += 1
            counts.append(tally)
        return {
            "buckets": buckets,
            "series": series,
            "counts": counts,
            "segmented": segmented,
            "mode": mode,
        }

    # Year mode fallback
    dated = [(n, p) for n, p in enumerate(cited, start=1) if p.year]
    if len(dated) < 2:
        return None
    year_buckets = _year_buckets([p.year for _, p in dated if p.year is not None])
    if not year_buckets:
        return None

    buckets = [(label, {n for n, p in dated if p.year in y_set}) for label, y_set in year_buckets]
    segmented = all(labels.get(n) in RELEVANCE_LABELS for n, _ in dated)
    series = (
        [
            lvl
            for lvl in ("direct", "related", "tangential")
            if any(labels.get(n) == lvl for n in range(1, len(cited) + 1))
        ]
        if segmented
        else ["cited"]
    )
    counts = []
    for _, members in buckets:
        tally = {lvl: 0 for lvl in series}
        for n in members:
            tally[labels[n] if segmented else "cited"] += 1
        counts.append(tally)
    return {
        "buckets": buckets,
        "series": series,
        "counts": counts,
        "segmented": segmented,
        "mode": "year",
    }


def _design_basis(cited: list[Paper]) -> str:
    """How Table 1 and Fig. 1 got their design labels, as a caption clause."""
    if sources.designs_model_labelled(cited):
        return (
            "Design was classified by a language model from each record's title, "
            "journal, index types and abstract"
        )
    return "Design is inferred from title, journal and index metadata"


def _box_html(
    article: dict,
    papers: list[Paper],
    cite_map: dict[int, int],
    flags: dict[str, str] | None = None,
) -> str:
    """Box 1 — the most relevant source, as a self-contained boxed display item."""
    parts = _box_parts(article, papers, cite_map)
    if not parts:
        return ""
    paper, fs = parts["paper"], parts
    display = parts["reference"]
    ref = f'<sup class="cite"><a href="#ref-{display}">{display}</a></sup>' if display else ""

    # Box 1 is a quotable unit too, and `verify` checks the featured study's
    # method and results along with the rest of the article.
    def field(name: str) -> str:
        return _mark_html(html.escape(fs[name]), flags or {})

    rows = []
    if fs.get("method"):
        rows.append(f'<p><span class="run-in">Method.</span> {field("method")}</p>')
    if fs.get("results"):
        rows.append(f'<p><span class="run-in">Results.</span> {field("results")}</p>')
    if fs.get("limitations"):
        rows.append(f'<p><span class="run-in">Limitations.</span> {field("limitations")}</p>')
    return (
        '<aside class="display box" aria-labelledby="box-1">\n'
        f'<p class="di-caption" id="box-1"><span class="di-label">Box 1 |</span> '
        f"Most relevant source: {html.escape(paper.title)}</p>\n"
        f'<p class="box-cite">{html.escape(_short_author(paper))} ({paper.year or "n.d."})'
        f"{(' · ' + html.escape(paper.venue)) if paper.venue else ''}{ref}"
        f"{_source_link_html(paper)}</p>\n"
        + "\n".join(rows)
        + f'\n<p class="box-note">{html.escape(_BOX_SELECTION_NOTE)}</p>'
        + "\n</aside>"
    )


def _table_html(cited: list[Paper], labels: dict[int, str]) -> str:
    """Table 1 — characteristics of the cited evidence, one row per source."""
    if not cited:
        return ""
    # Always render the Read column to explicitly indicate whether full text or
    # abstract was accessed for every cited paper.
    rows = []
    for row in _table_rows(cited, labels):
        relevance = (
            f'<span class="swatch swatch-{row["label"]}"></span>{row["relevance"]}' if row["label"] else "—"
        )
        rows.append(
            f'<tr><td class="t-num"><a href="#ref-{row["n"]}">{row["n"]}</a></td>'
            f"<td>{html.escape(row['study'])}</td>"
            f'<td class="t-num">{row["year"]}</td>'
            f'<td class="t-venue">{html.escape(row["venue"])}</td>'
            f"<td>{html.escape(row['design'])}</td>"
            f'<td class="t-num">{html.escape(row["sample"])}</td>'
            f'<td class="t-num">{html.escape(row["registered"])}</td>'
            f"<td>{html.escape(row['funding'])}</td>"
            f"<td>{relevance}</td>"
            f"<td>{row['read']}</td></tr>"
        )
    caption = (
        "Characteristics of the cited evidence, read as text from each record; "
        "no quality appraisal was performed. "
        + _design_basis(cited)
        + " (Other where none could be inferred). n is the largest "
        "sample size the abstract states. Registered is a trial registration number "
        "in the abstract or Europe\u00a0PMC record. Funding reads Grant listed where "
        "Europe\u00a0PMC lists a grant; a dash means none listed, not unfunded. Relevance is the "
        "curation label; Read is whether the model saw open-access full text or the "
        "abstract only."
    )
    return (
        '<div class="display table-wrap" aria-labelledby="table-1">\n'
        '<p class="di-caption" id="table-1"><span class="di-label">Table 1 |</span> '
        f"{caption}</p>\n"
        '<div class="table-scroll"><table>\n'
        "<thead><tr><th>Ref.</th><th>Study</th><th>Year</th><th>Source</th>"
        "<th>Design</th><th>n</th><th>Registered</th><th>Funding</th>"
        "<th>Relevance</th><th>Read</th></tr></thead>\n"
        "<tbody>" + "".join(rows) + "</tbody>\n</table></div>\n</div>"
    )


def _rounded_top_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    r = max(0.0, min(r, w / 2, h))
    return (
        f"M{x:.1f},{y + h:.1f} L{x:.1f},{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
        f"L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
        f"L{x + w:.1f},{y + h:.1f} Z"
    )


def _figure_html(cited: list[Paper], labels: dict[int, str]) -> str:
    """Fig. 1 — cited sources by study design (or publication year), segmented by relevance.

    An ordinal one-hue ramp (direct darkest -> background lightest) driven by CSS
    variables, so the figure re-steps itself for the dark theme.
    """
    data = _figure_series(cited, labels)
    if not data:
        return ""
    buckets, series, counts = data["buckets"], data["series"], data["counts"]
    segmented = data["segmented"]
    mode = data.get("mode", "year")

    totals = [sum(t.values()) for t in counts]
    y_max = max(totals)
    step = max(1, -(-y_max // 4))  # at most four ticks
    y_top = step * -(-y_max // step)

    width = 660.0 if len(buckets) <= FIGURE_WIDE_BUCKETS else 860.0
    height = 250.0
    pad_l, pad_r, pad_t, pad_b = 40.0, 12.0, 24.0, 44.0
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    slot = plot_w / len(buckets)
    bar_w = min(46.0, slot * 0.6)

    def y_of(value: float) -> float:
        return pad_t + plot_h - (value / y_top) * plot_h

    if mode == "design":
        aria_label = (
            "Cited sources by study design, segmented by relevance"
            if segmented
            else "Cited sources by study design"
        )
        x_axis_title = "Study design"
    else:
        aria_label = (
            "Cited sources by publication year, segmented by relevance"
            if segmented
            else "Cited sources by publication year"
        )
        x_axis_title = "Year of publication"

    parts = [
        f'<svg class="fig-svg" viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="{aria_label}">'
    ]
    for tick in range(0, y_top + 1, step):
        y = y_of(tick)
        parts.append(
            f'<line class="fig-grid" x1="{pad_l:.1f}" x2="{width - pad_r:.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}"></line>'
            f'<text class="fig-tick" x="{pad_l - 8:.1f}" y="{y + 3.5:.1f}" '
            f'text-anchor="end">{tick}</text>'
        )

    for i, ((label, _), tally) in enumerate(zip(buckets, counts, strict=True)):
        x = pad_l + slot * i + (slot - bar_w) / 2
        cursor = pad_t + plot_h
        topmost = next((lvl for lvl in reversed(series) if tally.get(lvl)), None)
        for lvl in series:
            value = tally.get(lvl, 0)
            if not value:
                continue
            seg_h = (value / y_top) * plot_h
            top = cursor - seg_h
            drawn = max(seg_h - 2, 1.0)  # 2px surface gap between segments
            name = RELEVANCE_LABELS.get(lvl, "Cited sources")
            title = f"<title>{label}: {value} {name.lower()}</title>"
            if lvl == topmost:
                parts.append(
                    f'<path class="fig-seg seg-{lvl}" '
                    f'd="{_rounded_top_path(x, top, bar_w, drawn)}">{title}</path>'
                )
            else:
                parts.append(
                    f'<rect class="fig-seg seg-{lvl}" x="{x:.1f}" y="{top:.1f}" '
                    f'width="{bar_w:.1f}" height="{drawn:.1f}">{title}</rect>'
                )
            cursor = top
        total = sum(tally.values())
        if total:
            parts.append(
                f'<text class="fig-value" x="{x + bar_w / 2:.1f}" '
                f'y="{cursor - 6:.1f}" text-anchor="middle">{total}</text>'
            )
        parts.append(
            f'<text class="fig-tick" x="{x + bar_w / 2:.1f}" '
            f'y="{pad_t + plot_h + 18:.1f}" text-anchor="middle">{html.escape(label)}</text>'
        )

    parts.append(
        f'<line class="fig-axis" x1="{pad_l:.1f}" x2="{width - pad_r:.1f}" '
        f'y1="{pad_t + plot_h:.1f}" y2="{pad_t + plot_h:.1f}"></line>'
    )
    parts.append(
        f'<text class="fig-axis-title" x="{width / 2:.1f}" y="{height - 8:.1f}" '
        f'text-anchor="middle">{x_axis_title}</text>'
    )
    parts.append(
        f'<text class="fig-axis-title" x="{-(pad_t + plot_h / 2):.1f}" y="12" '
        'text-anchor="middle" transform="rotate(-90)">Cited sources</text>'
    )
    parts.append("</svg>")

    legend = ""
    if segmented:
        chips = "".join(
            f'<li><span class="swatch swatch-{lvl}"></span>{RELEVANCE_LABELS[lvl]}</li>' for lvl in series
        )
        legend = f'<ul class="fig-legend">{chips}</ul>'

    if mode == "design":
        caption = "Composition of the evidence base. Cited sources by study design"
        caption += ", segmented by how directly each addresses the review question. " if segmented else ". "
        caption += (
            _design_basis(cited)
            + "; it is not a quality appraisal. Bar labels give the number of sources in "
            "each category; the underlying records are listed in Table 1."
        )
    else:
        caption = "Composition of the evidence base. Cited sources by year of publication"
        caption += ", segmented by how directly each addresses the review question. " if segmented else ". "
        caption += (
            "Bar labels give the number of sources in each period; the underlying records "
            "are listed in Table 1."
        )
    return (
        '<figure class="display figure">\n' + "".join(parts) + f"\n{legend}\n"
        '<figcaption class="di-caption"><span class="di-label">Fig. 1 |</span> '
        f"{caption}</figcaption>\n</figure>"
    )


def _box_markdown(
    article: dict,
    papers: list[Paper],
    cite_map: dict[int, int],
    flags: dict[str, str] | None = None,
) -> str:
    parts = _box_parts(article, papers, cite_map)
    if not parts:
        return ""
    paper = parts["paper"]
    ref = f" [{parts['reference']}]" if parts["reference"] else ""
    out = [
        f"> **Box 1 | Most relevant source: {paper.title}**",
        ">",
        f"> {_short_author(paper)} ({paper.year or 'n.d.'})"
        + (f", {paper.venue}" if paper.venue else "")
        + ref
        + (f" <{paper.link}>" if paper.link else ""),
    ]
    for label in ("method", "results", "limitations"):
        if parts[label]:
            out.append(f"> **{label.capitalize()}.** " + _mark_plain(parts[label], flags or {}))
    out.append(">")
    out.append(f"> _{_BOX_SELECTION_NOTE}_")
    return "\n".join(out)


def _table_markdown(cited: list[Paper], labels: dict[int, str]) -> str:
    if not cited:
        return ""
    rows = [
        "**Table 1 | Characteristics of the cited evidence.**",
        "",
        "| Ref. | Study | Year | Source | Design | n | Registered | Funding | Relevance | Read |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in _table_rows(cited, labels):
        rows.append(
            f"| {row['n']} | {row['study']} | {row['year']} | "
            f"{row['venue']} | {row['design']} | {row['sample']} | {row['registered']} | "
            f"{row['funding']} | {row['relevance']} | {row['read']} |"
        )
    return "\n".join(rows)


def _figure_markdown(cited: list[Paper], labels: dict[int, str]) -> str:
    data = _figure_series(cited, labels)
    if not data:
        return ""
    mode = data.get("mode", "year")
    segmented = data["segmented"]
    axis = "study design" if mode == "design" else "year of publication"
    lines = [
        f"**Fig. 1 | Composition of the evidence base.** Cited sources by {axis}"
        + (", segmented by how directly each addresses the review question." if segmented else "."),
        "",
    ]
    for (label, _), tally in zip(data["buckets"], data["counts"], strict=True):
        total = sum(tally.values())
        detail = ", ".join(f"{v} {RELEVANCE_LABELS.get(k, k).lower()}" for k, v in tally.items() if v)
        lines.append(f"- {label}: {total} ({detail})")
    return "\n".join(lines)
