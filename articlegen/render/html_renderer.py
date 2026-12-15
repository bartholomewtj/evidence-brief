"""HTML page rendering for briefings, reviews, and the drafts review-queue index."""

from __future__ import annotations

import datetime
import glob
import html
import os
import re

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
    _au_datetime,
    _citation_map,
    _display_relevance,
    _figure_flags,
    _full_text_count,
    _key_points,
    _prose,
    _reference_authors,
    _relevance_counts,
    _retracted_count,
    _same_words,
    _short_author,
    _summary_text,
    _titled,
    _year_range,
)
from .display import _box_html, _figure_html, _table_html
from .methods import (
    _assessment_html,
    _back_matter_html,
    _disclaimer_html,
    _disclosure_banner,
    _glossary_html,
    _grounding_note,
    _methods_html,
    _synthesis_label,
)
from .templates import (
    _CSS,
    _FOOT_SCRIPT,
    _HEAD_SCRIPT,
    _INDEX_TEMPLATE,
    _TEMPLATE,
    _TOOLBAR,
)

_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)


def _review_body_html(
    article: dict,
    papers: list[Paper],
    cite_map: dict[int, int],
    valid_numbers: set[int],
    flags: dict[str, str] | None,
    cited: list[Paper],
    labels: dict[int, str],
    verification: dict | None,
) -> str:
    """Introduction → figure → thematic sections → box → key points → conclusions."""
    sections_html = []
    for section in article.get("sections", []):
        paragraphs = "\n".join(
            f"<p>{_prose(para, cite_map, valid_numbers, flags)}</p>" for para in section.get("paragraphs", [])
        )
        sections_html.append(
            f'<section class="body-section">\n<h2>{html.escape(section["heading"])}</h2>\n'
            f"{paragraphs}\n</section>"
        )

    box = _box_html(article, papers, cite_map, flags)
    figure = _figure_html(cited, labels)

    key_points = "\n".join(
        f"<li>{_prose(point, cite_map, valid_numbers, flags)}</li>" for point in _key_points(article)
    )
    note = _grounding_note(verification, bool(_full_text_count(cited)))
    note_html = f'<p class="key-points-note">{html.escape(note)}</p>\n' if note else ""
    key_points_html = (
        f'<aside class="key-points">\n<h2>Key points</h2>\n{note_html}<ul>\n{key_points}\n</ul>\n</aside>'
        if key_points
        else ""
    )

    body: list[str] = []
    pending = [item for item in (figure, box) if item]
    positions = {1: figure, 2: box}
    for i, section_html in enumerate(sections_html, start=1):
        if key_points_html and i == len(sections_html) and i > 1:
            body.append(key_points_html)
        body.append(section_html)
        item = positions.get(i)
        if item and item in pending:
            body.append(item)
            pending.remove(item)
    body.extend(pending)
    if key_points_html and len(sections_html) <= 1:
        body.append(key_points_html)
    return "\n\n".join(body)


def _certainty_pill(level: str, prefix: str = "") -> str:
    if not level:
        return ""
    slug = level.replace(" ", "-")
    return (
        f' <span class="certainty c-{slug}" title="GRADE-style certainty, '
        f'assessed by the model">{html.escape(prefix + CERTAINTY_LABELS[level])}</span>'
    )


def _briefing_body_html(
    article: dict,
    papers: list[Paper],
    cite_map: dict[int, int],
    valid_numbers: set[int],
    flags: dict[str, str] | None,
    verification: dict | None,
    cited: list[Paper],
) -> str:
    """Findings, unknowns, papers to open. No journal display items.

    A structured finding leads with its claim and carries its own certainty
    grade; a legacy string finding renders as it always did, as plain text.
    """
    note = _grounding_note(verification, bool(_full_text_count(cited)))
    note_html = f'<p class="key-points-note">{html.escape(note)}</p>\n' if note else ""

    items_html = []
    for finding in article.get("findings") or []:
        claim, evidence, level = finding_parts(finding)
        if not (claim or evidence):
            continue
        if claim:
            pill = _certainty_pill(level)
            items_html.append(
                '<li class="finding">'
                f'<p class="finding-claim">{_prose(claim, cite_map, valid_numbers, flags)}'
                f"{pill}</p>"
                + (
                    f'<p class="finding-evidence">{_prose(evidence, cite_map, valid_numbers, flags)}</p>'
                    if evidence
                    else ""
                )
                + "</li>"
            )
        else:
            items_html.append(f"<li>{_prose(evidence, cite_map, valid_numbers, flags)}</li>")
    structured = any(isinstance(f, dict) for f in article.get("findings") or [])
    list_tag = "ol" if structured else "ul"
    findings_html = (
        f'<section class="key-points findings{" structured" if structured else ""}">\n'
        '<h2 id="findings">What the evidence shows</h2>\n'
        f"{note_html}<{list_tag}>\n" + "\n".join(items_html) + f"\n</{list_tag}>\n</section>"
        if items_html
        else ""
    )

    unknowns = "\n".join(
        f"<li>{_prose(item, cite_map, valid_numbers, flags)}</li>" for item in (article.get("unknowns") or [])
    )
    unknowns_html = (
        '<section class="key-points unknowns">\n<h2>What remains open</h2>\n'
        f"<ul>\n{unknowns}\n</ul>\n</section>"
        if unknowns
        else ""
    )

    items = []
    for raw, why in open_these_items(article):
        if not 1 <= raw <= len(papers):
            continue
        paper = papers[raw - 1]
        n = cite_map.get(raw)
        num = f'<a class="paper-num" href="#ref-{n}">{n}</a>' if n else ""
        title = html.escape(_titled(paper.title))
        title_html = f'<a href="{html.escape(paper.link, quote=True)}">{title}</a>' if paper.link else title
        venue = f" · {html.escape(paper.venue)}" if paper.venue else ""
        why_html = f'<p class="paper-why">{html.escape(why)}</p>' if why else ""
        items.append(
            f'<li>{num}<div><p class="paper-title">{title_html}</p>'
            f'<p class="paper-meta">{html.escape(_short_author(paper))} '
            f"({paper.year or 'n.d.'}){venue}</p>{why_html}</div></li>"
        )
        if len(items) == 3:
            break
    open_html = (
        '<section class="key-points open-these">\n<h2>Papers to open first</h2>\n'
        f'<ol class="paper-list">\n{"".join(items)}\n</ol>\n</section>'
        if items
        else ""
    )
    return "\n\n".join(p for p in (findings_html, unknowns_html, open_html) if p)


def _briefing_lead_html(
    article: dict,
    topic: str,
    cite_map: dict[int, int],
    valid_numbers: set[int],
    flags: dict[str, str] | None,
) -> str:
    """Question, then the answer with its verdict sentence set in bold and the
    overall certainty under it."""
    parts = []
    if article.get("question"):
        parts.append(
            '<p class="question"><span class="run-in-head">Question</span>'
            f"{_prose(article['question'], cite_map, valid_numbers, flags)}</p>"
        )
    verdict, rest = split_verdict(_summary_text(article))
    level, reason = overall_certainty(article)
    body = f'<strong class="verdict">{_prose(verdict, cite_map, valid_numbers, flags)}</strong>'
    if rest:
        body += " " + _prose(rest, cite_map, valid_numbers, flags)
    certainty = ""
    if level:
        certainty = (
            '<p class="certainty-row">'
            f"{_certainty_pill(level).strip()}"
            + (f' <span class="certainty-reason">{html.escape(reason)}</span>' if reason else "")
            + "</p>"
        )
    parts.append(
        '<section class="answer">\n<p class="answer-label">Answer</p>\n'
        f'<p class="answer-text">{body}</p>\n{certainty}\n</section>'
    )
    return "\n".join(parts)


def render_article(
    article: dict,
    papers: list[Paper],
    topic: str,
    curation: dict | None = None,
    verification: dict | None = None,
    provenance: dict | None = None,
    style_report: dict | None = None,
    standalone: bool = True,
) -> str:
    """Render the article as one self-contained HTML page.

    `standalone=False` drops the three scripted parts — the theme-restoring
    head script, the Share/Copy/Theme toolbar, and the script that backs it.
    Two reasons, and they point the same way.

    *Security.* The web app shows the article in an iframe, and until this
    existed that iframe ran same-origin with the visitor's API key in
    localStorage. It is fed model-written HTML, and worse, `#read=` and `#p=`
    links let anyone hand a visitor a page of their choosing. A `sandbox`
    attribute fixes that, but a sandbox without `allow-scripts` would leave the
    toolbar's buttons present and dead. Removing them is what makes the sandbox
    free (issue #100).

    *Duplication.* The app already has a sticky action bar with Share, Copy link
    and a theme toggle, so in that context the in-article toolbar was a second
    copy of controls the page around it already provides.

    A file written to `drafts/` is opened directly in a browser with no app
    around it, so it keeps all three.
    """
    cited, cite_map = _citation_map(article, papers)
    valid_numbers = set(range(1, len(cited) + 1))
    labels = _display_relevance(cite_map, curation)
    counts = _relevance_counts(cite_map, curation)
    flags = _figure_flags(verification)
    table = _table_html(cited, labels)
    briefing = is_briefing(article)

    if briefing:
        body_html = _briefing_body_html(article, papers, cite_map, valid_numbers, flags, verification, cited)
        article_type = "Evidence briefing"
        summary_label = "Answer"
    else:
        body_html = _review_body_html(
            article, papers, cite_map, valid_numbers, flags, cited, labels, verification
        )
        article_type = "Evidence Review"
        summary_label = "Abstract"

    question_html = ""
    if article.get("question"):
        question_html = (
            '<p class="question"><span class="run-in-head">Question</span>'
            f"{_prose(article['question'], cite_map, valid_numbers, flags)}</p>"
        )

    keywords = [k for k in (article.get("keywords") or []) if k]
    keywords_html = (
        '<p class="keywords"><span class="meta-label">Keywords</span> '
        + "; ".join(html.escape(k) for k in keywords)
        + "</p>"
        if keywords
        else ""
    )

    if briefing:
        # Keywords are index terms, not reading: they sit under the body rather
        # than between the answer and the evidence.
        lead_html = _briefing_lead_html(article, topic, cite_map, valid_numbers, flags)
        if keywords_html:
            body_html += "\n\n" + keywords_html.replace(
                'class="keywords"', 'class="keywords keywords-end"', 1
            )
        # Fig. 1 is referenced by the evidence assessment on both shapes; the
        # briefing used to cite it without ever drawing it.
        table = "\n\n".join(p for p in (_figure_html(cited, labels), table) if p)
    else:
        lead_html = (
            f"{question_html}\n"
            '<div class="abstract">\n'
            f'<p><span class="run-in-head">{html.escape(summary_label)}</span>'
            f"{_prose(_summary_text(article), cite_map, valid_numbers, flags)}</p>\n"
            "</div>\n" + keywords_html
        )

    # The subject is what the reader typed. A briefing's question restates it,
    # usually word for word, so the line only earns its place when they differ.
    subject_html = f'<p class="subject-line"><span class="meta-label">Subject</span>{html.escape(topic)}</p>'
    if briefing and _same_words(topic, article.get("question") or "", article.get("title") or ""):
        subject_html = ""

    refs_html = []
    for n, paper in enumerate(cited, start=1):
        title = html.escape(_titled(paper.title))
        title_html = f'<a href="{html.escape(paper.link, quote=True)}">{title}</a>' if paper.link else title
        venue = f" <em>{html.escape(paper.venue)}</em>" if paper.venue else ""
        cites = (
            f' <span class="ref-cites">Cited by {paper.citation_count:,}</span>'
            if paper.citation_count
            else ""
        )
        preprint = " (preprint, not peer reviewed)" if paper.is_preprint else ""
        correction = f" ({paper.correction_note})" if paper.correction_note else ""
        refs_html.append(
            f'<li id="ref-{n}"><span class="ref-authors">{html.escape(_reference_authors(paper))}</span> '
            f"{title_html}{venue} ({paper.year or 'n.d.'}).{preprint}{correction}{cites}</li>"
        )

    span = _year_range(cited)
    # The run's date, when the manifest carries one, so a page rendered again
    # later still says when it was generated; Methods uses the same rule.
    meta_bits = [
        f"Generated {(provenance or {}).get('date') or _au_date()}",
        f"{len(cited)} sources cited" + (f", {span}" if span else ""),
        _synthesis_label(cited),
    ]
    # The disclosure banner directly above already says it at full contrast;
    # the briefing does not need it a second time in grey.
    if not briefing:
        meta_bits.append("Not peer reviewed")

    # Format first, THEN inject the stylesheet: the CSS is full of braces that
    # str.format would try to read as fields.
    return _TEMPLATE.format(
        page_title=html.escape(article["title"]),
        title=html.escape(article["title"]),
        subject_line=subject_html,
        meta_line=" &middot; ".join(html.escape(b) for b in meta_bits),
        article_type=html.escape(article_type),
        lead=lead_html,
        body=body_html,
        methods=_methods_html(
            provenance,
            len(papers),
            len(cited),
            topic,
            n_full_cited=_full_text_count(cited),
            n_retracted=_retracted_count(papers),
        ),
        assessment=_assessment_html(cited, counts, verification, style_report),
        table=table,
        glossary=_glossary_html(article),
        references="\n".join(refs_html),
        additional=_back_matter_html(cited, topic, article, provenance),
        disclaimer=_disclaimer_html(topic, article, cited),
        disclosure_banner=html.escape(_disclosure_banner(cited)),
        head_script=_HEAD_SCRIPT if standalone else "",
        reader_nav=(
            '<nav class="reader-nav" aria-label="In this briefing">'
            + ('<a href="#findings">Findings</a>' if 'id="findings"' in body_html else "")
            + '<a href="#methods">Methods</a><a href="#references">References</a></nav>'
        ),
        toolbar=_TOOLBAR if standalone else "",
        foot_script=_FOOT_SCRIPT if standalone else "",
    ).replace("__STYLE__", _CSS)


def _draft_title(html_path: str) -> str:
    try:
        with open(html_path, encoding="utf-8", errors="replace") as f:
            match = _TITLE_RE.search(f.read())
        if match:
            return html.unescape(match.group(1).strip())
    except Exception:
        pass
    return os.path.basename(html_path)


def build_index(drafts_dir: str) -> str:
    """Scan a drafts folder and write drafts/index.html listing every draft, newest first."""
    html_files = [
        p for p in glob.glob(os.path.join(drafts_dir, "*.html")) if os.path.basename(p) != "index.html"
    ]
    html_files.sort(key=os.path.getmtime, reverse=True)

    items = []
    for path in html_files:
        name = os.path.basename(path)
        title = html.escape(_draft_title(path))
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(path))
        md_name = name[:-5] + ".md"
        md_link = (
            f' · <a href="{html.escape(md_name, quote=True)}">markdown</a>'
            if os.path.exists(os.path.join(drafts_dir, md_name))
            else ""
        )
        items.append(
            f'<li><a href="{html.escape(name, quote=True)}">{title}</a>'
            f'<div class="meta">{_au_datetime(mtime)} · '
            f'<a href="{html.escape(name, quote=True)}">open</a>{md_link}</div></li>'
        )

    body = "\n    ".join(items) if items else '<li class="empty">No drafts yet.</li>'
    index_html = _INDEX_TEMPLATE.format(count=len(html_files), items=body)
    index_path = os.path.join(drafts_dir, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)
    return index_path
