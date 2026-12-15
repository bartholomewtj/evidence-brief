"""Citation numbering, figure flagging, date formatting, and author/metadata helpers."""

from __future__ import annotations

import datetime
import html
import re

from ..sources import Paper

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# The same marker with any space in front of it, so dropping an ungrounded
# citation does not leave that space stranded before the punctuation.
_CITATION_WITH_LEAD_RE = re.compile(r"([ \t]*)\[(\d+(?:\s*,\s*\d+)*)\]")
# A citation marker sitting *before* the sentence punctuation, e.g. "…rest [1]."
_MARKER_BEFORE_PUNCT_RE = re.compile(r"[ \t]*(\[\d+(?:\s*,\s*\d+)*\])[ \t]*([.,;:?!])")
# A marker floated off the word it belongs to — the superscript should hug it.
_SPACE_BEFORE_MARKER_RE = re.compile(r"[ \t]+(\[\d+(?:\s*,\s*\d+)*\])")

RELEVANCE_LABELS = {"direct": "Direct", "related": "Related", "tangential": "Background"}


def _au_date(d: datetime.date | None = None) -> str:
    """Day month year, no leading zero: '24 August 2026'."""
    return (d or datetime.date.today()).strftime("%d %B %Y").lstrip("0")


def _au_datetime(dt: datetime.datetime) -> str:
    """Day month year with 24-hour time: '24 Aug 2026 18:02'."""
    return dt.strftime("%d %b %Y %H:%M").lstrip("0")


# --------------------------------------------------------------------------
# citation plumbing
# --------------------------------------------------------------------------


def _citation_map(article: dict, papers: list[Paper]) -> tuple[list[Paper], dict[int, int]]:
    """Resolve `references` (raw SOURCE indices, in first-citation order) into the
    ordered list of cited papers plus a map {raw SOURCE index -> display number 1..N}.

    The writer cites papers by their fed "SOURCE N" label; we renumber those to a
    clean 1..N sequence so the inline markers match the reference list exactly.
    """
    ordered: list[int] = []
    for raw in article.get("references", []):
        if isinstance(raw, int) and 1 <= raw <= len(papers) and raw not in ordered:
            ordered.append(raw)
    cited = [papers[raw - 1] for raw in ordered]
    mapping = {raw: position for position, raw in enumerate(ordered, start=1)}
    return cited, mapping


def _remap_citations(text: str, mapping: dict[int, int]) -> str:
    """Rewrite raw SOURCE-index markers to display numbers; drop any with no source.

    A dropped marker takes the space in front of it with it. The model does cite
    source numbers it was never given — the marker is then removed, and leaving
    the space behind stranded the sentence's full stop: "…the market ." appeared
    in a shipped article. The leading whitespace is captured rather than matched
    globally so a kept marker's spacing is untouched.
    """

    def replace(match: re.Match) -> str:
        lead, body = match.group(1), match.group(2)
        mapped = [str(mapping[int(n)]) for n in body.split(",") if int(n.strip()) in mapping]
        return f"{lead}[{', '.join(mapped)}]" if mapped else ""

    return _CITATION_WITH_LEAD_RE.sub(replace, text)


def _cited_papers(article: dict, papers: list[Paper]) -> list[Paper]:
    return _citation_map(article, papers)[0]


def _shift_markers_after_punctuation(text: str) -> str:
    """Move `[1].` to `.[1]` — journals set the superscript after the punctuation —
    and close up any space left between a marker and the word it attaches to."""
    return _SPACE_BEFORE_MARKER_RE.sub(r"\1", _MARKER_BEFORE_PUNCT_RE.sub(r"\2\1", text))


def _citation_runs(numbers: list[int]) -> list[tuple[int, int]]:
    """Collapse a sorted number list into (start, end) runs; runs of 3+ become ranges."""
    runs: list[tuple[int, int]] = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], n)
        else:
            runs.append((n, n))
    return runs


def _marker_parts(numbers: list[int], render_number) -> list[str]:
    """Format sorted citation numbers as runs — 1,3–5 — via `render_number(n)`."""
    parts = []
    for start, end in _citation_runs(numbers):
        if end - start >= 2:  # only a run of 3+ earns a range
            parts.append(f"{render_number(start)}–{render_number(end)}")
        elif end != start:
            parts.append(f"{render_number(start)},{render_number(end)}")
        else:
            parts.append(render_number(start))
    return parts


def _link_citations(escaped_text: str, valid_numbers: set[int]) -> str:
    """Turn [1] / [2, 3] markers into Nature-style superscript runs: ^1,3–5."""

    def replace(match: re.Match) -> str:
        raw = [n.strip() for n in match.group(1).split(",")]
        if not all(n.isdigit() and int(n) in valid_numbers for n in raw):
            return match.group(0)
        numbers = sorted({int(n) for n in raw})
        parts = _marker_parts(numbers, lambda n: f'<a href="#ref-{n}">{n}</a>')
        return f'<sup class="cite">{",".join(parts)}</sup>'

    return _CITATION_RE.sub(replace, escaped_text)


def _plain_citations(text: str) -> str:
    """Same run-collapsing for Markdown, where superscripts aren't available: [1,3–5]."""

    def replace(match: re.Match) -> str:
        raw = [n.strip() for n in match.group(1).split(",")]
        if not all(n.isdigit() for n in raw):
            return match.group(0)
        numbers = sorted({int(n) for n in raw})
        return "[" + ",".join(_marker_parts(numbers, str)) + "]"

    return _CITATION_RE.sub(replace, text)


# Figure flags. `verify` knows which numbers it could not ground, but that used
# to reach the reader only as a clause in the Limitations paragraph, thousands
# of words below the number it retracts and with no way to tell which figure it
# meant. Meanwhile the number carried a superscript citation — the strongest
# "this came from that paper" signal on the page. Someone copies the Key points
# into an email; the numbers travel and every qualification stays behind (#92).
#
# So the flag travels with the figure. A dagger is the journal convention for a
# footnote mark and needs no legend to read as "there is a caveat here".
UNVERIFIED_MARK = "†"
MISATTRIBUTED_MARK = "‡"

_MARK_TITLES = {
    UNVERIFIED_MARK: "This figure could not be located in the sources cited for it.",
    MISATTRIBUTED_MARK: "This figure was found only in a source other than the one cited.",
}


def _figure_flags(verification: dict | None) -> dict[str, str]:
    """{figure string -> mark}. Unverified wins if a figure is somehow in both."""
    v = verification or {}
    flags = {f: MISATTRIBUTED_MARK for f in (v.get("misattributed") or [])}
    flags.update({f: UNVERIFIED_MARK for f in (v.get("unverified") or [])})
    return {f: m for f, m in flags.items() if f}


def _flag_pattern(flags: dict[str, str]) -> re.Pattern | None:
    """Match a flagged figure, but never one inside a citation marker.

    The alternation is longest-first so "7,000 lux" is tried before "7,000",
    and the boundaries stop "12%" matching inside "112%" or "0.66" inside
    "0.665". The `cite` branch exists because at the point this runs the
    citation markers are still literal `[12]`, and a flagged figure of "12"
    would otherwise be found inside one.
    """
    if not flags:
        return None
    alts = "|".join(re.escape(f) for f in sorted(flags, key=len, reverse=True))
    return re.compile(
        r"(?P<cite>\[[\d,\s]+\])"
        r"|(?P<fig>(?<![\w.,])(?:" + alts + r")(?![\d,]))"
    )


def _apply_flags(text: str, flags: dict[str, str], render_mark) -> str:
    """Append each flagged figure's mark where the figure occurs."""
    pattern = _flag_pattern(flags)
    if pattern is None:
        return text

    def replace(match: re.Match) -> str:
        if match.group("cite"):
            return match.group(0)
        found = match.group("fig")
        return found + render_mark(flags[found])

    return pattern.sub(replace, text)


def _mark_html(escaped: str, flags: dict[str, str]) -> str:
    return _apply_flags(
        escaped,
        {html.escape(f): m for f, m in flags.items()},
        lambda mark: (
            f'<sup class="flag" title="{_MARK_TITLES[mark]}"><a href="#limitations">{mark}</a></sup>'
        ),
    )


def _mark_plain(text: str, flags: dict[str, str]) -> str:
    return _apply_flags(text, flags, lambda mark: mark)


def _prose(
    text: str,
    cite_map: dict[int, int],
    valid_numbers: set[int],
    flags: dict[str, str] | None = None,
) -> str:
    """Full text pipeline: renumber -> punctuation-first -> escape -> flag -> superscripts.

    Flagging runs *after* escaping (so the inserted markup survives) and
    *before* citation linking (so the only brackets in the string are still the
    literal `[N]` markers `_flag_pattern` knows to skip).
    """
    remapped = _shift_markers_after_punctuation(_remap_citations(text, cite_map))
    escaped = _mark_html(html.escape(remapped), flags or {})
    return _link_citations(escaped, valid_numbers)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

_CLINICAL_HINTS = (
    "clinician",
    "patient",
    "clinical",
    "therapy",
    "treatment",
    "diagnos",
    "schizophreni",
    "depress",
    "disorder",
    "disease",
    "dose",
    "drug",
    "symptom",
    "psychiat",
    "medic",
    "health",
)


def _summary_text(article: dict) -> str:
    """The article's lead paragraph — `answer` on a briefing, `standfirst` on legacy drafts."""
    return article.get("answer") or article.get("abstract") or article.get("standfirst") or ""


def _key_points(article: dict) -> list[str]:
    return article.get("key_points") or article.get("key_takeaways") or []


def _is_clinical(topic: str, article: dict) -> bool:
    blob = (topic + " " + article.get("title", "") + " " + _summary_text(article)).lower()
    return any(h in blob for h in _CLINICAL_HINTS)


def _year_range(papers: list[Paper]) -> str:
    years = [p.year for p in papers if p.year]
    if not years:
        return ""
    lo, hi = min(years), max(years)
    return str(lo) if lo == hi else f"{lo}–{hi}"


# Surname particles stay attached to the surname: "Hans Van Dongen" -> "Van Dongen, H."
_NAME_PARTICLES = {
    "van",
    "von",
    "de",
    "del",
    "della",
    "der",
    "den",
    "di",
    "da",
    "dos",
    "du",
    "la",
    "le",
    "los",
    "ten",
    "ter",
    "bin",
    "ibn",
}

# Words that mark an author as an organisation, not a person — "GBD 2019
# Collaborators" must not become "Collaborators, G." (issue #62). Consortium
# authors are common in exactly the literature this reads: guideline bodies,
# collaborations, working groups.
_CORPORATE_WORDS = {
    "collaborators",
    "collaboration",
    "group",
    "committee",
    "consortium",
    "network",
    "initiative",
    "trialists",
    "investigators",
    "society",
    "association",
    "organization",
    "organisation",
}


def _is_corporate_author(name: str) -> bool:
    """A digit anywhere, or any organisational word, marks a non-personal name."""
    if any(ch.isdigit() for ch in name):
        return True
    tokens = {t.strip(".,()").lower() for t in name.split()}
    return bool(tokens & _CORPORATE_WORDS)


def _format_author(name: str) -> str:
    """`Susanne Diekelmann` -> `Diekelmann, S.` (journal reference form)."""
    name = " ".join(name.split())
    if not name:
        return ""
    # An organisational name passes through whole: inventing initials from it is
    # always wrong, and passing it unchanged is always safe.
    if _is_corporate_author(name):
        return name
    parts = name.split(" ")
    if len(parts) == 1:
        return parts[0]
    split = len(parts) - 1
    while split > 1 and parts[split - 1].lower().strip(".") in _NAME_PARTICLES:
        split -= 1
    surname = " ".join(parts[split:])
    initials = " ".join(f"{p[0].upper()}." for p in parts[:split] if p[:1].isalpha())
    return f"{surname}, {initials}" if initials else surname


def _reference_authors(paper: Paper) -> str:
    """Vancouver/Nature author line: up to three names joined with `&`, then et al."""
    authors = [a.strip() for a in paper.authors if a and a.strip()]
    truncated = bool(authors) and authors[-1].lower().rstrip(".") == "et al"
    if truncated:
        authors = authors[:-1]
    if not authors:
        return "Unknown authors."
    formatted = [_format_author(a) for a in authors]
    if truncated or len(formatted) > 3:
        line = f"{formatted[0]} et al."
    elif len(formatted) == 1:
        line = formatted[0]
    else:
        line = ", ".join(formatted[:-1]) + " & " + formatted[-1]
    # The author line always closes with a stop, so a mononym or a corporate name
    # doesn't run straight into the title.
    return line if line.endswith(".") else line + "."


def _short_author(paper: Paper) -> str:
    """`Diekelmann & Born` / `Xie et al.` — for the table and box citation lines."""
    authors = [a.strip() for a in paper.authors if a and a.strip()]
    truncated = bool(authors) and authors[-1].lower().rstrip(".") == "et al"
    if truncated:
        authors = authors[:-1]
    if not authors:
        return "Unknown authors"
    surnames = [_format_author(a).split(",")[0] for a in authors]
    if truncated or len(surnames) > 2:
        return f"{surnames[0]} et al."
    return " & ".join(surnames)


def _titled(title: str) -> str:
    """Reference titles end in a full stop, per Nature's reference style."""
    title = title.strip()
    return title if title.endswith((".", "?", "!")) else title + "."


def _display_relevance(cite_map: dict[int, int], curation: dict | None) -> dict[int, str]:
    """{display number -> relevance label} for the cited papers only."""
    relevance = (curation or {}).get("relevance") or {}
    return {
        display: relevance[raw] for raw, display in cite_map.items() if relevance.get(raw) in RELEVANCE_LABELS
    }


def _relevance_counts(cite_map: dict[int, int], curation: dict | None) -> dict:
    """Tally direct/related/tangential over the CITED sources only (not all fetched)."""
    labels = _display_relevance(cite_map, curation)
    if not labels:
        return {}
    return {
        level: sum(1 for v in labels.values() if v == level) for level in ("direct", "related", "tangential")
    }


def _source_link_html(paper: Paper) -> str:
    """A ` · doi:10.1038/nrn2762` (or ` · Source`) trailer for a citation line."""
    if not paper.link:
        return ""
    label = f"doi:{paper.doi.removeprefix('https://doi.org/')}" if paper.doi else "Source"
    return f' · <a href="{html.escape(paper.link, quote=True)}">{html.escape(label)}</a>'


def _full_text_count(cited: list[Paper]) -> int:
    """How many cited sources the model read in full.

    Derived from the papers themselves, exactly as Table 1's Read column is, so
    the two cannot disagree. Methods counts what was *fetched* (from
    provenance); every statement about this synthesis's evidence base has to
    count what was fetched *and* cited, which is this. Absent full text this is
    0 and the abstracts-only wording is the truthful one — never assume either
    way, the same no-fallback rule as `databases`.
    """
    return sum(1 for p in cited if getattr(p, "full_text", None))


def _retracted_count(papers: list[Paper]) -> int:
    """How many screened records were withheld from the writer as retracted."""
    return sum(1 for p in papers if getattr(p, "is_retracted", False))


def _same_words(topic: str, *others: str) -> bool:
    """True when `topic` says nothing that one of `others` does not."""

    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower())) - {
            "the",
            "a",
            "an",
            "of",
            "in",
            "on",
            "for",
            "and",
            "to",
            "does",
            "do",
            "is",
            "are",
        }

    have = words(topic)
    return any(have and have <= words(o) for o in others if o)
