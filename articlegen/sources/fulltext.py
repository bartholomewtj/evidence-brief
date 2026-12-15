"""Open-access full-text fetching, JATS XML parsing, section-aware excerpts, and fetch ordering."""

from __future__ import annotations

import re
import time

from .. import paperfetch
from . import cache, clients
from .models import DESIGN_ORDER, Paper, SearchFailure, _normalize_doi, paper_design

EUROPE_PMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

# Back-matter sections that cost tokens and ground nothing. Matched against the
# lowercased section title; anything else is kept in document order. Same list
# as paperfetch (PR #37): a volume or page number in a citation must not sit
# in the verification haystack.
_FULLTEXT_SKIP_TITLES = re.compile(
    r"acknowledg|funding|reference|bibliograph|literature cited|supplementar"
    r"|supporting info|abbreviation|author contribution|conflict|competing"
    r"|availability|ethics|consent|orcid|appendix"
)

# Canonical section names. paperfetch writes a "## Results" marker line
# (title case, blank line after) before each one it finds; meta.json lists
# them lowercase under "sections". Unrecognised headings stay in the body
# under the nearest marker. Match that contract even while PR #37 is open.
SECTION_NAMES = (
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusions",
)
_SECTION_MARKER = re.compile(
    r"^## (" + "|".join(n.title() for n in SECTION_NAMES) + r")\s*$",
    re.MULTILINE,
)

# Excerpt picker spends the per-paper budget in this order. "discussion or
# conclusions" is one slot: discussion if the paper has it, otherwise
# conclusions. References are never a slot.
_EXCERPT_SECTION_GROUPS = (
    ("abstract",),
    ("results",),
    ("discussion", "conclusions"),
    ("methods",),
    ("introduction",),
)

# Heading text -> canonical name. Same patterns as paperfetch, matched
# against the whole heading after numbering ("2.", "III", "2 |") and
# trailing punctuation are stripped.
_HEADING_PREFIX = re.compile(r"^\s*(?:(?:\d+(?:\.\d+)*|[ivx]+)[.):|\s]+)?", re.IGNORECASE)
_CANONICAL = [
    ("abstract", re.compile(r"(structured )?abstract")),
    ("introduction", re.compile(r"introduction|background( and (objectives?|aims?))?")),
    (
        "methods",
        re.compile(
            r"((materials?|patients?|subjects?|participants?|study design|experimental|"
            r"design)( and | & |, ))?(methods?|methodology|procedures?)( and materials?)?"
            r"|experimental (procedures?|section)|study design and methods?"
        ),
    ),
    ("results", re.compile(r"results?( and discussion)?|findings|main results")),
    ("discussion", re.compile(r"discussion")),
    ("conclusions", re.compile(r"(summary and )?conclusions?|concluding remarks")),
    (
        "references",
        re.compile(r"references?( and notes| list| cited)?|bibliography|literature cited|works cited"),
    ),
]
_JATS_SEC_TYPES = {
    "intro": "introduction",
    "introduction": "introduction",
    "materials": "methods",
    "methods": "methods",
    "materials|methods": "methods",
    "results": "results",
    "discussion": "discussion",
    "conclusions": "conclusions",
    "conclusion": "conclusions",
}

# A whole-line references heading, with or without a leftover "## " marker
# or numbering. Used to cut the list out of unmarked PDF dumps.
_REFERENCES_HEADING = re.compile(
    r"(?im)^(?:##\s+)?(?:(?:\d+(?:\.\d+)*|[ivx]+)[.):|\s]+)?"
    r"(?:references?(?: and notes| list| cited)?|bibliography|"
    r"literature cited|works cited)\s*$"
)

_CITATION_BRACKETS_RE = re.compile(r"\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]")

# Prompt policy for full text, and simultaneously the verification contract:
# the writer is shown exactly the excerpts this function yields, and verify.py
# checks statistics against exactly the same excerpts. Both sides derive them
# from this one deterministic function so nothing has to be recorded per run —
# and so verification never searches text the writer was not shown, which
# would let a remembered figure pass as grounded.
FULLTEXT_PER_PAPER_CHARS = 12000
FULLTEXT_TOTAL_CHARS = 60000

# Which eligible sources get a deep read, and in what order. The set is the
# same as it always was (direct and related, never tangential); only the order
# changed. Rank order put citation weight ahead of everything (#143), while
# recency-first inside direct stranded landmark older reviews and trials (#166).
# The sort key is now relevance tier -> design weight -> recency -> search rank.
FULLTEXT_RELEVANCE_ORDER = ("direct", "related")

# DOI prefixes / tokens that usually have a legal OA PDF. Used only to
# decide fetch order so a hosted draft spends its short papers budget on
# copies it can actually attach.
_OA_DOI_MARKERS = (
    "10.1371/",  # PLOS
    "10.1186/",  # BMC / SpringerOpen
    "jamanetworkopen",
    "10.3389/",  # Frontiers
    "10.3390/",  # MDPI
    "10.7717/",  # PeerJ
    "10.12688/",  # F1000
    "10.1038/s41467",  # Nature Communications
    "10.1038/s41598",  # Scientific Reports
)


def _jats_text(node) -> str:
    return re.sub(r"\s+", " ", " ".join(node.itertext())).strip()


def _jats_body_text(sec, title_node) -> str:
    """Section text without its own title (the marker line carries that)."""
    if title_node is None:
        return _jats_text(sec)
    pieces = [title_node.tail or ""]
    for child in sec:
        if child is title_node:
            continue
        pieces.append(" ".join(child.itertext()))
        pieces.append(child.tail or "")
    text = (sec.text or "") + " ".join(pieces)
    return re.sub(r"\s+", " ", text).strip()


def _canonical_section(title: str) -> str | None:
    """'2. MATERIALS AND METHODS' -> 'methods'; None when not a standard heading."""
    t = _HEADING_PREFIX.sub("", (title or "").strip().lower())
    t = re.sub(r"\s+", " ", t).strip(" .:;-")
    if not t:
        return None
    for name, pattern in _CANONICAL:
        if pattern.fullmatch(t):
            return name
    return None


def _assemble_sections(segments: list[tuple[str | None, str]]) -> str:
    """[(canonical name or None, body text)] -> text with paperfetch marker lines."""
    parts: list[str] = []
    for name, body in segments:
        body = body.strip()
        if name is None:
            if body:
                parts.append(body)
            continue
        parts.append(f"## {name.title()}\n\n{body}" if body else f"## {name.title()}\n")
    return "\n\n".join(parts).strip() + ("\n" if parts else "")


def _strip_citation_brackets(text: str) -> str:
    """Remove the paper's own bracketed citation numbers.

    They collide with the pipeline's [N] SOURCE-index scheme: a writer reading
    "improves outcomes [ 4 ]" may echo that number as if it were one of ours.
    Every full-text path runs through this, whichever fetcher produced it.
    """
    if not text:
        return ""
    return _CITATION_BRACKETS_RE.sub("", text)


def _parse_fulltext_xml(xml_text: str) -> str:
    """JATS XML -> plain text with paperfetch-style section markers.

    Recognised sections get a ``## Results`` marker line (title case), a blank
    line, then the body without the heading. Back matter and the reference
    list are dropped. Falls back to unmarked body text when the article has
    no recognised <sec> structure. Markup is flattened because verification
    is a substring check over this text.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""
    body = root.find(".//body")
    if body is None:
        return ""

    segments: list[tuple[str | None, str]] = []
    seen: set[str] = set()
    abstract = root.find(".//front//abstract")
    if abstract is not None:
        text = _jats_text(abstract)
        text = re.sub(r"^abstract\s*", "", text, flags=re.IGNORECASE)
        if text:
            segments.append(("abstract", text))
            seen.add("abstract")
    for sec in body.findall("sec"):
        title_node = sec.find("title")
        title = _jats_text(title_node) if title_node is not None else ""
        if title and _FULLTEXT_SKIP_TITLES.search(title.lower()):
            continue
        name = _canonical_section(title) or _JATS_SEC_TYPES.get((sec.get("sec-type") or "").lower())
        if name == "references":
            continue
        if name and name not in seen:
            seen.add(name)
            text = _jats_body_text(sec, title_node)
        else:
            name = None
            text = _jats_text(sec)
        if text:
            segments.append((name, text))
    if not any(name for name, _ in segments):
        plain = "\n\n".join(body_seg for _, body_seg in segments)
        text = plain if plain else _jats_text(body)
    else:
        text = _assemble_sections(segments)
    # The paper's own bracketed citation numbers ("[ 1 ]", "[2, 5]", "[3-7]")
    # collide with the pipeline's [N] SOURCE-index scheme: a writer reading
    # "improves outcomes [ 4 ]" mid-paragraph may echo that number as if it
    # were one of OUR sources. Strip them; the prose keeps its meaning.
    return _strip_citation_brackets(text)


def _drop_references(text: str) -> str:
    """Cut the reference list from unmarked (or leftover) full text."""
    m = _REFERENCES_HEADING.search(text)
    if not m:
        return text
    return text[: m.start()].rstrip()


def _split_marked_sections(text: str) -> dict[str, str] | None:
    """Parse paperfetch-style ``## Results`` markers. None if none found."""
    matches = list(_SECTION_MARKER.finditer(text))
    if not matches:
        return None
    found: dict[str, str] = {}
    for i, m in enumerate(matches):
        name = m.group(1).lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if name not in found:
            found[name] = body
    return found


def _excerpt_from_full_text(text: str, budget: int) -> str:
    """Spend `budget` characters on the sections a briefing actually needs."""
    if not text or budget <= 0:
        return ""
    text = _drop_references(text)
    sections = _split_marked_sections(text)
    if sections is None:
        return text[:budget]
    parts: list[str] = []
    used = 0
    for group in _EXCERPT_SECTION_GROUPS:
        name = next((n for n in group if sections.get(n)), None)
        if name is None:
            continue
        body = sections[name]
        chunk = f"## {name.title()}\n\n{body}"
        extra = 2 if parts else 0
        room = budget - used - extra
        if room <= 0:
            break
        if len(chunk) > room:
            chunk = chunk[:room]
            if not chunk.strip():
                break
        parts.append(chunk)
        used += extra + len(chunk)
        if used >= budget:
            break
    return "\n\n".join(parts)


def full_text_excerpts(papers: list[Paper]) -> dict[int, str]:
    """{1-based index: the full-text excerpt shown to the writer}.

    When the text carries section markers (``## Results``), sections are
    picked in this order: abstract, results, discussion or conclusions,
    methods, introduction, until FULLTEXT_PER_PAPER_CHARS is spent.
    Unmarked text (older paperfetch, no headings) is still a head-slice.
    References never enter. Papers arrive ranked, so when the total budget
    runs out it is the least relevant full texts that are left as
    abstract-only.
    """
    out: dict[int, str] = {}
    used = 0
    for i, p in enumerate(papers, start=1):
        if not p.full_text:
            continue
        room = FULLTEXT_TOTAL_CHARS - used
        if room <= 0:
            break
        excerpt = _excerpt_from_full_text(p.full_text, min(FULLTEXT_PER_PAPER_CHARS, room))
        if not excerpt:
            continue
        out[i] = excerpt
        used += len(excerpt)
    return out


def likely_open_access(paper: Paper) -> bool:
    """True when a full-text fetch is more likely to land than miss."""
    if paper.pmcid and paper.is_open_access:
        return True
    doi = (paper.doi or "").lower()
    return any(marker in doi for marker in _OA_DOI_MARKERS)


def full_text_order(papers: list[Paper], relevance: dict[int, str]) -> list[int]:
    """1-based indices to attempt full text for, best candidate first.

    Direct before related; among those, likely-OA copies before paywalled
    ones; then systematic reviews / meta-analyses, then trials, then other
    designs (DESIGN_ORDER via paper_design); newest first inside a design
    tier; search rank breaks the remaining ties (#166, revising #143). A
    paper with no year sorts as if year 0 — an undated record is not evidence
    of being current. Tangential and unlabelled sources are absent from the
    result: they are never fetched, whether or not the target is met.
    """
    tier = {label: n for n, label in enumerate(FULLTEXT_RELEVANCE_ORDER)}
    design = {label: n for n, label in enumerate(DESIGN_ORDER)}
    ranked = []
    for index, paper in enumerate(papers, start=1):
        label = relevance.get(index)
        if label in tier:
            ranked.append(
                (
                    tier[label],
                    0 if likely_open_access(paper) else 1,
                    design[paper_design(paper)],
                    -(paper.year or 0),
                    index,
                )
            )
    return [index for _, _, _, _, index in sorted(ranked)]


def fetch_full_text(
    paper: Paper,
    use_cache: bool = True,
    log=lambda msg: None,
    timeout: float | None = None,
) -> str:
    """The paper's open-access full text as plain text, or "" when unavailable.

    When the `papers` CLI is available and the paper has a DOI, it is tried
    first. Otherwise falls back to Europe PMC via PMCID.
    Failures are cached briefly, like search refusals, so one dead fetch is
    not retried across a run.
    """
    now = time.time()
    doi = _normalize_doi(paper.doi)
    papers_timeout = paperfetch.DEFAULT_TIMEOUT if timeout is None else timeout
    if doi and paperfetch.available(log):
        key = f"papers:{doi}"
        if use_cache and cache._CACHE_TTL > 0:
            with cache._cache_open():
                entry = cache._fulltext_cache.get(key)
                if entry and entry[0] > now:
                    cached_text = entry[1]
                    cached_status = entry[2] if len(entry) > 2 else ""
                    if cached_text:
                        paper.full_text_via = "papers"
                        return cached_text
                    if cached_status in paperfetch.NOT_OA_STATUSES:
                        paper.full_text_not_oa = True
                        return cached_text
                    # Timeout / transport miss: still try Europe PMC below.
        text, status = paperfetch.fetch_via_papers_with_status(doi, timeout=papers_timeout, log=log)
        text = _strip_citation_brackets(text)
        if status in paperfetch.NOT_OA_STATUSES:
            paper.full_text_not_oa = True
            paper.oa_tried = paperfetch.tried_for(doi)
        if cache._CACHE_TTL > 0:
            ttl = cache._CACHE_TTL if text else cache._CACHE_FAILURE_TTL
            with cache._cache_open():
                cache._fulltext_cache[key] = (now + ttl, text, status)
                cache._save_cache_locked()
        if text:
            paper.full_text_via = "papers"
            paper.full_text_not_oa = False
            return text

    if not (paper.pmcid and paper.is_open_access):
        return ""
    if use_cache and cache._CACHE_TTL > 0:
        with cache._cache_open():
            entry = cache._fulltext_cache.get(paper.pmcid)
            if entry and entry[0] > now:
                if entry[1]:
                    paper.full_text_via = "europe_pmc"
                    paper.full_text_not_oa = False
                return entry[1]
    try:
        resp = clients._get_with_retry(
            EUROPE_PMC_FULLTEXT_URL.format(pmcid=paper.pmcid), params={}, headers={}
        )
        text = _parse_fulltext_xml(resp.text)
    except SearchFailure:
        text = ""
    if cache._CACHE_TTL > 0:
        ttl = cache._CACHE_TTL if text else cache._CACHE_FAILURE_TTL
        with cache._cache_open():
            cache._fulltext_cache[paper.pmcid] = (now + ttl, text, "")
            cache._save_cache_locked()
    if text:
        paper.full_text_via = "europe_pmc"
        paper.full_text_not_oa = False
    return text
