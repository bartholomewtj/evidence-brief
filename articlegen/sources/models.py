"""Paper data model, identifier/text normalization, and study-design classification."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields

# How each source is named in an article's Methods section. Keyed by the
# `source` value gather_evidence records in its outcomes.
DATABASE_NAMES = {
    "semantic_scholar": "Semantic Scholar Graph API",
    "openalex": "OpenAlex",
    "europe_pmc": "Europe PMC",
    "arxiv": "arXiv",
    "pubmed": "PubMed",
}

# Inline formatting tags the publishers' JATS leaves in a title. Named
# explicitly rather than matched as `<[^>]+>` (what `_strip_markup` does to
# abstracts): a real title like "Outcomes in adults aged <65 versus >80 years"
# contains a substring a generic tag pattern would eat whole, taking the visible
# text with it. Every tag listed here is character-level, so removing it never
# joins two words.
_TITLE_MARKUP_RE = re.compile(
    r"</?(?:scp|sc|i|b|u|em|strong|italic|bold|underline|monospace|sub|sup|span)\b[^>]*>",
    re.IGNORECASE,
)


def _strip_title_markup(title: str) -> str:
    """Remove publisher markup from a title, leaving the visible text intact.

    OpenAlex returns JATS tags inline ("The <scp>N-PACT</scp> team"), which
    reached Table 1, the reference list and the writer's prompt verbatim — and
    defeated dedupe, because `_normalize_title` kept "scp" as a word and the
    tagged and untagged copies of one paper no longer matched (issue #140).

    The tag goes without a replacement space, then whitespace is collapsed and
    the gaps the tags leave beside brackets and punctuation are closed, so
    "( N-PACT ):" reads "(N-PACT):" whichever way the publisher spaced it.
    """
    text = _TITLE_MARKUP_RE.sub("", title)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]:;,.])", r"\1", text)
    return text


def _strip_markup(text: str) -> str:
    """Europe PMC abstracts arrive with embedded HTML (<h4>, <i>, <p>...).

    verify.py checks statistics by substring presence in these abstracts, so
    markup left in place would hide a figure that sits next to a tag.
    """
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def _collapse(text: str) -> str:
    """Whitespace-collapse a field. arXiv wraps abstracts and titles at column 80.

    Same reason `_strip_markup` exists: `verify.py` checks a statistic by
    substring presence, so a figure split across a line break would be reported
    unverifiable.
    """
    return re.sub(r"\s+", " ", text).strip()


_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def _normalize_doi(doi: str) -> str:
    """One spelling for a DOI, so two records of one paper share a merge key.

    The four search sources spell the same DOI three ways — OpenAlex returns
    the resolver URL, Semantic Scholar returns mixed case, Europe PMC returns
    it bare — which is how one paper reached the reference list twice (#139).
    DOI prefixes and suffixes are case-insensitive for lookup, so lowercasing
    is safe.

    Anything that is not a DOI returns "" rather than itself: a junk value
    ("n/a", "unknown") repeated across two unrelated records would otherwise
    become a merge key and collapse two real papers into one.
    """
    text = _DOI_PREFIX_RE.sub("", (doi or "").strip()).strip()
    text = text.rstrip(".,;").lower()
    return text if text.startswith("10.") else ""


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


# DOI prefixes owned by preprint servers. A prefix belongs to one registrant, so
# matching one is an identity check rather than a guess — which is what makes
# this safe as a fallback for the sources that publish no type metadata.
#
# 10.1101 needs the extra digit. Cold Spring Harbor Laboratory Press registered
# that prefix and uses it for BOTH bioRxiv/medRxiv postings (10.1101/2024.03.01.
# 583912, or an older bare 10.1101/123456) and its peer-reviewed journals
# (10.1101/gr.*, 10.1101/gad.*, 10.1101/cshperspect.*). A bare `10.1101` check
# would print "not peer reviewed" under every Genome Research paper — a false
# flag is a wrong warning printed in the article, which is worse than a miss.
_PREPRINT_DOI_RES = (
    re.compile(r"^10\.21203/"),  # Research Square
    re.compile(r"^10\.1101/\d"),  # bioRxiv / medRxiv (digit, not a journal code)
    re.compile(r"^10\.48550/arxiv\."),  # arXiv's own registered DOIs
)

_PREPRINT_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/", re.IGNORECASE)


def _looks_like_preprint(doi: str, url: str) -> bool:
    """True when the identifier itself says the record is a preprint posting.

    The fallback for sources that return no usable type metadata (issue #144).
    Identifier-only on purpose: a title or an abstract can say anything, and a
    venue string arrives too inconsistently to key a printed claim on.
    """
    normalised = _normalize_doi(doi)
    if normalised and any(rx.match(normalised) for rx in _PREPRINT_DOI_RES):
        return True
    return bool(url and _PREPRINT_URL_RE.search(url))


def _clean_types(raw) -> tuple[str, ...]:
    """API document-type metadata as a tuple of lowercase strings.

    The three sources disagree on shape: Semantic Scholar sends a list, OpenAlex
    a single string, Europe PMC one string holding a delimited list. Normalising
    here keeps `paper_design` from knowing which API a paper came from.
    """
    if not raw:
        return ()
    items = [raw] if isinstance(raw, str) else list(raw)
    out = []
    for elem in items:
        if not elem or not isinstance(elem, str):
            continue
        for piece in re.split(r"[;,]", elem):
            cleaned = piece.strip().lower()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return tuple(out)


# ---------------------------------------------------------------- table facts
#
# Three deterministic reads off an abstract or a source's own metadata, never
# an appraisal (#244): sample size, trial registration, and (Europe PMC only)
# whether a funding statement was declared. No model call, no GRADE, no risk
# of bias, no quality score — these are text, read as text.

# Journals group thousands with a comma *and* with a space — a plain space,
# a no-break space (U+00A0), a thin space (U+2009), or a narrow no-break
# space (U+202F) — "28 431 unique participants" is a real abstract in the
# corpus.
_COUNT = r"\d{1,3}(?:[,\u00a0\u2009\u202f ]\d{3})+|\d+"

# People, and the events that stand for them, as reported in ED/clinical
# research. Plural only — that is how a sample size is stated. "records" is
# deliberately absent: a systematic review's "7732 non-duplicate records
# identified through literature search" is a search-hit count, not a sample
# size, and that exact phrasing is in the corpus (#244).
_PARTICIPANT_NOUNS = (
    "participants|patients|outpatients|inpatients|subjects|adults|children|"
    "adolescents|infants|neonates|women|men|individuals|people|persons|"
    "respondents|volunteers|veterans|students|nurses|clinicians|physicians|"
    "caregivers|families|cases|admissions|presentations|attendances|visits|"
    "encounters|episodes"
)

# Candidate A: "n = 123" / "N=3,671". The `n` must not be preceded by a letter
# or digit, so "ES = 1.28" and "HRSD(17)>or=14" cannot match.
_SAMPLE_EQ_RE = re.compile(rf"(?<![A-Za-z0-9])[Nn]\s*=\s*({_COUNT})")

# Candidate B: "123 participants" / "28 431 unique participants". Up to two
# plain word tokens (no digits, no commas) between the count and the noun, so
# "7 longitudinal studies, with 28 431 unique participants" cannot bind the
# `7` to `participants`.
_SAMPLE_NOUN_RE = re.compile(
    rf"({_COUNT})(?:\s+[A-Za-z][A-Za-z-]*){{0,2}}\s+(?:{_PARTICIPANT_NOUNS})\b",
    re.IGNORECASE,
)

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_DATE_LEAD_RE = re.compile(
    rf"(?:in|during|since|from|until|through|by|after|before|between|and|to|"
    rf"{_MONTHS})\s*$",
    re.IGNORECASE,
)
_RATE_LEAD_RE = re.compile(r"\d+\s+in\s*$", re.IGNORECASE)
_PAGE_LEAD_RE = re.compile(r"(?:pp?\.|pages?)\s*$", re.IGNORECASE)


def _strip_grouping(text: str) -> int:
    return int(re.sub(r"[,\u00a0\u2009\u202f ]", "", text))


def sample_size(abstract: str) -> int | None:
    """The largest number in `abstract` stated as a sample size, or None.

    Candidates come from "n = 123" and "123 participants" (and similar
    nouns); each is rejected by name before being counted (issue #244) —
    never a grade, just a deterministic text read. Rejections, each a real
    string from the corpus:

    1. A `%` follows immediately — "36.8%" is a rate, not a count.
    2. A `.` plus digit follows — the "1" of "1.46" (an effect size).
    3. Preceded by "<number> in " — "1 in 5 people" is a rate.
    4. Sits in a numeric range or page span — "0.91-2.01", "123-130",
       "200-300 mmHg" — a `-`/`–` with a digit on either side.
    5. Preceded by "p." / "pp." / "page(s)" — a page number.
    6. Looks like a year (1500-2100) preceded by a date word or month name —
       "up to August 2018", "from 2015 to 2019". Only applied to the "n = …"
       pattern: a count bound to a participant noun ("1500 participants") is
       already disambiguated by that noun, so a real trial's "up to 1500
       participants" is not rejected as a year (#244, the PENFUP trap).
    7. Value < 1 or > 10,000,000 — outside any real sample size.
    """
    if not abstract:
        return None
    candidates: list[tuple[int, int, str, bool]] = []  # (start, end, raw, noun_bound)
    for rx, noun_bound in ((_SAMPLE_EQ_RE, False), (_SAMPLE_NOUN_RE, True)):
        for m in rx.finditer(abstract):
            candidates.append((m.start(1), m.end(1), m.group(1), noun_bound))

    survivors: list[int] = []
    for start, end, raw, noun_bound in candidates:
        before = abstract[:start]
        after = abstract[end:]
        if after[:1] == "%":
            continue
        if re.match(r"\.\d", after):
            continue
        if _RATE_LEAD_RE.search(before):
            continue
        if re.match(r"\s*[-–]\s*\d", after) or re.search(r"\d\s*[-–]\s*$", before):
            continue
        if _PAGE_LEAD_RE.search(before):
            continue
        try:
            value = _strip_grouping(raw)
        except ValueError:
            continue
        if not noun_bound and 1500 <= value <= 2100 and _DATE_LEAD_RE.search(before):
            continue
        if value < 1 or value > 10_000_000:
            continue
        survivors.append(value)

    return max(survivors) if survivors else None


# Bounded digit counts on purpose: an unbounded `ISRCTN\d+` would swallow a
# run-on number, and a bounded pattern that misses one record is cheaper than
# a printed id that is wrong.
_REGISTRATION_RE = re.compile(r"\b(NCT\d{8}|ACTRN\d{14}|ISRCTN\d{6,8})\b", re.IGNORECASE)


def registration_id(text: str) -> str:
    """The first trial registration id in `text`, uppercased, or ""."""
    if not text:
        return ""
    m = _REGISTRATION_RE.search(text)
    return m.group(1).upper() if m else ""


@dataclass
class Paper:
    title: str
    abstract: str
    year: int | None = None
    authors: list[str] = field(default_factory=list)
    venue: str = ""
    citation_count: int = 0
    url: str = ""
    doi: str = ""
    source: str = ""  # which API it came from
    # Full-text plumbing (issue: expand grounding beyond abstracts). `pmcid`
    # and `is_open_access` come from the Europe PMC search response; only a
    # paper with both can have its full text fetched. `full_text` is filled by
    # `fetch_full_text` later in the pipeline, never by search.
    pmcid: str = ""
    is_open_access: bool = False
    full_text: str = ""
    # Which fetcher produced `full_text` ("papers" or "europe_pmc"). Set by
    # fetch_full_text; not populated by search or dedupe.
    full_text_via: str = ""
    # True when `papers` reported a not-OA status (`no_oa` from `paperfetch-oa`,
    # #173, or a queued-library status from a local `papers` CLI). The pipeline
    # tallies that as no-open-access, not as "OA but returned no text" (#191).
    full_text_not_oa: bool = False
    # Resolvers `papers` listed as tried when the status was not-OA. Passed
    # through to `papers queue --tried` so the pickup row is not blank.
    oa_tried: str = ""
    is_preprint: bool = False
    # Document type as the API reported it, lowercased, e.g. ("journal article",
    # "randomized controlled trial"). Fed to `paper_design` for the full-text
    # order and nothing else — it is never printed, so a source that reports
    # nothing costs nothing. Empty for arXiv, which has no such field.
    publication_types: tuple[str, ...] = ()
    # OpenAlex's `is_retracted`, or a DOI lookup for records from another
    # source (#242). A retracted record is kept in the pool and in the screened
    # count — it was screened — but `writer._writer_context` omits it from what
    # the model sees, so it cannot be cited.
    is_retracted: bool = False
    # Display text for a Crossref correction relation ("Corrected",
    # "Expression of concern"), or "" for the usual case. A note on the
    # reference list entry, never a reason to exclude anything.
    correction_note: str = ""
    # Three facts read off the abstract or the source's own metadata, never
    # judged (#244). They are printed in Table 1 as facts, not as a grade —
    # there is no appraisal anywhere in this pipeline and these do not add one.
    # Largest sample size stated in the abstract, or None when it states none.
    sample_size: int | None = None
    # Trial registration id as printed ("NCT02565745"), or "".
    registration: str = ""
    # True only when Europe PMC's record carries a non-empty grantsList.
    # False means "no grant listed there", never "unfunded" — every other
    # source leaves it False because no other source reports funding at all.
    has_funding_statement: bool = False
    # Study design as a language model classified it from the title, venue,
    # index types and abstract (`writer.label_designs`), one of
    # DESIGN_DISPLAY_ORDER, or "" when no model labelled it. `classify_design`
    # prefers it over the metadata regex, which was right on 40% of the eval
    # pools' papers against 92-94% for a cheap model (experiments/JEV_REPORT.md).
    design_label: str = ""

    def __post_init__(self) -> None:
        # The one place a title is cleaned. Four search functions build Papers
        # and a fifth would be added without remembering to call this, so the
        # cleaning belongs to the object rather than to each parse site.
        self.title = _strip_title_markup(self.title)
        # The identifier fallback lives here for the same reason the title clean
        # does: one choke point, so a fifth search source inherits it. A parser
        # that already knows from the API's type metadata sets the flag True
        # before construction, and this never clears it.
        if not self.is_preprint:
            self.is_preprint = _looks_like_preprint(self.doi, self.url)
        # Same choke point: a fifth search source inherits the sample-size and
        # registration reads without anyone remembering to call them (#244).
        # Only fill what is still empty, so a parser that already knows more
        # (Europe PMC's registration read, below) wins.
        if self.sample_size is None:
            self.sample_size = sample_size(self.abstract)
        if not self.registration:
            self.registration = registration_id(f"{self.title} {self.abstract}")

    @property
    def author_line(self) -> str:
        if not self.authors:
            return "Unknown authors"
        if len(self.authors) > 3:
            return f"{self.authors[0]} et al."
        return ", ".join(self.authors)

    @property
    def link(self) -> str:
        if self.doi:
            doi = self.doi.removeprefix("https://doi.org/")
            return f"https://doi.org/{doi}"
        return self.url

    def to_dict(self) -> dict:
        """Plain JSON-ready dict of every field, for the run manifest."""
        out = asdict(self)
        out["publication_types"] = list(self.publication_types)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Paper:
        """Rebuild a Paper from `to_dict` output.

        Unknown keys are ignored so a manifest written by a later version still
        loads; a missing key falls back to the field default.
        """
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs["publication_types"] = tuple(kwargs.get("publication_types") or ())
        return cls(**kwargs)


class SearchFailure(Exception):
    """A scholarly API did not answer. Distinct from answering with nothing.

    These used to be indistinguishable: every failure collapsed to an empty
    list, so a rate-limited or blocked API produced "no papers found for this
    topic" — blaming the user's topic for an infrastructure problem, with
    nothing in the message to suggest retrying.
    """

    retry_later: bool = True


def _merge_duplicate(kept: Paper, dup: Paper) -> None:
    """Fold a duplicate record's metadata into the copy already collected.

    The kept copy's *identity* is never swapped, only enriched. First-seen has
    to win: arXiv is queried last precisely so a preprint loses to the
    published version, and a preprint that happened to carry more metadata
    would otherwise take its place in the reference list.

    The preprint flag is never OR'd across a merge for the same reason: arXiv
    losing to a published version must not relabel that published version as
    a preprint. The flag is only updated if adopting the duplicate's identifier
    reveals the only identifier we now hold is a preprint one.

    Retraction is the opposite rule. Unlike `is_preprint`, `is_retracted` IS
    OR'd across a merge: a preprint and its published version are two
    documents and the flag distinguishes them, but a retraction is a fact
    about the one work both records describe, so whichever copy carries it,
    the kept record is retracted.

    The abstract is filled only when the kept copy has none. `verify.py`
    checks statistics against the abstract shown to the writer, so pulling a
    different source's wording in under a record identified by the first
    source's title and venue would quietly change what a figure is checked
    against. Every parser already drops records without an abstract, so this
    branch is a guard, not a common path.
    """
    if dup.pmcid and not kept.pmcid:
        kept.pmcid, kept.is_open_access = dup.pmcid, dup.is_open_access
    elif dup.pmcid and dup.pmcid == kept.pmcid:
        # Same PMC copy. A record that carries the PMCID without the flag
        # (PubMed when its metadata lookup failed) must not hide that the
        # other source found it open access.
        kept.is_open_access = kept.is_open_access or dup.is_open_access
    if dup.abstract and not kept.abstract:
        kept.abstract = dup.abstract
    if dup.citation_count > kept.citation_count:
        kept.citation_count = dup.citation_count
    if kept.year is None and dup.year is not None:
        kept.year = dup.year
    if dup.doi and not kept.doi:
        kept.doi = dup.doi
        # Adopting an identifier adopts what it says about the record: if the
        # only DOI we now hold is a preprint-server one, that is what the
        # reference link points at.
        kept.is_preprint = kept.is_preprint or _looks_like_preprint(kept.doi, "")
    if dup.authors and not kept.authors:
        kept.authors = dup.authors
    if dup.venue and not kept.venue:
        kept.venue = dup.venue
    if dup.url and not kept.url:
        kept.url = dup.url
        kept.is_preprint = kept.is_preprint or _looks_like_preprint("", kept.url)
    if dup.publication_types and not kept.publication_types:
        kept.publication_types = dup.publication_types
    kept.is_retracted = kept.is_retracted or dup.is_retracted
    if dup.correction_note and not kept.correction_note:
        kept.correction_note = dup.correction_note
    if dup.sample_size is not None and kept.sample_size is None:
        kept.sample_size = dup.sample_size
    if dup.registration and not kept.registration:
        kept.registration = dup.registration
    # OR'd across the merge, for the same reason `is_retracted` is: a grant is
    # a fact about the one work both records describe, and only the Europe PMC
    # copy can ever carry it.
    kept.has_funding_statement = kept.has_funding_statement or dup.has_funding_statement


# ---------------------------------------------------------------- study design

# Which study designs earn one of the five deep reads, best first. Not a quality
# score — nothing here appraises a study. It answers a narrower question: which
# paper repays 12,000 characters of reading? A systematic review carries the
# appraised evidence base, a trial carries the primary result, and a cross-
# sectional survey mostly restates its own abstract (#166).
DESIGN_ORDER = ("synthesis", "trial", "other")

DESIGN_DISPLAY_ORDER = (
    "synthesis",
    "trial",
    "observational",
    "qualitative",
    "case",
    "scoping",
    "narrative",
    "consensus",
    "other",
)
DESIGN_LABELS = {
    "synthesis": "Reviews",
    "trial": "Trials",
    "observational": "Observational",
    "qualitative": "Qualitative",
    "case": "Case reports",
    "scoping": "Scoping",
    "narrative": "Narrative",
    "consensus": "Consensus",
    "other": "Other",
}

_DESIGN_EXCLUDE_RE = re.compile(
    r"\b(?:study\s+protocol|trial\s+protocol|protocol\s+for\s+a|statistical\s+analysis\s+plan|rationale\s+and\s+design)\b"
    r"|:\s*a\s+protocol\b",
    re.IGNORECASE,
)
_SCOPING_RE = re.compile(r"\bscoping\s+reviews?\b", re.IGNORECASE)
_NARRATIVE_RE = re.compile(
    r"\b(?:narrative|literature|integrative|critical)\s+reviews?\b"
    r"|\breview\s+of\s+the\s+literature\b",
    re.IGNORECASE,
)
_CONSENSUS_RE = re.compile(
    r"\b(?:consensus\s+(?:statement|document|guidance|recommendations?|"
    r"development\s+conference)|expert\s+consensus|delphi)\b",
    re.IGNORECASE,
)
_CASE_RE = re.compile(r"\bcase[\s-]reports?\b|\bcase[\s-]series\b", re.IGNORECASE)

_SYNTHESIS_RE = re.compile(
    r"\b(?:systematic\s+(?:\w+\s+)?reviews?|meta-?analy\w+|umbrella\s+reviews?|evidence\s+synthesis|cochrane\s+reviews?)\b"
    r"|cochrane\s+database\s+of\s+systematic\s+reviews",
    re.IGNORECASE,
)
_TRIAL_RE = re.compile(
    r"\b(?:randomi[sz]\w*|rcts?|controlled\s+trials?|clinical\s+trials?|stepped[- ]wedge|cluster[- ]random\w*|pragmatic\s+trials?|feasibility\s+trials?)\b",
    re.IGNORECASE,
)
# Mixed-methods work is deliberately left unclassified — calling it qualitative
# would be a claim the metadata does not support.
_QUALITATIVE_RE = re.compile(
    r"\b(?:qualitative(?:\s+\w+)?\s+(?:study|studies|analysis|research|interviews?|evaluation)"
    r"|qualitative\s+study|focus\s+groups?|thematic\s+analysis|grounded\s+theory"
    r"|semi-?structured\s+interviews?|phenomenolog\w+|ethnograph\w+"
    r"|interpretative\s+phenomenological)\b",
    re.IGNORECASE,
)
_OBSERVATIONAL_RE = re.compile(
    r"\b(?:cohort\s+stud\w+|prospective\s+cohort|retrospective\s+cohort"
    r"|case[-\s]control|cross[-\s]sectional|longitudinal\s+stud\w+"
    r"|observational\s+stud\w+|registry\s+stud\w+"
    r"|population[-\s]based\s+stud\w+|national\s+survey)\b",
    re.IGNORECASE,
)


def classify_design(paper: Paper) -> str:
    """Classify a paper's study design into one of DESIGN_DISPLAY_ORDER.

    Reads title, venue, and `publication_types` metadata only — never the
    abstract (an abstract discussing what 'is needed' would misclassify).
    Preprints are untouched by design detection: a preprint of a trial still
    ranks as a trial.

    A label the pipeline's model assigned (`Paper.design_label`) wins; the
    regex below is the fallback when no model labelled the paper.
    """
    if paper.design_label in DESIGN_DISPLAY_ORDER:
        return paper.design_label
    text = f"{paper.title} {paper.venue}"
    types_text = " ".join(paper.publication_types)
    # Index vocabularies hyphenate ("systematic-review", "case-report"); match both
    # spellings rather than loosening every regex.
    combined = f"{text} {types_text} {types_text.replace('-', ' ')}"

    if _DESIGN_EXCLUDE_RE.search(combined):
        return "other"
    if _SYNTHESIS_RE.search(combined):
        return "synthesis"
    if _SCOPING_RE.search(combined):
        return "scoping"
    if _NARRATIVE_RE.search(combined):
        return "narrative"
    if _CONSENSUS_RE.search(combined):
        return "consensus"
    if _TRIAL_RE.search(combined):
        return "trial"
    if _CASE_RE.search(combined):
        return "case"
    if _QUALITATIVE_RE.search(combined):
        return "qualitative"
    if _OBSERVATIONAL_RE.search(combined):
        return "observational"
    # Bare 'review' publication types (OpenAlex 'type: review', Europe PMC 'Review')
    # are deliberately NOT mapped to narrative: OpenAlex tags systematic reviews that
    # way too, so mapping bare review to narrative would falsely label systematic
    # syntheses whose titles omit the words.
    return "other"


def paper_design(paper: Paper) -> str:
    """Fetch-ordering view of classify_design: synthesis / trial / other.

    Ordering-only: used by `full_text_order` to prioritise papers that repay
    a deep read (systematic reviews carry the appraised evidence base, trials
    carry primary results, whereas surveys and narrative reviews mostly restate
    their abstracts).

    The classification itself now lives in `classify_design`.
    """
    label = classify_design(paper)
    return label if label in DESIGN_ORDER else "other"


def designs_model_labelled(papers: list[Paper]) -> bool:
    """True when a model, not the metadata regex, labelled these papers' designs."""
    return any(p.design_label for p in papers)
