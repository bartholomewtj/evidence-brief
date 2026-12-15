"""Candidate ranking, deduplication, named-study discovery, and evidence gathering."""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Callable

from . import cache, clients
from .models import (
    Paper,
    SearchFailure,
    _merge_duplicate,
    _normalize_doi,
    _normalize_title,
)

RECENCY_WEIGHT = 3.0  # value of a brand-new paper, comparable to ~1000 citations
RECENCY_HALF_LIFE = 12  # years over which that value decays to nothing

# Constants for the named-source pass (issue #165, #190). Read by pipeline.py.
NAMED_SOURCE_SCAN = 3  # abstracts read for names
NAMED_SOURCE_LIMIT = 8  # lookups requested, and new records kept
NAMED_SOURCE_PER_QUERY = 5  # page size for a lookup; we want one exact record
NAMED_MATCH_RATE_MAX = 0.5  # share of returned records one name may match (#190)
NAMED_MATCH_MIN_MATCHES = 5  # below this, a high share means a small return (#190)

# Stoplist of capitalised non-names and apparatus acronyms. The negative
# controls in test_named_references_reads_names_not_noise and
# test_generic_named_lookups_are_skipped are the specification.
_NAMED_STOPLIST = frozenset(
    "this the our a an recent previous current prior one two we "
    "rct prisma consort grade prospero who nice nhs nih usa uk covid pico medline embase cinahl "
    "background objective objectives aim aims method methods result results findings "
    "conclusion conclusions discussion introduction design setting participants outcomes "
    "limitations registration funding data evidence eligibility "
    "zero three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand "
    "several many most some few both all other another further additional remaining various "
    "multiple numerous each every no included eligible "
    "us eu ed er icu gp".split()
)

_GENERIC_NAME_SUFFIXES = frozenset(
    "language based related led level wide term arm site centre center "
    "country year month week day group controlled blind blinded specific "
    "adjusted matched only".split()
)

# Capitalised words that look like a study name and are not. Live Luna runs
# looked up "RCTs trial" and "International Clinical trial" from Cochrane
# abstracts; both are how reviews describe the literature, not a paper.
_GENERIC_NAME_WORDS = frozenset(
    "international clinical national european american australian canadian british "
    "randomised randomized controlled observational prospective retrospective "
    "systematic narrative scoping qualitative quantitative "
    "cochrane group groups collaboration register registry "
    "placebo".split()
)

_DOI_EXTRACT_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]+")

_STUDY_ADJS_RE = (
    r"(?:(?:cluster|randomi[sz]ed|controlled|stepped-wedge|multicentre|multicenter|"
    r"pragmatic|pilot|feasibility|open-label|double-blind|blinded|cross-?over|"
    r"longitudinal|prospective|retrospective|observational|community|phase\s+[IVX\d]+)\s+)*"
)
_STUDY_NOUNS_PATTERN = r"(?:trials?|stud(?:y|ies)|programmes?|programs?|cohorts?|rcts?|interventions?)"

_NAME_THEN_NOUN_RE = re.compile(
    rf"\b(?P<name>[A-Z][A-Za-z0-9*'-]*(?:\s+[A-Z][A-Za-z0-9*'-]*){{0,2}})\s+"
    rf"(?P<adjs>(?i:{_STUDY_ADJS_RE}))"
    rf"(?P<noun>(?i:{_STUDY_NOUNS_PATTERN}))\b"
)

_NOUN_THEN_ACRONYM_RE = re.compile(
    rf"\b(?i:{_STUDY_ADJS_RE})"
    rf"(?P<noun>(?i:{_STUDY_NOUNS_PATTERN}))\s*\(\s*(?P<acronym>[A-Za-z0-9*'-]+)\s*\)"
)

_STUDY_NOUN_CANONICAL = {
    "trial": "trial",
    "trials": "trial",
    "study": "study",
    "studies": "study",
    "programme": "programme",
    "programmes": "programme",
    "program": "program",
    "programs": "program",
    "cohort": "cohort",
    "cohorts": "cohort",
    "rct": "RCT",
    "rcts": "RCT",
    "intervention": "intervention",
    "interventions": "intervention",
}

_STUDY_NOUNS_RE = re.compile(
    r"\s+(?:trials?|stud(?:y|ies)|programmes?|programs?|cohorts?|rcts?|interventions?)$",
    re.IGNORECASE,
)

# The pool the relevance gate gets to work on. At 20 it barely worked: three
# measured runs collected exactly 20 candidates and cited 16-19 of them, and a
# landmark cluster RCT named by a run's own planned query never made the pool
# (#141). Curation cost scales with this number and that is the accepted price
# — the alternative, truncating the abstracts sent to curation, was measured in
# #117 and destabilises the gate, so CURATION_ABSTRACT_CHARS stays None.
DEFAULT_MAX_PAPERS = 40


def _keyword_overlap(paper: Paper, terms: set[str]) -> int:
    if not terms:
        return 0
    hay = f"{paper.title} {paper.abstract}".lower()
    return sum(1 for t in terms if t in hay)


def _rank_score(paper: Paper, terms: set[str], now: int | None = None) -> tuple[int, float]:
    """Blend topic-keyword overlap, citation weight, and recency.

    Recency used to be `year / 1000`, which spans 0.02 across two decades while
    the citation term spans 0 to 4 — so it was arithmetically a rounding error
    and old, heavily-cited reviews always won. A real search returned a median
    paper year of 2013, with 2 of 20 papers from 2020 or later. That skews an
    article towards broad old reviews, which carry fewer specific findings than
    recent trials and make the prose vaguer.

    Recency is now on the same scale as the citation term and decays linearly
    to zero over RECENCY_HALF_LIFE years. Citations still matter — this ranks
    a well-cited recent paper top, not merely the newest thing indexed.
    """
    now = now or datetime.date.today().year
    overlap = _keyword_overlap(paper, terms)
    citation_weight = math.log10(paper.citation_count + 1)
    age = max(0, now - paper.year) if paper.year else RECENCY_HALF_LIFE
    recency = RECENCY_WEIGHT * max(0.0, 1.0 - age / RECENCY_HALF_LIFE)
    return (overlap, citation_weight + recency)


def _search_once(name: str, search, query: str, limit: int) -> tuple[list[Paper], str, bool]:
    """One source, one query, live. Returns (papers, error, cached=False).

    Failures are returned rather than raised so the caller can record them
    alongside successes; a source failing is survivable as long as another
    answers. The result is written to the cache either way.
    """
    key = (name, query, limit)
    try:
        papers, error = search(query, limit=limit), ""
    except SearchFailure as exc:
        papers, error = [], str(exc)
    except Exception as exc:  # malformed payload, etc.
        papers, error = [], f"{type(exc).__name__}: {exc}"

    cache._cache_put(key, papers, error)
    return papers, error, False


def _is_sentence_initial(text: str, pos: int) -> bool:
    prefix = text[:pos].rstrip()
    if not prefix:
        return True
    return bool(re.search(r"(?:[\.\!\?]\s*[\"\')\]]*|[\:\n]\s*)$", prefix))


def _name_token_key(token: str) -> str:
    """Lowercased token with a trailing possessive or plural-s stripped when known."""
    t = token.strip(".,;:\"'()").lower()
    t = re.sub(r"'s$", "", t)
    known = _NAMED_STOPLIST | _GENERIC_NAME_WORDS
    if t.endswith("s") and t[:-1] in known:
        return t[:-1]
    return t


def _is_generic_name_token(token: str) -> bool:
    t = token.strip(".,;:\"'()")
    if not t:
        return True
    key = _name_token_key(t)
    if key in _NAMED_STOPLIST or key in _GENERIC_NAME_WORDS:
        return True
    if "-" in t:
        tail = t.split("-")[-1].strip(".,;:\"'()").lower()
        if tail in _GENERIC_NAME_SUFFIXES:
            return True
    if any(c.isalpha() for c in t) and all(c.isupper() for c in t if c.isalpha()) and len(t) < 3:
        return True
    return False


def _is_valid_name_token(token: str, is_sentence_initial: bool) -> bool:
    t = token.strip(".,;:\"'()")
    if not t:
        return False
    if _is_generic_name_token(t):
        return False
    # ALL-CAPS (>= 3 chars, at least one letter, all alpha characters are uppercase)
    if len(t) >= 3 and any(c.isalpha() for c in t) and all(c.isupper() for c in t if c.isalpha()):
        return True
    # Capitalised word (not sentence-initial, starts with capital letter)
    if t[0].isupper() and not is_sentence_initial:
        return True
    return False


def named_references(text: str) -> list[str]:
    """Extract DOIs and study names mentioned in an abstract.

    Deterministic, ordered, deduped, and capped at NAMED_SOURCE_LIMIT.
    DOIs come first because they are exact; named studies follow.
    """
    dois: list[str] = []
    for m in _DOI_EXTRACT_RE.finditer(text):
        raw = m.group(0).rstrip(".,;:)\"'")
        doi = _normalize_doi(raw)
        if doi and doi not in dois:
            dois.append(doi)

    names: list[str] = []
    # Pattern 1: name-then-noun (e.g. "Safewards trial", "RAISE-ETP study")
    for m in _NAME_THEN_NOUN_RE.finditer(text):
        raw_name = m.group("name").strip()
        tokens = raw_name.split()
        match_start = m.start("name")
        while tokens:
            token_offset = text[match_start:].find(tokens[0])
            token_pos = match_start + (token_offset if token_offset >= 0 else 0)
            si = _is_sentence_initial(text, token_pos)
            if _is_valid_name_token(tokens[0], si):
                break
            match_start = token_pos + len(tokens[0])
            tokens.pop(0)

        if not tokens:
            continue
        if any(not _is_valid_name_token(tok, False) for tok in tokens[1:]):
            continue
        clean_name = " ".join(tokens)
        noun_key = m.group("noun").lower()
        canon_noun = _STUDY_NOUN_CANONICAL.get(noun_key, noun_key)
        q = f"{clean_name} {canon_noun}"
        if q not in names and q not in dois:
            names.append(q)

    # Pattern 2: noun-then-parenthesised acronym (e.g. "... trial (SAFEWARDS)")
    for m in _NOUN_THEN_ACRONYM_RE.finditer(text):
        acronym = m.group("acronym").strip()
        if not _is_valid_name_token(acronym, False):
            continue
        noun_key = m.group("noun").lower()
        canon_noun = _STUDY_NOUN_CANONICAL.get(noun_key, noun_key)
        q = f"{acronym} {canon_noun}"
        if q not in names and q not in dois:
            names.append(q)

    return (dois + names)[:NAMED_SOURCE_LIMIT]


def named_matches(paper: Paper, request: str) -> bool:
    """Acceptance rule: True when paper matches what the request asked for.

    A DOI request must match the paper's normalised DOI. A study name request
    must have its name portion appear in the paper's normalised title.
    """
    req_doi = _normalize_doi(request)
    if req_doi:
        return bool(paper.doi and _normalize_doi(paper.doi) == req_doi)

    name_part = _STUDY_NOUNS_RE.sub("", request).strip() or request
    norm_name = _normalize_title(name_part)
    if not norm_name:
        return False
    norm_title = _normalize_title(paper.title)
    return norm_name in norm_title


def filter_named_matches(records: list[Paper], requests: list[str]) -> tuple[list[Paper], list[str]]:
    """Keep the records a request genuinely asked for; drop requests that behave generically.

    Returns (kept records, requests dropped). A DOI request is never dropped —
    it identifies exactly one work. A name request is dropped when it matches
    at least NAMED_MATCH_MIN_MATCHES records AND more than NAMED_MATCH_RATE_MAX
    of everything returned: a name that matches most of the pool is describing
    the literature, not naming a paper.
    """
    if not records or not requests:
        return ([], [])

    dropped_requests: list[str] = []
    surviving_requests: list[str] = []
    total_records = len(records)

    for req in requests:
        if _normalize_doi(req):
            surviving_requests.append(req)
            continue
        matches = sum(1 for p in records if named_matches(p, req))
        if matches >= NAMED_MATCH_MIN_MATCHES and (matches / total_records) > NAMED_MATCH_RATE_MAX:
            dropped_requests.append(req)
        else:
            surviving_requests.append(req)

    kept_records = [p for p in records if any(named_matches(p, req) for req in surviving_requests)]
    return (kept_records, dropped_requests)


def merge_candidates(pool: list[Paper], extra: list[Paper], limit: int = NAMED_SOURCE_LIMIT) -> list[Paper]:
    """Merge extra papers into pool using DOI/title dedupe, appending up to `limit` new records.

    Existing records in `pool` are preserved in order (never re-sorted) and enriched via
    `_merge_duplicate` if an extra paper matches an existing DOI or title.
    Returns the list of newly appended Paper objects.
    """
    by_title: dict[str, Paper] = {}
    by_doi: dict[str, Paper] = {}
    for p in pool:
        t_key = _normalize_title(p.title)
        d_key = _normalize_doi(p.doi)
        if t_key and t_key not in by_title:
            by_title[t_key] = p
        if d_key and d_key not in by_doi:
            by_doi[d_key] = p

    new_papers: list[Paper] = []
    for paper in extra:
        title_key = _normalize_title(paper.title)
        doi_key = _normalize_doi(paper.doi)
        if not title_key:
            continue
        kept = by_doi.get(doi_key) if doi_key else None
        if kept is None:
            kept = by_title.get(title_key)
        if kept is not None:
            _merge_duplicate(kept, paper)
            by_title.setdefault(title_key, kept)
            if doi_key:
                by_doi.setdefault(doi_key, kept)
            continue
        if len(new_papers) < limit:
            by_title[title_key] = paper
            if doi_key:
                by_doi[doi_key] = paper
            pool.append(paper)
            new_papers.append(paper)

    return new_papers


def gather_evidence(
    queries: list[str],
    max_papers: int = DEFAULT_MAX_PAPERS,
    # Records without a retrievable abstract are discarded, and the yield is
    # poor: a real run of three queries against both APIs returned 10 usable
    # papers, which is thin for a review and leaves each section restating the
    # same few findings. Asking for more candidates costs one larger page per
    # query, not more requests, and the ranking still keeps only max_papers.
    per_query: int = 25,
    topic: str = "",
    core_entity: str = "",
    log=lambda msg: None,
    outcomes: list[dict] | None = None,
    use_cache: bool = True,
    patient: bool = True,
    exhausted: set[str] | None = None,
    stop_when_any: bool = False,
    pubmed_query: str = "",
) -> list[Paper]:
    """Run every query against every source, dedupe, and return the best candidates,
    ranked by a blend of topic relevance, citations, and recency.

    One source failing is survivable — another may still answer — so failures
    are recorded rather than raised. `outcomes` collects them so the caller can
    tell "this topic has no literature" from "every API refused us", which look
    identical from the returned list alone. Each outcome carries `cached`, so a
    caller can see whether a result reflects the sources' behaviour just now.

    `use_cache=False` forces a live probe of every source. Only the diagnostic
    endpoint wants this — it exists to answer "can this host reach its sources
    *right now*", which a cached answer cannot. Drafting always leaves it on.

    `patient=False` starts the run with the patient retry round already spent
    (used by pre-flight probes to fail fast without adding 30s).

    `stop_when_any=True` returns as soon as one source has produced papers.
    Pre-flight only needs to know someone is home; waiting out arXiv after
    OpenAlex already answered is how a hosted draft burns the proxy window
    before the first paid call.
    """
    clients._recency_query_refused = False
    # patient=False starts the run with the round already spent. The pre-flight
    # probe uses it: it exists to fail FAST before the caller is billed, so it
    # must never add 30s to a run that is about to work.
    clients._s2_patient_round_spent = not patient
    by_title: dict[str, Paper] = {}
    by_doi: dict[str, Paper] = {}
    collected: list[Paper] = []
    # A source that has already refused once in this run will almost certainly
    # refuse again — the limits are per-minute and the run takes seconds. Each
    # attempt costs three tries with backoff, about ten seconds, so retrying a
    # dead source across every query wasted a third of the gather time.
    # Semantic Scholar's keyless tier currently 429s on every call.
    exhausted = set() if exhausted is None else exhausted

    providers: tuple[tuple[str, Callable[..., list[Paper]]], ...] = (
        ("semantic_scholar", clients.search_semantic_scholar),
        ("openalex", clients.search_openalex),
        ("europe_pmc", clients.search_europe_pmc),
        ("arxiv", clients.search_arxiv),
    )
    batches: list[tuple[str, tuple[tuple[str, Callable[..., list[Paper]]], ...]]] = [
        (query, providers) for query in queries
    ]
    if pubmed_query:
        # Run this published-record pass first, ahead of every provider, so the
        # DOI/title merge keeps the MEDLINE record (NCBI's abstract and PMCID)
        # over any other copy, and above all over a matching preprint.
        batch: tuple[str, tuple[tuple[str, Callable[..., list[Paper]]], ...]] = (
            pubmed_query,
            (("pubmed", clients.search_pubmed),),
        )
        if stop_when_any:
            batches.append(batch)
        else:
            batches.insert(0, batch)
    for query, batch_providers in batches:
        # Keys are explicit rather than derived from `search.__name__`: the name
        # is not a stable identity (a replaced function reports whatever it is
        # called, and two lambdas are both `<lambda>`), and these keys index
        # DATABASE_NAMES and the outcome records. The tuple is rebuilt each call
        # so the module-level names are looked up fresh.
        #
        # arXiv goes last, and the order is load-bearing: dedupe is first-seen-
        # wins on the DOI, falling back to the normalised title, and a preprint
        # usually shares its title with the published version. Querying arXiv
        # last means the peer-reviewed record is the one kept, with the
        # preprint discarded as its duplicate — the wrong way round would cite
        # preprints for work that has since appeared in a journal.
        for name, search in batch_providers:
            # The cache is consulted before the exhausted set, not after: a hit
            # costs nothing and carries no risk of deepening a throttle, so a
            # source that has already refused this run can still contribute
            # results an earlier run stored for a different query.
            hit = cache._cache_get((name, query, per_query)) if use_cache else None
            if hit is None and name in exhausted:
                if outcomes is not None:
                    outcomes.append(
                        {
                            "source": name,
                            "query": query,
                            "count": 0,
                            "error": "skipped (already failed this run)",
                            "cached": False,
                        }
                    )
                log(f"  {name}({query!r}) -> skipped, already failed this run")
                continue

            if hit is not None:
                results, error, cached = hit[0], hit[1], True
            else:
                results, error, cached = _search_once(name, search, query, per_query)
                if error:
                    exhausted.add(name)

            if outcomes is not None:
                outcomes.append(
                    {
                        "source": name,
                        "query": query,
                        "count": len(results),
                        "error": error,
                        "cached": cached,
                    }
                )
            suffix = " (cached)" if cached else ""
            log(
                f"  {name}({query!r}) -> "
                + (f"{len(results)} papers{suffix}" if not error else f"FAILED ({error}){suffix}")
            )

            for paper in results:
                # DOI first, title second. A DOI is a stable identifier; a
                # title is text, and any wording difference between two
                # sources' copies of one record used to produce two candidates
                # — two slots in the capped pool and two entries in a "N
                # sources cited" count that should have said one (#139).
                title_key = _normalize_title(paper.title)
                doi_key = _normalize_doi(paper.doi)
                if not title_key:
                    continue
                kept = by_doi.get(doi_key) if doi_key else None
                if kept is None:
                    kept = by_title.get(title_key)
                if kept is not None:
                    _merge_duplicate(kept, paper)
                    # Register the duplicate's own keys against the kept copy,
                    # so a third record matching either spelling merges too.
                    by_title.setdefault(title_key, kept)
                    if doi_key:
                        by_doi.setdefault(doi_key, kept)
                    continue
                by_title[title_key] = paper
                if doi_key:
                    by_doi[doi_key] = paper
                collected.append(paper)

            if stop_when_any and collected:
                break
        else:
            continue
        break

    # Build a keyword set from the topic + core entity for a relevance signal.
    raw = f"{topic} {core_entity}".lower()
    terms = {w for w in re.split(r"[^a-z0-9]+", raw) if len(w) > 3}
    collected.sort(key=lambda p: _rank_score(p, terms), reverse=True)
    return collected[:max_papers]
