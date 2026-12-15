"""HTTP retry plumbing and scholarly API clients (Semantic Scholar, OpenAlex, Europe PMC, PubMed, arXiv, Unpaywall, Crossref)."""

from __future__ import annotations

import datetime
import os
import re
import threading
import time

import requests

from .. import paperfetch
from . import cache
from .models import (
    Paper,
    SearchFailure,
    _clean_types,
    _collapse,
    _merge_duplicate,
    _normalize_doi,
    _normalize_title,
    _strip_markup,
    registration_id,
)

SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_URL = "https://api.openalex.org/works"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ARXIV_URL = "https://export.arxiv.org/api/query"
UNPAYWALL_URL = "https://api.unpaywall.org/v2/{doi}"
CROSSREF_URL = "https://api.crossref.org/works/{doi}"

# Identify ourselves rather than sending requests' default
# "python-requests/x.y". OpenAlex sits behind a CDN, and a stock library
# user-agent arriving from a cloud provider's shared egress IP is the exact
# profile that gets throttled first. OpenAlex also documents the User-Agent as
# a way into the polite pool, so the mailto goes here as well as in the query
# string — belt and braces, since only the header reaches Semantic Scholar.
_UA_BASE = "articlegen/0.1.0 (+https://github.com/bartholomewtj/evidence-brief)"

# Longest we'll honour a Retry-After. A draft has a user watching a progress
# bar, so waiting out a 60s cool-off is worse than failing and letting the
# other source carry the run.
#
# Note what this means in combination with the `exhausted` set in discovery: a
# source that asks for a longer cool-off fails *immediately*, without retrying,
# and is then skipped for the rest of the run. One long Retry-After therefore
# removes a source entirely rather than slowing it down. That is deliberate —
# but it means the pipeline routinely runs on fewer sources than it appears to
# offer, so measure live behaviour with `/api/diag` rather than assuming all
# three answered. OpenAlex sends exactly this kind of long cool-off from shared
# cloud egress IPs.
_MAX_BACKOFF = 30.0

# One extra, patient attempt for the FIRST Semantic Scholar call of a run.
# Measured over four runs spanning more than an hour (#148): every first
# keyless Semantic Scholar query returned HTTP 429 after its three tries, the
# `exhausted` set then skipped the source for the rest of that run, and every
# draft that session was written without it.
#
# The wait sits AT _MAX_BACKOFF, never above it: 30s is the most this codebase
# is willing to make a caller with a progress bar wait. Semantic Scholar only,
# once per run, and once it has failed the source is exhausted exactly as
# before. This does not replace SEMANTIC_SCHOLAR_API_KEY — it only buys back
# the case where the limit clears inside half a minute.
_S2_PATIENT_WAIT = _MAX_BACKOFF

# Spent per run. Reset by gather_evidence, which is the run boundary — the same
# pattern as _recency_query_refused.
_s2_patient_round_spent = False

_SS_FIELDS = "title,abstract,year,authors,venue,citationCount,externalIds,url,publicationTypes"
_OA_FIELDS = (
    "id,title,publication_year,authorships,primary_location,"
    "cited_by_count,abstract_inverted_index,doi,type,is_retracted,referenced_works"
)

# Crossref registers an update relation on the *notice*, not on the paper it
# corrects: `update-to` on a record means "this record updates that one". The
# `relation.is-corrected-by` key is the other direction and is the one that
# actually fires on a corrected paper, so both are read. Either way the reader
# is being told the record sits inside a correction relationship and is worth a
# look — which is the whole point of the note.
#
# Retraction types are deliberately absent. Retraction is handled by OpenAlex's
# `is_retracted`, which is about the paper itself; printing "Retracted" off a
# Crossref notice record would label the wrong document.
_CROSSREF_UPDATE_LABELS = {
    "correction": "Corrected",
    "corrigendum": "Corrected",
    "erratum": "Corrected",
    "addendum": "Corrected",
    "clarification": "Corrected",
    "expression_of_concern": "Expression of concern",
}

# How far back the recency-biased companion query reaches. Eight years is wide
# enough to include the consolidation work that follows a finding, and narrow
# enough that the query returns something other than what relevance already gave.
RECENCY_WINDOW_YEARS = 8

# Set when the recency companion query refuses, and cleared at the start of each
# gather. Mirrors gather_evidence's `exhausted` set, which exists because
# retrying a dead source on every query cost more than half the gather time.
_recency_query_refused = False

# arXiv asks callers to leave three seconds between requests. Nothing enforces
# it per-key (there is no key), so the penalty for ignoring it is a block on the
# egress IP — which on the hosted backend is shared. A draft makes one arXiv
# call per planned query, so honouring it costs at most a few seconds spread
# across a run that already takes a minute.
_ARXIV_MIN_INTERVAL = 3.0
_arxiv_lock = threading.Lock()
_arxiv_last_call = 0.0

# arXiv's query parser reads a space after `all:` as the end of the term, so a
# multi-word topic sent verbatim searches for the first word alone. Terms are
# ANDed instead.
#
# Measured against the live API, ANDing is the only one of the three
# expressions that behaves: "machine learning emergency department triage" as a
# five-term AND returns 35 on-topic papers, the same words ORed return 135,233
# about anything with a grid in it, and as a quoted phrase, 0.
#
# Function words are dropped before the AND. Not for precision — every paper
# contains "the", so ANDing it excludes nothing — but because a query made of
# nothing else would otherwise become `all:the`, which matches the whole
# archive and ranks it by relevance to "the".
_ARXIV_MAX_TERMS = 8
_ARXIV_STOPWORDS = frozenset("a an and are as at be by for from in is of on or the to with".split())

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"

# Constants for the one-hop citation pass (issue #243). Read by pipeline.py.
REFERENCED_SEEDS = 3  # direct syntheses whose reference lists are read
REFERENCED_ID_LIMIT = 50  # ids resolved in one batched request (OpenAlex OR-filter cap)
REFERENCED_CITED_LIMIT = 8  # citing records fetched for the top direct trial


def _user_agent() -> str:
    """Our User-Agent, carrying the contact address when one is configured."""
    mailto = os.environ.get("OPENALEX_MAILTO")
    if mailto:
        return f"{_UA_BASE} mailto:{mailto}"
    return _UA_BASE


def _retry_delay(resp: requests.Response | None, fallback: float) -> float | None:
    """How long to wait before retrying, or None to stop trying now.

    A server that sends Retry-After is telling us exactly when it will answer;
    backing off less than that just burns an attempt. Backing off *more* than
    _MAX_BACKOFF isn't worth it either — return None and let the caller fail
    while the other source still has time to answer.
    """
    if resp is None:
        return fallback
    header = resp.headers.get("Retry-After", "")
    try:
        wanted = float(header)
    except ValueError:
        # Retry-After may also be an HTTP date. Neither API sends that form,
        # so fall back rather than carry a date parser for it.
        return fallback
    if wanted > _MAX_BACKOFF:
        return None
    return max(wanted, fallback)


def _on_shared_host() -> bool:
    """True on the public deployment (`ARTICLEGEN_STATELESS=1`).

    That path sits behind a ~100s proxy read timeout. A 30s socket wait that
    then retries twice is 90s of one source, which is how a live draft looks
    like the backend is down.
    """
    return os.environ.get("ARTICLEGEN_STATELESS", "").strip().lower() in ("1", "true", "yes")


def _search_timeout() -> float:
    return 10.0 if _on_shared_host() else 30.0


def _get_with_retry(url: str, params: dict, headers: dict, tries: int = 3) -> requests.Response:
    """Return a 200 response, or raise SearchFailure explaining why not."""
    headers = {"User-Agent": _user_agent(), **headers}
    delay = 2.0
    last = ""
    timeout = _search_timeout()
    for attempt in range(tries):
        resp: requests.Response | None
        try:
            fetched = requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.Timeout as exc:
            # A timeout already spent the backoff budget (or the hosted 10s
            # slice of it). Two more 30s waits is how arXiv made /api/diag
            # take 85s and /api/draft miss Cloudflare's ~100s window.
            last = f"{type(exc).__name__}: {exc}"
            fail = SearchFailure(f"{last} (no retry; socket wait is the backoff cap)")
            fail.retry_later = False
            raise fail from exc
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
            resp = None
        else:
            if fetched.status_code == 200:
                return fetched
            last = f"HTTP {fetched.status_code}"
            if fetched.status_code not in (429, 500, 502, 503):
                err = SearchFailure(last)  # non-retryable
                err.retry_later = False
                raise err
            resp = fetched
        if attempt < tries - 1:
            wait = _retry_delay(resp, delay)
            if wait is None:
                err = SearchFailure(f"{last}, cool-off longer than {_MAX_BACKOFF:.0f}s")
                err.retry_later = False
                raise err
            time.sleep(wait)
            delay *= 2
    err = SearchFailure(f"{last} after {tries} attempts")
    err.retry_later = True
    raise err


def search_semantic_scholar(query: str, limit: int = 15) -> list[Paper]:
    """Query Semantic Scholar Graph API.

    This is the one source with a patient retry round: under shared rate limits
    the first call routinely 429s after three quick tries (#148), so we give it
    one extra attempt after a 30s wait before declaring failure and exhausting
    the source for the run.
    """
    global _s2_patient_round_spent
    headers = {}
    api_key = paperfetch.env_get("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    params = {"query": query, "limit": limit, "fields": _SS_FIELDS}
    try:
        resp = _get_with_retry(SEMANTIC_SCHOLAR_URL, params=params, headers=headers)
    except SearchFailure as exc:
        # `retry_later` defaults True: an unlabelled failure costs one wait,
        # which is cheaper than missing the case this exists for.
        if _s2_patient_round_spent or not getattr(exc, "retry_later", True):
            raise
        _s2_patient_round_spent = True  # set BEFORE the wait: spent is spent,
        time.sleep(_S2_PATIENT_WAIT)  # whether or not this round succeeds
        resp = _get_with_retry(SEMANTIC_SCHOLAR_URL, params=params, headers=headers)
    papers = []
    for item in resp.json().get("data") or []:
        if not item.get("abstract"):
            continue
        external_ids = item.get("externalIds") or {}
        # Semantic Scholar's publicationTypes enum has no preprint value, and
        # externalIds["ArXiv"] is present on plenty of published papers, so keying
        # on it would false-flag them. The DOI fallback covers Research Square,
        # bioRxiv and arXiv-registered DOIs coming through this source.
        papers.append(
            Paper(
                title=item.get("title") or "",
                abstract=item["abstract"],
                year=item.get("year"),
                authors=[a.get("name", "") for a in item.get("authors") or []],
                venue=item.get("venue") or "",
                citation_count=item.get("citationCount") or 0,
                url=item.get("url") or "",
                doi=external_ids.get("DOI") or "",
                source="Semantic Scholar",
                publication_types=_clean_types(item.get("publicationTypes")),
            )
        )
    return papers


def _rebuild_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, indexes in inverted_index.items():
        if not word or not isinstance(indexes, list):
            continue
        for i in indexes:
            if isinstance(i, int) and i >= 0:
                positions[i] = word
    if not positions:
        return ""
    max_pos = max(positions.keys())
    return " ".join(positions.get(i, "") for i in range(max_pos + 1)).strip()


def _oa_paper(item: dict) -> Paper | None:
    """One OpenAlex result as a Paper, or None when it has no usable abstract."""
    abstract = _rebuild_abstract(item.get("abstract_inverted_index"))
    if not abstract:
        return None
    location = item.get("primary_location") or {}
    source_meta = location.get("source") or {}
    return Paper(
        title=item.get("title") or "",
        abstract=abstract,
        year=item.get("publication_year"),
        authors=[(a.get("author") or {}).get("display_name", "") for a in item.get("authorships") or []],
        venue=source_meta.get("display_name") or "",
        citation_count=item.get("cited_by_count") or 0,
        url=location.get("landing_page_url") or item.get("id") or "",
        doi=item.get("doi") or "",
        source="OpenAlex",
        is_preprint=(item.get("type") == "preprint"),
        publication_types=_clean_types(item.get("type")),
        is_retracted=bool(item.get("is_retracted")),
    )


def _openalex_page(query: str, limit: int, from_year: int | None = None) -> list[Paper]:
    """One OpenAlex request."""
    filters = ["has_abstract:true"]
    if from_year:
        filters.append(f"from_publication_date:{from_year}-01-01")
    params: dict[str, object] = {
        "search": query,
        "per-page": limit,
        "filter": ",".join(filters),
        "select": _OA_FIELDS,
    }
    mailto = os.environ.get("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    resp = _get_with_retry(OPENALEX_URL, params=params, headers={})
    papers = []
    for item in resp.json().get("results") or []:
        paper = _oa_paper(item)
        if paper is not None:
            papers.append(paper)
    return papers


def search_openalex(query: str, limit: int = 15) -> list[Paper]:
    """Relevance search, plus a recency-biased companion query over the same terms.

    OpenAlex's relevance ordering returns old, heavily-cited work. Measured over
    three topics, the median year of a 20-paper page was 2006-2016, with 13-18 of
    20 published before 2015 (issue #38). Ranking can only reorder what it is
    given, and asking for a bigger page makes it worse rather than better: one
    page of 50 returned *more* pre-2015 work, because it simply goes deeper into
    the same ordering.

    A second, date-filtered request fixes it without a hard cutoff that would
    exclude foundational work — on the same three topics the merged pool's median
    moved to 2018-2020 and the count of 2020-or-later papers rose three- to
    tenfold, while the number of pre-2015 papers was unchanged.

    The recency query is best-effort. If it refuses, the relevance results still
    stand: a thinner pool beats no pool, and the caller's `exhausted` bookkeeping
    treats OpenAlex as one source either way.

    A refusal also stops it being attempted again for the rest of the run, for
    the same reason `gather_evidence` keeps an `exhausted` set: the limits are
    per-minute and a run takes seconds, so re-attempting a dead query on every
    subsequent query would spend three tries and about ten seconds each time,
    which is what made gathering take 31s before that set existed.
    """
    global _recency_query_refused
    papers = _openalex_page(query, limit)
    if _recency_query_refused:
        return papers
    cutoff = datetime.date.today().year - RECENCY_WINDOW_YEARS
    try:
        recent = _openalex_page(query, limit, from_year=cutoff)
    except SearchFailure:
        _recency_query_refused = True
        return papers

    seen = {(_normalize_doi(p.doi) or _normalize_title(p.title)) for p in papers}
    for paper in recent:
        key = _normalize_doi(paper.doi) or _normalize_title(paper.title)
        if key not in seen:
            seen.add(key)
            papers.append(paper)
    return papers


def _europe_pmc_author(author: dict) -> str:
    """One Europe PMC author, in the given-name-first order the renderer expects.

    Europe PMC returns `fullName` **surname-first** ("Kim SH"); OpenAlex's
    `display_name` is the opposite ("Ari Min"). `render._format_author` takes the
    last token as the surname, so passing `fullName` straight through printed
    "SH, K." for "Kim SH" — every Europe PMC reference in an article had its
    surname and initials swapped, while OpenAlex ones were correct.

    Rather than teach the formatter to guess an order it cannot infer, normalise
    here from the structured fields Europe PMC already returns. Initials are
    split apart ("SH" -> "S H") so each survives as its own initial instead of
    being collapsed into one.
    """
    last = (author.get("lastName") or "").strip()
    if last:
        initials = [c for c in (author.get("initials") or "") if c.isalpha()]
        if initials:
            return f"{' '.join(initials)} {last}"
        first = (author.get("firstName") or "").strip()
        return f"{first} {last}" if first else last
    # Consortium authors carry `collectiveName` and no surname. `fullName` is the
    # last resort: wrong-order for a person, but better than dropping the name.
    return (author.get("collectiveName") or author.get("fullName") or "").strip()


def search_europe_pmc(query: str, limit: int = 15) -> list[Paper]:
    params = {
        # HAS_ABSTRACT restricts server-side, like OpenAlex's has_abstract
        # filter — otherwise most of the page is records we would discard.
        "query": f"({query}) AND HAS_ABSTRACT:y",
        "format": "json",
        # "core" is the smallest result type that includes the abstract.
        "resultType": "core",
        "pageSize": limit,
    }
    resp = _get_with_retry(EUROPE_PMC_URL, params=params, headers={})
    papers = []
    for item in (resp.json().get("resultList") or {}).get("result") or []:
        abstract = _strip_markup(item.get("abstractText") or "")
        if not abstract:
            continue
        # pubYear is a string ("2026"); missing or malformed becomes None and
        # ranking treats it as old.
        try:
            year = int(item.get("pubYear") or "")
        except ValueError:
            year = None
        journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title") or ""
        authors = [
            name
            for a in (item.get("authorList") or {}).get("author") or []
            if (name := _europe_pmc_author(a))
        ]
        # Europe PMC's document types live in pubTypeList.pubType (a list).
        # The flat pubType field is documented but null in practice on search
        # responses (measured live, 21 Aug 2026). Keep flat pubType as a fallback.
        raw_types = (item.get("pubTypeList") or {}).get("pubType") or item.get("pubType")
        cleaned_types = _clean_types(raw_types)
        src, ext_id = item.get("source") or "", item.get("id") or ""
        title = _strip_markup(item.get("title") or "")
        # Measured against the live API on 5 September 2026 with
        # resultType=core: grantsList is present, and is a
        # {"grant": [{"grantId": ..., "agency": ...}]} object, only on records
        # that carry a grant — it is absent (not empty) otherwise, so presence
        # is the whole test. There is no registry-id field in the core search
        # response; keywordList is the only extra place an id turns up, which
        # is why the registration read below is title + abstract + keywords
        # rather than a dedicated field.
        keywords_text = " ".join((item.get("keywordList") or {}).get("keyword") or [])
        papers.append(
            Paper(
                title=title,
                abstract=abstract,
                year=year,
                authors=authors,
                venue=journal,
                citation_count=item.get("citedByCount") or 0,
                url=f"https://europepmc.org/article/{src}/{ext_id}" if src and ext_id else "",
                doi=item.get("doi") or "",
                source="Europe PMC",
                pmcid=item.get("pmcid") or "",
                # Both flags are needed: isOpenAccess without inEPMC means the
                # OA copy lives somewhere Europe PMC cannot serve from.
                is_open_access=(item.get("isOpenAccess") == "Y" and item.get("inEPMC") == "Y"),
                is_preprint=(src == "PPR" or "preprint" in " ".join(cleaned_types)),
                publication_types=cleaned_types,
                has_funding_statement=bool((item.get("grantsList") or {}).get("grant")),
                registration=registration_id(" ".join([title, abstract, keywords_text])),
            )
        )
    return papers


def search_pubmed(query: str, limit: int = 25) -> list[Paper]:
    rows = paperfetch.pubmed_records(query, limit)
    papers = {}
    for row in rows:
        pmid = str(row.get("pmid") or "")
        if pmid.isdigit() and row.get("title") and row.get("abstract"):
            papers[pmid] = Paper(
                title=row["title"],
                abstract=row["abstract"],
                doi=row.get("doi") or "",
                pmcid=row.get("pmcid") or "",
                venue=row.get("source") or "",
                source="PubMed",
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            )
    if papers:
        # One batch supplies authors, date, citation count and publication type
        # for ranking. Keep NCBI's order and its abstracts if the mirror is down.
        ids = " OR ".join(f"EXT_ID:{pmid}" for pmid in papers)
        try:
            metadata = search_europe_pmc(f"SRC:MED AND ({ids})", len(papers))
        except (SearchFailure, requests.RequestException, ValueError):
            return cache._ShortLived(papers.values())
        for record in metadata:
            pmid = record.url.rsplit("/", 1)[-1]
            if pmid in papers:
                paper = papers[pmid]
                _merge_duplicate(paper, record)
                paper.is_open_access = record.is_open_access
                # Both copies are the same MEDLINE record, not a preprint and
                # its published version, so `_merge_duplicate`'s never-OR rule
                # for the preprint flag does not apply here.
                paper.is_preprint |= record.is_preprint
                paper.is_retracted |= "retracted publication" in record.publication_types
    return list(papers.values())


def _arxiv_query(query: str) -> str:
    """A free-text topic as an arXiv `search_query` expression.

    Short words are kept when they are all there is: "AI in ED" becomes
    `all:AI AND all:ED`, which returns 123 papers where the quoted phrase
    returns 0.
    """
    words = [w for w in re.split(r"[^A-Za-z0-9]+", query) if w]
    terms = [w for w in words if w.lower() not in _ARXIV_STOPWORDS] or words
    return " AND ".join(f"all:{t}" for t in terms[:_ARXIV_MAX_TERMS])


def search_arxiv(query: str, limit: int = 15) -> list[Paper]:
    """Preprints from arXiv, in the disciplines Europe PMC does not cover.

    Two things differ from the other three sources and both are deliberate.
    arXiv publishes no citation counts, so every paper arrives at `_rank_score`
    with a citation weight of zero and is ranked on topic overlap and recency
    alone — right for a preprint server, where the newest work is the point.
    And these are preprints: `venue` says so unless the record carries a
    `journal_ref`, because the reference list is the only place a reader learns
    that a source was never peer reviewed.
    """
    import xml.etree.ElementTree as ET

    with _arxiv_lock:
        global _arxiv_last_call
        wait = _ARXIV_MIN_INTERVAL - (time.time() - _arxiv_last_call)
        if wait > 0:
            time.sleep(wait)
        _arxiv_last_call = time.time()

    resp = _get_with_retry(
        ARXIV_URL,
        params={
            "search_query": _arxiv_query(query),
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
        },
        headers={},
    )
    # Atom, not JSON — arXiv offers no JSON representation. A malformed body
    # raises ParseError, which `_search_once` records like any other failure.
    root = ET.fromstring(resp.text)

    papers = []
    for entry in root.findall(f"{_ATOM}entry"):
        entry_id = (entry.findtext(f"{_ATOM}id") or "").strip()
        # arXiv reports a bad query as a normal-looking entry whose id points at
        # /api/errors. Parsed as a paper it becomes a source titled "Error".
        if "/api/errors" in entry_id:
            continue
        abstract = _collapse(entry.findtext(f"{_ATOM}summary") or "")
        if not abstract:
            continue
        published = (entry.findtext(f"{_ATOM}published") or "")[:4]
        try:
            year = int(published)
        except ValueError:
            year = None
        authors = [
            name
            for a in entry.findall(f"{_ATOM}author")
            if (name := (a.findtext(f"{_ATOM}name") or "").strip())
        ]
        journal_ref = _collapse(entry.findtext(f"{_ARXIV_NS}journal_ref") or "")
        # Unconditionally True: even when the entry carries a journal_ref, the
        # record we link and cite is the arXiv posting, not the journal's
        # version of record.
        papers.append(
            Paper(
                title=_collapse(entry.findtext(f"{_ATOM}title") or ""),
                abstract=abstract,
                year=year,
                authors=authors,
                venue=journal_ref or "arXiv preprint",
                # arXiv publishes no citation counts. Left at 0 rather than
                # guessed; see the docstring.
                citation_count=0,
                url=entry_id,
                doi=(entry.findtext(f"{_ARXIV_NS}doi") or "").strip(),
                source="arXiv",
                is_preprint=True,
            )
        )
    return papers


def _unpaywall_email() -> str:
    """The contact Unpaywall requires. Never a made-up address — it blocks those."""
    return os.environ.get("OPENALEX_MAILTO", "https://github.com/bartholomewtj/evidence-brief")


def probe_unpaywall(doi: str = "10.1371/journal.pone.0000308") -> dict:
    """Can this host reach Unpaywall right now?

    The full-text path grew a fourth keyless external dependency (#103) and it
    fails soft: if Unpaywall rate-limits, blocks the contact address or changes
    its response shape, every article silently drops to abstracts-only. Soft
    failure is right for the reader and useless for the operator, so it has to
    be visible from outside — the same reason `/api/diag` exists at all.

    The default DOI is a PLOS ONE paper that has been open access since 2007;
    an answer that says otherwise means the response shape changed, which is
    exactly one of the failures worth catching.
    """
    result: dict[str, object] = {
        "source": "unpaywall",
        "doi": doi,
        "email_set": bool(os.environ.get("OPENALEX_MAILTO")),
        "error": "",
    }
    try:
        resp = _get_with_retry(
            UNPAYWALL_URL.format(doi=doi),
            params={"email": _unpaywall_email()},
            headers={},
        )
        data = resp.json()
    except SearchFailure as exc:
        result["error"] = str(exc)
        return result
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    if not isinstance(data, dict) or "is_oa" not in data:
        result["error"] = "unexpected response shape (no is_oa field)"
        return result
    result["is_oa"] = bool(data.get("is_oa"))
    result["has_oa_location"] = bool(data.get("best_oa_location"))
    if not result["is_oa"]:
        result["error"] = "answered, but reports this known open-access DOI as closed"
    return result


def check_record_status(paper: Paper, use_cache: bool = True, log=lambda msg: None) -> None:
    """Fill `is_retracted` and `correction_note` for one paper, by DOI (#242).

    Two lookups, both best-effort and both soft-failing: a source index that is
    down must cost a note, never a draft.

    * OpenAlex, only when the record came from somewhere else. An OpenAlex
      record already carries `is_retracted` from the search, and a flag once set
      is never cleared — a second opinion that says nothing is not a retraction
      being lifted.
    * Crossref, for the correction relation. Crossref is the registry the
      notices are deposited with; OpenAlex does not expose them.

    Coverage is honest rather than complete: this runs where `resolve_pmcid`
    runs, which is the full-text loop, so a record from Semantic Scholar or
    arXiv that is never a full-text candidate is checked only against whatever
    its own search returned. OpenAlex is the source that supplies most of the
    pool and it is covered for free at search time.
    """
    doi = _normalize_doi(paper.doi)
    if not doi:
        return

    now = time.time()
    if use_cache and cache._CACHE_TTL > 0:
        with cache._cache_open():
            entry = cache._status_cache.get(doi)
        if entry and entry[0] > now:
            paper.is_retracted = paper.is_retracted or entry[1]
            paper.correction_note = paper.correction_note or entry[2]
            return

    retracted, note = False, ""

    if paper.source != "OpenAlex" and not paper.is_retracted:
        try:
            params: dict[str, object] = {
                "filter": f"doi:{doi}",
                "select": "id,doi,is_retracted",
                "per-page": 1,
            }
            mailto = os.environ.get("OPENALEX_MAILTO")
            if mailto:
                params["mailto"] = mailto
            resp = _get_with_retry(OPENALEX_URL, params=params, headers={})
            results = resp.json().get("results") or []
            if results and results[0].get("is_retracted"):
                retracted = True
        except SearchFailure as exc:
            log(f"  openalex retraction lookup failed for {doi}: {exc}")

    if not paper.correction_note:
        try:
            resp = _get_with_retry(CROSSREF_URL.format(doi=doi), params={}, headers={})
            message = (resp.json() or {}).get("message") or {}
            types = [
                str((u or {}).get("type") or "").strip().lower().replace(" ", "_")
                for u in (message.get("update-to") or [])
            ]
            if (message.get("relation") or {}).get("is-corrected-by"):
                types.append("correction")
            note = next(
                (_CROSSREF_UPDATE_LABELS[t] for t in types if t in _CROSSREF_UPDATE_LABELS),
                "",
            )
        except SearchFailure as exc:
            log(f"  crossref update lookup failed for {doi}: {exc}")

    if retracted:
        log(f"  retracted record excluded: {doi}  {paper.title}")

    paper.is_retracted = paper.is_retracted or retracted
    paper.correction_note = paper.correction_note or note

    if cache._CACHE_TTL > 0:
        ttl = cache._CACHE_TTL if (retracted or note) else cache._CACHE_FAILURE_TTL
        with cache._cache_open():
            cache._status_cache[doi] = (now + ttl, paper.is_retracted, paper.correction_note)
            cache._save_cache_locked()


def resolve_pmcid(paper: Paper, use_cache: bool = True, log=lambda msg: None) -> bool:
    """Look a paper's DOI up in Europe PMC to fill in `pmcid` / `is_open_access`.

    Only the Europe PMC *search* returns those two fields, so before this
    existed a paper's full text was reachable only if that search happened to
    be the one that found it. Everything from OpenAlex arrived with an empty
    pmcid and was therefore treated as abstract-only — including wholly
    open-access journals (Frontiers, MDPI, and the like) whose full text
    Europe PMC serves perfectly well. Measured on one real run, that cost 9 of
    11 available full texts: 2 were fetched where 11 could have been.

    If Europe PMC does not yield an open-access PMCID copy, a secondary lookup
    against Unpaywall is performed.

    Returns True when the paper now has a fetchable open-access full text. Up
    to four HTTP calls per unseen DOI now (Europe PMC, Unpaywall, and the
    retraction/correction lookups in `check_record_status`), so callers must
    bound how many they make.
    """
    doi = (paper.doi or "").removeprefix("https://doi.org/").strip()
    # Retraction and correction status, from the same DOI, before the early
    # return: a paper that already has its PMCID still needs checking. The
    # lookups live in their own function because this one's error handling is
    # pinned by test_full_text_dependencies_fail_loudly_enough_to_diagnose.
    if doi:
        check_record_status(paper, use_cache=use_cache, log=log)
    if (paper.pmcid and paper.is_open_access) or not doi:
        return bool(paper.pmcid and paper.is_open_access)

    now = time.time()
    if use_cache and cache._CACHE_TTL > 0:
        with cache._cache_open():
            entry = cache._pmcid_cache.get(doi)
        if entry and entry[0] > now:
            paper.pmcid, paper.is_open_access = entry[1], entry[2]
            return bool(entry[1] and entry[2])

    pmcid, open_access = "", False
    try:
        resp = _get_with_retry(
            EUROPE_PMC_URL,
            # The DOI field is exact-match, so this returns the one record or none.
            params={
                "query": f'DOI:"{doi}"',
                "format": "json",
                "resultType": "core",
                "pageSize": 1,
            },
            headers={},
        )
        results = (resp.json().get("resultList") or {}).get("result") or []
        if results:
            item = results[0]
            pmcid = item.get("pmcid") or ""
            # Both flags, for the same reason as in `search_europe_pmc`:
            # isOpenAccess without inEPMC means the copy is somewhere else.
            open_access = item.get("isOpenAccess") == "Y" and item.get("inEPMC") == "Y"
    except SearchFailure as exc:
        # A refused lookup is cached briefly, like a refused search, so a
        # throttled Europe PMC is not asked the same question twice a run.
        # Soft-failing is right for the reader; failing *silently* left the
        # operator with halved full-text coverage and nothing to look at (#104).
        log(f"  europe_pmc DOI lookup failed for {doi}: {exc}")

    if not (pmcid and open_access):
        try:
            unpaywall_resp = _get_with_retry(
                UNPAYWALL_URL.format(doi=doi),
                # Unpaywall requires a real contact and blocks addresses that
                # bounce, so never send a made-up one. It accepts a project URL
                # when no address is configured.
                params={"email": _unpaywall_email()},
                headers={},
            )
            data = unpaywall_resp.json()
            if isinstance(data, dict) and data.get("is_oa") is True and data.get("best_oa_location"):
                best_oa = data.get("best_oa_location") or {}
                extracted_pmcid = best_oa.get("pmcid") or data.get("pmcid")
                if not extracted_pmcid:
                    pmc_match = re.search(
                        r"PMC\d+",
                        str(best_oa.get("url") or "")
                        + " "
                        + str(best_oa.get("url_for_pdf") or "")
                        + " "
                        + str(best_oa.get("pmh_id") or ""),
                    )
                    if pmc_match:
                        extracted_pmcid = pmc_match.group(0)
                if extracted_pmcid:
                    extracted_pmcid = str(extracted_pmcid).strip()
                    if (
                        extracted_pmcid
                        and not extracted_pmcid.startswith("PMC")
                        and extracted_pmcid.isdigit()
                    ):
                        extracted_pmcid = f"PMC{extracted_pmcid}"
                    pmcid = extracted_pmcid
                open_access = True
        except SearchFailure as exc:
            # Same reasoning as above, and this is the one the issue was
            # actually about: a blocked contact address here halves full-text
            # coverage across every article and looks like nothing at all.
            log(f"  unpaywall lookup failed for {doi}: {exc}")

    if cache._CACHE_TTL > 0:
        ttl = cache._CACHE_TTL if (pmcid or open_access) else cache._CACHE_FAILURE_TTL
        with cache._cache_open():
            cache._pmcid_cache[doi] = (now + ttl, pmcid, open_access)
            cache._save_cache_locked()

    paper.pmcid, paper.is_open_access = pmcid, open_access
    return bool(pmcid and open_access)


def openalex_work(paper: Paper) -> tuple[str, list[str]]:
    """OpenAlex work id and reference-list ids for one paper. ("", []) when unknown.

    One request. Looked up by DOI (`filter=doi:<doi>`), because a Paper carries
    no OpenAlex id. Raises SearchFailure if OpenAlex refuses — the caller
    decides what that means for the run.
    """
    doi = _normalize_doi(paper.doi)
    if not doi:
        return ("", [])
    params: dict[str, object] = {
        "filter": f"doi:{doi}",
        "select": "id,referenced_works",
        "per-page": 1,
    }
    mailto = os.environ.get("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    resp = _get_with_retry(OPENALEX_URL, params=params, headers={})
    results = resp.json().get("results") or []
    if not results:
        return ("", [])
    return (results[0].get("id") or "", list(results[0].get("referenced_works") or []))


def openalex_records(ids: list[str]) -> list[Paper]:
    """Papers for up to REFERENCED_ID_LIMIT OpenAlex work ids, in one request."""
    seen: set[str] = set()
    deduped: list[str] = []
    for i in ids:
        if i and i not in seen:
            seen.add(i)
            deduped.append(i)
    deduped = deduped[:REFERENCED_ID_LIMIT]
    if not deduped:
        return []
    params: dict[str, object] = {
        "filter": f"openalex_id:{'|'.join(deduped)},has_abstract:true",
        "select": _OA_FIELDS,
        "per-page": len(deduped),
    }
    mailto = os.environ.get("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    resp = _get_with_retry(OPENALEX_URL, params=params, headers={})
    papers = []
    for item in resp.json().get("results") or []:
        paper = _oa_paper(item)
        if paper is not None:
            papers.append(paper)
    return papers


def openalex_citing_works(work_id: str, limit: int = REFERENCED_CITED_LIMIT) -> list[Paper]:
    """The most-cited papers that cite `work_id`. One request."""
    if not work_id:
        return []
    params: dict[str, object] = {
        "filter": f"cites:{work_id},has_abstract:true",
        "select": _OA_FIELDS,
        "per-page": limit,
        "sort": "cited_by_count:desc",
    }
    mailto = os.environ.get("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    resp = _get_with_retry(OPENALEX_URL, params=params, headers={})
    papers = []
    for item in resp.json().get("results") or []:
        paper = _oa_paper(item)
        if paper is not None:
            papers.append(paper)
    return papers
