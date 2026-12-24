"""Scholarly search clients, cache persistence, dedupe, ranking, and discovery."""

from __future__ import annotations

import json
import os

from _offline_helpers import check


def test_source_failures_are_distinguishable() -> None:
    """An API refusing must not be reported as the topic having no literature.

    Every failure used to collapse to an empty list, so a rate-limited API
    produced "no papers found for this topic" — sending the user off to reword
    a query that was fine.
    """
    from articlegen import sources
    from articlegen.pipeline import NoPapersFound

    real = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    refuse = lambda msg: lambda q, limit=15: (_ for _ in ()).throw(sources.SearchFailure(msg))
    try:
        # Every source refuses. The cache is cleared between phases because both
        # use the same query, and a cached refusal would otherwise answer for
        # the source the second phase is trying to prove works.
        sources.clear_search_cache()
        sources.search_semantic_scholar = refuse("HTTP 429 after 3 attempts")
        sources.search_openalex = refuse("HTTP 403")
        sources.search_europe_pmc = refuse("HTTP 503 after 3 attempts")
        sources.search_arxiv = refuse("HTTP 429 after 3 attempts")
        outcomes: list[dict] = []
        papers = sources.gather_evidence(["x"], outcomes=outcomes)
        check("no papers when all refuse", papers == [])
        check("every failure recorded", len([o for o in outcomes if o["error"]]) == 4)
        check("the reason is kept", any("429" in o["error"] for o in outcomes))

        # Two sources down, one fine — the run must survive.
        sources.clear_search_cache()
        sources.search_openalex = lambda q, limit=15: [
            sources.Paper(title=f"P{i}", abstract="a") for i in range(3)
        ]
        outcomes = []
        papers = sources.gather_evidence(["x"], outcomes=outcomes)
        check("one working source is enough", len(papers) == 3)
        check(
            "the failed sources are still recorded",
            any(o["error"] for o in outcomes) and any(not o["error"] for o in outcomes),
        )
    finally:
        sources.clear_search_cache()
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = real

    check(
        "NoPapersFound carries the distinction",
        NoPapersFound("x", sources_failed=True).sources_failed is True,
    )
    check("and defaults to a topic problem", NoPapersFound("x").sources_failed is False)


def test_search_cache() -> None:
    """A repeated query must not cost a second call against the shared quota.

    The scholarly APIs meter against this server's IP and refuse constantly, so
    the same topic searched twice in a day is far likelier to fail the second
    time than to return anything new. Caching is what makes a demo repeatable.
    """
    from articlegen import sources

    real = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    calls = {"n": 0, "fail": 0}
    try:
        sources.clear_search_cache()

        def counting(q, limit=15):
            calls["n"] += 1
            return [sources.Paper(title=f"{q}-paper", abstract="a", year=2024)]

        def failing(q, limit=15):
            calls["fail"] += 1
            raise sources.SearchFailure("HTTP 429 after 3 attempts")

        sources.search_semantic_scholar = counting
        sources.search_openalex = failing
        sources.search_europe_pmc = failing
        sources.search_arxiv = failing

        first: list[dict] = []
        got_first = sources.gather_evidence(["topic a"], outcomes=first)
        second: list[dict] = []
        got_second = sources.gather_evidence(["topic a"], outcomes=second)

        check("the same query is fetched once, not twice", calls["n"] == 1)
        check("the cached run returns the same papers", got_first == got_second)
        check("the first run is not marked cached", all(not o["cached"] for o in first))
        check("the second run is served from cache", all(o["cached"] for o in second))

        # A refusal is cached too, so a rate-limited source is not re-attempted
        # by every request that arrives while the limit is still in force.
        check("a refusal is cached, not retried", calls["fail"] == 3)
        check("and is still reported as a failure", sum(1 for o in second if o["error"]) == 3)

        # A different query is a different key — the cache must not answer for
        # a topic nobody searched.
        sources.gather_evidence(["topic b"], outcomes=[])
        check("a new query still fetches", calls["n"] == 2)

        sources.clear_search_cache()
        sources.gather_evidence(["topic a"], outcomes=[])
        check("clearing the cache forces a fresh fetch", calls["n"] == 3)
    finally:
        sources.clear_search_cache()
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = real


def test_search_cache_survives_a_new_process() -> None:
    """A second CLI run on the same topic makes no search request at all.

    Every `articlegen draft` is a fresh process, so an in-memory cache only
    ever helped the web server and the README's "re-running is instant" was
    false for the CLI. The three caches now round-trip through one JSON file
    under ARTICLEGEN_CACHE_DIR. A new process is simulated the honest way: the
    dicts are emptied and the loaded flag reset, so the only place the second
    run can get its answer from is the file.
    """
    import shutil
    import tempfile
    import time

    from articlegen import sources

    def forget_process() -> None:
        # What a fresh interpreter starts with: empty dicts, nothing loaded.
        sources._search_cache.clear()
        sources._fulltext_cache.clear()
        sources._pmcid_cache.clear()
        sources._cache_loaded = False

    real = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    real_ttl = sources._CACHE_TTL
    saved_dir = os.environ.get("ARTICLEGEN_CACHE_DIR")
    folder = tempfile.mkdtemp(prefix="articlegen-cache-test-")
    os.environ["ARTICLEGEN_CACHE_DIR"] = folder
    calls = {"n": 0}
    try:
        sources.clear_search_cache()
        cache_file = os.path.join(folder, "cache.json")
        check("the cache file lives under ARTICLEGEN_CACHE_DIR", str(sources._cache_file()) == cache_file)

        def counting(q, limit=15):
            calls["n"] += 1
            return [
                sources.Paper(
                    title=f"{q} paper",
                    abstract="a",
                    year=2024,
                    doi="10.1000/x1",
                    authors=["A", "B"],
                    venue="V",
                    citation_count=3,
                    url="https://x",
                    source="semantic_scholar",
                    pmcid="PMC1",
                    is_open_access=True,
                    publication_types=("journal article", "review"),
                )
            ]

        sources.search_semantic_scholar = counting
        sources.search_openalex = counting
        sources.search_europe_pmc = counting
        sources.search_arxiv = counting

        first: list[dict] = []
        got_first = sources.gather_evidence(["topic a"], outcomes=first)
        check("the first run searches every source", calls["n"] == 4)
        check("the first run writes the file", os.path.isfile(cache_file))
        with open(cache_file, encoding="utf-8") as fh:
            on_disk = json.load(fh)
        check(
            "the file holds the search entries",
            {e["source"] for e in on_disk["search"]}
            == {"semantic_scholar", "openalex", "europe_pmc", "arxiv"},
        )
        check(
            "the file names the query and limit",
            on_disk["search"][0]["query"] == "topic a" and isinstance(on_disk["search"][0]["limit"], int),
        )

        # Second "process": nothing in memory, and the file is the only memory.
        forget_process()
        second: list[dict] = []
        got_second = sources.gather_evidence(["topic a"], outcomes=second)
        check("the second process makes no search request", calls["n"] == 4)
        check("every outcome in the second process is cached", second and all(o["cached"] for o in second))
        check("the papers round-trip unchanged", got_second == got_first)
        check(
            "tuple fields come back as tuples",
            got_second and got_second[0].publication_types == ("journal article", "review"),
        )

        # The other two caches ride in the same file, with the same shape rule.
        with sources._cache_open():
            sources._fulltext_cache["PMC1"] = (time.time() + 60, "body text", "")
            sources._fulltext_cache["papers:10.1000/x1"] = (time.time() + 60, "", "no_oa")
            sources._pmcid_cache["10.1000/x1"] = (time.time() + 60, "PMC1", True)
            sources._save_cache_locked()
        forget_process()
        with sources._cache_open():
            check("full text round-trips", sources._fulltext_cache.get("PMC1", ("", ""))[1] == "body text")
            check(
                "the papers CLI status round-trips",
                sources._fulltext_cache.get("papers:10.1000/x1", ("", "", ""))[2] == "no_oa",
            )
            check(
                "the PMCID lookup round-trips",
                sources._pmcid_cache.get("10.1000/x1") == sources._pmcid_cache["10.1000/x1"]
                and sources._pmcid_cache["10.1000/x1"][1:] == ("PMC1", True),
            )

        # An expired entry is not loaded, so yesterday's refusal cannot answer.
        with sources._cache_open():
            sources._search_cache[("openalex", "stale", 15)] = (time.time() - 1, [], "HTTP 429")
            sources._save_cache_locked()
        forget_process()
        with sources._cache_open():
            check(
                "an expired entry is dropped on load", ("openalex", "stale", 15) not in sources._search_cache
            )

        # The file never carries a key: nothing from the environment goes in.
        with open(cache_file, encoding="utf-8") as fh:
            text = fh.read()
        check("the file carries no API key", "sk-" not in text and "API_KEY" not in text)

        # clear_search_cache() empties the file too, so a fresh process after a
        # clear has to search again.
        sources.clear_search_cache()
        check("clearing removes the file", not os.path.exists(cache_file))
        forget_process()
        sources.gather_evidence(["topic a"], outcomes=[])
        check("after a clear the next process searches again", calls["n"] == 8)

        # A corrupt file is one stderr line and an empty start, never a failure.
        with open(cache_file, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        forget_process()
        sources.gather_evidence(["topic a"], outcomes=[])
        check("a corrupt file is ignored and the search runs", calls["n"] == 12)
        with open(cache_file, encoding="utf-8") as fh:
            check("the corrupt file is replaced by a valid one", isinstance(json.load(fh), dict))

        # TTL 0 disables the file along with everything else.
        sources.clear_search_cache()
        sources._CACHE_TTL = 0
        forget_process()
        sources.gather_evidence(["topic a"], outcomes=[])
        check("TTL 0 writes no file", not os.path.exists(cache_file))
    finally:
        sources._CACHE_TTL = real_ttl
        sources.clear_search_cache()
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = real
        if saved_dir is None:
            os.environ.pop("ARTICLEGEN_CACHE_DIR", None)
        else:
            os.environ["ARTICLEGEN_CACHE_DIR"] = saved_dir
        shutil.rmtree(folder, ignore_errors=True)


def test_first_semantic_scholar_refusal_buys_one_patient_round() -> None:
    """The first Semantic Scholar refusal of a run buys one patient retry (#148).

    Measured over four runs spanning more than an hour: every first keyless
    Semantic Scholar query returned HTTP 429 after its three tries, the
    `exhausted` set then skipped the source for the rest of that run, and every
    draft that session was written without it.

    The patient wait stays at _MAX_BACKOFF (30s) and is scoped to Semantic
    Scholar only, once per run. A second refusal still exhausts the source for
    the run, and non-retryable failures or probe runs (patient=False) get no wait.
    """
    from articlegen import sources

    check("the patient wait stays within the backoff cap", sources._S2_PATIENT_WAIT <= sources._MAX_BACKOFF)

    real_get = sources._get_with_retry
    real_sleep = sources.time.sleep
    reals = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    try:
        sources.clear_search_cache()

        # 1. First refusal buys a second round; scoped to S2; second refusal exhausts for the run
        url_calls: dict[str, int] = {}
        waits: list[float] = []

        def fake_get_429(url, params=None, headers=None, tries=3):
            url_calls[url] = url_calls.get(url, 0) + 1
            exc = sources.SearchFailure("HTTP 429 after 3 attempts")
            exc.retry_later = True
            raise exc

        def fake_sleep(seconds):
            waits.append(seconds)

        sources._get_with_retry = fake_get_429
        sources.time.sleep = fake_sleep
        sources.search_europe_pmc = lambda q, limit=15: []
        sources.search_arxiv = lambda q, limit=15: []

        outs: list[dict] = []
        sources.gather_evidence(["q one", "q two"], outcomes=outs)

        s2_calls = url_calls.get(sources.SEMANTIC_SCHOLAR_URL, 0)
        oa_calls = url_calls.get(sources.OPENALEX_URL, 0)

        check("first Semantic Scholar refusal buys a second round", s2_calls == 2)
        check(
            "exactly one patient wait was recorded, matching _S2_PATIENT_WAIT",
            waits == [sources._S2_PATIENT_WAIT],
        )
        check("patient round is scoped to Semantic Scholar (OpenAlex called once)", oa_calls == 1)
        check(
            "second S2 refusal still exhausts the source for the run",
            any(
                o["source"] == "semantic_scholar"
                and o["query"] == "q two"
                and "skipped (already failed this run)" in o["error"]
                for o in outs
            ),
        )

        # 2. Non-retryable failure gets no patient wait (maintains _MAX_BACKOFF invariant)
        sources.clear_search_cache()
        url_calls.clear()
        waits.clear()

        def fake_get_non_retryable(url, params=None, headers=None, tries=3):
            url_calls[url] = url_calls.get(url, 0) + 1
            exc = sources.SearchFailure("HTTP 400")
            exc.retry_later = False
            raise exc

        sources._get_with_retry = fake_get_non_retryable
        outs_non_retryable: list[dict] = []
        sources.gather_evidence(["q three"], outcomes=outs_non_retryable)

        check(
            "non-retryable failure gets no patient wait",
            url_calls.get(sources.SEMANTIC_SCHOLAR_URL, 0) == 1 and waits == [],
        )

        # 3. Pre-flight probe (patient=False) does not buy the round
        sources.clear_search_cache()
        url_calls.clear()
        waits.clear()
        sources._get_with_retry = fake_get_429
        outs_probe: list[dict] = []
        sources.gather_evidence(["q four"], outcomes=outs_probe, patient=False)

        check(
            "pre-flight probe (patient=False) buys no patient wait",
            url_calls.get(sources.SEMANTIC_SCHOLAR_URL, 0) == 1 and waits == [],
        )

    finally:
        sources.clear_search_cache()
        sources._get_with_retry = real_get
        sources.time.sleep = real_sleep
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = reals
        sources._s2_patient_round_spent = False


def test_read_timeout_does_not_retry() -> None:
    """A socket timeout already spent the backoff cap; do not retry twice more.

    /api/diag on 5 September 2026 spent 85s, almost all of it arXiv
    ReadTimeout 30s × 3. Cloudflare in front of Render drops the request
    around 100s, so a live draft then looks like the backend is down.
    """
    from articlegen import sources

    calls: list = []
    real_get = sources.requests.get
    real_sleep = sources.time.sleep
    saved_hosted = os.environ.get("ARTICLEGEN_STATELESS")
    try:
        os.environ.pop("ARTICLEGEN_STATELESS", None)

        def boom(*a, **kw):
            calls.append(kw.get("timeout"))
            raise sources.requests.ReadTimeout("read timed out")

        sources.requests.get = boom
        sources.time.sleep = lambda s: calls.append(("sleep", s))
        raised = None
        try:
            sources._get_with_retry("http://example.test", {}, {})
        except sources.SearchFailure as exc:
            raised = exc
        check("a socket timeout is a SearchFailure", raised is not None)
        check("and is not retried", calls == [30.0])
        check(
            "retry_later is False so S2 does not buy a patient wait",
            raised is not None and getattr(raised, "retry_later", True) is False,
        )

        os.environ["ARTICLEGEN_STATELESS"] = "1"
        calls.clear()
        try:
            sources._get_with_retry("http://example.test", {}, {})
        except sources.SearchFailure:
            pass
        check("hosted search timeout is 10s, still not retried", calls == [10.0])
    finally:
        sources.requests.get = real_get
        sources.time.sleep = real_sleep
        if saved_hosted is None:
            os.environ.pop("ARTICLEGEN_STATELESS", None)
        else:
            os.environ["ARTICLEGEN_STATELESS"] = saved_hosted


def test_preflight_stops_when_a_source_answers() -> None:
    """Pre-flight only needs to know someone is home.

    Waiting out arXiv after OpenAlex already answered is how a hosted draft
    burned the proxy window before the first paid call.
    """
    from articlegen import pipeline, sources

    called: list[str] = []
    reals = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    saved_ok, saved_fail = pipeline._sources_last_ok, pipeline._sources_last_fail
    try:
        sources.clear_search_cache()

        def s2(q, limit=15):
            called.append("s2")
            raise sources.SearchFailure("HTTP 429")

        def oa(q, limit=15):
            called.append("oa")
            return [sources.Paper(title="P", abstract="enough abstract text")]

        def epmc(q, limit=15):
            called.append("epmc")
            return []

        def arx(q, limit=15):
            called.append("arxiv")
            return []

        sources.search_semantic_scholar = s2
        sources.search_openalex = oa
        sources.search_europe_pmc = epmc
        sources.search_arxiv = arx
        pipeline._sources_last_ok = 0.0
        pipeline._sources_last_fail = (0.0, "")
        pipeline._preflight_sources("topic", lambda m: None)
        check("preflight called S2 then OpenAlex", called == ["s2", "oa"])
        check(
            "and did not wait for Europe PMC or arXiv after a source answered",
            "epmc" not in called and "arxiv" not in called,
        )
    finally:
        sources.clear_search_cache()
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = reals
        pipeline._sources_last_ok = saved_ok
        pipeline._sources_last_fail = saved_fail


def test_polite_pool_identification() -> None:
    """We must identify ourselves, and respect a cool-off the server asks for.

    Requests' default "python-requests/x.y" arriving from a cloud provider's
    shared egress IP is the profile CDNs throttle first, and a fixed 2s/4s
    backoff ignores a server that just told us exactly when to come back.
    """
    from articlegen import sources

    real = os.environ.get("OPENALEX_MAILTO")
    try:
        os.environ.pop("OPENALEX_MAILTO", None)
        ua = sources._user_agent()
        check("user-agent names the project", "articlegen/" in ua)
        check("and is not the requests default", "python-requests" not in ua)
        check("no mailto when unconfigured", "mailto:" not in ua)

        os.environ["OPENALEX_MAILTO"] = "you@example.com"
        check("mailto rides in the header when set", "mailto:you@example.com" in sources._user_agent())
    finally:
        os.environ.pop("OPENALEX_MAILTO", None)
        if real is not None:
            os.environ["OPENALEX_MAILTO"] = real

    class FakeResp:
        def __init__(self, retry_after=None):
            self.headers = {} if retry_after is None else {"Retry-After": retry_after}

    check("a short Retry-After wins over the backoff", sources._retry_delay(FakeResp("10"), 2.0) == 10.0)
    check("but never shortens it", sources._retry_delay(FakeResp("1"), 4.0) == 4.0)
    check("no header falls back to the backoff", sources._retry_delay(FakeResp(), 2.0) == 2.0)
    check(
        "an HTTP-date form falls back too",
        sources._retry_delay(FakeResp("Wed, 21 Oct 2026 07:28:00 GMT"), 2.0) == 2.0,
    )
    check(
        "a cool-off past the cap gives up instead of waiting",
        sources._retry_delay(FakeResp("600"), 2.0) is None,
    )
    check("a connection error has no response to read", sources._retry_delay(None, 2.0) == 2.0)


def test_europe_pmc_parsing() -> None:
    """Europe PMC records parse into Papers without trusting any field.

    Real records have string years, absent DOIs/journals, and HTML inside the
    abstract. The markup matters beyond cosmetics: verify.py checks statistics
    by substring presence in the abstract, so a figure adjacent to a tag would
    be reported unverifiable if tags were left in.
    """
    from articlegen import render, sources

    payload = {
        "resultList": {
            "result": [
                {  # the full-featured record
                    "id": "38000001",
                    "source": "MED",
                    "title": "A <i>trial</i> of something",
                    "abstractText": "<h4>Background</h4>Depression affects 20% of adults.<h4>Results</h4>Improved.",
                    "pubYear": "2026",
                    "citedByCount": 7,
                    "doi": "10.1000/xyz",
                    "authorString": "Kim SH, Jang G",
                    # The real shape: Europe PMC gives surname and initials separately,
                    # and `fullName` surname-first — the opposite of OpenAlex.
                    "authorList": {
                        "author": [
                            {
                                "fullName": "Kim SH",
                                "lastName": "Kim",
                                "initials": "SH",
                                "firstName": "Su Hyun",
                            },
                            {
                                "fullName": "Jang G",
                                "lastName": "Jang",
                                "initials": "G",
                                "firstName": "Geunsoo",
                            },
                        ]
                    },
                    "journalInfo": {"journal": {"title": "J Affect Disord"}},
                    "pubType": "research-article; Randomized Controlled Trial",
                },
                {  # pubTypeList list-form (the real EPMC API shape; pubType flat field is null)
                    "id": "38000004",
                    "source": "MED",
                    "title": "Treatment outcomes in adults with bipolar disorder",
                    "abstractText": "Results of synthesis.",
                    "pubYear": "2023",
                    "citedByCount": 12,
                    "doi": "10.1001/jamapsychiatry.2023.2225",
                    "pubTypeList": {
                        "pubType": [
                            "Meta-Analysis",
                            "research-article",
                            "Systematic Review",
                            "Journal Article",
                        ]
                    },
                },
                {  # sparse: book chapter — no journal, no doi, bad year
                    "id": "PPR000002",
                    "source": "PPR",
                    "title": "Sparse record",
                    "abstractText": "An abstract.",
                    "pubYear": "n.d.",
                },
                {  # no abstract despite the filter — must be dropped, like the others do
                    "id": "38000003",
                    "source": "MED",
                    "title": "No abstract",
                    "pubYear": "2025",
                },
            ]
        }
    }

    class FakeResp:
        def json(self):
            return payload

    real = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: FakeResp()
        papers = sources.search_europe_pmc("depression", limit=4)
    finally:
        sources._get_with_retry = real

    check("abstract-less record dropped", len(papers) == 3)
    full, meta, sparse = papers
    check("markup stripped from the abstract", "<h4>" not in full.abstract)
    check("statistics survive stripping adjacent tags", "Depression affects 20% of adults." in full.abstract)
    check("markup stripped from the title", full.title == "A trial of something")
    check("string year becomes int", full.year == 2026)
    check("publication_types parsed from pubType", "randomized controlled trial" in full.publication_types)
    check(
        "publication_types parsed from pubTypeList.pubType list",
        "meta-analysis" in meta.publication_types and "systematic review" in meta.publication_types,
    )
    check(
        "classify_design identifies synthesis from pubTypeList alone",
        sources.classify_design(meta) == "synthesis",
    )
    # Europe PMC names arrive surname-first; the renderer takes the last token as
    # the surname, so they are normalised to given-name-first at parse time.
    # Passing `fullName` through printed "SH, K." for "Kim SH" in every reference.
    check("authors are normalised to given-name-first", full.authors == ["S H Kim", "G Jang"])
    check(
        "and render as a correct reference line", render._reference_authors(full) == "Kim, S. H. & Jang, G."
    )
    check("and as a correct short form", render._short_author(full) == "Kim & Jang")
    check(
        "a consortium author survives without a surname",
        sources._europe_pmc_author({"collectiveName": "GBD 2019 Collaborators"}) == "GBD 2019 Collaborators",
    )
    check(
        "a record with only fullName still yields a name",
        sources._europe_pmc_author({"fullName": "Lee K"}) == "Lee K",
    )
    check(
        "dotted initials are split too",
        sources._europe_pmc_author({"lastName": "Kim", "initials": "S.H."}) == "S H Kim",
    )
    check(
        "firstName is used when initials are absent",
        sources._europe_pmc_author({"lastName": "Kim", "firstName": "Su Hyun"}) == "Su Hyun Kim",
    )
    check("journal title found", full.venue == "J Affect Disord")
    check("europepmc url built from source+id", full.url.endswith("/MED/38000001"))
    check("unparseable year becomes None", sparse.year is None)
    check("missing doi/journal tolerated", sparse.doi == "" and sparse.venue == "")
    check("source is named in DATABASE_NAMES", "europe_pmc" in sources.DATABASE_NAMES)

    saved_providers = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    outcomes: list[dict] = []
    try:
        sources.search_semantic_scholar = lambda q, limit=15: []
        sources.search_openalex = lambda q, limit=15: []
        sources.search_europe_pmc = lambda q, limit=15: [full]
        sources.search_arxiv = lambda q, limit=15: []
        got = sources.gather_evidence(["q"], outcomes=outcomes, use_cache=False)
    finally:
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = saved_providers
    check(
        "gather_evidence queries europe_pmc",
        any(o["source"] == "europe_pmc" and o["count"] == 1 for o in outcomes) and len(got) == 1,
    )


def test_sample_size_never_reads_a_year_or_a_page_number() -> None:
    """A sample size is read as a fact, and a year or page number is never one (#244)."""
    import json

    from articlegen import sources

    for text in (
        "Data were collected from 2015 to 2019 in primary care.",
        "Reported in J Emerg Med 2019;21(4):123-130.",
        "With 1 in 5 people doing shift work...",
        "Scores on the 21-item Hamilton scale improved.",
        "Remission was reached by 36.8% of patients in the first step.",
        "Adults aged 65 years or older were eligible.",
    ):
        check(f"never a false positive: {text!r}", sources.sample_size(text) is None)

    for text, expected in (
        ("n = 1,204", 1204),
        ("28 431 unique participants", 28431),
        ("randomised 364 patients", 364),
        ("Of the 17 subjects treated", 17),
    ):
        check(f"reads the count in {text!r}", sources.sample_size(text) == expected)

    check("NCT id found", sources.registration_id("see NCT04655638") == "NCT04655638")
    check("ACTRN id found", sources.registration_id("see ACTRN12613000710729") == "ACTRN12613000710729")
    check("ISRCTN id found", sources.registration_id("see ISRCTN91737921") == "ISRCTN91737921")
    check("short NCT id rejected", sources.registration_id("see NCT123") == "")
    check("bare ISRCTN rejected", sources.registration_id("see ISRCTN alone") == "")
    check("lowercase id comes back uppercased", sources.registration_id("see nct04655638") == "NCT04655638")

    path = os.path.join(os.path.dirname(__file__), "real_abstracts.json")
    corpus = json.load(open(path, encoding="utf-8"))
    mismatches = []
    for entry in corpus:
        got_n = sources.sample_size(entry["abstract"])
        if got_n != entry.get("expect_n"):
            mismatches.append((entry["title"][:50], "n", got_n, entry.get("expect_n")))
        got_reg = sources.registration_id(entry["abstract"])
        if got_reg != entry.get("expect_registration", ""):
            mismatches.append(
                (entry["title"][:50], "registration", got_reg, entry.get("expect_registration", ""))
            )
    if mismatches:
        for title, field, got, expected in mismatches:
            print(f"      {title}: {field} got {got!r}, expected {expected!r}")
    check(f"sample size and registration match expectations on {len(corpus)} real abstracts", not mismatches)


def test_arxiv_parsing() -> None:
    """arXiv Atom entries parse into Papers, and an error entry is not one.

    arXiv is the only source that returns XML rather than JSON, the only one
    with no citation counts, and the only one that reports a bad query as a
    normal-looking entry — parsed naively that becomes a source titled "Error"
    in the reference list of a real article.
    """
    from articlegen import sources

    atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2306.08302v3</id>
        <published>2023-06-14T17:59:59Z</published>
        <title>Gravity batteries
  for grid storage</title>
        <summary>  Storage costs fell by
  38% over the decade.
        </summary>
        <author><name>Ada Lovelace</name></author>
        <author><name>Alan Turing</name></author>
        <arxiv:doi>10.1000/arxiv-example</arxiv:doi>
        <arxiv:journal_ref>Nature Energy 9, 1 (2024)</arxiv:journal_ref>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <published>bad-date</published>
        <title>A preprint that was never published</title>
        <summary>An abstract.</summary>
        <author><name>Grace Hopper</name></author>
      </entry>
      <entry>
        <id>http://arxiv.org/api/errors#incorrect_id_format</id>
        <title>Error</title>
        <summary>incorrect id format for 1234</summary>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2401.00002v1</id>
        <title>No abstract</title>
        <summary>   </summary>
      </entry>
    </feed>"""

    class FakeResp:
        text = atom

    seen = {}
    real = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: seen.update(params) or FakeResp()
        papers = sources.search_arxiv("gravity battery storage", limit=3)
    finally:
        sources._get_with_retry = real

    check("the error entry and the abstract-less one are dropped", len(papers) == 2)
    published, preprint = papers
    check("the title is unwrapped to one line", published.title == "Gravity batteries for grid storage")
    check(
        "statistics survive the line the abstract was wrapped at",
        "fell by 38% over the decade." in published.abstract,
    )
    check("the year comes from the published date", published.year == 2023)
    check("authors keep given-name-first order", published.authors == ["Ada Lovelace", "Alan Turing"])
    check(
        "a journal_ref is preferred over the preprint label", published.venue == "Nature Energy 9, 1 (2024)"
    )
    check("the arxiv doi is picked up", published.doi == "10.1000/arxiv-example")
    check("no journal_ref says preprint, so the reference list can", preprint.venue == "arXiv preprint")
    check("an unparseable date becomes None", preprint.year is None)
    check("arXiv publishes no citation counts", published.citation_count == 0)
    check("the abs url is kept as the link", preprint.url == "http://arxiv.org/abs/2401.00001v1")

    # The query expression, not the raw topic: `all:gravity battery storage`
    # searches arXiv for "gravity" alone.
    check(
        "multi-word topics are ANDed, not sent verbatim",
        seen["search_query"] == "all:gravity AND all:battery AND all:storage",
    )
    # `all:the` alone would match the whole archive, which is the only reason
    # function words are dropped — ANDing one excludes nothing.
    check(
        "function words are dropped, short content words are not",
        sources._arxiv_query("AI in the ED") == "all:AI AND all:ED",
    )
    check(
        "a query of nothing but function words still searches for them",
        sources._arxiv_query("in the of") == "all:in AND all:the AND all:of",
    )
    check(
        "the term count is capped",
        sources._arxiv_query(" ".join(f"term{i}" for i in range(20))).count(" AND ")
        == sources._ARXIV_MAX_TERMS - 1,
    )

    check("source is named in DATABASE_NAMES", "arxiv" in sources.DATABASE_NAMES)

    from articlegen.sources import Paper as _Paper

    saved_providers = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    order: list[str] = []
    published = _Paper(title="Shared Work", abstract="published abstract", year=2025, source="Europe PMC")
    preprint = _Paper(
        title="Shared Work",
        abstract="preprint abstract",
        year=2025,
        source="arXiv",
        is_preprint=True,
    )
    try:
        sources.search_semantic_scholar = lambda q, limit=15: order.append("semantic_scholar") or []
        sources.search_openalex = lambda q, limit=15: order.append("openalex") or []
        sources.search_europe_pmc = lambda q, limit=15: order.append("europe_pmc") or [published]
        sources.search_arxiv = lambda q, limit=15: order.append("arxiv") or [preprint]
        got = sources.gather_evidence(["q"], use_cache=False)
    finally:
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = saved_providers
    check("gather_evidence queries arxiv", "arxiv" in order)
    check(
        "arXiv is queried last, so the published version wins dedupe",
        order.index("arxiv") > order.index("europe_pmc")
        and len(got) == 1
        and got[0].source == "Europe PMC"
        and not got[0].is_preprint,
    )


def test_titles_arrive_without_markup() -> None:
    """Publisher markup never reaches a Paper title (issue #140).

    OpenAlex passes JATS through, so a real cited title arrived as
    "The <scp>Nurse-Police</scp> ... (<scp>N-PACT</scp>): ...". The tags reached
    Table 1, the reference list and the writer's prompt, and they defeated
    dedupe: `_normalize_title` keeps "scp" as a word, so the tagged and untagged
    copies of one paper were cited as two references.
    """
    from articlegen import sources
    from articlegen.sources import Paper, _normalize_title, _strip_title_markup

    clean = "The Nurse-Police Assistance Crisis Team (N-PACT): A new role for nursing"

    # Both spacings the publisher may send: tags tight against the bracket, and
    # tags with the space the markup itself introduced.
    tight = "The <scp>Nurse-Police</scp> Assistance Crisis Team (<scp>N-PACT</scp>): A new role for nursing"
    spaced = (
        "The <scp>Nurse-Police</scp> Assistance Crisis Team ( <scp>N-PACT</scp> ): A new role for nursing"
    )
    check("tags removed and spacing normalised", _strip_title_markup(tight) == clean)
    check("and the spaces the tags left are closed too", _strip_title_markup(spaced) == clean)

    # Case and attributes.
    check("uppercase tags go too", _strip_title_markup("A <SCP>MDMA</SCP> trial") == "A MDMA trial")
    check(
        "attributes do not save a tag",
        _strip_title_markup('Effects of <i class="genus">Lactobacillus</i> on IBS')
        == "Effects of Lactobacillus on IBS",
    )
    check(
        "sub/sup go too",
        _strip_title_markup("Serum 25(OH)D<sub>3</sub> and CO<sub>2</sub>") == "Serum 25(OH)D3 and CO2",
    )

    # Negative control: comparison operators are not markup. A generic
    # `<[^>]+>` sweep eats "<65 versus >" and the title loses its meaning.
    operators = "Outcomes in adults aged <65 versus >80 years"
    check("comparison operators survive", _strip_title_markup(operators) == operators)

    # The choke point: every Paper, whichever API built it.
    check("Paper cleans its own title", Paper(title=tight, abstract="a").title == clean)

    # Which is what restores dedupe.
    check(
        "tagged and untagged copies now dedupe together",
        _normalize_title(Paper(title=tight, abstract="a").title)
        == _normalize_title(Paper(title=clean, abstract="a").title),
    )

    # And through a real OpenAlex parse, since that is where it came from.
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "title": tight,
                "publication_year": 2024,
                "cited_by_count": 3,
                "abstract_inverted_index": {"An": [0], "abstract.": [1]},
                "authorships": [{"author": {"display_name": "Ann Ab"}}],
                "primary_location": {
                    "source": {"display_name": "J Psychiatr Nurs"},
                    "landing_page_url": "https://example.org/1",
                },
                "doi": "10.1000/npact",
            }
        ]
    }

    class FakeResp:
        def json(self):
            return payload

    real = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: FakeResp()
        papers = sources._openalex_page("nurse police", limit=1)
    finally:
        sources._get_with_retry = real
    check("an OpenAlex record parses with a clean title", papers[0].title == clean)


def test_candidate_papers_dedupe_by_doi() -> None:
    """Papers are deduped by normalised DOI first, then by title (issue #139).

    Two of three recent runs cited one paper twice because the search sources
    spell the same DOI three ways (resolver URL, mixed case, bare) and the
    titles differed by a subtitle or publisher markup.
    """
    from articlegen import sources
    from articlegen.sources import Paper, _normalize_doi

    # 1. _normalize_doi unit checks
    expected = "10.1001/jamapsychiatry.2025.1317"
    check("bare lowercase DOI normalises", _normalize_doi("10.1001/jamapsychiatry.2025.1317") == expected)
    check("mixed-case DOI is lowercased", _normalize_doi("10.1001/JAMAPsychiatry.2025.1317") == expected)
    check(
        "https://doi.org/ prefix stripped",
        _normalize_doi("https://doi.org/10.1001/jamapsychiatry.2025.1317") == expected,
    )
    check(
        "http://dx.doi.org/ prefix stripped",
        _normalize_doi("http://dx.doi.org/10.1001/jamapsychiatry.2025.1317") == expected,
    )
    check(
        "doi: prefix stripped and trimmed",
        _normalize_doi("doi: 10.1001/JAMAPsychiatry.2025.1317") == expected,
    )
    check(
        "surrounding whitespace and punctuation stripped",
        _normalize_doi("  https://doi.org/10.1001/jamapsychiatry.2025.1317.  ") == expected,
    )
    check("empty DOI returns empty string", _normalize_doi("") == "")
    # Junk values ("n/a", "unknown") must return "" rather than becoming a shared merge key
    # that would collapse unrelated records into one.
    check("junk non-DOI returns empty string", _normalize_doi("n/a") == "")
    check("unknown non-DOI returns empty string", _normalize_doi("unknown") == "")

    reals = (
        sources.search_semantic_scholar,
        sources.search_openalex,
        sources.search_europe_pmc,
        sources.search_arxiv,
    )
    try:
        sources.search_semantic_scholar = lambda q, limit=15: []
        sources.search_arxiv = lambda q, limit=15: []

        # 2. Different casings/prefixes merge, keeping richer metadata and first-seen identity
        oa_thin = Paper(
            title="Janik Study: A Randomized Trial on Psychiatric Care",
            abstract="Abstract from OpenAlex",
            doi="https://doi.org/10.1001/jamapsychiatry.2025.1317",
            citation_count=0,
            year=None,
            source="openalex",
        )
        epmc_rich = Paper(
            title="Janik Study",
            abstract="Abstract from EPMC",
            doi="10.1001/JAMAPsychiatry.2025.1317",
            pmcid="PMC55",
            is_open_access=True,
            citation_count=12,
            year=2025,
            source="europe_pmc",
        )
        sources.search_openalex = lambda q, limit=15: [oa_thin]
        sources.search_europe_pmc = lambda q, limit=15: [epmc_rich]
        sources.clear_search_cache()
        merged = sources.gather_evidence(["q"], use_cache=False)

        check("same DOI in different formats merges to one record", len(merged) == 1)
        # First-seen title wins: this preserves the invariant that arXiv querying last
        # discards a preprint in favour of the peer-reviewed published version.
        check(
            "first-seen title is kept",
            merged[0].title == "Janik Study: A Randomized Trial on Psychiatric Care",
        )
        check("pmcid is enriched from duplicate", merged[0].pmcid == "PMC55" and merged[0].is_open_access)
        check("citation count is enriched from duplicate", merged[0].citation_count == 12)
        check("year is enriched from duplicate", merged[0].year == 2025)

        # 3. No-DOI records still dedupe by title
        no_doi_1 = Paper(title="No DOI Study", abstract="Abs 1", doi="")
        no_doi_2 = Paper(title="No DOI Study", abstract="Abs 2", doi="")
        sources.search_openalex = lambda q, limit=15: [no_doi_1]
        sources.search_europe_pmc = lambda q, limit=15: [no_doi_2]
        sources.clear_search_cache()
        merged_no_doi = sources.gather_evidence(["q"], use_cache=False)
        check("no-DOI records still dedupe by title", len(merged_no_doi) == 1)

        # 4. Distinct DOIs never merge on DOI
        diff_1 = Paper(title="Title A", abstract="Abs A", doi="10.1000/1")
        diff_2 = Paper(title="Title B", abstract="Abs B", doi="10.1000/2")
        sources.search_openalex = lambda q, limit=15: [diff_1]
        sources.search_europe_pmc = lambda q, limit=15: [diff_2]
        sources.clear_search_cache()
        merged_diff = sources.gather_evidence(["q"], use_cache=False)
        check("distinct DOIs and titles never merge", len(merged_diff) == 2)

        # Same title with distinct DOIs still merges via title fallback (the preprint case)
        preprint_pub_1 = Paper(title="Same Title Everywhere", abstract="Pub abs", doi="10.1000/journal.1")
        preprint_pub_2 = Paper(title="Same Title Everywhere", abstract="Preprint abs", doi="10.48550/arxiv.1")
        sources.search_openalex = lambda q, limit=15: [preprint_pub_1]
        sources.search_europe_pmc = lambda q, limit=15: [preprint_pub_2]
        sources.clear_search_cache()
        merged_preprint = sources.gather_evidence(["q"], use_cache=False)
        check(
            "same title with different DOIs merges via title (preprint vs published)",
            len(merged_preprint) == 1,
        )

    finally:
        (
            sources.search_semantic_scholar,
            sources.search_openalex,
            sources.search_europe_pmc,
            sources.search_arxiv,
        ) = reals
        sources.clear_search_cache()


def test_preprints_are_marked_as_preprints() -> None:
    """Preprints are detected and marked in references and Table 1 (issue #144).

    A recent draft cited a Research Square preprint (10.21203/rs.3.rs-9924877/v1)
    beside a Cochrane review with nothing to tell them apart except a blank journal
    cell in Table 1.
    """
    from articlegen import render, sources
    from articlegen.sources import Paper, _looks_like_preprint

    # 1. Identifier detection
    check("Research Square DOI flagged", _looks_like_preprint("10.21203/rs.3.rs-9924877/v1", ""))
    check(
        "Research Square resolver URL flagged",
        _looks_like_preprint("https://doi.org/10.21203/rs.3.rs-1/v1", ""),
    )
    check("bioRxiv/medRxiv date-format DOI flagged", _looks_like_preprint("10.1101/2024.03.01.583912", ""))
    check(
        "CSH journal Genome Research negative control not flagged",
        not _looks_like_preprint("10.1101/gr.123456", ""),
    )
    check(
        "CSH journal Perspectives negative control not flagged",
        not _looks_like_preprint("10.1101/cshperspect.a012345", ""),
    )
    check("arXiv registered DOI flagged (mixed-case)", _looks_like_preprint("10.48550/arXiv.2401.00001", ""))
    check("arXiv URL with no DOI flagged", _looks_like_preprint("", "https://arxiv.org/abs/2401.00001"))
    check(
        "ordinary journal DOI not flagged", not _looks_like_preprint("10.1001/jamapsychiatry.2025.1317", "")
    )
    check("empty identifier not flagged", not _looks_like_preprint("", ""))

    # 2. The choke point in Paper.__post_init__
    p_preprint = Paper(title="T", abstract="a", doi="10.21203/rs.3.rs-1/v1")
    check("Paper dataclass identifies preprint on construction", p_preprint.is_preprint is True)
    p_journal = Paper(title="T", abstract="a", doi="10.1001/jamapsychiatry.2025.1317")
    check("Paper dataclass leaves journal paper unflagged", p_journal.is_preprint is False)

    # 3. Parsers
    # OpenAlex type=preprint
    oa_payload = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "title": "OA Preprint",
                "publication_year": 2024,
                "cited_by_count": 0,
                "abstract_inverted_index": {"An": [0], "abstract.": [1]},
                "authorships": [{"author": {"display_name": "Author A"}}],
                "primary_location": {
                    "source": {"display_name": ""},
                    "landing_page_url": "https://example.org/1",
                },
                "doi": "10.1000/ordinary-doi",
                "type": "preprint",
            }
        ]
    }

    class FakeOAResp:
        def json(self):
            return oa_payload

    # Europe PMC source=PPR vs source=MED
    epmc_payload = {
        "resultList": {
            "result": [
                {
                    "id": "PPR123",
                    "source": "PPR",
                    "title": "EPMC Preprint",
                    "pubYear": "2024",
                    "authorList": {"author": [{"fullName": "Author B"}]},
                    "abstractText": "EPMC preprint abstract.",
                    "doi": "10.1000/ordinary-epmc-doi",
                    "pubType": "preprint",
                },
                {
                    "id": "MED123",
                    "source": "MED",
                    "title": "EPMC Journal Paper",
                    "pubYear": "2024",
                    "authorList": {"author": [{"fullName": "Author C"}]},
                    "abstractText": "EPMC journal abstract.",
                    "doi": "10.1000/ordinary-med-doi",
                    "journalInfo": {"journal": {"title": "Journal of Medicine"}},
                },
            ]
        }
    }

    class FakeEPMCResp:
        def json(self):
            return epmc_payload

    # arXiv Atom XML sample
    atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <published>2024-01-01T00:00:00Z</published>
        <title>arXiv Paper</title>
        <summary>arXiv abstract</summary>
        <author><name>Author D</name></author>
        <arxiv:doi>10.1000/arxiv-doi</arxiv:doi>
        <arxiv:journal_ref>Nature Energy 9, 1 (2024)</arxiv:journal_ref>
      </entry>
    </feed>"""

    class FakeArxivResp:
        text = atom

    real_get = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: FakeOAResp()
        oa_papers = sources._openalex_page("test query", limit=1)
        check("OpenAlex type=preprint sets is_preprint", oa_papers[0].is_preprint is True)

        sources._get_with_retry = lambda url, params, headers: FakeEPMCResp()
        epmc_papers = sources.search_europe_pmc("test query", limit=2)
        check("Europe PMC PPR source sets is_preprint", epmc_papers[0].is_preprint is True)
        check("Europe PMC MED source leaves is_preprint False", epmc_papers[1].is_preprint is False)

        sources._get_with_retry = lambda url, params, headers: FakeArxivResp()
        arxiv_papers = sources.search_arxiv("test query", limit=1)
        check("arXiv search unconditionally sets is_preprint", arxiv_papers[0].is_preprint is True)
    finally:
        sources._get_with_retry = real_get

    # 4. Rendering
    paper_preprint = Paper(
        title="Preprint Study",
        abstract="Abstract of preprint",
        authors=["Alice Smith"],
        doi="10.21203/rs.3.rs-9924877/v1",
        year=2024,
        venue="",
    )
    paper_journal = Paper(
        title="Cochrane Review",
        abstract="Abstract of Cochrane review",
        authors=["Bob Jones"],
        doi="10.1002/14651858.CD001",
        year=2023,
        venue="Cochrane Database Syst Rev",
    )
    cited_pair = [paper_preprint, paper_journal]

    t_html = render._table_html(cited_pair, {})
    check("Table 1 HTML marks preprint in Source column", "Preprint" in t_html)
    check("Table 1 HTML keeps journal venue", "Cochrane Database Syst Rev" in t_html)

    t_md = render._table_markdown(cited_pair, {})
    check("Table 1 Markdown marks preprint in Source column", "Preprint" in t_md)
    check("Table 1 Markdown keeps journal venue", "Cochrane Database Syst Rev" in t_md)

    article_payload = {
        "title": "A Test Review Article",
        "abstract": "Summary with references [1] and [2].",
        "keywords": ["testing"],
        "evidence_note": "Evidence note [1].",
        "featured_study": {"source_index": 1, "method": "Trial", "results": "Results"},
        "sections": [
            {"heading": "Introduction", "paragraphs": ["Intro referencing [1] and [2]."]},
            {"heading": "Conclusions", "paragraphs": ["Conclusion [1]."]},
        ],
        "key_points": ["Key point referencing [2]."],
        "glossary": [],
        "references": [1, 2],
    }

    h_out = render.render_article(article_payload, cited_pair, "test topic", None, None, None)
    md_out = render.render_markdown(article_payload, cited_pair, "test topic", None, None, None)

    marker = "(preprint, not peer reviewed)"
    check("HTML render has preprint marker exactly once", h_out.count(marker) == 1)
    check("Markdown render has preprint marker exactly once", md_out.count(marker) == 1)

    # 5. _merge_duplicate adoption
    kept_no_doi = Paper(title="Duplicate Study", abstract="Abs", doi="", url="")
    dup_preprint_doi = Paper(title="Duplicate Study", abstract="Abs", doi="10.21203/rs.3.rs-9924877/v1")
    sources._merge_duplicate(kept_no_doi, dup_preprint_doi)
    check("adopting preprint DOI in merge sets is_preprint", kept_no_doi.is_preprint is True)

    kept_published = Paper(
        title="Published Paper", abstract="Abs", doi="10.1001/jamapsychiatry.2025.1317", is_preprint=False
    )
    dup_arxiv = Paper(title="Published Paper", abstract="Abs", doi="10.48550/arXiv.1", is_preprint=True)
    sources._merge_duplicate(kept_published, dup_arxiv)
    check(
        "published paper does not inherit preprint flag across merge when kept has DOI",
        kept_published.is_preprint is False,
    )


def test_retracted_records_never_reach_the_writer() -> None:
    """A clinical evidence tool that cites a retracted paper without saying so
    has a gap that matters (issue #242). OpenAlex's `is_retracted` and
    Crossref's `update-to`/`is-corrected-by` are one field away.
    """

    from articlegen import render, sources, writer
    from articlegen.sources import Paper

    # 1. The field is requested.
    check("OpenAlex asks for is_retracted", "is_retracted" in sources._OA_FIELDS)

    # 2. _openalex_page reads it.
    oa_payload = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "title": "Retracted work",
                "publication_year": 2024,
                "cited_by_count": 0,
                "abstract_inverted_index": {"An": [0], "abstract.": [1]},
                "authorships": [{"author": {"display_name": "Author A"}}],
                "primary_location": {
                    "source": {"display_name": ""},
                    "landing_page_url": "https://example.org/1",
                },
                "doi": "10.1000/retracted-doi",
                "type": "article",
                "is_retracted": True,
            },
            {
                "id": "https://openalex.org/W2",
                "title": "Sound work",
                "publication_year": 2024,
                "cited_by_count": 0,
                "abstract_inverted_index": {"An": [0], "abstract.": [1]},
                "authorships": [{"author": {"display_name": "Author B"}}],
                "primary_location": {
                    "source": {"display_name": ""},
                    "landing_page_url": "https://example.org/2",
                },
                "doi": "10.1000/sound-doi",
                "type": "article",
            },
        ]
    }

    class FakeOAResp:
        def json(self):
            return oa_payload

    real_get = sources._get_with_retry
    try:
        sources._get_with_retry = lambda url, params, headers: FakeOAResp()
        oa_papers = sources._openalex_page("test query", limit=2)
        check("OpenAlex is_retracted=True is read", oa_papers[0].is_retracted is True)
        check("absent is_retracted reads False, not None", oa_papers[1].is_retracted is False)
    finally:
        sources._get_with_retry = real_get

    # 3. check_record_status
    real_get = sources._get_with_retry
    real_ttl = sources._CACHE_TTL
    sources._CACHE_TTL = 0
    urls_called: list[str] = []

    def fake_status_get(url, params, headers):
        urls_called.append(url)
        if url == sources.OPENALEX_URL:

            class R:
                def json(self):
                    return {"results": [{"id": "W1", "is_retracted": True}]}

            return R()
        if url.startswith("https://api.crossref.org"):

            class R:
                def json(self):
                    return {"message": {"update-to": [{"type": "correction"}]}}

            return R()
        raise AssertionError(f"unexpected url {url}")

    try:
        sources._get_with_retry = fake_status_get
        p = Paper(title="T", abstract="a", doi="10.1000/ss-doi", source="Semantic Scholar")
        sources.check_record_status(p)
        check("Semantic Scholar record flagged retracted", p.is_retracted is True)
        check("Semantic Scholar record gets a correction note", p.correction_note == "Corrected")

        urls_called.clear()
        p_oa = Paper(title="T", abstract="a", doi="10.1000/oa-doi", source="OpenAlex")
        sources.check_record_status(p_oa)
        check(
            "OpenAlex-sourced record makes no OpenAlex retraction call",
            sources.OPENALEX_URL not in urls_called,
        )
        check(
            "OpenAlex-sourced record still makes the Crossref call",
            any(u.startswith("https://api.crossref.org") for u in urls_called),
        )

        def fake_is_corrected_by(url, params, headers):
            if url == sources.OPENALEX_URL:

                class R:
                    def json(self):
                        return {"results": []}

                return R()

            class R:
                def json(self):
                    return {"message": {"relation": {"is-corrected-by": [{"id": "10.1/x"}]}}}

            return R()

        sources._get_with_retry = fake_is_corrected_by
        p2 = Paper(title="T", abstract="a", doi="10.1000/corrected-doi")
        sources.check_record_status(p2)
        check("is-corrected-by relation alone yields Corrected", p2.correction_note == "Corrected")

        def fake_eoc(url, params, headers):
            if url == sources.OPENALEX_URL:

                class R:
                    def json(self):
                        return {"results": []}

                return R()

            class R:
                def json(self):
                    return {"message": {"update-to": [{"type": "expression_of_concern"}]}}

            return R()

        sources._get_with_retry = fake_eoc
        p3 = Paper(title="T", abstract="a", doi="10.1000/eoc-doi")
        sources.check_record_status(p3)
        check(
            "expression_of_concern update type yields the matching note",
            p3.correction_note == "Expression of concern",
        )

        def fake_empty(url, params, headers):
            if url == sources.OPENALEX_URL:

                class R:
                    def json(self):
                        return {"results": []}

                return R()

            class R:
                def json(self):
                    return {"message": {}}

            return R()

        sources._get_with_retry = fake_empty
        p4 = Paper(title="T", abstract="a", doi="10.1000/empty-doi")
        sources.check_record_status(p4)
        check("no update relation leaves correction_note empty", p4.correction_note == "")

        calls = []
        sources._get_with_retry = lambda url, params, headers: calls.append(url)
        p5 = Paper(title="T", abstract="a", doi="")
        sources.check_record_status(p5)
        check("a paper with no DOI makes no calls at all", calls == [])

        def fake_fails(url, params, headers):
            raise sources.SearchFailure("boom")

        sources._get_with_retry = fake_fails
        p6 = Paper(title="T", abstract="a", doi="10.1000/fails-doi")
        sources.check_record_status(p6)  # must not raise
        check(
            "a soft failure leaves the paper untouched", p6.is_retracted is False and p6.correction_note == ""
        )
    finally:
        sources._get_with_retry = real_get
        sources._CACHE_TTL = real_ttl

    # 4. resolve_pmcid invokes check_record_status and logs both Europe PMC and
    #    Unpaywall failures with the DOI when they refuse.
    status_calls: list[str] = []
    saved_status = sources.check_record_status
    saved_get_4 = sources._get_with_retry
    saved_ttl_4 = sources._CACHE_TTL
    try:
        sources._CACHE_TTL = 0

        def _spy_status(paper, use_cache=True, log=lambda m: None):
            status_calls.append(paper.doi)

        def _fail_search(*a, **kw):
            raise sources.SearchFailure("HTTP 503")

        sources.check_record_status = _spy_status
        sources._get_with_retry = _fail_search
        logs_4: list[str] = []
        probe_paper = Paper(title="Status check", abstract="a", doi="10.1000/status-test")
        sources.resolve_pmcid(probe_paper, use_cache=False, log=logs_4.append)
    finally:
        sources.check_record_status = saved_status
        sources._get_with_retry = saved_get_4
        sources._CACHE_TTL = saved_ttl_4
    joined_4 = "\n".join(logs_4)
    check(
        "resolve_pmcid keeps its two named failures",
        "europe_pmc DOI lookup failed" in joined_4 and "unpaywall lookup failed" in joined_4,
    )
    check(
        "resolve_pmcid keeps its two named failure log lines",
        joined_4.count("failed for 10.1000/status-test") == 2,
    )
    check("resolve_pmcid calls the status check", status_calls == ["10.1000/status-test"])

    # 5. _merge_duplicate: retraction IS OR'd, unlike is_preprint.
    kept = Paper(title="Dup", abstract="a", doi="10.1000/kept-doi", is_retracted=False)
    dup = Paper(title="Dup", abstract="a", doi="10.1000/dup-doi", is_retracted=True)
    sources._merge_duplicate(kept, dup)
    check("is_retracted IS OR'd across a merge", kept.is_retracted is True)

    kept_published = Paper(
        title="Published Paper", abstract="Abs", doi="10.1001/jamapsychiatry.2025.1317", is_preprint=False
    )
    dup_arxiv = Paper(title="Published Paper", abstract="Abs", doi="10.48550/arXiv.1", is_preprint=True)
    sources._merge_duplicate(kept_published, dup_arxiv)
    check(
        "is_preprint is still not OR'd across a merge when kept already has a DOI",
        kept_published.is_preprint is False,
    )

    # 6. The writer never sees a retracted record — the "done means".
    papers = [
        Paper(title="First paper", abstract="Abstract one", doi="10.1000/p1", year=2020),
        Paper(
            title="Retracted paper", abstract="Abstract two", doi="10.1000/p2", year=2021, is_retracted=True
        ),
        Paper(title="Third paper", abstract="Abstract three", doi="10.1000/p3", year=2022),
    ]
    curation = {
        "relevance": {1: "direct", 2: "direct", 3: "direct"},
        "most_relevant_index": 1,
        "counts": {"direct": 3, "related": 0, "tangential": 0},
    }
    context, _ = writer._writer_context("topic", papers, "", curation, kind="briefing")
    check("retracted paper's title is not in the writer context", "Retracted paper" not in context)
    check("SOURCE 3 numbering is not re-packed", "SOURCE 3" in context)
    check("SOURCE 2 block is gone", "SOURCE 2\n" not in context)
    check("the context names a retracted record as withheld", "retracted" in context.lower())

    format_only = writer._format_sources(papers, omit={2})
    check("_format_sources omits by index the same way", "Retracted paper" not in format_only)
    check("_format_sources keeps the untouched numbering", "SOURCE 3" in format_only)

    # 7. Table 1 and Methods.
    retracted_paper = Paper(
        title="Retracted Study",
        abstract="Abs",
        doi="10.1000/r1",
        year=2021,
        venue="Some Journal",
        is_retracted=True,
    )
    journal_paper = Paper(
        title="Journal Study", abstract="Abs", doi="10.1000/j1", year=2021, venue="Another Journal"
    )
    cited_pair = [retracted_paper, journal_paper]
    check("Table 1 HTML prints Retracted", "Retracted" in render._table_html(cited_pair, {}))
    check("Table 1 Markdown prints Retracted", "Retracted" in render._table_markdown(cited_pair, {}))

    check("_retracted_count counts screened retracted records", render._retracted_count(papers) == 1)

    with_retractions = render._methods_paragraphs(None, 40, 8, "topic", n_retracted=2)["search"]
    check("Methods names the retraction count", "2" in with_retractions)
    check("Methods says 'retracted'", "retracted" in with_retractions.lower())
    without_retractions = render._methods_paragraphs(None, 40, 8, "topic", n_retracted=0)["search"]
    check(
        "Methods says nothing about retraction when there is none",
        "retracted" not in without_retractions.lower(),
    )
    for word in ("GRADE", "risk of bias", "quality", "appraisal"):
        check(
            f"Methods retraction sentence carries no {word!r}", word.lower() not in with_retractions.lower()
        )

    # 8. The correction note reaches both renderers, and a corrected paper is
    # never omitted.
    corrected_paper = Paper(
        title="Corrected Study",
        abstract="Abs",
        doi="10.1000/c1",
        year=2022,
        venue="Journal X",
        correction_note="Corrected",
    )
    plain_paper = Paper(title="Plain Study", abstract="Abs", doi="10.1000/pl1", year=2022, venue="Journal Y")
    correction_pair = [corrected_paper, plain_paper]
    article_payload = {
        "title": "A Test Review Article",
        "abstract": "Summary with references [1] and [2].",
        "keywords": ["testing"],
        "evidence_note": "Evidence note [1].",
        "featured_study": {"source_index": 1, "method": "Trial", "results": "Results"},
        "sections": [
            {"heading": "Introduction", "paragraphs": ["Intro referencing [1] and [2]."]},
            {"heading": "Conclusions", "paragraphs": ["Conclusion [1]."]},
        ],
        "key_points": ["Key point referencing [2]."],
        "glossary": [],
        "references": [1, 2],
    }
    h_out = render.render_article(article_payload, correction_pair, "test topic", None, None, None)
    md_out = render.render_markdown(article_payload, correction_pair, "test topic", None, None, None)
    check("HTML render has the correction note exactly once", h_out.count("(Corrected)") == 1)
    check("Markdown render has the correction note exactly once", md_out.count("(Corrected)") == 1)

    corrected_curation = {
        "relevance": {1: "direct", 2: "direct"},
        "most_relevant_index": 1,
        "counts": {"direct": 2, "related": 0, "tangential": 0},
    }
    corrected_context, _ = writer._writer_context(
        "topic", correction_pair, "", corrected_curation, kind="briefing"
    )
    check("a corrected paper is not omitted from the writer context", "Corrected Study" in corrected_context)


def test_arxiv_rate_limit_is_honoured() -> None:
    """arXiv asks for three seconds between requests; there is no key to throttle.

    Ignoring it gets the egress IP blocked, and on the hosted backend that IP is
    shared with every other user of the deployment.
    """
    from articlegen import sources

    class FakeResp:
        text = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    slept = []
    real_get, real_sleep = sources._get_with_retry, sources.time.sleep
    real_last = sources._arxiv_last_call
    try:
        sources._get_with_retry = lambda url, params, headers: FakeResp()
        sources.time.sleep = lambda s: slept.append(s)
        sources._arxiv_last_call = 0.0
        sources.search_arxiv("first")
        check("the first call in a cold process does not wait", not slept)
        sources.search_arxiv("second")
        check(
            "a back-to-back call waits out the interval",
            len(slept) == 1 and 0 < slept[0] <= sources._ARXIV_MIN_INTERVAL,
        )
    finally:
        sources._get_with_retry, sources.time.sleep = real_get, real_sleep
        sources._arxiv_last_call = real_last


def test_openalex_reaches_for_recent_work_as_well() -> None:
    """The evidence pool skewed old, and ranking alone could not fix it.

    OpenAlex's relevance ordering returns old, heavily-cited work: measured over
    three topics the median year of a 20-paper page was 2006-2016, with 13-18 of
    20 published before 2015 (issue #38). Ranking only reorders what it is given,
    and a bigger page makes it worse — one page of 50 returned *more* pre-2015
    work, because it goes deeper into the same ordering.

    So the source now issues a second, date-filtered query over the same terms
    and merges. Live, that moved the median to 2018-2020 and tripled the count of
    2020-or-later papers while leaving the pre-2015 count untouched — recent work
    reaches the pool without a cutoff excluding foundational work.
    """
    from articlegen import sources
    from articlegen.sources import Paper

    calls = []

    def fake_page(query, limit, from_year=None):
        calls.append({"query": query, "limit": limit, "from_year": from_year})
        if from_year:
            return [
                Paper(title="Recent study", abstract="a", year=from_year + 3, doi="10.1/recent"),
                Paper(title="Shared study", abstract="a", year=from_year + 1, doi="10.1/shared"),
            ]
        return [
            Paper(title="Old classic", abstract="a", year=1998, doi="10.1/old"),
            Paper(title="Shared study", abstract="a", year=from_year or 2020, doi="10.1/shared"),
        ]

    real = sources._openalex_page
    try:
        sources._openalex_page = fake_page
        papers = sources.search_openalex("sleep", limit=10)
    finally:
        sources._openalex_page = real

    check("both a plain and a dated query are issued", len(calls) == 2)
    check("the plain query carries no date filter", calls[0]["from_year"] is None)
    check("the companion query does", isinstance(calls[1]["from_year"], int))
    import datetime as _dt

    check("and reaches back a sensible window", 0 < _dt.date.today().year - calls[1]["from_year"] <= 15)
    check("both use the same search terms", calls[0]["query"] == calls[1]["query"])

    titles = [p.title for p in papers]
    check("the old classic is kept", "Old classic" in titles)
    check("recent work is added", "Recent study" in titles)
    check("the overlap is deduplicated", titles.count("Shared study") == 1)

    # If the companion query refuses, the relevance results must still stand.
    def half_failing(query, limit, from_year=None):
        if from_year:
            raise sources.SearchFailure("HTTP 429")
        return [Paper(title="Only result", abstract="a", year=2001)]

    attempts = []

    def half_failing_counted(query, limit, from_year=None):
        attempts.append(from_year)
        if from_year:
            raise sources.SearchFailure("HTTP 429")
        return [Paper(title="Only result", abstract="a", year=2001)]

    try:
        sources._recency_query_refused = False
        sources._openalex_page = half_failing_counted
        survived = sources.search_openalex("sleep", limit=10)
        # A second query in the same run must not re-attempt the dead one: the
        # limits are per-minute, so retrying costs three tries and ~10s each.
        sources.search_openalex("sleep again", limit=10)
    finally:
        sources._openalex_page = real
        sources._recency_query_refused = False
    check(
        "a refused recency query does not lose the plain results",
        [p.title for p in survived] == ["Only result"],
    )
    check("and is not retried for the rest of the run", sum(1 for a in attempts if a) == 1)


def test_ranking() -> None:
    from articlegen.sources import Paper, _rank_score

    terms = {"schizophrenia", "light"}
    on_topic = Paper(
        title="Light therapy in schizophrenia",
        abstract="light schizophrenia trial",
        year=2020,
        citation_count=50,
    )
    famous = Paper(title="A review of depression", abstract="depression mood", year=2011, citation_count=5000)
    check("on-topic outranks famous off-topic", _rank_score(on_topic, terms) > _rank_score(famous, terms))


def test_recency_actually_counts() -> None:
    """Recency must be able to outweigh citation count, within reason.

    It used to be `year / 1000`, spanning 0.02 across two decades while the
    citation term spans 0-4 — arithmetically a rounding error. A real search
    returned a median paper year of 2013 with only 2 of 20 papers from 2020 or
    later, which pushes the writer towards broad old reviews that carry fewer
    specific findings than recent trials.
    """
    from articlegen.sources import RECENCY_HALF_LIFE, Paper, _rank_score

    now = 2026
    terms: set[str] = set()
    old_famous = Paper(title="A", abstract="a", year=2003, citation_count=2750)
    recent_solid = Paper(title="B", abstract="b", year=2025, citation_count=100)
    check(
        "a recent solid paper beats an old famous one",
        _rank_score(recent_solid, terms, now) > _rank_score(old_famous, terms, now),
    )

    # But citations must still count — not merely "newest wins".
    recent_ignored = Paper(title="C", abstract="c", year=2026, citation_count=0)
    recent_cited = Paper(title="D", abstract="d", year=2026, citation_count=500)
    check(
        "among equally recent papers, citations still decide",
        _rank_score(recent_cited, terms, now) > _rank_score(recent_ignored, terms, now),
    )

    # And topic relevance still dominates both — it's the primary sort key.
    off_topic_new = Paper(title="unrelated", abstract="unrelated", year=2026, citation_count=9999)
    on_topic_old = Paper(title="shift work sleep", abstract="shift work sleep", year=2005, citation_count=1)
    topic_terms = {"shift", "work", "sleep"}
    check(
        "topic relevance still outranks recency and fame",
        _rank_score(on_topic_old, topic_terms, now) > _rank_score(off_topic_new, topic_terms, now),
    )

    # Beyond the half-life the recency bonus is spent, not negative.
    ancient = Paper(title="E", abstract="e", year=now - RECENCY_HALF_LIFE - 30, citation_count=10)
    older_still = Paper(title="F", abstract="f", year=now - RECENCY_HALF_LIFE - 60, citation_count=10)
    check(
        "recency decays to zero rather than going negative",
        _rank_score(ancient, terms, now) == _rank_score(older_still, terms, now),
    )

    check(
        "a missing year does not crash or win",
        _rank_score(Paper(title="G", abstract="g", year=None), terms, now)[1] >= 0,
    )


def test_pubmed_discovery() -> None:
    from unittest.mock import patch

    from articlegen import sources
    from articlegen.render import _methods_paragraphs

    rows = [
        {"pmid": "12", "title": "Test paper", "abstract": "Trial result"},
        {"pmid": "13", "title": "Only a title"},
    ]
    mirror = sources.Paper(
        title="Test paper",
        abstract="Result",
        year=2025,
        url="https://europepmc.org/article/MED/12",
        is_preprint=True,
    )
    with (
        patch.object(sources.paperfetch, "pubmed_records", return_value=rows) as lookup,
        patch.object(sources, "search_europe_pmc", return_value=[mirror]),
    ):
        outcomes = []
        papers = sources.gather_evidence([], pubmed_query="trial[tiab]", use_cache=False, outcomes=outcomes)
    check(
        "PubMed runs its own query exactly once",
        lookup.call_count == 1 and outcomes[0]["query"] == "trial[tiab]",
    )
    check(
        "PMID-only records keep a working link and exact-match metadata",
        len(papers) == 1
        and papers[0].link.endswith("/12/")
        and papers[0].year == 2025
        and papers[0].is_preprint,
    )
    metadata = {"databases": ["OpenAlex", "PubMed"], "queries": ["general"], "pubmed_query": "trial[tiab]"}
    check(
        "Methods distinguishes the PubMed search",
        "PubMed contributed results for ‘trial[tiab]’"
        in _methods_paragraphs(metadata, 1, 1, "topic")["search"],
    )
    with patch.object(sources, "search_pubmed", side_effect=sources.SearchFailure("unavailable")):
        outcomes = []
        missing = sources.gather_evidence([], pubmed_query="other", use_cache=False, outcomes=outcomes)
    check(
        "Unavailable PubMed is recorded separately from zero matches",
        not missing and outcomes[0]["error"] == "unavailable",
    )

    # Review of #271: a failed metadata lookup left a PMCID-bearing record
    # closed-access for a day, hiding the general Europe PMC copy's flag.
    with_pmc = [{"pmid": "21", "title": "Open trial", "abstract": "Result", "pmcid": "PMC9"}]
    open_copy = sources.Paper(
        title="Open trial", abstract="Result", pmcid="PMC9", is_open_access=True, source="Europe PMC"
    )
    with (
        patch.object(sources.paperfetch, "pubmed_records", return_value=with_pmc),
        patch.object(sources, "search_europe_pmc", side_effect=sources.SearchFailure("429")),
    ):
        bare = sources.search_pubmed("trial", 5)
    check(
        "an un-enriched PubMed result is cached only briefly",
        isinstance(bare, sources._ShortLived) and len(bare) == 1,
    )
    sources._merge_duplicate(bare[0], open_copy)
    check("a same-PMCID duplicate carries its open-access flag over", bare[0].is_open_access)
    closed = sources.Paper(title="t", abstract="a", pmcid="PMC9", is_open_access=True)
    sources._merge_duplicate(closed, sources.Paper(title="t", abstract="a", pmcid="PMC9"))
    check("and a duplicate never clears it", closed.is_open_access)

    from articlegen import pipeline

    saved_ok, saved_probe = pipeline._sources_last_ok, os.environ.pop("ARTICLEGEN_SOURCE_PROBE", None)
    pipeline._sources_last_ok = 0.0
    try:
        with (
            patch.object(pipeline, "gather_evidence", return_value=[]) as probe,
            patch.object(pipeline, "_sources_last_fail", (0.0, "")),
        ):
            pipeline._preflight_sources("topic", lambda m: None)
        check(
            "pre-flight does not count PubMed as a general source answering",
            not probe.call_args.kwargs.get("pubmed_query"),
        )
    finally:
        pipeline._sources_last_ok = saved_ok
        if saved_probe is not None:
            os.environ["ARTICLEGEN_SOURCE_PROBE"] = saved_probe

    import subprocess

    from articlegen import paperfetch

    with patch.object(paperfetch, "_run", side_effect=subprocess.TimeoutExpired(["papers", "q"], 30)):
        try:
            paperfetch.pubmed_records("secret query", 5)
            message = ""
        except ValueError as exc:
            message = str(exc)
    check("a PubMed timeout is a clean error that names no argv", message == "PubMed search timed out")
    with patch.object(paperfetch, "_run") as run:
        run.return_value.returncode, run.return_value.stdout = 0, '{"results": []}'
        paperfetch.pubmed_records("-dash query", 5)
    check("the query follows `--`", run.call_args.args[0][-2:] == ["--", "-dash query"])


def test_named_references_reads_names_not_noise() -> None:
    """The extractor pulls DOIs and named studies, rejecting noise and apparatus words."""
    from articlegen.sources import _NAMED_STOPLIST, NAMED_SOURCE_LIMIT, named_references

    # Positive controls
    pos1 = named_references("the Safewards cluster randomised controlled trial")
    check("extracts Safewards trial", pos1 == ["Safewards trial"])

    pos2 = named_references("(doi: 10.1001/jama.2015.1234)")
    check("extracts DOI from abstract", pos2 == ["10.1001/jama.2015.1234"])

    pos3 = named_references("the RAISE-ETP study")
    check("extracts RAISE-ETP study", pos3 == ["RAISE-ETP study"])

    pos4 = named_references("a stepped-wedge trial (STAR)")
    check("extracts parenthesised acronym as STAR trial", pos4 == ["STAR trial"])

    # Negative controls
    check("rejects sentence-initial 'This study'", named_references("This study found…") == [])
    check("rejects sentence-initial 'Recent trials'", named_references("Recent trials suggest…") == [])
    check("rejects apparatus acronym (RCT)", named_references("a randomised controlled trial (RCT)") == [])
    check("rejects PRISMA guideline mention", named_references("reported using PRISMA") == [])
    check("rejects sentence-initial 'The trial'", named_references("The trial was registered") == [])

    # Sweep all 16 abstracts in tests/real_abstracts.json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    real_abstracts_path = os.path.join(root, "tests", "real_abstracts.json")
    with open(real_abstracts_path, encoding="utf-8") as f:
        real_abstracts = json.load(f)

    check("real_abstracts has 16 entries", len(real_abstracts) == 16)
    for i, entry in enumerate(real_abstracts, start=1):
        refs = named_references(entry.get("abstract", ""))
        check(
            f"real abstract {i} extraction stays within NAMED_SOURCE_LIMIT", len(refs) <= NAMED_SOURCE_LIMIT
        )
        for ref in refs:
            tokens = ref.lower().split()
            for tok in tokens:
                clean_tok = tok.strip(".,;:\"'()")
                # The trailing study noun is permitted (e.g. trial, study); verify name tokens aren't stoplisted apparatus words
                if clean_tok in ("trial", "study", "programme", "program", "cohort", "rct", "intervention"):
                    continue
                check(
                    f"real abstract {i} extracted query token {tok!r} is not in stoplist",
                    clean_tok not in _NAMED_STOPLIST,
                )


def test_generic_named_lookups_are_skipped() -> None:
    """A generic 'name' is never looked up and names that match most records are dropped (#190)."""
    from articlegen import pipeline
    from articlegen.sources import (
        Paper,
        filter_named_matches,
        named_references,
    )

    # Negative controls (each must return [])
    negatives = [
        "RESULTS Twelve studies were included in the review.",
        "We included Twelve studies of seclusion.",
        "We searched for English-language trials of seclusion reduction.",
        "The ED intervention reduced restraint use.",
        "Three ED interventions were compared.",
        "Data from the US trial and UK trials were combined.",
        "A population-based cohort study followed adults.",
        "BACKGROUND Several trials have examined restraint.",
        # Live Luna runs looked these up from Cochrane abstracts (#190 missed them).
        "The Cochrane Schizophrenia Group's trial register was searched.",
        "We identified RCTs trial reports of pimozide versus placebo.",
        "The International Clinical trial registry was searched for unpublished studies.",
    ]
    for text in negatives:
        check(f"named_references rejects: {text[:35]!r}", named_references(text) == [])

    # Positive controls (must still be extracted)
    check(
        "named_references extracts Safewards trial",
        named_references("the Safewards cluster randomised controlled trial") == ["Safewards trial"],
    )
    check(
        "named_references extracts RAISE-ETP study",
        named_references("In the RAISE-ETP study, comprehensive care improved outcomes.")
        == ["RAISE-ETP study"],
    )
    check(
        "named_references extracts DOI",
        named_references("(doi: 10.1001/jama.2015.1234)") == ["10.1001/jama.2015.1234"],
    )
    check(
        "named_references extracts parenthesised acronym",
        named_references("a stepped-wedge trial (STAR)") == ["STAR trial"],
    )
    check(
        "named_references orders DOI first then real name",
        named_references("In the Safewards trial (doi: 10.1001/jama.2015.1234), restraint dropped.")
        == ["10.1001/jama.2015.1234", "Safewards trial"],
    )

    # filter_named_matches tests
    # 1. 16 records, a name request matching 15 of them -> request dropped, none of its records kept
    records_16 = [
        Paper(title=f"Twelve study comparison in adult unit #{i}", abstract="text") for i in range(16)
    ]
    records_16[15] = Paper(title="Completely unrelated study of restraint", abstract="text")
    kept, dropped = filter_named_matches(records_16, ["Twelve study"])
    check("filter_named_matches drops request matching 15 of 16 records", dropped == ["Twelve study"])
    check("filter_named_matches keeps 0 records when only request is dropped", kept == [])

    # 2. Same 16 records, a name request matching 2 -> kept
    records_16_safewards = [
        Paper(title=f"General psychiatric unit report #{i}", abstract="text") for i in range(16)
    ]
    records_16_safewards[0] = Paper(title="Safewards model implementation in acute wards", abstract="text")
    records_16_safewards[1] = Paper(title="Safewards outcomes in inpatient psychiatry", abstract="text")
    kept, dropped = filter_named_matches(records_16_safewards, ["Safewards trial"])
    check("filter_named_matches keeps request matching 2 of 16 records", dropped == [])
    check("filter_named_matches keeps matching records for surviving request", len(kept) == 2)

    # 3. A DOI request matching every record -> never dropped (a DOI identifies one work)
    doi_records = [
        Paper(title=f"Paper #{i}", abstract="text", doi="10.1001/jama.2015.1234") for i in range(10)
    ]
    kept, dropped = filter_named_matches(doi_records, ["10.1001/jama.2015.1234"])
    check(
        "filter_named_matches never drops a DOI request (identifies one work)",
        dropped == [] and len(kept) == 10,
    )

    # 4. 3 records, a name matching 2 (0.67 rate, below NAMED_MATCH_MIN_MATCHES) -> kept
    small_records = [
        Paper(title="Safewards trial part 1", abstract="text"),
        Paper(title="Safewards trial part 2", abstract="text"),
        Paper(title="Unrelated study", abstract="text"),
    ]
    kept, dropped = filter_named_matches(small_records, ["Safewards trial"])
    check(
        "filter_named_matches keeps high-rate match below MIN_MATCHES floor", dropped == [] and len(kept) == 2
    )

    # 5. A record matching one dropped and one surviving request -> kept
    records_mixed = [Paper(title="Twelve study of Safewards in psychiatric wards", abstract="text")]
    records_mixed.extend([Paper(title=f"Twelve study comparison #{i}", abstract="text") for i in range(15)])
    kept, dropped = filter_named_matches(records_mixed, ["Twelve study", "Safewards trial"])
    check("filter_named_matches drops generic name and keeps specific one", dropped == ["Twelve study"])
    check(
        "filter_named_matches keeps record that matches surviving request",
        len(kept) == 1 and kept[0].title == "Twelve study of Safewards in psychiatric wards",
    )

    # 6. Empty records and empty requests -> ([], [])
    check("filter_named_matches returns ([], []) for empty inputs", filter_named_matches([], []) == ([], []))
    check(
        "filter_named_matches returns ([], []) for empty records",
        filter_named_matches([], ["Safewards trial"]) == ([], []),
    )
    check(
        "filter_named_matches returns ([], []) for empty requests",
        filter_named_matches(small_records, []) == ([], []),
    )

    # Pipeline end-to-end: a second gather that returns records all matching one generic-behaving name adds no new papers
    p_init = Paper(
        title="Initial paper", abstract="The Safewards trial showed reduction.", year=2024, doi="10.1000/p1"
    )
    initial_curation = {
        "relevance": {1: "direct"},
        "most_relevant_index": 1,
        "counts": {"direct": 1, "related": 0, "tangential": 0},
    }
    article = {
        "title": "Topic",
        "abstract": "Summary",
        "keywords": [],
        "sections": [],
        "key_points": [],
        "glossary": [],
        "references": [1],
    }
    # Second gather returns 16 records that all match a generic term, but do not match Safewards
    generic_results = [
        Paper(
            title=f"Twelve study comparison in psychiatric wards #{i}",
            abstract="text",
            year=2020 + i,
            doi=f"10.2000/g{i}",
        )
        for i in range(16)
    ]

    saved = (
        pipeline.plan_queries,
        pipeline.gather_evidence,
        pipeline.curate_sources,
        pipeline.write_briefing,
        pipeline.write_article,
        pipeline.fetch_full_text,
        pipeline.enforce_style,
        pipeline.resolve_pmcid,
    )
    gather_calls: list[dict] = []
    # The source probe calls gather_evidence too, unless an earlier test left
    # its "answered recently" timestamp behind. It would take the first reply.
    os.environ["ARTICLEGEN_SOURCE_PROBE"] = "0"
    try:
        pipeline.plan_queries = lambda topic, **kw: (["query 1"], "core")

        def fake_gather(queries, **kw):
            gather_calls.append(dict(kw))
            if len(gather_calls) == 1:
                return [p_init]
            return generic_results

        pipeline.gather_evidence = fake_gather
        pipeline.curate_sources = lambda topic, papers, **kw: dict(initial_curation)
        pipeline.write_briefing = lambda topic, p, **kw: dict(article)
        pipeline.write_article = pipeline.write_briefing
        pipeline.enforce_style = lambda a, **kw: (a, {"issues": [], "stats": {}})
        pipeline.resolve_pmcid = lambda p, **kw: False
        pipeline.fetch_full_text = lambda p, **kw: ""

        draft = pipeline.generate_draft("topic")
        check(
            "pipeline adds no generic-behaving records to draft.papers",
            len(draft.papers) == 1 and draft.papers[0].title == "Initial paper",
        )
    finally:
        (
            pipeline.plan_queries,
            pipeline.gather_evidence,
            pipeline.curate_sources,
            pipeline.write_briefing,
            pipeline.write_article,
            pipeline.fetch_full_text,
            pipeline.enforce_style,
            pipeline.resolve_pmcid,
        ) = saved


def test_named_sources_merge_without_renumbering() -> None:
    """merge_candidates enriches duplicates and appends new records; named_matches filters properly."""
    from articlegen.sources import Paper, merge_candidates, named_matches

    # 1. named_matches
    p_doi = Paper(title="Any Title", abstract="a", doi="10.1001/jama.2015.1234")
    check("named_matches accepts exact DOI", named_matches(p_doi, "10.1001/jama.2015.1234"))
    check(
        "named_matches accepts formatted DOI URL",
        named_matches(p_doi, "https://doi.org/10.1001/jama.2015.1234"),
    )
    check("named_matches rejects different DOI", not named_matches(p_doi, "10.1001/other.5678"))

    p_title = Paper(
        title="The Safewards cluster randomised controlled trial in acute psychiatric wards",
        abstract="a",
        doi="10.1016/j.ijnurstu.2015.07.001",
    )
    check("named_matches accepts matching study name", named_matches(p_title, "Safewards trial"))
    check("named_matches rejects non-matching study name", not named_matches(p_title, "RAISE-ETP study"))

    # 2. merge_candidates dedupe and append
    original_p1 = Paper(title="Original Paper Title", abstract="orig abstract", doi="10.1234/test.doi")
    pool = [original_p1]

    # Duplicates by DOI (different formats) and title
    dup1 = Paper(
        title="Original Paper Title Subtitle",
        abstract="dup abstract",
        doi="https://doi.org/10.1234/TEST.DOI",
        year=2021,
    )
    dup2 = Paper(
        title="original paper title", abstract="dup2 abstract", doi="doi: 10.1234/test.doi", citation_count=42
    )

    appended = merge_candidates(pool, [dup1, dup2])
    check("duplicates are not appended", appended == [])
    check("pool length unchanged after duplicates", len(pool) == 1)
    check("original paper identity preserved", pool[0] is original_p1)
    check("metadata enriched onto original paper (year)", pool[0].year == 2021)
    check("metadata enriched onto original paper (citation_count)", pool[0].citation_count == 42)

    # Genuine new papers with limit
    new1 = Paper(title="New Paper One", abstract="a", doi="10.9999/new1")
    new2 = Paper(title="New Paper Two", abstract="a", doi="10.9999/new2")
    new3 = Paper(title="New Paper Three", abstract="a", doi="10.9999/new3")

    appended_new = merge_candidates(pool, [new1, new2, new3], limit=2)
    check("merge_candidates honours limit", len(appended_new) == 2 and appended_new == [new1, new2])
    check("pool has 3 papers", len(pool) == 3)
    check("existing indices never move", pool[0] is original_p1 and pool[1] is new1 and pool[2] is new2)


def test_referenced_works_fetch_asks_openalex_correctly() -> None:
    """The one-hop citation fetches (issue #243) ask OpenAlex exactly what they claim to.

    Pins the request shape for openalex_work, openalex_records and
    openalex_citing_works: filters, select fields, and the no-request early exits.
    """
    from articlegen import sources
    from articlegen.sources import Paper

    check("referenced_works is selected on every OpenAlex record", "referenced_works" in sources._OA_FIELDS)

    calls: list[tuple[str, dict]] = []

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    real_get = sources._get_with_retry
    try:
        # openalex_work: a paper with a DOI sends filter=doi:<doi> and returns
        # the work id plus reference-list ids.
        def fake_get_work(url, params, headers):
            calls.append((url, dict(params)))
            return FakeResp(
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W100",
                            "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2"],
                        }
                    ]
                }
            )

        sources._get_with_retry = fake_get_work
        work_id, ref_ids = sources.openalex_work(Paper(title="A review", abstract="a", doi="10.1/review"))
        check(
            "openalex_work sends filter=doi:<doi>",
            "filter=doi:10.1/review" in calls[-1][1].get("filter", "")
            or calls[-1][1].get("filter") == "filter=doi:10.1/review"
            or calls[-1][1].get("filter") == "doi:10.1/review",
        )
        check("openalex_work returns the work id", work_id == "https://openalex.org/W100")
        check(
            "openalex_work returns the reference-list ids",
            ref_ids == ["https://openalex.org/W1", "https://openalex.org/W2"],
        )

        calls.clear()
        no_doi_id, no_doi_refs = sources.openalex_work(Paper(title="No DOI", abstract="a", doi=""))
        check("a paper with no DOI makes no request", calls == [])
        check("no DOI returns empty id and empty list", no_doi_id == "" and no_doi_refs == [])

        # openalex_records: batched request, filter with OR-joined ids and has_abstract.
        calls.clear()

        def fake_get_records(url, params, headers):
            calls.append((url, dict(params)))
            return FakeResp(
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "title": "Referenced paper",
                            "abstract_inverted_index": {"Some": [0], "abstract": [1]},
                        },
                    ]
                }
            )

        sources._get_with_retry = fake_get_records
        recs = sources.openalex_records(["W1", "W2"])
        check("openalex_records makes exactly one request", len(calls) == 1)
        check(
            "openalex_records filter contains openalex_id:W1|W2",
            "openalex_id:W1|W2" in calls[-1][1]["filter"],
        )
        check(
            "openalex_records filter contains has_abstract:true",
            "has_abstract:true" in calls[-1][1]["filter"],
        )
        check("openalex_records returns one paper", len(recs) == 1)

        calls.clear()
        empty_recs = sources.openalex_records([])
        check("an empty id list makes no request", calls == [])
        check("an empty id list returns no papers", empty_recs == [])

        calls.clear()
        many_ids = [f"W{i}" for i in range(sources.REFERENCED_ID_LIMIT + 20)]
        sources.openalex_records(many_ids)
        sent_filter = calls[-1][1]["filter"]
        sent_ids = sent_filter.split(",")[0].split(":", 1)[1].split("|")
        check(
            "more than REFERENCED_ID_LIMIT ids are trimmed to that many",
            len(sent_ids) == sources.REFERENCED_ID_LIMIT,
        )

        # openalex_citing_works: cites: filter, sorted by citation count.
        calls.clear()

        def fake_get_citing(url, params, headers):
            calls.append((url, dict(params)))
            return FakeResp({"results": []})

        sources._get_with_retry = fake_get_citing
        sources.openalex_citing_works("W9")
        check("openalex_citing_works sends filter=cites:W9", "cites:W9" in calls[-1][1]["filter"])
        check(
            "openalex_citing_works sorts by cited_by_count:desc",
            calls[-1][1].get("sort") == "cited_by_count:desc",
        )

        calls.clear()
        empty_citing = sources.openalex_citing_works("")
        check("an empty work id makes no request", calls == [])
        check("an empty work id returns no papers", empty_citing == [])
    finally:
        sources._get_with_retry = real_get


def test_the_candidate_pool_is_big_enough_to_curate() -> None:
    """The pool default is one constant, and 20 was too small to be curated.

    Three runs on 2026-08-15 collected exactly 20 candidates and cited 16-19 of
    them — the relevance gate discarding almost nothing — and a landmark cluster
    RCT named by a run's own planned query never made the pool (issue #141).

    The number lived in four places, and one of them was a hardcoded argument in
    the web handler rather than a default. Raising the pipeline default alone
    would have left the deployed web app on 20 with nothing to show for it.
    """
    import inspect

    from articlegen import cli, pipeline, sources, web, writer

    check("the pool default is 40", sources.DEFAULT_MAX_PAPERS == 40)

    for fn in (sources.gather_evidence, pipeline.generate_draft):
        default = inspect.signature(fn).parameters["max_papers"].default
        check(f"{fn.__name__} defaults to the constant", default == sources.DEFAULT_MAX_PAPERS)

    parser = cli.build_parser()
    args = parser.parse_args(["draft", "a topic"])
    check("the CLI flag defaults to the constant", args.max_papers == sources.DEFAULT_MAX_PAPERS)

    # Exercise web.produce_draft with a spy on generate_draft to confirm the
    # web handler passes DEFAULT_MAX_PAPERS rather than hardcoding 20.
    captured_max: list[int] = []
    saved_web_gen = web.generate_draft
    saved_stateless = web.STATELESS
    try:
        web.STATELESS = True

        def _spy_gen(topic, **kw):
            captured_max.append(kw.get("max_papers"))
            raise pipeline.NoPapersFound("stop", sources_failed=False)

        web.generate_draft = _spy_gen
        web.produce_draft(
            {
                "topic": "t",
                "style": "",
                "search_terms": None,
                "pico": None,
                "api_key": None,
                "model": None,
                "resolved": "m",
            },
            log=lambda m: None,
        )
    finally:
        web.generate_draft = saved_web_gen
        web.STATELESS = saved_stateless
    check(
        "the web handler reads the constant rather than its own number",
        captured_max == [sources.DEFAULT_MAX_PAPERS],
    )

    # Confirm none of the four entry points defaults to the legacy 20 cap.
    check(
        "no entry point hardcodes the legacy candidate cap of 20",
        sources.DEFAULT_MAX_PAPERS != 20
        and inspect.signature(sources.gather_evidence).parameters["max_papers"].default == 40
        and inspect.signature(pipeline.generate_draft).parameters["max_papers"].default == 40
        and args.max_papers == 40
        and captured_max == [40],
    )

    # The bigger pool is paid for in curation tokens, never in truncation.
    # Truncating at 400 chars was measured in #117 and destabilised the gate.
    check("a bigger pool did not buy itself truncated abstracts", writer.CURATION_ABSTRACT_CHARS is None)
