"""Deterministic journal-register prose style and substance rules."""

from __future__ import annotations

import json
import os

from _offline_helpers import check


def test_substance_checks() -> None:
    """Thin, repetitive prose must fail even when the register is perfect.

    Every other rule in style.py is a prohibition. A model optimising only
    against prohibitions writes vague hedged filler, because asserting nothing
    breaks no rule — a real draft passed clean at 803 words with one number in
    it, hedging at 0.69/sentence (three times the floor) using four stock
    phrases. These rules fail a draft for saying too little.
    """
    from articlegen.style import SUBSTANCE_RULES, check_style, errors, revision_brief

    def rules(article):
        return {i["rule"] for i in errors(check_style(article))}

    filler = (
        "The evidence suggests that these effects may be significant, although the "
        "magnitude may vary. It appears that the risk may be higher among some workers. "
        "The evidence suggests that these strategies may be effective in some settings. "
        "It appears that this approach may be beneficial, although the evidence may be limited. "
    )
    thin = {
        "sections": [
            {"heading": h, "paragraphs": [filler * 2]} for h in ("Introduction", "Effects", "Conclusions")
        ]
    }
    found = rules(thin)
    check("too-few-sections flagged", "too-few-sections" in found)
    check("hedge-monotony flagged", "hedge-monotony" in found)
    check("under-length is only a warning, not an error", "under-length" not in found)

    # Verbatim recycling across sections, which the register rules never noticed.
    # Padded past MIN_SENTENCES_FOR_VARIETY, below which repetition counts are noise.
    line = (
        "a range of strategies can be used to mitigate these effects including "
        "sleep hygiene education and flexible scheduling for affected staff"
    )
    padding = " ".join(f"Investigators in cohort {i} recorded a distinct outcome." for i in range(8))
    recycled = {
        "sections": [
            {"heading": "Introduction", "paragraphs": [line + ". " + padding]},
            {"heading": "Conclusions", "paragraphs": [line + ". A different closing thought here."]},
        ]
    }
    check("recycled-phrasing flagged", "recycled-phrasing" in rules(recycled))

    # A varied, specific draft must stay clean. Written out rather than looped:
    # a loop produces near-identical sections, which these rules rightly reject.
    good = {
        "sections": [
            {
                "heading": "Introduction",
                "paragraphs": [
                    "Rotating rosters are the dominant scheduling pattern in acute hospital "
                    "nursing, and their health consequences have been studied for three "
                    "decades. Whether any intervention reliably offsets those consequences "
                    "remains unresolved."
                ],
            },
            {
                "heading": "Mechanisms",
                "paragraphs": [
                    "Circadian misalignment is the account most often advanced, resting "
                    "largely on preclinical work in which light exposure was manipulated "
                    "directly. Human evidence for the pathway is indirect."
                ],
            },
            {
                "heading": "Interventions",
                "paragraphs": [
                    "A 12-week randomised trial reported a 62% reduction in insomnia "
                    "symptoms among rotating-shift nurses. A later cohort study of "
                    "fixed-night staff did not reproduce that finding, and investigators "
                    "attributed the discrepancy to how rapidly each roster rotated."
                ],
            },
            {
                "heading": "Populations",
                "paragraphs": [
                    "Across three cohorts the direction of effect held, though its "
                    "magnitude differed considerably and the confidence intervals were "
                    "wide. No controlled study has enrolled workers over 55."
                ],
            },
            {
                "heading": "Conclusions",
                "paragraphs": [
                    "Roster design plausibly matters more than any individual sleep "
                    "intervention, but no trial has compared the two directly. An "
                    "adequately powered comparison would settle most of what is uncertain."
                ],
            },
        ]
    }
    check("a specific, varied draft passes", not (rules(good) & SUBSTANCE_RULES))

    # The abstract, key points and Introduction written as one paragraph three
    # times. Paraphrased too loosely for the 8-word recycled-phrasing rule, which
    # is exactly how a real shipped draft slipped through: its Introduction
    # repeated 38% of the abstract's 6-word runs and its key points 24%.
    abstract = (
        "Night shift work has been linked to adverse health outcomes, including "
        "metabolic, immune and cardiovascular impairments. The disruption of "
        "circadian rhythms, particularly in shift workers, has been increasingly "
        "associated with these outcomes. This review explores the impact of "
        "artificial light on the health of night shift workers, with a focus on "
        "the circadian system and its health implications."
    )
    echoed = {
        "abstract": abstract,
        "key_points": [
            "The disruption of circadian rhythms, particularly in shift workers, "
            "has been increasingly associated with these outcomes. [1]",
            "Artificial light has been linked to adverse health outcomes, including "
            "metabolic, immune and cardiovascular impairments. [2]",
        ],
        "sections": [
            {
                "heading": "Introduction",
                "paragraphs": [
                    "This review explores the impact of artificial light on the health of "
                    "night shift workers, with a focus on the circadian system and its "
                    "health implications. The disruption of circadian rhythms, particularly "
                    "in shift workers, has been increasingly associated with these outcomes."
                ],
            }
        ],
    }
    check("echoed-abstract flagged", "echoed-abstract" in rules(echoed))
    check("echoed-abstract is a substance rule", "echoed-abstract" in SUBSTANCE_RULES)

    # Sources cited only ever in a bundle have had nothing said about them.
    bundled = dict(good)
    bundled["sections"] = list(good["sections"])
    bundled["sections"][2] = {
        "heading": "Interventions",
        "paragraphs": [
            "Several studies report benefit from roster redesign [1, 2, 3, 4]. The "
            "direction of effect was consistent across them [1, 2, 3, 4]. One review "
            "considered the same question [5]."
        ],
    }
    check("bundled-citations flagged", "bundled-citations" in rules(bundled))

    solo = dict(bundled)
    solo["sections"] = list(bundled["sections"])
    solo["sections"][2] = {
        "heading": "Interventions",
        "paragraphs": [
            "A randomised trial in rotating-shift nurses reported fewer insomnia "
            "symptoms [1]. A fixed-night cohort did not reproduce it [2]. A third "
            "cohort found the effect only in workers under 40 [3]. A pooled analysis "
            "reached no conclusion [4]. Together these suggest roster speed matters "
            "[1, 2, 3, 4]."
        ],
    }
    check("citing sources individually clears bundled-citations", "bundled-citations" not in rules(solo))

    # The curated sample is the calibration reference: these rules must never
    # reject it, or they are measuring the wrong thing.
    from articlegen.demo import SAMPLE_ARTICLE

    check("the curated demo sample still passes", not (rules(SAMPLE_ARTICLE) & SUBSTANCE_RULES))

    # The brief must invert when the fix requires adding material, not rewording.
    brief = revision_brief(check_style(thin))
    check("substance brief asks for sources", "SOURCES" in brief)
    check(
        "substance brief does not forbid new numbers", "do not introduce new claims or numbers" not in brief
    )

    # Register faults only — enough sections that no substance rule fires, so
    # this tests which brief is chosen rather than how many sections there are.
    register_only = dict(good)
    register_only["sections"] = list(good["sections"])
    register_only["sections"][0] = {
        "heading": "Introduction",
        "paragraphs": ["You should note that this clearly proves the point!"],
    }
    reg_brief = revision_brief(check_style(register_only))
    check(
        "register-only brief still forbids new numbers", "do not introduce new claims or numbers" in reg_brief
    )


def test_prose_style_check() -> None:
    """The style gate must catch magazine register and pass real journal prose."""
    from articlegen.style import check_style, errors, revision_brief

    magazine = {
        "abstract": "Ever wondered what your brain does at night? It's incredible.",
        "sections": [
            {
                "heading": "The night shift",
                "paragraphs": [
                    "The last two decades have dramatically inverted that picture.",
                    "Scientists have definitively proven that sleep matters, and in order to "
                    "understand why, we ran through the literature ourselves.",
                ],
            }
        ],
        "key_points": ["Sleep clearly matters!"],
    }
    found = {i["rule"] for i in check_style(magazine)["issues"]}
    for rule in (
        "rhetorical-question",
        "second-person",
        "contraction",
        "booster",
        "overclaim",
        "first-person",
        "exclamation",
        "wordiness",
    ):
        check(f"style catches {rule}", rule in found)

    brief = revision_brief(check_style(magazine))
    check(
        "revision brief locates and quotes each offence",
        "[abstract]" in brief and "Offending text:" in brief and "Addresses the reader directly" in brief,
    )

    from articlegen import demo

    demo_report = check_style(demo.SAMPLE_ARTICLE)
    check("demo prose passes the style gate", not errors(demo_report))
    check(
        "style stats are reported",
        demo_report["stats"]["sentences"] > 20 and demo_report["stats"]["hedges_per_sentence"] > 0,
    )

    # The reviewing frame journals themselves use is allowed; other first person is not.
    allowed = {
        "sections": [
            {"heading": "H", "paragraphs": ["Here we review the evidence for clearance during sleep."]}
        ]
    }
    denied = {
        "sections": [
            {"heading": "H", "paragraphs": ["Our results show that clearance increases during sleep."]}
        ]
    }
    check(
        "'here we review' is permitted",
        not any(i["rule"] == "first-person" for i in check_style(allowed)["issues"]),
    )
    check("'our results' is not", any(i["rule"] == "first-person" for i in check_style(denied)["issues"]))

    long_sentence = {
        "sections": [
            {"heading": "H", "paragraphs": ["This sentence " + "goes on and on " * 15 + "without stopping."]}
        ]
    }
    check(
        "long sentences are flagged",
        any(i["rule"] == "long-sentence" for i in check_style(long_sentence)["issues"]),
    )

    # Density rules need enough prose to mean anything.
    thin = {"sections": [{"heading": "H", "paragraphs": ["A flat claim about a thing."]}]}
    check(
        "density rules stay quiet on short drafts",
        not any(i["rule"] == "under-hedged" for i in check_style(thin)["issues"]),
    )
    # Flat, unhedged assertion at the length where density figures start to mean
    # something (the gate needs both a sentence count and a word count).
    flat = (
        "The compound binds the receptor and increases the rate of clearance in "
        "every model tested. The effect is dose dependent across the full range "
        "studied. Uptake rises with temperature in each preparation examined. "
        "The pathway drives waste removal from the interstitial space. Levels of "
        "the metabolite fall after a single treatment. The response is linear "
        "throughout the measured interval. Binding saturates at the highest dose "
        "administered. Efflux doubles overnight in every animal studied. The "
        "volume of the interstitial space expands during rest. Transport slows "
        "with age in all cohorts examined. Flow returns to baseline by morning "
        "in each experiment. The mechanism accounts for the whole of the observed "
        "difference between the groups."
    )
    unhedged = {"sections": [{"heading": "H", "paragraphs": [flat] * 3}]}
    report = check_style(unhedged)
    check("under-hedged prose is flagged", any(i["rule"] == "under-hedged" for i in report["issues"]))


def test_rules_do_not_reject_real_journal_prose() -> None:
    """The register rules must not fire on genuinely published writing.

    Every rule here is a guess about what journal prose looks like, and the guesses
    have been wrong in ways no synthetic fixture could reveal. Checked against real
    abstracts, an earlier version of the first-person rule flagged five of eight,
    because its allowlist required "we" immediately followed by an approved verb —
    so "we also review", "we searched", "we aimed to" all read as a human author
    intruding. Three more false positives were pure clinical notation: "Axis I",
    "I2 = 70.6%" (the meta-analysis heterogeneity statistic) and "US $16.3 million"
    all matched a first-person pronoun.

    `tests/real_abstracts.json` is a frozen corpus of real abstracts, stored rather
    than fetched so the suite stays offline and deterministic. Two entries carry a
    documented `expect_register_errors` — one rhetorical "we", and one genuine
    author-voice "we hope" that the house style bans on purpose, which doubles as a
    positive control that the rule still bites.
    """

    from articlegen.style import check_style, errors

    register = {
        "first-person",
        "second-person",
        "contraction",
        "booster",
        "overclaim",
        "rhetorical-question",
        "exclamation",
    }
    path = os.path.join(os.path.dirname(__file__), "real_abstracts.json")
    corpus = json.load(open(path, encoding="utf-8"))
    check("corpus is a usable size", len(corpus) >= 12)

    unexpected = []
    for entry in corpus:
        article = {"sections": [{"heading": "Introduction", "paragraphs": [entry["abstract"]]}]}
        fired = sorted({i["rule"] for i in errors(check_style(article))} & register)
        if fired != entry["expect_register_errors"]:
            unexpected.append((entry["title"][:50], fired, entry["expect_register_errors"]))
    if unexpected:
        for title, fired, expected in unexpected:
            print(f"      {title}: fired {fired}, expected {expected}")
    check(f"register rules match expectations on {len(corpus)} real abstracts", not unexpected)

    check(
        "every documented exception carries a reason",
        all(e.get("note") for e in corpus if e["expect_register_errors"]),
    )

    # The corpus must not be so permissive that the rules stop working. These are
    # the things the house style genuinely bans.
    for text, expected in [
        ("We believe this is the most important question.", "first-person"),
        ("Our findings show a clear benefit.", "first-person"),
        ("You should note the risk before prescribing.", "second-person"),
        ("This clearly proves the point.", "booster"),
        ("It doesn't replicate.", "contraction"),
    ]:
        fired = {
            i["rule"]
            for i in errors(check_style({"sections": [{"heading": "Introduction", "paragraphs": [text]}]}))
        }
        check(f"still catches {expected}: {text[:34]!r}", expected in fired)

    # Clinical notation that must never read as a first-person pronoun.
    for text in (
        "Axis I comorbidity was recorded in most participants.",
        "Heterogeneity was substantial (I2 = 70.6%).",
        "Costs reached US $16.3 million by 2030.",
        "A Phase I trial enrolled 40 participants.",
    ):
        fired = {
            i["rule"]
            for i in errors(check_style({"sections": [{"heading": "Introduction", "paragraphs": [text]}]}))
        }
        check(f"not first person: {text[:38]!r}", "first-person" not in fired)


def test_clinical_directives_are_an_error() -> None:
    """Reporting what studies found is the job; instructing a clinician is not.

    A shipped draft carried a titration protocol — "starting with a low-dose
    exposure of 15 minutes per day... titrated upward by 15 minutes each week" —
    for a population the same article said had zero studies (issue #102). The
    footer disclaimer does no work against that.

    The pairs below are the rule's specification. Each "reports" line is real
    review prose that must stay legal; each "instructs" line is the same
    clinical content turned into advice. A rule that cannot tell them apart is
    the wrong rule, not a strict one.
    """

    from articlegen import render
    from articlegen.style import check_style, errors

    def fired(text: str) -> set:
        return {
            i["rule"]
            for i in errors(check_style({"sections": [{"heading": "Introduction", "paragraphs": [text]}]}))
        }

    instructs = [
        "Treatment should be initiated at a low-dose exposure of 15 minutes per "
        "day, titrated upward by 15 minutes each week.",
        "Clinicians should prescribe the lowest effective dose.",
        "Monitor serum levels every four weeks.",
        "The starting dose is 25 mg at night.",
        "Ensuring therapeutic antipsychotic levels is an absolute prerequisite.",
        "Exposure must be titrated according to response.",
        "Patients should be referred for specialist review.",
    ]
    for text in instructs:
        check(f"instruction is an error: {text[:44]!r}", "clinical-directive" in fired(text))

    # The negative controls matter more than the positives here. Every one of
    # these is ordinary, correct review prose about the same clinical subject
    # matter, and an over-eager rule kills the article's ability to report.
    reports = [
        "Participants received 10,000 lux for 30 minutes each morning.",
        "The trial titrated the dose to response over eight weeks.",
        "Dosing varied across trials, from 25 mg to 100 mg daily.",
        "Screening was performed at baseline and at 12 weeks.",
        "Treatment of the underlying condition was reported in three studies.",
        "Monitoring of adherence was inconsistent across the cohort studies.",
        "Screen time was associated with poorer sleep in two cohorts.",
        # Idioms that borrow a clinical verb for something else.
        "These findings should be treated as provisional.",
        "The syndrome should be referred to as post-exertional malaise.",
        # Trial-arm names are reports. A Luna briefing of RADAR was branded a
        # working draft because `_PRESCRIPTION_RE` treated "dose reduction" as
        # advice. Instructional dose changes still fail via starting/target dose
        # or a modal + clinical act, tested above.
        "A separate recurrent-psychosis trial found no social-functioning "
        "advantage from dose reduction over maintenance at two years.",
        "The RADAR trial assigned adults to gradual antipsychotic dose reduction or maintenance.",
        # A recommendation for research is not a recommendation for care, and
        # it is standard in a Conclusions section.
        "Future trials should monitor adherence more closely.",
        "Further research should assess whether the effect persists.",
    ]
    for text in reports:
        check(f"report is not an error: {text[:44]!r}", "clinical-directive" not in fired(text))

    # The rule against the corpus. One abstract fires: a Lancet trial report
    # concluding "WBRT and stereotactic radiosurgery should... be standard
    # treatment". Those authors ran the trial and may say that; articlegen is a
    # synthesis and may only report that they said it — the same argument as
    # the investigator-voice finding in docs/journal-style.md §12.
    corpus = json.load(
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "style_corpus.json"), encoding="utf-8")
    )
    hits = [e for e in corpus if "clinical-directive" in fired(e["abstract"])]
    check("exactly one corpus abstract is a clinical directive", len(hits) == 1)
    check(
        "and it is the one recommending a standard treatment",
        hits and "standard treatment" in hits[0]["abstract"],
    )

    # demo.SAMPLE_ARTICLE must always pass every rule (CLAUDE.md invariant).
    from articlegen import demo

    check(
        "the demo article carries no directive",
        "clinical-directive" not in {i["rule"] for i in errors(check_style(demo.SAMPLE_ARTICLE))},
    )

    # The writer is told, not only checked. A rule the prompt never mentions is
    # a revision round trip on every draft.
    from articlegen import writer

    check(
        "the writer prompt carries the prohibition",
        "NEVER GIVE CLINICAL ADVICE" in writer._WRITER_SYSTEM
        and "not even a hedged one" in writer._WRITER_SYSTEM,
    )
    check(
        "and the briefing prompt carries it too",
        "NEVER GIVE CLINICAL ADVICE" in writer._BRIEFING_SYSTEM
        and "not even a hedged one" in writer._BRIEFING_SYSTEM,
    )
    check("and the reader is told when it survived", "clinical-directive" in render._STYLE_FAILURE_WORDING)


def test_house_style_is_fixed_not_a_preference() -> None:
    """There is one register, and the front end must not offer alternatives to it.

    The Tone selector used to fold a choice into the `style_note` the writer is
    given, defaulting to "Engaging Science Journalism (Wired/Quanta style)" —
    while `style.py` deterministically bans second person, contractions,
    boosters and rhetorical questions, which is precisely that register. Three
    of its four options asked for prose the checker then rejected, so the
    setting could only make the output worse.

    `docs/journal-style.md` defines the register and `style.py` enforces it, so
    the tone is part of the house style rather than something a reader picks.
    The selector is gone and the label is a constant.

    Article length and evidence depth were removed for the same reason: every
    option except the house artefact + strict empirical asked for prose the
    substance rules then failed. All three are constants now; only the output
    language is still selectable. The length constant is the briefing, not a
    journal Review — `--long` is CLI-only and is not a front-end preference.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html")
    html = open(path, encoding="utf-8").read()

    check("the tone selector is gone", 'id="prefTone"' not in html)
    check("and no tone map survives it", "toneMap" not in html)
    for banned in ("Wired", "Quanta", "ELI5", "Executive Briefing"):
        check(f"no alternative register is offered: {banned}", banned not in html)

    # The writer is still told the register explicitly; it just isn't selectable.
    check("the tone label is a single constant", html.count("const TONE_LABEL") == 1)
    check("and it names the academic register", "Formal Academic & Technical" in html)
    check("styleGuidance still sends a tone", "'Tone: ' + p.toneLabel" in html)
    check("which now resolves to the constant", "toneLabel: TONE_LABEL" in html)

    # Length and evidence depth went the same way and for the same reason: the
    # short lengths and the narrative/balanced depths asked for prose the
    # substance rules in style.py then failed. One combination survives, so it
    # is a constant rather than a selector.
    for gone in ("prefLength", "prefDepth"):
        check(f"the {gone} selector is gone", f'id="{gone}"' not in html)
    for label, value in (("LENGTH_LABEL", "Evidence briefing"), ("DEPTH_LABEL", "Strict Empirical Focus")):
        check(f"{label} is a single constant", html.count(f"const {label}") == 1)
        check(f"and it names {value}", value in html)
    check("styleGuidance still sends a length", "'Length: ' + p.lengthLabel" in html)
    check("and an evidence focus", "'Evidence focus: ' + p.depthLabel" in html)

    # Language is still the reader's choice.
    check("prefLang still offered", 'id="prefLang"' in html)


def test_register_rules_are_scoped_to_the_synthesis_voice() -> None:
    """The register rules model one voice, and the corpus proves which.

    `tests/style_corpus.json` is 20 high-cited abstracts stratified across
    article type (primary / systematic review / narrative review) and domain
    (clinical psychiatry / neuroscience / health services), 20 distinct journals.

    Each is labelled by the voice it is written in. A primary trial report says
    "we randomly assigned patients" because those authors ran the trial; a
    synthesis speaks about other people's work. `articlegen` only ever writes the
    second, so banning the first is correct — but it means primary-research
    abstracts are *not* a negative control for the first-person rule, which is
    the trap the older corpus had to paper over with per-entry exceptions.

    The separation is clean, and that is the assertion: every investigator-voice
    entry fires a register rule, no synthesis-voice entry does.
    """

    from articlegen.style import check_style, errors

    register = {
        "first-person",
        "second-person",
        "contraction",
        "booster",
        "overclaim",
        "rhetorical-question",
        "exclamation",
    }
    path = os.path.join(os.path.dirname(__file__), "style_corpus.json")
    corpus = json.load(open(path, encoding="utf-8"))

    check("corpus is 20 articles", len(corpus) == 20)
    check("every type/domain cell is represented", len({(e["type"], e["domain"]) for e in corpus}) == 9)
    check("drawn from many journals, not one house style", len({e["journal"] for e in corpus}) >= 15)

    mismatched = []
    for entry in corpus:
        article = {"sections": [{"heading": "Introduction", "paragraphs": [entry["abstract"]]}]}
        fired = sorted({i["rule"] for i in errors(check_style(article))} & register)
        if fired != entry["expect_register_errors"]:
            mismatched.append((entry["title"][:48], fired, entry["expect_register_errors"]))
    for title, fired, expected in mismatched:
        print(f"      {title}: fired {fired}, expected {expected}")
    check("register rules match expectations on all 20", not mismatched)

    synthesis = [e for e in corpus if e["register"] == "synthesis"]
    investigator = [e for e in corpus if e["register"] == "investigator"]
    check("the corpus carries both voices", synthesis and investigator)
    check(
        "no synthesis-voice abstract trips a register rule",
        all(not e["expect_register_errors"] for e in synthesis),
    )
    check("every investigator-voice abstract does", all(e["expect_register_errors"] for e in investigator))


def test_hedging_floor_is_calibrated_against_body_prose() -> None:
    """The hedging floor is validated — against body prose, not abstracts.

    #56 recorded that `MIN_HEDGES_PER_SENTENCE = 0.20` had never been checked
    against the register it polices: abstracts run at a median of 0.031, but
    they compress and assert, and 18 of the 20 in `style_corpus.json` are too
    short for the density gate to apply at all.

    `body_prose_measurements.json` closes that gap: the body paragraphs of 18
    open-access reviews (Lancet, Lancet Psychiatry, BMJ, PLoS, Frontiers…),
    abstract and references excluded. They hedge at a **median of 0.22** — the
    0.20 floor is very nearly the median of published review prose. The guess
    was right; it had simply been compared with the wrong text type.

    Only the measurements are stored, not the articles: the statistics are the
    evidence, and the repo has no business carrying other people's full texts.
    """
    import statistics

    from articlegen import style

    path = os.path.join(os.path.dirname(__file__), "body_prose_measurements.json")
    corpus = json.load(open(path, encoding="utf-8"))
    check("body-prose corpus is a usable size", len(corpus) >= 15)
    check("every entry is identifiable", all(e.get("pmcid") for e in corpus))
    check("drawn from several journals", len({e["journal"] for e in corpus}) >= 10)
    check("covers all three domains", len({e["domain"] for e in corpus}) == 3)

    hedges = [e["hps"] for e in corpus]
    median = statistics.median(hedges)
    check(
        f"body prose hedges near the floor (median {median:.3f})",
        abs(median - style.MIN_HEDGES_PER_SENTENCE) < 0.05,
    )
    check("which is why the floor stands", style.MIN_HEDGES_PER_SENTENCE == 0.20)

    # Unlike abstracts, real body prose is long enough to be judged at all.
    check(
        "all of it clears the density gate",
        all(
            e["sentences"] > style.MIN_SENTENCES_FOR_DENSITY and e["body_words"] > style.MIN_WORDS_FOR_DENSITY
            for e in corpus
        ),
    )

    # And it uses many distinct hedges, which is what hedge-monotony assumes.
    distinct = [e["distinct"] for e in corpus]
    check(
        f"body prose varies its hedges (median {statistics.median(distinct):.0f} distinct)",
        statistics.median(distinct) >= 8,
    )
    check("so demanding variety is fair once there are enough hedges", style.MIN_HEDGES_FOR_MONOTONY >= 8)

    passive = [e["passive"] for e in corpus]
    check(
        "the passive threshold clears review prose too",
        sum(1 for p in passive if p > style.MAX_PASSIVE_RATIO) == 0,
    )


def test_density_thresholds_are_documented_against_the_corpus() -> None:
    """The density thresholds are house preferences, not measurements — say so.

    Measured over the 20-article corpus: hedging runs at a median of 0.03 markers
    per sentence and 17 of 20 sit below the 0.20 floor, half using no hedge at
    all. `docs/journal-style.md` §15 cites corpus work reporting one marker every
    two to three sentences, but that figure is for *whole research articles*,
    where the Discussion carries most of the hedging — not for abstracts, which
    compress and assert.

    So this test does not assert that the floor is right. It pins the measured
    distribution, so that changing a threshold without re-measuring fails here,
    and records that abstracts cannot calibrate a rule aimed at body prose (18 of
    20 are too short for the density gate to even apply).
    """
    import statistics

    from articlegen import style

    path = os.path.join(os.path.dirname(__file__), "style_corpus.json")
    corpus = json.load(open(path, encoding="utf-8"))
    hedges = [e["measured"]["hedges_per_sentence"] for e in corpus]
    passive = [e["measured"]["passive_ratio"] for e in corpus]
    sentence_words = [e["measured"]["mean_sentence_words"] for e in corpus]

    check(
        "published abstracts hedge far below the floor",
        statistics.median(hedges) < style.MIN_HEDGES_PER_SENTENCE / 2,
    )
    check(
        "most of the corpus would fail the hedging floor",
        sum(1 for h in hedges if h < style.MIN_HEDGES_PER_SENTENCE) >= 15,
    )
    check(
        "and most are too short for the density gate to apply",
        sum(
            1
            for e in corpus
            if e["measured"]["sentences"] > style.MIN_SENTENCES_FOR_DENSITY
            and e["measured"]["words"] > style.MIN_WORDS_FOR_DENSITY
        )
        <= 4,
    )

    # These two are calibrated: real prose sits comfortably inside them, so they
    # flag genuine outliers rather than the norm.
    check(
        "the passive ratio threshold clears real prose",
        sum(1 for p in passive if p > style.MAX_PASSIVE_RATIO) <= 3,
    )
    check(
        "mean sentence length matches the 15-30 guidance",
        sum(1 for w in sentence_words if 15 <= w <= 30) >= 17,
    )

    # A measured corpus is the guard the docs promise; keep the recorded stats
    # honest by recomputing one of them.
    entry = corpus[0]
    report = style.check_style({"sections": [{"heading": "Introduction", "paragraphs": [entry["abstract"]]}]})
    check(
        "recorded stats still match a fresh run",
        round(report["stats"]["passive_ratio"], 3) == entry["measured"]["passive_ratio"],
    )


def test_issue_order_is_pinned() -> None:
    """The report lists issues in a fixed order: per block, in prose order, then whole-article.

    Within a block the register rules run in a fixed sequence (punctuation,
    second person, contractions, boosters, proof claims, clinical directives,
    first person, wordiness, long sentences); the density and substance rules
    follow. Revision briefs and the manifest's `style_report` read in this
    order, so a refactor of `check_style` must not reshuffle it.
    """
    from articlegen.style import check_style

    long_tail = ", ".join(f"cohort {n} of shift workers in hospital settings" for n in range(1, 9))
    article = {
        "form": "review",
        "question": "Does night shift work raise cardiovascular risk?",
        "answer": "Why does this matter? Night work clearly proves harm! It doesn't vary by sex [1, 2].",
        "findings": [
            {
                "claim": "Risk rose [1].",
                "evidence": "The cohort reported a 12% rise in events.",
                "certainty": "low",
            },
        ],
        "sections": [
            {
                "heading": "Introduction",
                "paragraphs": [
                    "You should note that exposure should be titrated upward each week [1, 2]. "
                    "In our view we believe the trials were dramatically positive [1, 3]. "
                    "In order to assess this, the studies were reviewed in detail [2, 4]. "
                    f"The reviews pooled {long_tail} [3, 4]."
                ],
            }
        ],
    }
    order = [(i["rule"], i["severity"], i["where"]) for i in check_style(article, direct_sources=4)["issues"]]
    check(
        "issues come out in the pinned order",
        order
        == [
            ("rhetorical-question", "error", "answer"),
            ("exclamation", "error", "answer"),
            ("contraction", "error", "answer"),
            ("booster", "error", "answer"),
            ("overclaim", "error", "answer"),
            ("second-person", "error", "Introduction"),
            ("booster", "error", "Introduction"),
            ("clinical-directive", "error", "Introduction"),
            ("first-person", "error", "Introduction"),
            ("wordiness", "warning", "Introduction"),
            ("long-sentence", "warning", "Introduction"),
            ("too-few-sections", "error", "whole article"),
            ("under-length", "warning", "whole article"),
            ("recycled-phrasing", "error", "whole article"),
            ("bundled-citations", "error", "whole article"),
            ("uncited-evidence", "error", "findings"),
        ],
    )
