# Clinical hazard log

This is a hazard log for evidence-brief, laid out the way NHS standard DCB0129
asks a manufacturer of health IT to record clinical risk. I wrote it myself. No
independent Clinical Safety Officer has reviewed it, and evidence-brief is not a
registered medical device. Treat it as a self-assessment that shows where the
risks are, which ones the code controls and which ones it does not.

Every control links to the code at commit
[`e1ba477`](https://github.com/bartholomewtj/evidence-brief/tree/e1ba477a9ad540756c30adf54402e7bef69b1767),
so the line numbers stay true as the code moves on. Last reviewed 15 December
2026.

## Scope and intended use

evidence-brief turns a clinical question into a one-page evidence brief. It
searches PubMed, Semantic Scholar, OpenAlex, Europe PMC and arXiv, has a
language model write the brief from the papers it finds and then checks the
result in code.

- **Intended users:** clinicians, students and researchers who want a sourced
  starting point before they read the papers.
- **Intended use:** orientation. Which studies exist, what they found and how
  sure we can be.
- **Not intended for:** decisions about an individual patient, dosing,
  guideline writing or anything that replaces reading the primary sources.

The public site is free, needs no account and runs the same pipeline as the CLI.

## How risk is scored

Each hazard gets a severity and a likelihood, and the DCB0129 matrix turns them
into a risk rating from 1 to 5.

| Likelihood ↓ / Severity → | Minor | Significant | Considerable | Major | Catastrophic |
|---|---|---|---|---|---|
| Very high | 3 | 4 | 4 | 5 | 5 |
| High | 2 | 3 | 3 | 4 | 5 |
| Medium | 2 | 2 | 3 | 3 | 4 |
| Low | 1 | 2 | 2 | 3 | 4 |
| Very low | 1 | 1 | 2 | 2 | 3 |

1 and 2 are acceptable. 3 is undesirable and needs a reason to accept it and a
plan. 4 and 5 are unacceptable.

Severity assumes the worst realistic case: a clinician reads the brief, does not
open the papers and lets it shape care. Initial risk is the risk with no
controls. Residual risk is the risk with the controls below in place.

## Summary

| ID | Hazard | Initial | Residual | Status |
|---|---|---|---|---|
| H1 | A reference that does not exist | 3 | 2 | Controlled |
| H2 | A claim the cited paper does not support | 3 | 3 | **Open** |
| H3 | A wrong number in the brief | 3 | 2 | Controlled, flagged not blocked |
| H4 | A real number credited to the wrong paper | 3 | 2 | Controlled, flagged not blocked |
| H5 | Certainty graded higher than the evidence allows | 3 | 3 | **Open** |
| H6 | A retracted or unreliable source | 3 | 2 | Partly controlled |
| H7 | Key or recent studies missed | 3 | 3 | Accepted, disclosed |
| H8 | Text inside a paper steers the model | 2 | 2 | **Open** |
| H9 | Patient-identifiable details typed into the question | 3 | 3 | **Open** |
| H10 | The brief is read as clinical advice | 4 | 3 | Controlled, accepted |
| H11 | A brief that failed its checks still publishes | 3 | 3 | **Open** |

## Hazards

### H1. A reference that does not exist

- **Cause:** language models invent plausible citations.
- **Effect:** a clinician cites or searches for a paper that was never written,
  or trusts a finding with no source behind it.
- **Severity / likelihood:** Considerable. High without controls, Very low with
  them.
- **Controls:**
  - The reference list is built only from retrieved paper records. The model
    returns numbers, and only numbers inside the retrieved pool survive
    ([`render/citations.py:38`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/citations.py#L38-L51)).
    Titles, authors and DOIs come from the API record, never the model
    ([`render/html_renderer.py:334`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/html_renderer.py#L334-L349)).
  - An in-text marker with no matching record is removed
    ([`render/citations.py:54`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/citations.py#L54-L69)).
  - A finding sentence with a number and no citation is a style error and buys
    a revision
    ([`style.py:818`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/style.py#L818-L829)).
- **Tests:** `test_render.py::test_citation_renumbering`,
  `test_ungrounded_citations_leave_no_trace`; journal conformance check
  `_markers_resolve`.
- **Residual:** 2. The reference itself cannot be made up. A real paper cited
  for the wrong claim is H2.

### H2. A claim the cited paper does not support

- **Cause:** the model cites a real paper for a statement the paper does not
  make, or overreaches from it.
- **Effect:** a finding looks sourced when it is not.
- **Severity / likelihood:** Considerable. Medium, with or without controls.
- **Controls:** prompt rules only. The writer is told never to cite a number
  with no source
  ([`writer.py:695`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/writer.py#L695-L697)).
  Numbers are checked in code (H3). Words are not.
- **Evidence it is real:** I tested a claim-checking model on five known
  overreaches and it caught none of them
  ([experiments](../experiments/README.md)). The probe stays out of the
  pipeline and a test asserts it
  ([`tests/test_replays.py:404`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/tests/test_replays.py#L404-L407)).
- **Residual:** 3. Accepted for now because every brief tells the reader to
  open the papers, and the three papers to open first are listed on the page.
- **Action:** find a claim check that catches overreach in testing before it is
  wired in. Until then this stays open.

### H3. A wrong number in the brief

- **Cause:** the model misreads or invents an effect size, percentage or sample
  size.
- **Effect:** a clinician acts on a figure that is not in the evidence.
- **Severity / likelihood:** Considerable. Medium without controls, Low with
  them.
- **Controls:**
  - Every figure is searched for in the title, abstract and the full-text
    excerpts the writer saw
    ([`verify.py:203`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/verify.py#L203-L286)).
  - A flagged figure buys one revision. The revision is rejected unless it has
    fewer flags and adds no new numbers
    ([`pipeline.py:572`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/pipeline.py#L572-L638)).
  - A figure that still fails is marked † in the text and named in
    Limitations
    ([`render/methods.py:46`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/methods.py#L46-L120)).
- **Tests:** `test_verify.py::test_statistic_verification`,
  `test_unverified_figures_are_marked_inline`,
  `test_flagged_figures_buy_one_revision`, `test_figures_survive_typography`;
  `test_replays.py::test_replays` on a recorded real run.
- **Limits:** the check asks whether the number is in the source at all, not
  whether the words around it match. Bare counts without a clinical unit,
  verbal sizes like "halved" and the title are not checked.
- **Residual:** 2.

### H4. A real number credited to the wrong paper

- **Cause:** the model pools figures from several sources and attaches one to
  the wrong citation.
- **Effect:** a reader looks up the paper and cannot find the figure, or trusts
  a result from a different population.
- **Severity / likelihood:** Considerable. Medium without controls, Low with
  them.
- **Controls:** a cited sentence is checked only against its own sources. A
  figure found only elsewhere is reported as misattributed and marked ‡
  ([`verify.py:230`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/verify.py#L230-L279)).
- **Tests:** `test_verify.py::test_statistic_verification` ("a figure real in
  another source is not a pass").
- **Limits:** the answer paragraph carries no citations, so its figures are
  checked against the whole pool and can never be flagged as misattributed.
- **Residual:** 2.

### H5. Certainty graded higher than the evidence allows

- **Cause:** the GRADE-style certainty for each finding is chosen by the model.
- **Effect:** a reader gives weak evidence more weight than it deserves.
- **Severity / likelihood:** Considerable. Medium, with or without controls.
- **Controls:**
  - The grade is only normalised to one of four levels in code
    ([`briefing.py:30`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/briefing.py#L30-L34)),
    and revisions may not change it.
  - Style rules flag boosters, overclaiming and too few hedges
    ([`style.py:575`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/style.py#L575-L598)).
  - When no cited source studies the question directly, Limitations says so.
    That count comes from code, not the model
    ([`render/methods.py:541`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/methods.py#L541-L546)).
- **Gaps:** nothing checks the grade against study design, sample size or
  number of trials. A surviving overclaim error is logged but does not reach
  the page
  ([`render/methods.py:387`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/methods.py#L387-L389)).
- **Residual:** 3.
- **Action:** cap the grade in code from the designs already in Table 1. For
  example, no "high" without at least one randomised trial or systematic
  review. Show surviving overclaim errors on the page.

### H6. A retracted or unreliable source

- **Cause:** search results include retracted papers, preprints and weak
  journals.
- **Effect:** a finding rests on a withdrawn or unreviewed result.
- **Severity / likelihood:** Considerable. Medium without controls, Low with
  them.
- **Controls:**
  - Retraction flags are read from OpenAlex and PubMed at search time
    ([`sources/clients.py:314`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/sources/clients.py#L314)),
    and retracted records are withheld from the writer
    ([`writer.py:1693`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/writer.py#L1693-L1710)).
  - If one is cited anyway, Table 1 labels it "Retracted"
    ([`render/display.py:76`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/display.py#L76-L81)).
  - Preprints are labelled "not peer reviewed" in the references.
- **Tests:** `test_sources.py::test_retracted_records_never_reach_the_writer`,
  `test_preprints_are_marked_as_preprints`.
- **Gaps:** the Crossref retraction check runs late and only for some cited
  papers. There is no check for predatory journals or risk of bias.
- **Residual:** 2.

### H7. Key or recent studies missed

- **Cause:** a rapid search over open databases is not a systematic review.
  Embase, Cochrane and trial registries are not searched, and full text is read
  for at most five papers (two on the hosted site).
- **Effect:** the brief reflects an incomplete or dated picture.
- **Severity / likelihood:** Considerable. Medium, with or without controls.
- **Controls:**
  - A second OpenAlex query covers the last eight years, and ranking weights
    recency
    ([`sources/clients.py:341`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/sources/clients.py#L341-L382)).
  - Citation follow-up and landmark-paper lookup widen the pool
    ([`pipeline.py:641`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/pipeline.py#L641-L883)).
  - Methods names only the databases that answered, and the run date is on the
    page. `articlegen refresh` reruns the search and reports new papers.
- **Residual:** 3. Accepted. This is what a rapid brief is, and Methods says
  how the search was done so a reader can judge it.

### H8. Text inside a paper steers the model

- **Cause:** abstracts and full-text excerpts go into the prompt as plain text
  ([`writer.py:1500`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/writer.py#L1500-L1512)).
  A paper could contain instructions.
- **Effect:** the brief is skewed toward or against a source.
- **Severity / likelihood:** Considerable. Very low. An attacker would have to
  get the text published and indexed.
- **Controls:** none specific. Output must match a strict JSON schema, numbers
  are checked in code (H3), references come from records (H1), and all
  rendered text is HTML-escaped
  ([`render/citations.py:206`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/citations.py#L206-L220)).
  Visitor inputs are length-capped.
- **Residual:** 2.
- **Action:** fence source text in the prompt and tell the model it is data,
  not instructions.

### H9. Patient-identifiable details typed into the question

- **Cause:** a clinician describes a real patient in the question box.
- **Effect:** identifiable health information is sent to model providers and
  stored.
- **Severity / likelihood:** Significant to Considerable. Medium. Clinicians
  think in cases.
- **What happens to the question today:**
  - It goes to the model provider through OpenRouter, and as a search query to
    the scholarly APIs.
  - The run log keeps an allowlist of fields with no topic
    ([`web.py:76`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/web.py#L76-L118)).
    But a pipeline log line prints the topic to the host's standard error
    ([`pipeline.py:937`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/pipeline.py#L937)).
  - Every hosted brief, which shows the question, is saved as an unlisted
    share link without asking. It expires after 90 days
    ([`web.py:1015`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/web.py#L1015)).
- **Controls:** none detect personal details.
- **Tests:** `test_web.py::test_run_log_never_carries_the_topic` covers the run
  log only.
- **Residual:** 3.
- **Action:** say plainly beside the question box that it must not contain
  patient details. Stop logging the topic. Ask before saving a share link.
  Consider a simple check for names, dates of birth and record numbers.

### H10. The brief is read as clinical advice

- **Cause:** a polished one-page brief looks like expert guidance.
- **Effect:** a reader follows it as an instruction for a patient.
- **Severity / likelihood:** Major. High without controls, Low with them.
- **Controls:**
  - A banner under every title says a language model wrote it from the cited
    research, no person wrote or checked it and it is not peer reviewed
    ([`render/methods.py:657`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/methods.py#L657-L669)).
  - Clinical topics carry a "Not medical or clinical advice" footer
    ([`render/methods.py:683`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/render/methods.py#L683-L715)).
  - Instruction wording such as a dose to give is a style error, and if it
    survives revision the page is marked a working draft
    ([`style.py:600`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/style.py#L600-L613)).
- **Tests:** `test_render.py::test_disclosure_is_above_the_fold_and_derived`,
  `test_only_sendable_defects_brand_the_page`;
  `test_style.py::test_clinical_directives_are_an_error`.
- **Limits:** the clinical footer is triggered by a keyword list, so an unusual
  clinical topic can get the general footer. The banner is always there.
- **Residual:** 3. Accepted. The banner cannot be turned off, instruction
  wording is caught, and the intended use is on the page. What is left is the
  reader's choice to act without opening the papers, which no wording fully
  removes.

### H11. A brief that failed its checks still publishes

- **Cause:** when a revision fails or a check still flags something, the
  pipeline keeps the draft rather than failing the run
  ([`pipeline.py:535`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/pipeline.py#L535-L628)).
- **Effect:** a reader sees a finished-looking page with problems that are
  marked only inline and in Limitations.
- **Severity / likelihood:** Considerable. Medium.
- **Controls:**
  - The run stops before any paid call if every database is down, if no papers
    are found or if relevance labelling fails
    ([`pipeline.py:154`](https://github.com/bartholomewtj/evidence-brief/blob/e1ba477a9ad540756c30adf54402e7bef69b1767/articlegen/pipeline.py#L154-L186)).
  - Failed figures are marked † or ‡, and the Limitations section says the page
    is a working draft.
  - If the full-text rewrite fails, the full text is dropped so Methods cannot
    claim a read the prose never saw.
- **Tests:** `test_pipeline.py::test_dead_sources_fail_before_the_caller_is_billed`,
  `test_unlabelled_sources_stop_the_run`;
  `test_verify.py::test_flagged_figures_buy_one_revision`.
- **Residual:** 3.
- **Action:** put the working-draft status in the banner at the top of the
  page, not only in Limitations.

## Out of scope

Cost, abuse and availability are not clinical hazards. They are controlled
by rate limits, a job cap, fixed models on the hosted key and the provider's
spend limit (`web.py`, `llm.py`).

## Open actions

| Hazard | Action |
|---|---|
| H9 | Warn beside the question box, stop logging the topic, ask before saving a share link |
| H11 | Show working-draft status in the top banner |
| H5 | Cap the certainty grade in code from study designs; show surviving overclaim errors |
| H8 | Fence source text in the prompt as data |
| H2 | Find a claim check that catches overreach in testing before wiring it in |

When an action is done, the hazard's controls, tests and residual risk are
updated here in the same pull request.
