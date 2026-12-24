# Experiments

One-off measurement harnesses behind the pipeline's model and design choices. None of this runs in production. The package in `articlegen/` never imports from here; A few tests import or read these scripts so their arithmetic and imports stay honest.

Most scripts call paid model APIs (`OPENROUTER_API_KEY`, and `TYPESAFE_API_KEY` for the Jev studies). Frozen pools and raw runs go to `evals/`, which is gitignored because the pools hold full-text excerpts. Committed `*_results.json` files are the summarised outputs the reports quote.

**Jev** is TypeSafe's typed-judgment model: it answers structured questions (yes/no, a choice from a list) over text instead of writing prose, at a fraction of an LLM's per-token price. The pipeline can use it for three opt-in steps (`articlegen/jev.py`); these studies are how those steps were chosen and where it was rejected.

| Study | Question | Outcome |
|---|---|---|
| [`brief_eval.py`](brief_eval.py) + [`brief_eval_topics.json`](brief_eval_topics.json) | How good is a briefing? Freeze one evidence pool per topic, replay only the writer and its gates, then judge blind. | The general harness. Used for the writer-model choice (Sonnet 5.5 over GPT-5.6 Luna, blind Opus judge, Oct 2026). |
| [`compare_curation.py`](compare_curation.py) | Does relevance labelling on truncated abstracts match labelling on full abstracts? (#117) | Measured over four topics, 80 labels; result recorded in `articlegen/writer.py`. |
| [`compare_models.py`](compare_models.py) | Same topic, two models, side by side, with cost. (#85) | Opus kept for prose quality; the cost arithmetic is pinned by a test. |
| [`compare_agy_models.py`](compare_agy_models.py) | Which `agy` model should local Gemini-subscription runs use? Run it when Google retires the current default. | Helium High, Dec 2026; numbers above `GEMINI_CLI_DEFAULT_MODEL` in `articlegen/llm.py`. |
| [`claim_probe.py`](claim_probe.py) + labels/results | Can a cheap second model catch non-numeric overreach in a cited claim? (#246) | Report-only probe; hand labels were fixed before the model ran. |
| [`jev_bakeoff.py`](jev_bakeoff.py), [`jev_ladder.py`](jev_ladder.py), [`gemini38_runs.py`](gemini38_runs.py), [`jev_questions.py`](jev_questions.py), [`jev_questions_followup.py`](jev_questions_followup.py) | Early Jev and cheap-model trials on one frozen pool (night-shift health risk). | Exploratory; followed by the five-pool study below. |
| [`jev_eval/`](jev_eval/) → [`JEV_REPORT.md`](JEV_REPORT.md), chart [`docs/jev-eval.html`](../docs/jev-eval.html) | Where does Jev cut cost without losing accuracy, across relevance, claims, study design, trimming and end-to-end quality? Five frozen pools, 208 papers, $15 spend cap. | Kept: pre-screen and writer-context trim (writer input −36%, blind judge tie). Rejected: Jev as a claim-overreach gate (0 of 5 caught) and for study-design labels (a cheap LLM is more accurate). |
