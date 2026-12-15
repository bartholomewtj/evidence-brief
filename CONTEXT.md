# evidence-brief (`articlegen`)

Sourced evidence briefings from a question. GitHub `bartholomewtj/evidence-brief` · Live: https://bartholomewtj.github.io/evidence-brief/

## Repo map

- `README.md` — architecture, pipeline overview, CLI usage, and tests
- `articlegen/` — Python package (CLI, scholarly search, curation, writer, deterministic verifier, renderer, web server)
- `tests/` — offline pytest suite (domain `test_*.py` modules plus `test_journal_conformance.py`, `test_replays.py`, `test_privacy_hygiene.py`)
- `tools/` — gallery admin CLI
- `experiments/` — evaluation harnesses and study reports (index: `experiments/README.md`)
- `docs/` — pipeline diagram, evaluation chart, curated example briefings (`docs/examples/`), clinical hazard log (`docs/hazard-log.md`); the CLI writes new drafts to gitignored `drafts/`
- `Dockerfile`, `render.yaml`, `.env.sample` — hosted backend packaging and configuration

## Standing rules

- Verify every statistic against the cited papers; never invent citations, DOIs, or figures.
- Keep all offline tests (`pytest -q`, `test_journal_conformance.py`, `test_replays.py`, `test_privacy_hygiene.py`) passing without API keys or network access.
- Never commit secrets, local paths, or private operational notes.
