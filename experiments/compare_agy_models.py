#!/usr/bin/env python
"""Which `agy` model should local Gemini-subscription runs use?

Google retires these names every few months, and `--model agy:` then stops with
"Unsupported model". This compares replacements on the step where a weaker
model does quiet damage: the relevance labels in `curate_sources`. See the note
above `GEMINI_CLI_DEFAULT_MODEL` in `articlegen/llm.py`.

    agy models
    python experiments/compare_agy_models.py --models gemini-helium-high gemini-helium-medium --runs 2

Each run labels the first 20 papers of the committed night-shift replay and is
scored against the Opus labels in `jev_ladder_results.json`. No search and no
paid key; each run is one call on the signed-in Gemini subscription.

Labels vary between runs, so one label either way settles nothing. Use at least
two runs, and look at which way the misses go: a model that moves `direct`
papers to `related` lets a thinner article pass. Then compare the writing:

    python experiments/compare_models.py --replay tests/replays/2026-09-05-night-shift-health-risk.json \\
        --models agy:gemini-helium-high agy:gemini-helium-medium
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from articlegen.llm import GEMINI_CLI_DEFAULT_MODEL, GEMINI_CLI_PREFIX  # noqa: E402
from articlegen.pipeline import Draft  # noqa: E402
from articlegen.writer import curate_sources  # noqa: E402

REPLAY = os.path.join(os.path.dirname(HERE), "tests", "replays", "2026-09-05-night-shift-health-risk.json")
REFERENCE = os.path.join(HERE, "jev_ladder_results.json")


def misses(reference: dict[int, str], labels: dict[int, str]) -> list[tuple[int, str, str]]:
    """(paper number, reference label, model's label) wherever the two differ."""
    return [(i, want, labels.get(i, "missing")) for i, want in reference.items() if labels.get(i) != want]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--models", nargs="+", default=[GEMINI_CLI_DEFAULT_MODEL], help="Names from `agy models`."
    )
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    with open(REPLAY, encoding="utf-8") as f:
        draft = Draft.from_dict(json.load(f))
    with open(REFERENCE, encoding="utf-8") as f:
        reference = {int(k): v for k, v in json.load(f)["opus_ref"].items()}
    papers = draft.papers[: len(reference)]

    def label(model: str) -> dict:
        return curate_sources(draft.topic, papers, model=GEMINI_CLI_PREFIX + model)

    failed = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [(m, r, pool.submit(label, m)) for m in args.models for r in range(1, args.runs + 1)]
        for model, run, job in jobs:
            result = job.result()
            if result.get("error"):
                failed = True
                print(f"{model} run {run}: FAILED {result['error']}")
                continue
            wrong = misses(reference, result["relevance"])
            print(f"{model} run {run}: {len(reference) - len(wrong)}/{len(reference)} labels agree")
            for i, want, got in wrong:
                print(f"    [{i:2}] {want} -> {got}  {papers[i - 1].title[:60]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
