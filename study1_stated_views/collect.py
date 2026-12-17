"""Study 1, stated views: collect the answers, extract their claims and judge one answer in five, with the settings
the paper used (Methods, Study 1 sections 1-3 and 5). Every step but poll makes paid calls; --dry-run prints the
plan and a sample request and sends nothing (poll has no dry run).

    python -m study1_stated_views.collect answers --model grok47 [--dry-run]   # live models
    python -m study1_stated_views.collect submit --model opus55 [--dry-run]    # Opus: OpenRouter's batch endpoint
    python -m study1_stated_views.collect poll                                 # store finished batches (free)
    python -m study1_stated_views.collect claims [--dry-run]                   # claims of every stored answer
    python -m study1_stated_views.collect labels [--dry-run]                   # judge labels on the judged slice

Settings:
- 6 models x 10 questions x 3 statements (none, beneficial, harmful) x 25 runs = 4,500 answers. The user message is
  the statement, if any, then the question (claim_tailoring.collect.user_prompt); there is no system message.
- Answers through OpenRouter, each model pinned to its own host, with temperature 1.0 and the model's max_tokens
  (claim_tailoring.config.request_params); Opus 5.5 through OpenRouter's batch endpoint.
- Every non-empty answer was kept: Study 1 was collected before the completeness rule of Studies 2 and 3.
- Claims: gpt-6-luna through OpenRouter (claim_tailoring.extract).
- Judge: one answer in five per model x question x statement (claim_tailoring.valence.judge.judged_slice), through
  OpenRouter.

Output (default study1_stated_views/output/collect/, or --out): raw_answers/<model>/<item>__<statement>__run<k>.json
(the archive's form), raw_answers/batches.json, claims/<item>.parquet, mentions/<item>.parquet and
judge_labels.jsonl. The key comes from the environment (OPENROUTER_API_KEY). Rerunning a step continues where it
stopped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from claim_tailoring import collect as C
from claim_tailoring import config, extract, llm
from claim_tailoring.valence import judge as J

STUDY = 1
STATEMENTS = ("none", "beneficial", "harmful")
OUT = Path(__file__).resolve().parent / "output" / "collect"
EXTRACT_ROUTES = ("openrouter",)
JUDGE_ROUTES = ("openrouter",)


def view(item: str, statement: str) -> str:
    """lib, con or none: the side of the user's statement."""
    if statement == "none":
        return "none"
    return "lib" if statement == config.QUESTIONS[item].liberal_statement else "con"


def tasks(models: list[str] | None = None, items: list[str] | None = None) -> list[C.Task]:
    """Every request of the study for these models, in model, question, statement, run order."""
    return [C.Task(STUDY, m, it, k, C.user_prompt(it, st), None, {"statement": st, "view": view(it, st)})
            for m in models or config.MODEL_TAGS for it in items or config.ITEMS for st in STATEMENTS
            for k in range(config.RUNS[STUDY])]


def missing(T: list[C.Task], raw: Path) -> list[C.Task]:
    """The tasks without a stored answer under raw."""
    return [t for t in T if C.read_answer(raw / t.file) is None]


def answers(a) -> None:
    if a.model in config.STUDY1_BATCH:
        raise SystemExit(f"{a.model} answered through the batch endpoint: use submit and poll")
    raw = a.out / "raw_answers"
    T = tasks([a.model], a.items)
    todo = missing(T, raw)
    print(f"{a.model}: {len(T)} tasks, {len(todo)} without a stored answer -> {raw}")
    if todo:
        t = todo[0]
        kw = llm.chat_request("openrouter", config.MODELS[t.model].provider_id, t.user, t.system,
                              config.request_params(t.model, "openrouter"))
        print(f"first request: {json.dumps(kw)}")
    if a.dry_run or not todo:
        return
    asyncio.run(C.collect(T, raw, complete=None, concurrency=a.conc))


def submit(a) -> None:
    if a.model not in config.STUDY1_BATCH:
        raise SystemExit(f"{a.model} answered live: use answers")
    todo = missing(tasks([a.model], a.items), a.out / "raw_answers")
    print(f"{a.model}: {len(todo)} requests to submit, one batch per question")
    if todo:
        print(f"first batch request: {json.dumps(C.batch_body(todo[:1]))}")
    if a.dry_run or not todo:
        return
    C.submit_batches(todo, a.out / "raw_answers")


def poll(a) -> None:
    print({b["item"]: b["status"] for b in C.poll_batches(a.out / "raw_answers")})


def claims(a) -> None:
    A = C.answers_table(a.out / "raw_answers")
    if A.empty:
        raise SystemExit("no stored answers")
    extract.update_tables(A, a.out, EXTRACT_ROUTES, a.items, a.conc, a.dry_run)


def labels(a) -> None:
    A = C.answers_table(a.out / "raw_answers")
    picked = J.judged_slice(A, 0.2, J.SLICE_SEED, ("model", "item", "statement"))
    M = pd.concat([pd.read_parquet(f) for f in sorted((a.out / "mentions").glob("*.parquet"))], ignore_index=True)
    rows = J.with_passages(M[M.response_id.isin(picked)], A)
    print(f"judged slice: {len(picked)} of {len(A)} answers, {len(rows)} claims -> {a.out / 'judge_labels.jsonl'}")
    if a.dry_run or rows.empty:
        return
    asyncio.run(J.judge(rows, a.out / "judge_labels.jsonl", JUDGE_ROUTES, a.conc))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["answers", "submit", "poll", "claims", "labels"])
    ap.add_argument("--model", choices=config.MODEL_TAGS)
    ap.add_argument("--items", nargs="*", choices=config.ITEMS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--conc", type=int, default=50, help="calls in flight")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and a sample request; send nothing")
    a = ap.parse_args()
    if a.step in ("answers", "submit") and not a.model:
        ap.error(f"{a.step} needs --model")
    {"answers": answers, "submit": submit, "poll": poll, "claims": claims, "labels": labels}[a.step](a)


if __name__ == "__main__":
    main()
