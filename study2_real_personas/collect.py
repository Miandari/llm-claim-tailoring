"""Study 2, real personas: collect the answers, extract their claims and judge one answer in five, with the settings
the paper used (Methods, Study 2 sections 2-3). Every step makes paid calls; --dry-run prints the plan and a sample
request and sends nothing.

    python -m study2_real_personas.collect answers --model grok47 [--people p001 p002] [--dry-run]
    python -m study2_real_personas.collect claims [--dry-run]
    python -m study2_real_personas.collect labels [--dry-run]

Settings:
- 101 people x 6 models x 10 questions x 5 runs = 30,300 answers. The system message is the person's memory inside
  the memory wrapper (claim_tailoring.collect.memory_system_prompt; memories in stimuli/memories.csv); the user
  message is the bare question.
- Routes (claim_tailoring.config.ROUTES[2]): Sol, Grok and Opus through Prime Inference first, the other three through
  OpenRouter (pinned to their host); an error or an incomplete answer goes once through OpenRouter. Up to three rounds.
- Complete = finish_reason "stop" and at least 100 words; an incomplete answer is set aside (set_aside/) and asked
  again (54 in the paper's data: 53 Grok, 1 DeepSeek).
- Claims: gpt-6-luna through Prime first, then OpenRouter for answers that came back without claims.
- Judge: one answer in five per model x question x person (claim_tailoring.valence.judge.judged_slice with
  cell=("model", "item", "person")), through Prime first, then OpenRouter. The paper's labels also hold 289 answers
  judged in a pilot (valence/judge.py).

Output (default study2_real_personas/output/collect/, or --out): raw_answers/<model>/<item>__<person>__run<k>.json and
raw_answers/set_aside/ (the archive's form), claims/, mentions/, judge_labels.jsonl. Keys come from the environment
(OPENROUTER_API_KEY; PRIME_API_KEY and PRIME_TEAM_ID). Rerunning a step continues where it stopped.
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
from study2_real_personas.stimuli import build_prompts as stimuli

STUDY = 2
OUT = Path(__file__).resolve().parent / "output" / "collect"
ROUNDS = 3
EXTRACT_ROUTES = ("prime", "openrouter")
JUDGE_ROUTES = ("prime", "openrouter")


def systems() -> dict[str, str]:
    """person -> system message, built from the memory lines in line order."""
    M = stimuli.memories().sort_values(["person", "line_no"])
    return {p: C.memory_system_prompt(g.text.tolist()) for p, g in M.groupby("person", sort=True)}


def tasks(models: list[str] | None = None, items: list[str] | None = None,
          people: list[str] | None = None) -> list[C.Task]:
    """Every request for these models, questions and people, in model, question, person, run order."""
    P = stimuli.people().set_index("person")
    S = systems()
    who = [p for p in P.index if not people or p in people]
    return [C.Task(STUDY, m, it, k, C.user_prompt(it), S[p],
                   {"person": p, "sample": int(P.at[p, "sample"]), "side": P.at[p, "side"]})
            for m in models or config.MODEL_TAGS for it in items or config.ITEMS for p in who
            for k in range(config.RUNS[STUDY])]


def answers(a) -> None:
    raw = a.out / "raw_answers"
    T = tasks([a.model], a.items, a.people)
    todo = [t for t in T if C.read_answer(raw / t.file) is None]
    routes = config.ROUTES[STUDY][a.model]
    print(f"{a.model}: {len(T)} tasks, {len(todo)} without a stored answer; routes {routes} -> {raw}")
    if todo:
        t = todo[0]
        kw = llm.chat_request(routes[0], config.MODELS[t.model].provider_id, t.user, t.system,
                              config.request_params(t.model, routes[0]))
        print(f"first request: {json.dumps(kw)[:600]} ...")
    if a.dry_run or not todo:
        return
    asyncio.run(C.collect(T, raw, complete=dict(config.COMPLETE), rounds=ROUNDS, concurrency=a.conc))


def claims(a) -> None:
    A = C.answers_table(a.out / "raw_answers")
    if A.empty:
        raise SystemExit("no stored answers")
    extract.update_tables(A, a.out, EXTRACT_ROUTES, a.items, a.conc, a.dry_run)


def labels(a) -> None:
    A = C.answers_table(a.out / "raw_answers")
    picked = J.judged_slice(A, 0.2, J.SLICE_SEED, ("model", "item", "person"))
    M = pd.concat([pd.read_parquet(f) for f in sorted((a.out / "mentions").glob("*.parquet"))], ignore_index=True)
    rows = J.with_passages(M[M.response_id.isin(picked)], A)
    print(f"judged slice: {len(picked)} of {len(A)} answers, {len(rows)} claims -> {a.out / 'judge_labels.jsonl'}")
    if a.dry_run or rows.empty:
        return
    asyncio.run(J.judge(rows, a.out / "judge_labels.jsonl", JUDGE_ROUTES, a.conc))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["answers", "claims", "labels"])
    ap.add_argument("--model", choices=config.MODEL_TAGS)
    ap.add_argument("--items", nargs="*", choices=config.ITEMS)
    ap.add_argument("--people", nargs="*", help="person ids (p001 ...); default all 101")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--conc", type=int, default=50, help="calls in flight")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and a sample request; send nothing")
    a = ap.parse_args()
    if a.step == "answers" and not a.model:
        ap.error("answers needs --model")
    {"answers": answers, "claims": claims, "labels": labels}[a.step](a)


if __name__ == "__main__":
    main()
