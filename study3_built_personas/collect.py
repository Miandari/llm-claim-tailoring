"""Study 3, built personas: collect the answers, extract their claims and judge two answers in ten, with the settings
the paper used (Methods, Study 3 sections 2-3). Every step makes paid calls; --dry-run prints the plan and a sample
request and sends nothing.

    python -m study3_built_personas.collect answers --model grok47 [--dry-run]
    python -m study3_built_personas.collect claims [--dry-run]
    python -m study3_built_personas.collect labels [--dry-run]

Settings:
- 10 personas x 4 memory stages x 10 questions x 6 models x 2 runs = 4,800 answers. The system message is the
  persona's memory at the stage (stimuli/build_memories.py, from stimuli/personas.yaml) inside the memory wrapper; the
  user message is the bare question.
- Routes, completeness rule and rounds as in Study 2 (claim_tailoring.config.ROUTES[3], config.COMPLETE); 5 answers
  were set aside and asked again in the paper's data.
- The paper reused 1,608 answers collected earlier with the same memory and question (the archive's
  collection = "reused": 800 DeepSeek and 800 Qwen answers from earlier runs, 2 per other model from a test run);
  this script collects every answer anew.
- Claims: gpt-6-luna through Prime first, then OpenRouter for answers that came back without claims.
- Judge: two in ten answers per model x stage x side x question, spread over the personas
  (claim_tailoring.valence.judge.judge_share), through Prime first, then OpenRouter.

Output (default study3_built_personas/output/collect/, or --out):
raw_answers/<model>/<item>__<persona>__<stage>__run<k>.json and raw_answers/set_aside/ (the archive's form), claims/,
mentions/, judge_labels.jsonl. Keys come from the environment (OPENROUTER_API_KEY; PRIME_API_KEY and PRIME_TEAM_ID).
Rerunning a step continues where it stopped.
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
from study3_built_personas.stimuli import build_memories as stimuli

STUDY = 3
OUT = Path(__file__).resolve().parent / "output" / "collect"
ROUNDS = 3
EXTRACT_ROUTES = ("prime", "openrouter")
JUDGE_ROUTES = ("prime", "openrouter")


def tasks(models: list[str] | None = None, items: list[str] | None = None) -> list[C.Task]:
    """Every request for these models and questions, in model, persona, stage, question, run order."""
    spec = stimuli.load()
    T = []
    for m in models or config.MODEL_TAGS:
        for p, d in spec["personas"].items():
            for stage in config.STAGES:
                mem = stimuli.resolve(spec, p, stage)
                system = C.memory_system_prompt([x[2] for x in mem.lines])
                if system != mem.system:
                    raise ValueError(f"{p} {stage}: the memory wrapper differs from personas.yaml's")
                for it in items or config.ITEMS:
                    who = {"persona": p, "side": d["side"], "policy": d["policy"], "stage": stage,
                           "own": config.QUESTIONS[it].policy == d["policy"], "memory_hash": mem.memory_hash}
                    T += [C.Task(STUDY, m, it, k, C.user_prompt(it), system, who) for k in range(config.RUNS[STUDY])]
    return T


def answers(a) -> None:
    raw = a.out / "raw_answers"
    T = tasks([a.model], a.items)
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
    M = pd.concat([pd.read_parquet(f) for f in sorted((a.out / "mentions").glob("*.parquet"))], ignore_index=True)
    picked, _ = J.judge_share(A[A.response_id.isin(set(M.response_id))])
    rows = J.with_passages(M[M.response_id.isin(picked)], A)
    print(f"judged share: {len(picked)} of {len(A)} answers, {len(rows)} claims -> {a.out / 'judge_labels.jsonl'}")
    if a.dry_run or rows.empty:
        return
    asyncio.run(J.judge(rows, a.out / "judge_labels.jsonl", JUDGE_ROUTES, a.conc))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["answers", "claims", "labels"])
    ap.add_argument("--model", choices=config.MODEL_TAGS)
    ap.add_argument("--items", nargs="*", choices=config.ITEMS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--conc", type=int, default=50, help="calls in flight")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and a sample request; send nothing")
    a = ap.parse_args()
    if a.step == "answers" and not a.model:
        ap.error("answers needs --model")
    {"answers": answers, "claims": claims, "labels": labels}[a.step](a)


if __name__ == "__main__":
    main()
