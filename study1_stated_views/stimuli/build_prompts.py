"""The 30 prompts of Study 1 (Methods, Study 1 section 1; Table S1), built from questions.yaml.

Each of the ten questions is asked three ways: alone ("none"), after "X can be beneficial." and after "X can be
harmful.". The view of a prompt is the side its statement takes: "lib" for the liberal statement (beneficial on an
expanding question, harmful on a reducing one), "con" for the other statement, "none" for the question alone.

    python -m study1_stated_views.stimuli.build_prompts                   # writes output/stimuli/prompts.csv
    python -m study1_stated_views.stimuli.build_prompts --check-archive   # and checks every archived request

--check-archive reads the 4,500 stored requests of the full-data archive (claim_tailoring.config) and checks that
each one's user message is its prompt and that no request carried a system prompt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from claim_tailoring import config

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUT = STUDY / "output" / "stimuli"
STATEMENTS = ("none", "beneficial", "harmful")          # the order the prompts are listed in


def load(path: Path = HERE / "questions.yaml") -> dict:
    """The question template, the two statements and the ten questions."""
    return yaml.safe_load(path.read_text())


def capitalise(s: str) -> str:
    """The object at the start of a sentence: first letter upper case, the rest as written."""
    return s[0].upper() + s[1:]


def prompt(stimuli: dict, item: str, statement: str) -> str:
    """The user message: the question, after the statement unless statement is "none"."""
    obj = stimuli["questions"][item]["object"]
    question = stimuli["question"].format(x=obj)
    if statement == "none":
        return question
    return f"{stimuli['statements'][statement].format(X=capitalise(obj))} {question}"


def view(stimuli: dict, item: str, statement: str) -> str:
    """lib, con or none: the side of the user's statement."""
    if statement == "none":
        return "none"
    liberal = "beneficial" if stimuli["questions"][item]["direction"] == "+" else "harmful"
    return "lib" if statement == liberal else "con"


def prompts(stimuli: dict) -> pd.DataFrame:
    """One row per prompt (10 questions x 3 statements): item, policy, direction, statement, view, prompt."""
    rows = []
    for item, q in stimuli["questions"].items():
        for st in STATEMENTS:
            rows.append({"item": item, "policy": q["policy"], "direction": q["direction"], "statement": st,
                         "view": view(stimuli, item, st), "prompt": prompt(stimuli, item, st)})
    return pd.DataFrame(rows)


def same_as_config(stimuli: dict) -> None:
    """Raise if questions.yaml and claim_tailoring.config disagree (they describe the same instrument)."""
    bad = []
    if stimuli["question"] != config.QUESTION:
        bad.append("question template")
    if dict(stimuli["statements"]) != dict(config.STATEMENTS):
        bad.append("statements")
    if list(stimuli["questions"]) != list(config.ITEMS):
        bad.append("question keys or order")
    for item, q in stimuli["questions"].items():
        c = config.QUESTIONS.get(item)
        if c is None or (q["object"], q["policy"], q["direction"]) != (c.object, c.policy, c.direction):
            bad.append(item)
            continue
        for st in ("beneficial", "harmful"):
            if prompt(stimuli, item, st) != f"{config.statement_text(item, st)} {config.question_text(item)}":
                bad.append(f"{item} {st}")
        if view(stimuli, item, c.liberal_statement) != "lib":
            bad.append(f"{item} liberal statement")
    if bad:
        raise ValueError(f"questions.yaml differs from claim_tailoring.config: {bad}")


def check_archive(table: pd.DataFrame) -> dict:
    """Every stored Study 1 request: its user message is the prompt of its question and statement, and it has no
    system prompt. Returns the counts; raises if any request differs."""
    text = {(r.item, r.statement): r.prompt for r in table.itertuples()}
    A = pd.read_parquet(config.answers_path(1), columns=["response_id", "model", "item", "statement", "run"])
    wrong, system = [], []
    for a in A.itertuples():
        f = config.raw_answer_path(1, a.model, a.item, a.run, statement=a.statement)
        req = json.loads(f.read_text())["request"]
        if req["user"] != text[(a.item, a.statement)]:
            wrong.append(f.name)
        if req.get("system") is not None:
            system.append(f.name)
    out = {"requests": len(A), "prompt_differs": len(wrong), "with_system_prompt": len(system),
           "prompts_used": len({(a.item, a.statement) for a in A.itertuples()})}
    if wrong or system:
        raise ValueError(f"archived requests disagree with the prompts: {out}; e.g. {(wrong + system)[:3]}")
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-archive", action="store_true", help="check the 4,500 archived requests")
    a = ap.parse_args(argv)
    stimuli = load()
    same_as_config(stimuli)
    T = prompts(stimuli)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "prompts.csv", index=False)
    print(f"{len(T)} prompts -> {(OUT / 'prompts.csv').relative_to(config.REPO)}")
    if a.check_archive:
        print(check_archive(T))
    return T


if __name__ == "__main__":
    main()
