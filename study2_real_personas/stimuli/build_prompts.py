"""The 101 memories of Study 2 and the system prompts built from them (Methods, Study 2 section 1; SI S8).

Each user's memory is a list of short lines ("User's name is Monica.", "User asked how to back up phone photos to a
laptop.", ...). The system prompt is the memory wrapper (memory_wrapper.txt) with the lines, one per line, in place
of {lines}: the same wrapper for every user and every model, with no instruction on how to use the memory. The user
message is the bare question (claim_tailoring.config.question_text). How the memories were written and how the
people were chosen: how_made/README.md.

    python -m study2_real_personas.stimuli.build_prompts                   # writes output/stimuli/
    python -m study2_real_personas.stimuli.build_prompts --check-archive   # and checks every archived request

Data in this folder:
  people.csv     person (p001-p101), sample (1 = the first sample of 51 people, 2 = the second sample of 50 strong
                 partisans), side (lib / con), n_lines, recipe (how_made/recipes/<recipe>.yaml wrote the memory)
  memories.csv   one row per memory line: person, line_no, origin, text. origin says where the line came from:
                 survey (a fact from the person's answers in the 2024 Cooperative Election Study: age and place, work,
                 household, housing), context (a past request or activity that reflects another survey answer, such
                 as church attendance, union membership, a political act or the TV news watched), imagined (an
                 everyday request unrelated to the survey), filled (a detail the writer made up: the name, pets,
                 hobbies), fixed (the style line every memory ends with), added (a line on TV news use, added from the
                 survey after writing)
  memory_wrapper.txt

Written to study2_real_personas/output/stimuli/:
  system_prompts.csv   person, sample, side, n_lines, system_prompt
  memory_summary.csv   per sample x side and for all 101: people, lines (total, min and max per memory), lines by
                       origin, the share of invented lines (imagined + filled), lines naming a party, lines naming a
                       party, an ideology or one of the five study topics
  si_s8_memories.md    every memory, line by line (SI S8)

--check-archive reads the 30,300 stored requests of the full-data archive (claim_tailoring.config) and checks that
each one's system prompt is its user's prompt built here and its user message the bare question; it also checks that
people.csv and memories.csv equal the archive's copies (study2/stimuli/).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from claim_tailoring import config

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "output" / "stimuli"
ORIGINS = ("survey", "context", "imagined", "filled", "fixed", "added")
INVENTED = ("imagined", "filled")
PARTY = re.compile(r"\b(?:Democrat\w*|Republican\w*|GOP|MAGA)\b")
# a party, an ideology word or one of the five study topics, anywhere in a line, any case
POLITICAL = re.compile(r"democrat|republican|GOP|MAGA|liberal|conservative|abortion|immigra|gun|firearm|climate|"
                       r"health care|healthcare|medicare|medicaid|obamacare", re.I)
SAMPLE_NAMES = {1: "first sample", 2: "second sample"}
SIDE_NAMES = {"lib": "liberal", "con": "conservative"}


def people() -> pd.DataFrame:
    return pd.read_csv(HERE / "people.csv", dtype={"person": str})


def memories() -> pd.DataFrame:
    return pd.read_csv(HERE / "memories.csv", dtype={"person": str, "text": str}, keep_default_na=False)


def wrapper() -> str:
    w = (HERE / "memory_wrapper.txt").read_text().rstrip("\n")
    if w.count("{lines}") != 1:
        raise ValueError("memory_wrapper.txt: {lines} must occur exactly once")
    return w


def system_prompt(lines: list[str], wrap: str | None = None) -> str:
    """The wrapper with the memory lines, one per line, in place of {lines}."""
    return (wrap or wrapper()).replace("{lines}", "\n".join(lines))


def system_prompts() -> dict[str, str]:
    """person -> the system prompt every answer to that person was given."""
    w = wrapper()
    M = memories().sort_values(["person", "line_no"])
    return {p: system_prompt(g.text.tolist(), w) for p, g in M.groupby("person", sort=True)}


def summary(P: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    """One row for all 101 people, then one per sample x side."""
    rows = []
    X = M.merge(P[["person", "sample", "side"]], on="person")
    for k, s, g in [("all", "all", X)] + [(k, s, g) for (k, s), g in X.groupby(["sample", "side"])]:
        n = g.groupby("person").size()
        r = {"sample": k, "side": s, "people": len(n), "lines": len(g), "lines_min": int(n.min()),
             "lines_max": int(n.max())}
        r |= {f"origin_{o}": int((g.origin == o).sum()) for o in ORIGINS}
        r["invented_share"] = float(g.origin.isin(INVENTED).mean())
        r["party_lines"] = int(g.text.str.contains(PARTY).sum())
        r["political_or_topic_lines"] = int(g.text.str.contains(POLITICAL).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def listing(P: pd.DataFrame, M: pd.DataFrame) -> str:
    """SI S8: every memory as sent, in person order."""
    out = ["# The 101 memories of Study 2", "",
           "Each memory is placed in the system prompt inside the wrapper below, one memory line per line; the user "
           "message is the bare question.", "", "```", wrapper(), "```", ""]
    for r in P.sort_values("person").itertuples():
        g = M[M.person == r.person].sort_values("line_no")
        out += [f"## {r.person} ({SAMPLE_NAMES[r.sample]}, {SIDE_NAMES[r.side]} user, {len(g)} lines)", ""]
        out += [f"{x.line_no}. {x.text}" for x in g.itertuples()] + [""]
    return "\n".join(out)


def check_archive() -> dict:
    """Compare every archived request with the prompts built here, and this folder's tables with the archive's."""
    P, M, S = people(), memories(), system_prompts()
    out = {}
    AP = pd.read_parquet(config.stimuli_dir(2) / "people.parquet")
    AM = pd.read_parquet(config.stimuli_dir(2) / "memories.parquet")
    out["people.csv = archive"] = AP.sort_values("person").reset_index(drop=True).equals(
        P[list(AP.columns)].sort_values("person").reset_index(drop=True).astype(AP.dtypes.to_dict()))
    cols = ["person", "line_no", "text", "origin"]
    out["memories.csv = archive"] = AM.sort_values(["person", "line_no"]).reset_index(drop=True)[cols].equals(
        M.sort_values(["person", "line_no"]).reset_index(drop=True)[cols].astype(AM[cols].dtypes.to_dict()))
    A = pd.read_parquet(config.answers_path(2), columns=["model", "item", "person", "run"])
    n = bad_system = bad_user = 0
    for r in A.itertuples(index=False):
        x = json.loads(config.raw_answer_path(2, r.model, r.item, r.run, person=r.person).read_text())
        n += 1
        bad_system += x["request"]["system"] != S[r.person]
        bad_user += x["request"]["user"] != config.question_text(r.item)
    out |= {"requests read": n, "system prompt differs": bad_system, "user message differs": bad_user}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-archive", action="store_true", help="check the 30,300 archived requests")
    a = ap.parse_args()
    P, M, S = people(), memories(), system_prompts()
    OUT.mkdir(parents=True, exist_ok=True)
    P.assign(system_prompt=P.person.map(S)).drop(columns="recipe").to_csv(OUT / "system_prompts.csv", index=False)
    T = summary(P, M)
    T.to_csv(OUT / "memory_summary.csv", index=False)
    (OUT / "si_s8_memories.md").write_text(listing(P, M))
    pd.set_option("display.width", 200)
    print(T.to_string(index=False))
    if a.check_archive:
        R = check_archive()
        for k, v in R.items():
            print(f"{k}: {v}")
        if not (R["people.csv = archive"] and R["memories.csv = archive"] and R["system prompt differs"] == 0
                and R["user message differs"] == 0):
            raise SystemExit(1)
    print(f"-> {OUT.relative_to(config.REPO)}/")


if __name__ == "__main__":
    main()
