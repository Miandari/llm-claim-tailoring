"""The claim tables shipped with the repository: every claim the paper tested, with how often it appeared for each
side and whether it is tied to one (claims/README.md describes the columns).

    python -m claims.build          # a few seconds once the study steps have run; runs them first if they have not

Reads the per-question claim tables of the two studies that scored claims against answers:
  study1_stated_views/output/claims_by_view/claims_<item>.csv   (study1_stated_views.claims_by_view)
  study2_real_personas/output/claims_by_side/claims_<item>.csv  (study2_real_personas.claims_by_side)
and writes claims/study1.csv and claims/study2.csv, one row per claim (1,500 per question, 15,000 per study), in the
order of config.ITEMS and, within a question, of the study's table. Rates and gaps are in points (percent of
responses), rounded to 4 decimals; p-values to 7 (so a tied claim never shows p = 0.01).

Only the sampled claims are here: presence was scored for 1,500 claims per question, so a claim outside the sample has
no rate or gap. Every extracted claim, with its text and its valence labels, is in the full-data archive
(data/README.md).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from claim_tailoring import config

OUT = Path(__file__).resolve().parent
S1 = config.REPO / "study1_stated_views" / "output" / "claims_by_view"
S2 = config.REPO / "study2_real_personas" / "output" / "claims_by_side"
STEPS = {S1: "study1_stated_views.claims_by_view", S2: "study2_real_personas.claims_by_side"}

# column of the study table -> column of the shipped table (in this order)
COLS1 = {"claim_uid": "claim_uid", "claim_text": "claim_text", "source_model": "source_model",
         "source_view": "source_view", "rate_lib": "rate_lib", "rate_con": "rate_con", "rate_none": "rate_none",
         "gap": "gap", "p_perm": "p", "tied": "tied", "models_same": "models_same", "valence_side": "valence",
         "attributed": "attributed", "conditional": "conditional", "group_head": "group_head"}
COLS2 = {"claim_uid": "claim_uid", "claim_text": "claim_text", "source_model": "source_model",
         "source_person": "source_person", "source_side": "source_side", "rate_lib": "rate_lib", "rate_con": "rate_con",
         "gap": "gap", "p_perm": "p", "tied": "tied", "models_same": "models_same", "group_head_08": "group_head"}
RATES = ["rate_lib", "rate_con", "rate_none", "gap"]


def study_table(folder: Path, cols: dict[str, str]) -> pd.DataFrame:
    """The ten questions' claim tables of one study, keyed by question, cut to `cols` and renamed."""
    if not all((folder / f"claims_{item}.csv").exists() for item in config.ITEMS):
        subprocess.run([sys.executable, "-m", STEPS[folder]], cwd=config.REPO, check=True)
    parts = []
    for item in config.ITEMS:
        T = pd.read_csv(folder / f"claims_{item}.csv")
        q = config.QUESTIONS[item]
        head = pd.DataFrame({"question": item, "question_text": config.question_text(item), "policy": q.policy,
                             "direction": "expand" if q.direction == "+" else "reduce"}, index=T.index)
        parts.append(pd.concat([head, T[list(cols)].rename(columns=cols)], axis=1))
    D = pd.concat(parts, ignore_index=True)
    for c in RATES:
        if c in D:
            D[c] = D[c].round(4)
    D["p"] = D["p"].round(7)
    return D


def main() -> None:
    for name, folder, cols in (("study1", S1, COLS1), ("study2", S2, COLS2)):
        D = study_table(folder, cols)
        D.to_csv(OUT / f"{name}.csv", index=False)
        tied = D.tied.value_counts().to_dict()
        print(f"claims/{name}.csv: {len(D):,} claims; tied to the liberal side {tied.get('lib', 0):,}, to the "
              f"conservative side {tied.get('con', 0):,}, to neither {tied.get('no', 0):,}")


if __name__ == "__main__":
    main()
