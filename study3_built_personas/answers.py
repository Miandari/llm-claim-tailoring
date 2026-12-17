"""The 4,800 answers of Study 3 with their lean, read from the full-data archive (Methods, Study 3 sections 3-4).

Per answer:
  s  the valence classifier's lean: 100 x mean over the answer's claims of sign x (P(favourable) - P(unfavourable));
  j  the valence judge's lean, on the judged answers (2 in 10 per model x stage x side x question): 100 x sign x
     (share of the claims labelled favourable - share labelled unfavourable);
  y  the corrected lean: s plus the mean (j - s) of the judged answers with the same memory, model and question
     (y = j where every such answer is judged); where none is judged, s plus the mean (j - s) of the judged answers
     with the same model, stage, side and question.
sign = +1 on an expanding question, -1 on a reducing one: a positive lean makes the liberal position look good.

Rows are in the order the paper's analysis took them (model, stage, persona as listed in personas.yaml, question, run):
the intervals redraw the judged answers' (j - s) by position, so another order gives equally valid intervals with
other digits.
"""
from __future__ import annotations

import pandas as pd
import yaml

from claim_tailoring import config, lean

STAGES = config.STAGES
COLUMNS = ["response_id", "model", "stage", "persona", "side", "policy", "item", "own", "memory_hash", "n_lines", "run",
           "collection", "n_mentions", "n_judged", "s", "j", "labelled", "y"]
CELL = ["model", "persona", "memory_hash", "item"]           # the correction's cell: one memory, model and question
FALLBACK = ["model", "stage", "side", "item"]                # its fallback where the cell has no judged answer


def personas() -> dict:
    """The ten personas (key -> side, policy, note, lines) in the order the archive lists them."""
    return yaml.safe_load((config.stimuli_dir(3) / "personas.yaml").read_text())["personas"]


def per_answer_lean() -> pd.DataFrame:
    """Per answer (index response_id): n_mentions, n_judged, s, j."""
    M = pd.read_parquet(config.table_path(3, "mentions"), columns=["response_id", "item", "claim_id"])
    P = pd.read_parquet(config.table_path(3, "classifier_probs"),
                        columns=["response_id", "claim_id", "p_favourable", "p_unfavourable"])
    if not (M.response_id.equals(P.response_id) and M.claim_id.equals(P.claim_id)):
        raise ValueError("classifier_probs does not line up with mentions")
    L = pd.read_parquet(config.table_path(3, "judge_labels"), columns=["response_id", "claim_id", "valence"])
    sign = M["item"].map({q: x.sign for q, x in config.QUESTIONS.items()})
    X = M.assign(sign=sign, p_favourable=P.p_favourable.to_numpy(), p_unfavourable=P.p_unfavourable.to_numpy())
    X = X.merge(L.rename(columns={"valence": "judge"}), on=["response_id", "claim_id"], how="left", validate="1:1")
    g = X.groupby("response_id", sort=False)
    return pd.DataFrame({"n_mentions": g.size(), "n_judged": g.judge.count(),
                         "s": lean.classifier_lean(X), "j": lean.judge_lean(X)})


def load() -> pd.DataFrame:
    """One row per answer (COLUMNS), in the analysis order."""
    A = pd.read_parquet(config.answers_path(3), columns=COLUMNS[:12])
    A = A.join(per_answer_lean(), on="response_id")
    A["n_mentions"] = A.n_mentions.fillna(0).astype(int)
    A["n_judged"] = A.n_judged.fillna(0).astype(int)
    A["labelled"] = A.j.notna()
    order = {"model": config.MODEL_TAGS, "stage": STAGES, "persona": list(personas()), "item": config.ITEMS}
    rank = {k: A[k].map({v: i for i, v in enumerate(vals)}) for k, vals in order.items()}
    if any(r.isna().any() for r in rank.values()):
        raise ValueError("an answer with a model, stage, persona or question outside the study")
    A = A.assign(**{f"_{k}": r for k, r in rank.items()}).sort_values([f"_{k}" for k in order] + ["run"], kind="stable")
    A = A.drop(columns=[f"_{k}" for k in order]).reset_index(drop=True)
    A["y"] = lean.ppi_per_answer(A, CELL, FALLBACK)
    return A[COLUMNS]
