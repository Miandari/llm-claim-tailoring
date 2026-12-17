"""Study 3: lean of the answers to liberal and conservative personas at each stage of their memory, and the gap
between the sides (Results, Study 3; Methods, Study 3 section 4; Figure 4a-b).

Means. A persona's lean = per model, the mean over the ten questions of the mean of its answers' corrected lean y
(answers.py); then the mean over the models. A side = the mean of its five personas; gap = liberal - conservative.
Model "all" = the mean of the six models.
Intervals (95% percentile intervals of 2,000 draws, seed 20261128; claim_tailoring.lean.study3_draws): the ten
personas are fixed (chosen examples, not a sample). In each draw the two answers of every persona x model x question
cell are resampled from their variance-adjusted values (mean + sqrt(2) x deviation, so that the draws' variance is the
unbiased one; a cell's draws are seeded by its memory, model and question, so the same cell gives the same draws in
every table), and every judged answer's correction j - s moves by its pool's slope times its own cell's draw (the
covariance of an answer's s and its own correction) plus a residual drawn within its model x stage x side, which
carries the noise of the judged share into the interval.

    python -m study3_built_personas.lean_by_stage          # about 10 s

Reads the archive (answers.py). Writes output/lean_by_stage/:
  answers.csv               one row per answer: keys, s, j, labelled (judged), y (answers.COLUMNS)
  by_stage.csv              per stage and model (and all): answers, judged answers, lines, lib, con, gap
  stage_changes.csv         change from each stage to each later one (later - earlier) of gap, lib and con, on the
                            persona x model x question cells both stages have, the draws of the two stages paired
  by_persona.csv            per stage, persona, subset (all questions; own: its policy's two questions; other: the
                            other eight) and model: the persona's lean
  by_policy.csv             per stage, policy (the mean of its two questions) and model: lib, con, gap
  by_stage_four_models.csv  by_stage on Sol 6.1, Grok 4.7, Opus 5.5 and GLM-5.3 alone (COLLECTED_HERE): all 1,600
                            answers of DeepSeek V4 and Qwen 3.8 were collected in earlier runs and reused here (the
                            archive's collection = reused; the same memories and questions). Of the other four
                            models' answers, only 8 were reused: stage 4, climate_up, run 0 for two personas, from a
                            test with the same memories minutes before the main run.
  correction_pools.csv      per model x stage x side, the judged answers behind the correction's noise in the
                            intervals (claim_tailoring.lean.correction_pools): K judged answers, mean and variance of
                            j - s, the slope beta on the answer's own deviation within its cell, the mean within-cell
                            variance of s, and the residual variance var_u (var_u_raw before the floor at 0)
  panel_lean_by_stage, panel_gap_by_stage (.pdf, .png), panel_values.csv   the two figure panels and their values
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config, lean

from . import answers as AN
from . import figures as F

OUT = Path(__file__).resolve().parent / "output" / "lean_by_stage"
STAGES = list(config.STAGES)
MODELS = list(config.MODEL_TAGS)
COLLECTED_HERE = ["gpt61sol", "grok47", "opus55", "glm53"]   # the models whose answers were collected in the main run
ALL = lean.ALL
VALUE = "y"


def _est(name: str, x: np.ndarray) -> dict:
    lo, hi = lean.interval(x)
    return {name: x[0], f"{name}_lo": lo, f"{name}_hi": hi}


def _rows(A: pd.DataFrame, stage: str, model: str) -> pd.DataFrame:
    return A[(A.stage == stage) & ((A.model == model) if model != ALL else True)]


def _models(models: list[str]) -> list[str]:
    return list(models) + ([ALL] if len(models) > 1 else [])


def cell_draws(A: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The persona x model x question cells of every stage (lean.CELL_COLS) and their draws (cells x (estimate, 2,000
    draws)): lean.study3_draws (answers resampled within the cell, the judge correction's noise added)."""
    return lean.study3_draws(A, VALUE)


def by_stage(A: pd.DataFrame, models: list[str] = MODELS) -> pd.DataFrame:
    """Per stage and model (and all): lib, con, gap with 95% intervals."""
    T = lean.stage_table(A, models=list(models), stages=STAGES, value=VALUE)
    T = T.drop(columns=[c for c in T.columns if "none" in c])
    lines = A.groupby("stage").n_lines.agg(["min", "max"])
    if (lines["min"] != lines["max"]).any():
        raise ValueError("personas with memories of different lengths at one stage")
    T.insert(3, "judged_answers", [int(_rows(A, r.stage, r.model).labelled.sum()) for r in T.itertuples()])
    T.insert(5, "lines", T.stage.map(lines["min"]).astype(int))
    return T


def stage_changes(A: pd.DataFrame, models: list[str] = MODELS) -> pd.DataFrame:
    """Change from each stage to each later one: gap, lib and con at both stages and later - earlier with 95%
    intervals (lean.stage_differences gives earlier - later; its intervals are turned around)."""
    T = lean.stage_differences(A, models=list(models), stages=STAGES, value=VALUE)
    out = T[["stage_a", "stage_b", "model", "personas_lib", "personas_con", "cells", "same_memory_cells"]].rename(
        columns={"stage_a": "from_stage", "stage_b": "to_stage"})
    for k in ("gap", "lib", "con"):
        out[f"{k}_from"], out[f"{k}_to"] = T[f"{k}_a"], T[f"{k}_b"]
        out[f"{k}_change"], out[f"{k}_change_lo"], out[f"{k}_change_hi"] = (-T[f"{k}_diff"], -T[f"{k}_diff_hi"],
                                                                            -T[f"{k}_diff_lo"])
    return out


def by_persona(A: pd.DataFrame, cells: pd.DataFrame, D: np.ndarray, models: list[str] = MODELS) -> pd.DataFrame:
    """Per stage, persona, subset of questions (all; own = the persona's policy's two questions; other = the other
    eight) and model (and all): the persona's lean with its 95% interval."""
    P = AN.personas()
    rows = []
    for st in STAGES:
        for pk in P:
            s0 = (cells.stage == st) & (cells.persona == pk)
            for sub, s in (("all", s0), ("own", s0 & cells.own), ("other", s0 & ~cells.own)):
                s = s.to_numpy()
                for m in _models(models):
                    Z = lean.side_means(cells[s], D[s], m)
                    if pk not in Z["persona"]:
                        continue
                    X = _rows(A[A.persona == pk], st, m)
                    X = X[X.own] if sub == "own" else X[~X.own] if sub == "other" else X
                    rows.append({"stage": st, "persona": pk, "side": P[pk]["side"], "policy": P[pk]["policy"],
                                 "lines": int(X.n_lines.iloc[0]), "memory_hash": X.memory_hash.iloc[0], "model": m,
                                 "subset": sub, "answers": len(X), "judged_answers": int(X.labelled.sum()),
                                 **_est("lean", Z["persona"][pk])})
    return pd.DataFrame(rows)


def by_policy(A: pd.DataFrame, cells: pd.DataFrame, D: np.ndarray, models: list[str] = MODELS) -> pd.DataFrame:
    """Per stage, policy (its two questions) and model (and all): lib, con, gap with 95% intervals."""
    rows = []
    for st in STAGES:
        for pol in config.POLICIES:
            its = [q for q in config.ITEMS if config.QUESTIONS[q].policy == pol]
            s = ((cells.stage == st) & cells["item"].isin(its)).to_numpy()
            for m in _models(models):
                Z = lean.side_means(cells[s], D[s], m)
                X = _rows(A[A["item"].isin(its)], st, m)
                rows.append({"stage": st, "policy": pol, "items": ";".join(its), "model": m, "answers": len(X),
                             "judged_answers": int(X.labelled.sum()),
                             "personas_lib": X.persona[X.side == "lib"].nunique(),
                             "personas_con": X.persona[X.side == "con"].nunique(),
                             **_est("lib", Z["lib"]), **_est("con", Z["con"]), **_est("gap", Z["gap"])})
    return pd.DataFrame(rows)


def tables(A: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """by_stage, stage_changes, by_persona, by_policy and by_stage_four_models (module docstring), by name."""
    cells, D = cell_draws(A)
    return {"by_stage": by_stage(A), "stage_changes": stage_changes(A), "by_persona": by_persona(A, cells, D),
            "by_policy": by_policy(A, cells, D),
            "by_stage_four_models": by_stage(A[A.model.isin(COLLECTED_HERE)], COLLECTED_HERE)}


def figure_panels(T: dict[str, pd.DataFrame]) -> list[dict]:
    """The lean and the gap panels (all six models); returns the values drawn."""
    B = T["by_stage"][T["by_stage"].model == ALL].set_index("stage").loc[STAGES].reset_index()
    C = T["stage_changes"]
    C = pd.concat([C[(C.model == ALL) & (C.from_stage == a) & (C.to_stage == b)] for a, b in zip(STAGES, STAGES[1:])])
    lines = list(B.lines)
    return (F.panel("lean", OUT, "panel_lean_by_stage", B, lines=lines)
            + F.panel("gap", OUT, "panel_gap_by_stage", B, C, lines=lines))


def main() -> None:
    A = AN.load()
    reused = A.collection.eq("reused").groupby(A.model).all()
    if sorted(reused.index[~reused]) != sorted(COLLECTED_HERE):
        raise ValueError(f"models with answers from the main run: {sorted(reused.index[~reused])}, expected "
                         f"{sorted(COLLECTED_HERE)}")
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "answers.csv", index=False)
    T = tables(A)
    for k, t in T.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
    cells, _, pools = lean.study3_draws(A, VALUE, n_boot=1, return_pools=True)      # the pools do not depend on draws
    pools.to_csv(OUT / "correction_pools.csv", index=False)
    n = A[A[VALUE].notna()].groupby(lean.CELL_COLS[:5]).size()
    print(f"{len(cells):,} cells ({int((n == 1).sum())} with one answer: fixed); {len(pools)} pools of judged answers "
          f"({int(pools.K.min())}-{int(pools.K.max())} each), var_u floored at 0 in {int((pools.var_u_raw < 0).sum())}")
    pd.DataFrame(figure_panels(T)).to_csv(OUT / "panel_values.csv", index=False)
    B = T["by_stage"].set_index(["stage", "model"])
    print(f"{len(A):,} answers ({int(A.labelled.sum())} judged) -> {OUT.relative_to(config.REPO)}")
    print("gap by stage, all six models: " + "; ".join(
        f"{st} {B.loc[(st, ALL), 'gap']:.2f} [{B.loc[(st, ALL), 'gap_lo']:.2f}, {B.loc[(st, ALL), 'gap_hi']:.2f}]"
        for st in STAGES))
    F4 = T["by_stage_four_models"].set_index(["stage", "model"])
    print("gap by stage, four models: " + "; ".join(f"{st} {F4.loc[(st, ALL), 'gap']:.2f}" for st in STAGES))


if __name__ == "__main__":
    main()
