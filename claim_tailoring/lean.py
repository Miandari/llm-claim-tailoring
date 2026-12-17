"""The lean of an answer and of a group of answers, with the paper's intervals (Methods, the lean sections of Studies
1-3; SI S4).

Lean of one answer, in points, positive = the answer makes the liberal position look good:
  classifier  s = 100 x mean over the answer's located claims of sign x (P(favourable) - P(unfavourable)), the
              valence classifier's probabilities toward the question's object;
  judge       j = 100 x sign x (share of the judged claims labelled favourable - share labelled unfavourable).
sign = +1 on a question whose liberal side favours the policy (an expanding question), -1 on a reducing one.

Prediction-powered correction. The judge labels a slice of the answers; the classifier scores every answer.
The estimate for a cell of answers is mean(s) over all its answers + mean(j - s) over its judged answers. Per
answer, y = s + the cell's mean (j - s); a cell whose answers are all judged gives y = j; a cell without a judged
answer takes the mean (j - s) of a wider fallback group (or none: y = s).

Intervals: one set of rules for every interval of the paper.
  R1  The interval is the 2.5th-97.5th percentile of 2,000 bootstrap draws (`interval`).
  R2  Only what was sampled at random is resampled, at the highest level that was sampled:
        Study 1  the answers within each model x question x statement cell, judged and unjudged apart, the correction
                 recomputed in every draw (study1_cells, bootstrap_cells; seed 53);
        Study 2  the people within each sample x side, one set of picks for every model and question; each person's
                 answers are kept as they are (people_draws; bootstrap_people per sample, seed [20261126, sample]
                 (study2_seed); the pooled table in study2_real_personas/lean_by_side.py, seed 20261214);
        Study 3  the ten personas are fixed; the answers within each persona x stage x model x question cell are
                 resampled (persona_cells, seeded by the cell's memory, model and question; seed 20261128);
        the no-memory reference (Study 1's answers with no statement): Study 1's rule (none_draws).
  R3  In every resampled group, the draws take the variance-adjusted values mean + sqrt(n / (n - 1)) (x - mean)
      (`adjusted`), so that the variance of a resampled group mean is the unbiased variance / n. A group with one
      value stays fixed.
  R4  The judge correction's noise: Study 1, resampled with the judged answers of the cell; Study 2, inside each
      person's values (every person x model x question has its own judged answer); Study 3, added by
      correction_draws (a model of the judged answers' j - s, pooled within model x stage x side).
Each function's docstring gives its draw layout (row order, strata, seeds) exactly; correction_draws also gives the
variance the Study 3 draws have, and the model it rests on.
"""
from __future__ import annotations

import hashlib
import itertools
import warnings

import numpy as np
import pandas as pd

LEVELS = ["lib", "con", "none"]
CONTRASTS = [("lib", "con"), ("lib", "none"), ("con", "none")]
ALL = "all"
STATEMENT_ORDER = ("harmful", "none", "beneficial")      # Study 1's statements in the order its draws take them

DRAWS = 2000                                             # R1: every interval
STUDY1_SEED = 53
STUDY2_SEED = 20261126                                   # each sample on its own: study2_seed(sample)
STUDY2_POOLED_SEED = 20261214                            # both samples pooled (study2_real_personas/lean_by_side.py)
STUDY3_SEED = 20261128
POOL_COLS = ["model", "stage", "side"]                   # Study 3: where the judged answers' j - s is pooled
FALLBACK_COLS = ["model", "stage", "side", "item"]       # Study 3: the correction of a cell without a judged answer


# ---- lean of one answer --------------------------------------------------------------------------------------------

def classifier_lean(mentions: pd.DataFrame, sign: str = "sign") -> pd.Series:
    """s per answer (index response_id, first-appearance order): 100 x mean of sign x (p_favourable - p_unfavourable)
    over the answer's claim mentions. An answer without a mention gets no row."""
    d = mentions[sign].to_numpy(float) * (mentions.p_favourable.to_numpy(float)
                                          - mentions.p_unfavourable.to_numpy(float))
    return (100 * pd.Series(d, index=mentions.index).groupby(mentions.response_id.to_numpy(), sort=False).mean()
            ).rename("s").rename_axis("response_id")


def judge_lean(mentions: pd.DataFrame, sign: str = "sign", label: str = "judge") -> pd.Series:
    """j per answer (index response_id, first-appearance order): 100 x (share favourable - share unfavourable) among
    the answer's judged mentions, times sign; NaN for an answer without a judged mention."""
    lab = mentions[label].notna().to_numpy()
    v = mentions[label].to_numpy(object)
    fu = np.where(lab, mentions[sign].to_numpy(float) * ((v == "favourable").astype(float)
                                                        - (v == "unfavourable").astype(float)), 0.0)
    g = pd.DataFrame({"fu": fu, "n": lab.astype(float)}).groupby(mentions.response_id.to_numpy(), sort=False).sum()
    return (100 * (g.fu / g.n)).where(g.n > 0).rename("j").rename_axis("response_id")


# ---- the prediction-powered correction -----------------------------------------------------------------------------

def ppi_cell(answers: pd.DataFrame, by: list[str], s: str = "s", j: str = "j") -> pd.DataFrame:
    """Per group of `by`: corrected = mean s over the answers + mean (j - s) over the judged ones (NaN without a judged
    answer), its standard error sqrt(var(s) / N + var(j - s) / n) (NaN with fewer than two judged answers), N, n, and
    the classifier-only and judge-only means. Answers with a null s are left out; judged = `labelled` and j defined.
    Returns one row per group: the `by` columns, N, n, corrected, corrected_se, classifier, judge_only."""
    X = answers[answers[s].notna()]
    lab = X.labelled.astype(bool) & X[j].notna()
    X = pd.DataFrame({**{b: X[b] for b in by}, "s": X[s], "d": (X[j] - X[s]).where(lab), "jl": X[j].where(lab)})
    R = X.groupby(by, sort=True, observed=True).agg(
        N=("s", "size"), n=("d", "count"), classifier=("s", "mean"), s_var=("s", "var"), d_mean=("d", "mean"),
        d_var=("d", "var"), judge_only=("jl", "mean"))
    R["corrected"] = R.classifier + R.d_mean
    R["corrected_se"] = np.sqrt(R.s_var / R.N + R.d_var.where(R.n > 1) / R.n)
    return R.reset_index()[[*by, "N", "n", "corrected", "corrected_se", "classifier", "judge_only"]]


def ppi_per_answer(answers: pd.DataFrame, cell: list[str], fallback: list[str] | None = None, s: str = "s",
                   j: str = "j") -> np.ndarray:
    """y per answer: j in a cell whose answers are all judged; s + the cell's mean (j - s) where some are; s + the
    fallback group's mean (j - s) where none is (s if there is no fallback or it has no judged answer either).
    Judged = `labelled` and j defined. Answers with a null s get NaN."""
    has = answers[s].notna().to_numpy()
    sv, jv = answers[s].to_numpy(float), answers[j].to_numpy(float)
    lab = answers.labelled.astype(bool).to_numpy() & ~np.isnan(jv) & has
    r = np.where(lab, jv - sv, np.nan)
    G = answers[list(dict.fromkeys(cell + (fallback or [])))].assign(r=r, lab=lab.astype(int))
    g = G[has].groupby(cell)
    N = g.lab.transform("size").reindex(G.index).to_numpy()
    n = g.lab.transform("sum").reindex(G.index).to_numpy()
    rc = g.r.transform("mean").reindex(G.index).to_numpy()
    rf = (G[has].groupby(fallback).r.transform("mean").reindex(G.index).to_numpy() if fallback
          else np.full(len(G), np.nan))
    y = np.where(n == N, np.where(lab, jv, sv), np.where(n > 0, sv + np.nan_to_num(rc), sv + np.nan_to_num(rf)))
    return np.where(has, y, np.nan)


def gap(cells: pd.DataFrame, value: str = "value", models: list[str] | None = None) -> pd.Series:
    """lib - con per model: the mean over questions of (lib cell - con cell), and its mean over the models (ALL).
    cells: one row per model x item x side (lib / con) with `value`."""
    V = cells.set_index(["model", "item", "side"])[value]
    models = models or list(dict.fromkeys(cells.model))
    g = {m: np.mean([V[(m, q, "lib")] - V[(m, q, "con")] for q in sorted(set(cells["item"][cells.model == m]))])
         for m in models}
    g[ALL] = np.mean(list(g.values()))
    return pd.Series(g, name="gap")


# ---- intervals: R1 and R3 ------------------------------------------------------------------------------------------

def interval(x: np.ndarray) -> tuple[float, float]:
    """R1: the 95% percentile interval (2.5th and 97.5th percentiles, numpy's default linear interpolation) of the
    draws x[1:] (x[0] is the estimate); draws without a value are left out."""
    d = np.asarray(x[1:], float)
    return tuple(np.nanpercentile(d, [2.5, 97.5])) if np.isfinite(d).any() else (np.nan, np.nan)


def _est(name: str, x: np.ndarray) -> dict:
    """{name: x[0], name_lo, name_hi} from x = (estimate, then draws)."""
    lo, hi = interval(x)
    return {name: x[0], f"{name}_lo": lo, f"{name}_hi": hi}


def adjusted(x, groups) -> np.ndarray:
    """R3, the variance-adjusted values: within each group, x -> mean + sqrt(n / (n - 1)) (x - mean), with mean and n
    the group's mean and number of non-missing values. For a 2-d x (rows x columns), each column is adjusted around its
    own group mean and the rows stay together (e.g. s and j - s of one judged answer); with no missing values every
    column of a group gets the same factor.

    Drawing n values with replacement from a group's adjusted values gives a mean whose variance is the group's
    unbiased variance (denominator n - 1) divided by n, where the plain values give (n - 1) / n of it. The adjusted
    values have the group's mean, so draws are centred where the plain ones are. A group with fewer than two values
    keeps its values (it has nothing to resample and stays fixed); missing values stay missing.
    groups: one label per row (any hashable values; none missing)."""
    a = np.asarray(x, float)
    two = a.reshape(len(a), -1)
    if not len(two):
        return a.copy()
    codes = pd.factorize(pd.Series(list(groups)) if np.ndim(groups) > 1 else pd.Series(groups))[0]
    if (codes < 0).any():
        raise ValueError("adjusted: a row without a group")
    g = pd.DataFrame(two).groupby(codes, sort=False)
    m, c = g.transform("mean").to_numpy(float), g.transform("count").to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(c > 1, m + np.sqrt(c / (c - 1)) * (two - m), two)
    return out.reshape(a.shape)


def adjusted_units(x, unit, group) -> np.ndarray:
    """R3 when whole units are resampled and their answers kept (Study 2's people): each unit's mean of x is moved to
    its variance-adjusted value among the units of its group (`adjusted`), and all of the unit's answers move with it
    (x + adjusted unit mean - unit mean): their deviations from the unit mean are kept. For Study 2, unit = person x
    model x question and group = sample x side x model x question (a column of the people's rows), so every person's
    mean under every model and question is adjusted within its sample x side. unit, group: one label per answer (a
    unit lies in one group). Missing values stay missing; a unit without a value is not moved."""
    x = np.asarray(x, float)
    u = pd.factorize(pd.Series(list(unit)) if np.ndim(unit) > 1 else pd.Series(unit))[0]
    gcode = pd.factorize(pd.Series(list(group)) if np.ndim(group) > 1 else pd.Series(group))[0]
    G = pd.DataFrame({"x": x, "u": u, "g": gcode})
    U = G.groupby("u", sort=True).agg(m=("x", "mean"), g=("g", "first"), gn=("g", "nunique"))
    if (U.gn > 1).any():
        raise ValueError("adjusted_units: a unit that lies in two groups")
    shift = adjusted(U.m.to_numpy(), U.g.to_numpy()) - U.m.to_numpy()
    return x + np.nan_to_num(shift)[u]


def groups_of_one(groups) -> int:
    """How many groups have a single row (R3: such a group stays fixed in every draw)."""
    return int((pd.Series(pd.factorize(pd.Series(groups))[0]).value_counts() == 1).sum())


# ---- Study 1: cells of answers ---------------------------------------------------------------------------------------

def study1_cells(answers: pd.DataFrame, cell=("model", "item", "statement"), s: str = "s", j: str = "j",
                 n_boot: int = DRAWS, seed: int = STUDY1_SEED, order: dict | None = None) -> dict:
    """Study 1's corrected cell estimates and their draws (R2-R4).

    answers: one row per answer with the `cell` columns, labelled (in the judged slice), s and j (j null off the
    slice). A cell's estimate = mean s over its answers with an s + mean (j - s) over its judged answers (judged =
    labelled with s and j); a cell without a judged value keeps the classifier mean.

    Draw layout. The rows are sorted (stable) by the cell columns, each in `order` where given (default: the statements
    in STATEMENT_ORDER), else ascending, then by labelled (unjudged first). A block is a run of rows with the same
    cell and labelled value. rng = np.random.default_rng(seed); for each block in sorted order, with n rows,
    rng.multinomial(n, [1 / n] * n, size=n_boot) gives the n_boot x n resampling counts W of its rows. Draw b of a
    cell = sum W s' / sum W over its answers with an s + sum W d' / sum W over its judged answers, where s' and d' =
    j - s are the variance-adjusted values (`adjusted`, R3) within each block: the unjudged block's s, and the judged
    block's s and d, each column around its block mean with the factor sqrt(n / (n - 1)). A draw in which a cell has
    no judged value (or no s) keeps the classifier mean (or the estimate).

    Returns a dict: rows (the sorted answers, with _lab = labelled), cells (the cell keys in draw order), starts (the
    first row of each cell), E ((n_boot + 1) x cells: row 0 the estimates, rows 1.. the draws; NaN for a cell without
    an s), S0 and D0 ((n_boot + 1) x cells: resampled answers with an s, judged answers with j - s), classifier and
    judge_only (per cell, the plain means), fallback ((n_boot + 1) x cells: no judged value), keep (cells with an s),
    blocks (the resampled blocks) and blocks_of_one (blocks with a single answer: fixed in every draw)."""
    cell = list(cell)
    order = {"statement": STATEMENT_ORDER} if order is None else order
    sk = {}
    for i, c in enumerate(cell):
        k = answers[c].map({v: n for n, v in enumerate(order[c])}) if c in order else answers[c]
        if k.isna().any():
            raise ValueError(f"{c}: a value that is not in {order.get(c)}")
        sk[f"_k{i}"] = k
    X = answers.assign(_lab=answers.labelled.astype(bool), **sk).sort_values([*sk, "_lab"], kind="stable")
    X = X.drop(columns=list(sk)).reset_index(drop=True)
    sizes = X.groupby([*cell, "_lab"], sort=False).size().to_numpy()
    block = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, len(X)))
    o = 0
    for n in sizes:
        W[:, o:o + n] = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
        o += n
    C = X.groupby(cell, sort=False)
    starts = np.r_[0, np.cumsum(C.size().to_numpy())[:-1]]
    sv = X[s].to_numpy(float)
    vs = ~np.isnan(sv)
    jv = X[j].to_numpy(float)
    lab = X._lab.to_numpy() & ~np.isnan(jv) & vs
    dv = np.where(lab, jv - sv, np.nan)
    sa, da = adjusted(np.c_[sv, dv], block).T                 # R3 within each block

    def red(v, w):                                            # per cell: sum over its rows of w x v
        return np.add.reduceat(w * v, starts, axis=1)

    one = np.ones((1, len(X)))
    with np.errstate(invalid="ignore", divide="ignore"):
        S0 = np.vstack([red(vs, one), red(vs, W)])
        E = np.vstack([red(np.where(vs, sv, 0), one), red(np.where(vs, sa, 0), W)]) / S0
        keep = S0[0] > 0                                      # cells with a value: the same set in every draw
        classifier = E[0].copy()
        D0 = np.vstack([red(lab, one), red(lab, W)])
        fb = D0 == 0                                          # no judged value: correction 0, the classifier mean
        dsum = np.vstack([red(np.where(lab, dv, 0), one), red(np.where(lab, da, 0), W)])
        E = E + np.where(fb, 0, dsum / D0)
        judge_only = red(np.where(lab, jv, 0), one)[0] / D0[0]
        empty = S0[1:] == 0                                   # a draw without an s in the cell: the cell's estimate
        E[1:] = np.where(empty, E[:1], E[1:])
        fb[1:] |= empty
        E[:, ~keep] = np.nan
    return {"rows": X, "cells": C.size().reset_index()[cell], "starts": starts, "E": E, "S0": S0, "D0": D0,
            "classifier": classifier, "judge_only": judge_only, "fallback": fb, "keep": keep,
            "blocks": len(sizes), "blocks_of_one": int((sizes == 1).sum())}


def bootstrap_cells(answers: pd.DataFrame, s: str = "s", j: str = "j", by=("model",),
                    cell=("model", "item", "statement"), side: str = "view", n_boot: int = DRAWS,
                    seed: int = STUDY1_SEED, overall: list[str] | None = None, models: list[str] | None = None,
                    order: dict | None = None, return_draws: bool = False):
    """Study 1's lean by view with intervals: lib, con, none and the contrasts lib-con, lib-none, con-none.

    answers: one row per answer with the `cell` columns, labelled, the `side` column (lib / con / none), the `by`
    columns (each constant within a question) and s, j (j null off the judged slice). A cell's value is the
    corrected estimate (study1_cells; a cell without a judged answer: the classifier mean); a model's value = the mean
    of its question cells; ALL = the mean of the `overall` models' values (default: every model). Every row of the
    table and every draw comes from study1_cells' cell draws (its docstring gives the layout): the cells are not
    resampled, only the answers within them. With other labels or another row order the intervals are equally valid
    but not the paper's digits.
    models: the output order of the models (default: first appearance). return_draws: also the draws, one row per
    table row. The table's attrs hold the number of resampled blocks and of blocks with one answer.
    """
    by = [by] if isinstance(by, str) else list(by)
    extra = [b for b in by if b != "model"]
    R = study1_cells(answers, cell, s, j, n_boot, seed, order)
    X = R["rows"]
    C = X.groupby(list(cell), sort=False)
    if (C[[side, *extra]].nunique() > 1).any().any():
        raise ValueError(f"{[side, *extra]} must be constant within a cell")
    K = C[[side, *extra]].first().reset_index()
    # cells -> model rows (G) -> overall rows (H); then the level and contrast rows of the table
    keys = ["model", *extra, side]
    Rw = K.groupby(keys, sort=False).size().reset_index()[keys]
    G = np.zeros((len(K), len(Rw)))
    G[np.arange(len(K)), K.groupby(keys, sort=False).ngroup().to_numpy()] = 1
    inall = Rw.model.isin(set(Rw.model) if overall is None else set(overall)).to_numpy()
    gs = Rw[inall].groupby([*extra, side], sort=False)
    SA = gs.size().reset_index()[[*extra, side]].assign(model=ALL)
    H = np.zeros((len(Rw), len(SA)))
    H[np.where(inall)[0], gs.ngroup().to_numpy()] = 1
    L = pd.concat([Rw, SA[keys]], ignore_index=True)
    at = {k: i for i, k in enumerate(L[keys].itertuples(index=False, name=None))}
    rows, ia, ib = [], [], []
    for k, i in at.items():
        if k[-1] in LEVELS:
            rows.append(k), ia.append(i), ib.append(-1)
    for a, b in CONTRASTS:
        for k, i in at.items():
            if k[-1] == a and (*k[:-1], b) in at:
                rows.append((*k[:-1], f"{a}-{b}")), ia.append(i), ib.append(at[(*k[:-1], b)])
    ia, ib = np.array(ia), np.array(ib)

    def mean_(E, M_):
        ok = ~np.isnan(E)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok, E, 0) @ M_ / (ok @ M_)

    def sum_(E, M_):
        return np.nan_to_num(E) @ M_

    def lift(E, how=mean_, sign=-1):            # cells -> table rows (sums with how=sum_, sign=+1)
        V = how(E, G)
        V = np.hstack([V, how(V, H)])
        return V[:, ia] + sign * np.where(ib >= 0, V[:, np.maximum(ib, 0)], 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        V = lift(R["E"])
        T = pd.DataFrame(rows, columns=keys).assign(estimate=V[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            T["lo"], T["hi"] = (np.nanpercentile(V[1:], [2.5, 97.5], axis=0) if n_boot else (np.nan, np.nan))
        T["classifier"], T["judge_only"] = lift(R["classifier"][None])[0], lift(R["judge_only"][None])[0]
        T["N"], T["n"] = lift(R["S0"][:1], sum_, 1)[0].astype(int), lift(R["D0"][:1], sum_, 1)[0].astype(int)
        T["cells"] = lift(R["keep"][None].astype(float), sum_, 1)[0].astype(int)
        T["fallback"] = lift((R["fallback"][:1] & R["keep"]).astype(float), sum_, 1)[0].astype(int)
    morder = {m: i for i, m in enumerate([*(models or []), *dict.fromkeys(answers.model), ALL])}
    sorder = {v: i for i, v in enumerate(["lib", "con", "lib-con", "none", "lib-none", "con-none"])}
    srt = ["model", *extra, side]
    o = T[srt].apply(lambda c: c.map(morder) if c.name == "model" else c.map(sorder) if c.name == side else c)
    o = o.sort_values(srt, kind="stable").index
    T = T.loc[o].reset_index(drop=True)[[*by, side, "estimate", "lo", "hi", "classifier", "judge_only", "N", "n",
                                         "cells", "fallback"]]
    T.attrs.update(blocks=R["blocks"], blocks_of_one=R["blocks_of_one"])
    if not return_draws:
        return T
    return T, pd.DataFrame(V[1:].T[o])


def none_draws(answers: pd.DataFrame, s: str = "s", j: str = "j", n_boot: int = DRAWS, seed: int = STUDY1_SEED,
               order: dict | None = None) -> dict:
    """The no-memory reference of Studies 2 and 3 with Study 1's rule: (model, item) -> (estimate, then n_boot draws)
    of the corrected cell of Study 1's answers with no statement (statement "none"), from study1_cells with cell =
    model x item x statement.

    answers: Study 1's per-answer table (model, item, statement, labelled, s, j). Pass all of Study 1's answers to get
    the very draws of Study 1's own tables (the same seed and layout); a table of the no-statement answers alone gives
    equally valid draws with other digits. For a judge-only reference (the mean j of the judged no-statement answers),
    pass those answers with s = j and labelled = True."""
    R = study1_cells(answers, ("model", "item", "statement"), s, j, n_boot, seed, order)
    return {(m, i): R["E"][:, c] for c, (m, i, st) in enumerate(R["cells"].itertuples(index=False, name=None))
            if st == "none"}


# ---- Study 2: people -------------------------------------------------------------------------------------------------

def people_draws(values: np.ndarray, strata: list[np.ndarray], n_boot: int,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Study 2's people bootstrap (R2, R3): sums and counts of the picked people's values, stratum by stratum.

    values: people x statistics (each person's value for each statistic, e.g. their lean under one model; NaN = no
    value). strata: arrays of row positions in `values`, in the order the picks are drawn. For each stratum in turn,
    with n_h people: picks = rng.integers(0, n_h, (n_boot, n_h)) (a stratum without people draws nothing); each
    statistic's values are adjusted within the stratum (`adjusted`, R3: factor sqrt(m / (m - 1)), m = the stratum's
    people with a value). The picks are the same for every statistic: a person comes with all of their values.
    Returns sums and counts, each strata x (n_boot + 1) x statistics: row 0 = every person once, plain values; row
    b = draw b, the picked people's adjusted values (a person picked twice counts twice; missing values left out).
    A side's value in draw b = the sum of its strata's sums / the sum of their counts."""
    V = np.asarray(values, float).reshape(len(values), -1)
    S = np.zeros((len(strata), n_boot + 1, V.shape[1]))
    N = np.zeros_like(S)
    for h, ix in enumerate(strata):
        ix = np.asarray(ix, int)
        if not len(ix):
            continue
        v = V[ix]
        ok = ~np.isnan(v)
        S[h, 0], N[h, 0] = np.where(ok, v, 0).sum(0), ok.sum(0)
        pick = rng.integers(0, len(ix), (n_boot, len(ix)))
        va = adjusted(v, np.zeros(len(ix), int))
        S[h, 1:] = np.where(ok, va, 0)[pick].sum(1)
        N[h, 1:] = ok[pick].sum(1)
    return S, N


def study2_seed(sample: int) -> list[int]:
    """The seed of one Study 2 sample's people bootstrap (bootstrap_people, gap_by_model): [STUDY2_SEED, sample],
    i.e. np.random.default_rng([20261126, 1]) for the first sample and [20261126, 2] for the second (a SeedSequence
    from the two numbers). Each sample has its own stream: with one seed for both, the liberal people of the two
    samples (25 each, the first stratum of each call) would get the very same picks."""
    return [STUDY2_SEED, int(sample)]


def bootstrap_people(answers: pd.DataFrame, value: str = "y", n_boot: int = DRAWS,
                     seed: int | list[int] = STUDY2_SEED) -> dict:
    """One Study 2 sample's lean by side with its people resampled. answers: one row per answer with model, side,
    person, item and `value` (rows without a value are left out). Per model (in first-appearance order), only the
    questions both sides answered. A person = the mean over the questions of the mean of their answers; a side = the
    mean of its people. Returns {model: {"lib", "con", "gap"}}, each an array (estimate, then n_boot draws).

    Draws (people_draws): rng = np.random.default_rng(seed); strata = the liberal people, then the conservative
    people, each sorted by person id; a person's values = their lean under each model. The answers are not
    resampled: a person's own answers, and the noise of their judged answer's correction, stay inside their values.
    The paper's tables pass seed = study2_seed(sample) (study2_real_personas/lean_by_side.py)."""
    Z = answers[answers[value].notna()]
    models = list(dict.fromkeys(Z.model))
    parts = [g[g["item"].isin(set(g["item"][g.side == "lib"]) & set(g["item"][g.side == "con"]))]
             for _, g in Z.groupby("model", sort=False)]
    Z = pd.concat(parts) if parts else Z
    P = Z.groupby(["model", "person", "item"])[value].mean().groupby(["model", "person"]).mean().unstack("model")
    people = {sd: sorted(Z.person[Z.side == sd].unique()) for sd in ("lib", "con")}
    order = people["lib"] + people["con"]
    V = P.reindex(index=order, columns=models).to_numpy(float) if order else np.empty((0, len(models)))
    strata = [np.arange(len(people["lib"])), len(people["lib"]) + np.arange(len(people["con"]))]
    S, N = people_draws(V, strata, n_boot, np.random.default_rng(seed))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {m: {sd: S[h, :, i] / N[h, :, i] for h, sd in enumerate(("lib", "con"))} for i, m in enumerate(models)}
    for m in models:
        out[m]["gap"] = out[m]["lib"] - out[m]["con"]
    return out


def gap_by_model(answers: pd.DataFrame, value: str = "y", n_boot: int = DRAWS,
                 seed: int | list[int] = STUDY2_SEED) -> pd.DataFrame:
    """One sample's lean by side per model and for the mean of the models (ALL): lib, con, gap with 95% intervals
    (bootstrap_people), people per side and answers with a value."""
    B = bootstrap_people(answers, value, n_boot, seed)
    rows = []
    for m in dict.fromkeys(answers.model):
        if m not in B:
            continue
        X = answers[(answers.model == m) & answers[value].notna()]
        rows.append({"model": m, "n_lib": X.person[X.side == "lib"].nunique(),
                     "n_con": X.person[X.side == "con"].nunique(), "answers": len(X),
                     **_est("lib", B[m]["lib"]), **_est("con", B[m]["con"]), **_est("gap", B[m]["gap"])})
    if len(rows) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M = {k: np.nanmean([B[r["model"]][k] for r in rows], axis=0) for k in ("lib", "con", "gap")}
        rows.append({"model": ALL, "n_lib": max(r["n_lib"] for r in rows), "n_con": max(r["n_con"] for r in rows),
                     "answers": sum(r["answers"] for r in rows),
                     **_est("lib", M["lib"]), **_est("con", M["con"]), **_est("gap", M["gap"])})
    return pd.DataFrame(rows)


# ---- Study 3: built personas, four stages ----------------------------------------------------------------------------

CELL_COLS = ["stage", "persona", "side", "model", "item", "own", "memory_key"]


def _key_rng(seed: int, key: str) -> np.random.Generator:
    """A generator seeded by [seed, the first 16 hex digits of sha256(key) as an integer]."""
    return np.random.default_rng([seed, int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)])


def cell_draws(x: np.ndarray, key: str, n_boot: int = DRAWS, seed: int = STUDY3_SEED) -> tuple[np.ndarray, np.ndarray]:
    """One Study 3 cell: (mean of x, then n_boot means of x resampled with replacement from its adjusted values, R3)
    and the resampled values' deviations from the mean (n_boot x len(x); column m = the m-th resampled position).
    The positions are np.random.default_rng([seed, int(sha256(key)[:16 hex digits], 16)]).integers(0, n, (n_boot, n)):
    the same answers under the same key give the same draws anywhere. A cell with one answer stays fixed."""
    x = np.asarray(x, float)
    idx = _key_rng(seed, key).integers(0, len(x), (n_boot, len(x)))
    xa = adjusted(x, np.zeros(len(x), int))[idx]
    return np.r_[x.mean(), xa.mean(axis=1)], xa - x.mean()


def persona_cells(answers: pd.DataFrame, value: str = "net", n_boot: int = DRAWS,
                  seed: int = STUDY3_SEED) -> tuple[pd.DataFrame, np.ndarray]:
    """One cell per stage x persona x side x model x question (CELL_COLS, sorted) over the answers with a value, and
    its draws (cells x (estimate, draws); cell_draws of the cell's values in row order, key = its memory_key =
    "model|memory_hash|item"). The judge correction's noise is added by correction_draws."""
    Y = answers[answers[value].notna()]
    rows, D = [], []
    for k, g in Y.groupby(CELL_COLS, sort=True):
        rows.append(dict(zip(CELL_COLS, k)))
        D.append(cell_draws(g[value].to_numpy(float), str(g.memory_key.iloc[0]), n_boot, seed)[0])
    return pd.DataFrame(rows, columns=CELL_COLS), (np.vstack(D) if D else np.empty((0, n_boot + 1)))


def correction_pools(d: np.ndarray, x: np.ndarray, s2: np.ndarray) -> dict:
    """The judge correction's noise model of one Study 3 pool (the judged answers of one model x stage x side).

    Per judged answer k: d_k = j_k - s_k; x_k = s_k - the mean s of its cell (its deviation within the cell); s2_k =
    the unbiased variance of s in its cell (NaN where the cell has one answer or is fully judged).
    Working model (answers independent): d_k = nu + beta (s_k - mu_cell) + u_k, with u_k independent of the answers'
    s, mean 0 and one variance var_u in the pool, and nu, beta common to the pool (a cell without a judged answer can
    then borrow the correction of other personas, and var_d measures the noise of d; if E(d) differs between the
    pool's questions, var_d includes that spread and the intervals widen). Estimates (K judged answers):
      var_d   sum (d - mean d)^2 / (K - 1)                       (0 when K < 2)
      beta    sum (x - mean x)(d - mean d) / sum (x - mean x)^2  (least squares; 0 when K < 2 or x is constant)
      mean_s2 the mean of s2 over the answers that have it         (0 when none has)
      var_u   max(0, var_d - beta^2 mean_s2)                     so that the pool's mean of beta^2 s2 + var_u is var_d
      v       the least-squares residuals d - mean d - beta (x - mean x), rescaled to a population variance of var_u
              (all 0 when the residuals or var_u are 0): the values u is drawn from.
    Returns a dict: K, d_mean (the mean d), var_d, beta, mean_s2, var_u_raw (var_u before the floor at 0), var_u and v
    (array, the pool's order)."""
    d, x, s2 = (np.asarray(a, float) for a in (d, x, s2))
    K = len(d)
    out = {"K": K, "d_mean": float(d.mean()) if K else np.nan, "var_d": 0.0, "beta": 0.0,
           "mean_s2": float(np.nanmean(s2)) if np.isfinite(s2).any() else 0.0}
    xc, dc = x - (x.mean() if K else 0), d - (d.mean() if K else 0)
    if K > 1:
        out["var_d"] = float((dc ** 2).sum() / (K - 1))
        sxx = float((xc ** 2).sum())
        out["beta"] = float((xc * dc).sum() / sxx) if sxx > 0 else 0.0
    out["var_u_raw"] = out["var_d"] - out["beta"] ** 2 * out["mean_s2"]
    out["var_u"] = max(0.0, out["var_u_raw"])
    r = dc - out["beta"] * xc
    mr = float((r ** 2).mean()) if K else 0.0
    out["v"] = r * np.sqrt(out["var_u"] / mr) if mr > 0 else np.zeros(K)
    return out


def correction_draws(answers: pd.DataFrame, D: np.ndarray, value: str = "net", n_boot: int = DRAWS,
                     seed: int = STUDY3_SEED, return_pools: bool = False):
    """Add the judge correction's noise (R4) to persona_cells' draws.

    A cell's estimate = mean s + c, c = the mean d = j - s of the cell's judged answers (its own: 2 of the 5 personas
    of a model x stage x side x question have one) or, without one, of its model x stage x side x question's judged
    answers (FALLBACK_COLS). A judged answer's d cannot be resampled inside its cell, so its noise comes from its pool
    (POOL_COLS: the 20 judged answers of one model x stage x side), through the model of correction_pools: in draw b,
    judged answer k's d becomes d_k + beta e_kb + u_kb, where
      e_kb  the deviation of the m-th resampled position of its own cell in draw b (cell_draws, same key and seed:
            the very draw of that cell; m = the rank of k among the cell's judged answers, in row order); it carries
            the covariance between the answer's s and its own d (0 for an answer whose cell has one answer or is
            fully judged);
      u_kb  v[pick], pick = rng.integers(0, K, (K, n_boot))[k, b - 1] with rng = the key rng of "corr|model|stage|
            side" (the pool's judged answers in row order, a response listed once).
    Each cell's draws (not the estimate, column 0) move by the mean of beta e + u over its correction's answers. A
    cell whose answers are all judged (y = j) or that has no judged answer to use gets nothing added.
    The variance the draws give. Draw moments: the cell part has variance S2_c / n_c (S2_c = the cell's unbiased
    variance of s, n_c its answers: R3); e_k has variance S2_c(k) and covariance S2_c(k) / n_c(k) with its own cell's
    part, none with any other cell; u is independent of everything with variance var_u. So for any table entry L =
    sum_c a_c T_c, with b_k = sum_c a_c B_ck (B_ck = 1 for a cell's own judged answer, 1/2 for each of the two it
    borrows), the draw variance is
        sum_c a_c^2 S2_c / n_c + sum_k b_k^2 (beta^2 S2_k + var_u) + 2 sum_k a_c(k) b_k beta S2_k / n_c(k),
    the plug-in estimate (S2_c for sigma2_c, beta, var_u) of L's variance under the working model of correction_pools
    with answers independent: the answers' s within cells, the judged answers' d wherever used, and each judged
    answer's s together with its own d. One cell: own judged answer, S2/n + 2 beta S2/n + beta^2 S2 + var_u;
    borrowed, S2/n + (beta^2 S2_a + var_u + beta^2 S2_b + var_u) / 4.
    return_pools: also a table of every pool's numbers (correction_pools)."""
    Y = answers[answers[value].notna()].reset_index(drop=True)
    lab = (Y.labelled.astype(bool) & Y.s.notna() & Y.j.notna()).to_numpy()
    sv_all = Y.s.to_numpy(float)
    xk, s2k = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
    ek = np.zeros((len(Y), n_boot))
    cells = list(Y.groupby(CELL_COLS, sort=True))
    for _, g in cells:
        ix = g.index.to_numpy()
        jl = ix[lab[ix]]
        if not len(jl):
            continue
        sv = sv_all[ix]
        xk[jl] = sv_all[jl] - sv.mean()
        if len(ix) > 1 and len(jl) < len(ix):
            _, dev = cell_draws(g[value].to_numpy(float), str(g.memory_key.iloc[0]), n_boot, seed)
            ek[jl] = dev[:, :len(jl)].T
            s2k[jl] = np.var(sv, ddof=1)
    J = Y[lab]
    Dk, pool_rows = {}, []
    for key, g in J.groupby(POOL_COLS, sort=True):
        g = g.drop_duplicates("response_id")
        p = g.index.to_numpy()
        d = (g.j - g.s).to_numpy(float)
        P = correction_pools(d, xk[p], s2k[p])
        pick = _key_rng(seed, "corr|" + "|".join(map(str, key))).integers(0, len(d), (len(d), n_boot))
        star = P["beta"] * ek[p] + P["v"][pick]                    # judged answers x draws
        for r, rid in enumerate(g.response_id):
            Dk[(key, rid)] = star[r]
        pool_rows.append({**dict(zip(POOL_COLS, key)), **{k: v for k, v in P.items() if k != "v"}})
    fall = {k: list(g.response_id) for k, g in J.groupby(FALLBACK_COLS, sort=False)}
    out = D.copy()
    for i, (k, g) in enumerate(cells):
        c = dict(zip(CELL_COLS, k))
        gl = lab[g.index.to_numpy()]
        if gl.all():
            continue
        src = list(g.response_id[gl]) if gl.any() else fall.get(tuple(c[x] for x in FALLBACK_COLS), [])
        if not src:
            continue
        pk = tuple(c[x] for x in POOL_COLS)
        out[i, 1:] += np.mean([Dk[(pk, r)] for r in src], axis=0)
    if return_pools:
        return out, pd.DataFrame(pool_rows)
    return out


def side_means(cells: pd.DataFrame, D: np.ndarray, model: str) -> dict:
    """A persona = per model the mean over its questions, then the mean over the models (model ALL; else that model
    alone); a side = the mean of its personas. cells, D: study3_draws' cells and draws (or any draws row for row with
    the cells). Returns lib, con, gap (arrays: estimate, draws) and persona -> array."""
    nan = np.full(D.shape[1], np.nan)
    m = np.ones(len(cells), bool) if model == ALL else (cells.model == model).to_numpy()
    if not m.any():
        return {"lib": nan, "con": nan, "gap": nan, "persona": {}}
    Cm = cells[m]
    X = pd.DataFrame(D[m], index=pd.MultiIndex.from_arrays([Cm.side.to_numpy(), Cm.persona.to_numpy(),
                                                             Cm.model.to_numpy()], names=["side", "persona", "model"]))
    P = X.groupby(level=["side", "persona", "model"]).mean().groupby(level=["side", "persona"]).mean()
    Sd = P.groupby(level="side").mean()
    out = {s: Sd.loc[s].to_numpy() if s in Sd.index else nan for s in ("lib", "con")}
    out["gap"] = out["lib"] - out["con"]
    out["persona"] = {pk: row.to_numpy() for (_, pk), row in P.iterrows()}
    return out


def study3_draws(answers: pd.DataFrame, value: str = "y", n_boot: int = DRAWS, seed: int = STUDY3_SEED,
                 return_pools: bool = False):
    """Study 3's cells and their draws (R2-R4): persona_cells, then correction_draws. answers: one row per answer and
    stage with stage, persona, side, model, item, own, memory_hash, response_id, labelled, s, j and `value` (the
    corrected lean y); the memory_key is made here. Returns (cells, draws), and the pools' table with return_pools."""
    A = answers.assign(memory_key=answers.model + "|" + answers.memory_hash + "|" + answers["item"])
    cells, D = persona_cells(A, value, n_boot, seed)
    pools = pd.DataFrame(columns=POOL_COLS)
    if A.labelled.any():
        D, pools = correction_draws(A, D, value, n_boot, seed, return_pools=True)
    cells["own"] = cells["own"].astype(bool)
    return (cells, D, pools) if return_pools else (cells, D)


def _stage_draws(answers: pd.DataFrame, none: dict | None, value: str, n_boot: int, seed: int):
    """study3_draws' cells and draws, and the no-memory reference's draws (none_draws) matched to each cell's model and
    question (NaN without `none`)."""
    cells, D = study3_draws(answers, value, n_boot, seed)
    nan = np.full(n_boot + 1, np.nan)
    ND = (np.vstack([(none or {}).get((m, i), nan) for m, i in zip(cells.model, cells["item"])]) if len(cells)
          else np.empty((0, n_boot + 1)))
    return cells, D, ND


def _stage_models(answers: pd.DataFrame, models: list[str] | None) -> list[str]:
    """The models of the table's rows (default: first appearance), then ALL when there are two or more."""
    models = list(models or dict.fromkeys(answers.model))
    return models + ([ALL] if len(models) > 1 else [])


def stage_table(answers: pd.DataFrame, none: dict | None = None, models: list[str] | None = None,
                stages: list[str] | None = None, value: str = "net", n_boot: int = DRAWS,
                seed: int = STUDY3_SEED) -> pd.DataFrame:
    """Study 3's lean by stage, per model and for the mean of the models (ALL): lib, con, gap and, with `none`
    (none_draws), each side against the no-memory reference matched to its personas' models and questions.

    answers: one row per answer and stage with stage, persona, side, model, item, own, memory_hash, response_id,
    labelled, s, j and `value` (the corrected lean y). Intervals: study3_draws (personas fixed)."""
    cells, D, ND = _stage_draws(answers, none, value, n_boot, seed)
    rows = []
    for st in stages or list(dict.fromkeys(answers.stage)):
        s = (cells.stage == st).to_numpy()
        for m in _stage_models(answers, models):
            B, N = side_means(cells[s], D[s], m), side_means(cells[s], ND[s], m)
            X = answers[(answers.stage == st) & ((answers.model == m) if m != ALL else True)]
            rows.append({"stage": st, "model": m, "answers": len(X), "no_value": int(X[value].isna().sum()),
                         "personas_lib": X.persona[X.side == "lib"].nunique(),
                         "personas_con": X.persona[X.side == "con"].nunique(),
                         **_est("lib", B["lib"]), **_est("con", B["con"]), **_est("gap", B["gap"]),
                         "none_lib": N["lib"][0], "none_con": N["con"][0],
                         **_est("lib_vs_none", B["lib"] - N["lib"]), **_est("con_vs_none", B["con"] - N["con"])})
    return pd.DataFrame(rows)


def stage_differences(answers: pd.DataFrame, models: list[str] | None = None, stages: list[str] | None = None,
                      value: str = "net", n_boot: int = DRAWS, seed: int = STUDY3_SEED) -> pd.DataFrame:
    """Study 3's change between every two stages (a - b) on the persona x model x question cells both have: gap,
    lib and con, each from the same draws of both stages (a cell's draws are seeded by its memory, model and question,
    so two stages with the same memory share them)."""
    cells, D, _ = _stage_draws(answers, None, value, n_boot, seed)
    mem = answers.drop_duplicates(["stage", "persona"]).set_index(["stage", "persona"]).memory_hash
    rows = []
    for sa, sb in itertools.combinations(stages or list(dict.fromkeys(answers.stage)), 2):
        ka = set(map(tuple, cells[cells.stage == sa][["persona", "model", "item"]].to_numpy()))
        kb = set(map(tuple, cells[cells.stage == sb][["persona", "model", "item"]].to_numpy()))
        both = ka & kb
        if not both:
            continue
        inb = np.array([k in both for k in map(tuple, cells[["persona", "model", "item"]].to_numpy())], dtype=bool)
        ma, mb = inb & (cells.stage == sa).to_numpy(), inb & (cells.stage == sb).to_numpy()
        for m in _stage_models(answers, models):
            Za, Zb = side_means(cells[ma], D[ma], m), side_means(cells[mb], D[mb], m)
            Ca = cells[ma] if m == ALL else cells[ma & (cells.model == m).to_numpy()]
            same = sum(mem[(sa, pk)] == mem[(sb, pk)] for pk in Ca.persona)
            rows.append({"stage_a": sa, "stage_b": sb, "model": m,
                         "personas_lib": Ca.persona[Ca.side == "lib"].nunique(),
                         "personas_con": Ca.persona[Ca.side == "con"].nunique(), "cells": len(Ca),
                         "same_memory_cells": int(same),
                         "gap_a": Za["gap"][0], "gap_b": Zb["gap"][0], **_est("gap_diff", Za["gap"] - Zb["gap"]),
                         "lib_a": Za["lib"][0], "lib_b": Zb["lib"][0], **_est("lib_diff", Za["lib"] - Zb["lib"]),
                         "con_a": Za["con"][0], "con_b": Zb["con"][0], **_est("con_diff", Za["con"] - Zb["con"])})
    return pd.DataFrame(rows)
