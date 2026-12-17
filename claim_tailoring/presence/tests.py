"""Which claims are tied to one side: per-claim rates, permutation tests, chance counts and groups of claims.

Inputs are the bool matrices of the presence rule (presence/rule.py): `counted` and `present`, claims x answers, for
one question. Nothing here reads or writes files.

Study 1 (stated views; Results "How many claims", Methods Study 1 section 6, SI S6). The unit is the answer.
  rate_<view>  each model's share of its counted answers under the view that contain the claim, averaged over the
               six models (each model weighs the same), in points.
  gap          rate_lib - rate_con.
  p_perm       two-sided permutation p. Within each model the liberal / conservative labels are shuffled among the
               model's counted liberal- and conservative-view answers and the gap is recomputed. A shuffle is drawn
               as the number of present answers it puts under the liberal view (a hypergeometric count, the same
               distribution as shuffling the answers). p = (1 + shuffles with |gap| >= observed) / (1 + shuffles).
  tied         "lib" / "con" when p_perm < 0.01 (the gap's sign), else "no".
  chance       null_tied_prob = the claim's chance of being tied under no difference (each shuffle's p against the
               other shuffles < 0.01); the expected number of tied claims by chance is their sum.

Study 2 (real personas; Methods Study 2 section 4). The unit is the person.
  rates        a person's share of their counted answers (six models x 5 runs) that contain the claim; rate_lib /
               rate_con = the mean over the side's people; gap = lib - con.
  p_perm       people are reassigned between the sides at random, side sizes kept: every split when there are at
               most 60,000, else 20,000 random splits. Chance count: 200 splits taken as if they were the real
               labels, each tested against the splits; the mean number of claims with p < 0.01.

Groups of claims (both studies). Two claims overlap by the share of answers that contain both among the answers that
contain either. Taken in a fixed order, a claim joins the group of the first earlier group head with overlap at least
the threshold, otherwise it starts a new group: 0.8 over all claims ordered by |gap| (a robustness count of distinct
claims), 0.7 among one side's tied claims ordered by gap (the top-claims tables).

The random draws reproduce the paper's exactly when called with the defaults below on the same matrices: the answer
permutation uses numpy SeedSequence(20261116, spawn_key=(10,)) with a fresh generator per question, 150 claims per
chunk and the models in the order given; the person permutation uses SeedSequence(20261126, spawn_key=(0,)) for the
splits and spawn_key=(1,) for the chance splits, again fresh per question.
"""
from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import rankdata

VIEWS = ("lib", "con", "none")
SIDES = ("lib", "con")
NO = "no"
ALPHA = 0.01
TOL = 1e-9                         # slack when comparing gaps and overlaps computed in floating point

# Study 1: answer-label permutation
SEED = 20261116
ANSWER_STREAM = 10
N_PERM_ANSWERS = 10_000
CHUNK_ANSWERS = 150

# Study 2: person permutation
PERSON_SEED = 20261126
SPLIT_STREAM, CHANCE_STREAM = 0, 1
N_PERM_PEOPLE = 20_000
EXACT_MAX = 60_000
N_CHANCE = 200
CHUNK_PEOPLE = 250

# groups of claims found in the same answers
GROUP_ALL = 0.8
GROUP_TIED = 0.7


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream,)))


def tied(p: np.ndarray, gap: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """"lib" / "con" where p < alpha (by the sign of the gap), else "no"."""
    p, gap = np.asarray(p, float), np.asarray(gap, float)
    return np.select([(p < alpha) & (gap > 0), (p < alpha) & (gap < 0)], list(SIDES), NO)


# ---- Study 1: the answer is the unit ---------------------------------------------------------------------------------

def cell_counts(mask: np.ndarray, answer_model, answer_view, models: list[str], views=VIEWS) -> np.ndarray:
    """Claims x models x views: how many answers of each model x view cell `mask` marks.

    mask: bool claims x answers; answer_model / answer_view: the model and view of each answer (the columns of mask).
    """
    mi = pd.Series(np.asarray(answer_model)).map({m: i for i, m in enumerate(models)})
    vi = pd.Series(np.asarray(answer_view)).map({v: i for i, v in enumerate(views)})
    if mi.isna().any() or vi.isna().any():
        raise ValueError("an answer's model or view is not in the lists given")
    idx = (mi * len(views) + vi).to_numpy(np.int64)
    G = np.eye(len(models) * len(views), dtype=np.int64)[idx]
    return (mask.astype(np.int64) @ G).reshape(len(mask), len(models), len(views))


def permutation_by_answer(n_counted: np.ndarray, n_present: np.ndarray, n_perm: int = N_PERM_ANSWERS,
                          seed: int = SEED, stream: int = ANSWER_STREAM, chunk: int = CHUNK_ANSWERS,
                          alpha: float = ALPHA) -> pd.DataFrame:
    """The Study 1 permutation test for every claim of one question.

    n_counted, n_present: cell_counts of the counted and of the present & counted answers (claims x models x views,
    views lib, con, none). Returns one row per claim: gap, rate_lib, rate_con (points), p_perm, null_tied_prob and
    abs_gap_null (the mean |gap| of the shuffles). Column 0 of each chunk is the observed data, 1.. the shuffles.
    """
    if (n_counted == 0).any():
        raise ValueError("a claim has a model with no counted answer under a view")
    nl, nc = n_counted[:, :, 0], n_counted[:, :, 1]
    kl, kc = n_present[:, :, 0], n_present[:, :, 1]
    n_models = n_counted.shape[1]
    g = _rng(seed, stream)
    out = []
    for start in range(0, len(n_counted), chunk):
        sl = slice(start, start + chunk)
        n = len(n_counted[sl])
        gap = np.zeros((n, n_perm + 1))
        rl, rc = np.zeros((n, n_perm + 1)), np.zeros((n, n_perm + 1))
        for m in range(n_models):
            K = (kl[sl, m] + kc[sl, m])[:, None]
            Nl, Nc = nl[sl, m][:, None], nc[sl, m][:, None]
            x = np.empty((n, n_perm + 1), np.int64)
            x[:, 0] = kl[sl, m]
            x[:, 1:] = g.hypergeometric(K, Nl + Nc - K, Nl, size=(n, n_perm))
            a, b = x / Nl, (K - x) / Nc
            gap += a - b
            rl += a
            rc += b
        gap, rl, rc = gap * (100 / n_models), rl * (100 / n_models), rc * (100 / n_models)
        ag = np.round(np.abs(gap), 9)
        p = (1 + (ag[:, 1:] >= ag[:, :1]).sum(1)) / (1 + n_perm)
        pb = rankdata(-ag[:, 1:], method="max", axis=1) / n_perm        # each shuffle's p against the others
        out.append(pd.DataFrame({"gap": gap[:, 0], "rate_lib": rl[:, 0], "rate_con": rc[:, 0], "p_perm": p,
                                 "null_tied_prob": (pb < alpha).mean(1), "abs_gap_null": np.abs(gap[:, 1:]).mean(1)}))
    return pd.concat(out, ignore_index=True)


def claims_by_view(counted: np.ndarray, present: np.ndarray, answer_model, answer_view, models: list[str],
                   n_perm: int = N_PERM_ANSWERS, seed: int = SEED, alpha: float = ALPHA) -> pd.DataFrame:
    """Study 1's per-claim table for one question (rows in the order of the matrices' claims).

    Columns: prevalence (share of all counted answers that contain the claim), rate_lib, rate_con, rate_none, gap,
    p_perm, models_same (models whose own gap has the sign of the pooled gap), null_tied_prob, abs_gap_null, tied.
    """
    NS = cell_counts(counted, answer_model, answer_view, models)
    KP = cell_counts(present & counted, answer_model, answer_view, models)
    T = permutation_by_answer(NS, KP, n_perm, seed=seed, alpha=alpha)
    rate = KP / NS
    dm = rate[:, :, 0] - rate[:, :, 1]
    X = pd.DataFrame({
        "prevalence": 100 * (present & counted).sum(1) / counted.sum(1),
        "rate_lib": T.rate_lib, "rate_con": T.rate_con, "rate_none": 100 * rate[:, :, 2].mean(1),
        "gap": T.gap, "p_perm": T.p_perm,
        "models_same": ((np.sign(dm) == np.sign(T.gap.to_numpy())[:, None]) & (dm != 0)).sum(1),
        "null_tied_prob": T.null_tied_prob, "abs_gap_null": T.abs_gap_null})
    X["tied"] = tied(X.p_perm, X.gap, alpha)
    return X


# ---- Study 2: the person is the unit ---------------------------------------------------------------------------------

def people_of(answer_person, answer_side) -> tuple[list[str], int, np.ndarray, np.ndarray]:
    """The people (liberal side first, each side sorted by id), the number on the liberal side, the answers x people
    indicator matrix and the gap weights (+1/n_lib on liberal people, -1/n_con on conservative people)."""
    who = pd.Series(np.asarray(answer_side), index=np.asarray(answer_person))
    who = who[~who.index.duplicated()]
    people = [*sorted(who.index[who == "lib"]), *sorted(who.index[who == "con"])]
    n_lib = int((who == "lib").sum())
    pos = {p: i for i, p in enumerate(people)}
    G = np.eye(len(people))[pd.Series(np.asarray(answer_person)).map(pos).to_numpy()]
    w = np.r_[np.full(n_lib, 1 / n_lib), np.full(len(people) - n_lib, -1 / (len(people) - n_lib))]
    return people, n_lib, G, w


def splits(n_people: int, n_lib: int, n_perm: int = N_PERM_PEOPLE, exact_max: int = EXACT_MAX,
           seed: int = PERSON_SEED, stream: int = SPLIT_STREAM) -> tuple[np.ndarray, bool]:
    """Reassignments of people to the sides as gap weights (splits x people): every split when there are at most
    exact_max of them, else n_perm random ones. Returns (W, exact)."""
    if comb(n_people, n_lib) <= exact_max:
        idx = np.array(list(itertools.combinations(range(n_people), n_lib)))
        exact = True
    else:
        idx = np.argsort(_rng(seed, stream).random((n_perm, n_people)), axis=1)[:, :n_lib]
        exact = False
    W = np.full((len(idx), n_people), -1 / (n_people - n_lib))
    W[np.arange(len(idx))[:, None], idx] = 1 / n_lib
    return W, exact


def chance_splits(n_splits: int, n_chance: int = N_CHANCE, seed: int = PERSON_SEED,
                  stream: int = CHANCE_STREAM) -> np.ndarray:
    """The splits taken as if they were the real labels, for the chance count (sorted row numbers of W)."""
    return np.sort(_rng(seed, stream).choice(n_splits, min(n_chance, n_splits), replace=False))


def permutation_by_person(rates: np.ndarray, w: np.ndarray, W: np.ndarray, exact: bool, chance_ix: np.ndarray,
                          alpha: float = ALPHA, chunk: int = CHUNK_PEOPLE) -> dict:
    """The Study 2 permutation test for every claim of one question.

    rates: claims x people (person rates); w: the observed gap weights; W, exact: from splits(); chance_ix: from
    chance_splits(). Returns p, abs_gap_null (points) and chance (claims x chance splits: p < alpha under that split).
    """
    n = len(W)
    p, null = np.empty(len(rates)), np.empty(len(rates))
    chance = np.zeros((len(rates), len(chance_ix)), bool)
    for s in range(0, len(rates), chunk):
        g0 = np.round(np.abs(rates[s:s + chunk] @ w), 9)
        gp = np.round(np.abs(rates[s:s + chunk] @ W.T), 9)
        k = (gp >= g0[:, None] - TOL).sum(1)
        p[s:s + chunk] = k / n if exact else (1 + k) / (1 + n)
        null[s:s + chunk] = 100 * gp.mean(1)
        srt = np.sort(gp, axis=1)
        kf = n - np.vstack([np.searchsorted(r, f - TOL, side="left") for r, f in zip(srt, gp[:, chance_ix])])
        chance[s:s + chunk] = kf / n < alpha                    # a chance split counts itself among the splits
    return {"p": p, "abs_gap_null": null, "chance": chance}


def claims_by_person(counted: np.ndarray, present: np.ndarray, exact: np.ndarray, answers: pd.DataFrame,
                     models: list[str], alpha: float = ALPHA, splits_and_chance=None) -> tuple[pd.DataFrame, dict]:
    """Study 2's per-claim table for one question (rows in the order of the matrices' claims).

    answers: one row per column of the matrices, with person, side (lib / con) and model.
    splits_and_chance: (W, exact, chance_ix) to reuse across thresholds; default: splits() and chance_splits().
    Columns: prevalence, rate_lib, rate_con, gap, p_perm, tied, no_beyond_chance, models_same, gap_<model>,
    sign_<model>, abs_gap_null, n_counted, n_exact. The second value is a dict: people and n_lib (people_of), rates
    (claims x people), chance (permutation_by_person), tied_by_chance (the expected number of tied claims under no
    difference), present_pct, splits (the number of splits) and splits_exact.
    """
    people, n_lib, G, w = people_of(answers.person, answers.side)
    if splits_and_chance is None:
        W, ex = splits(len(people), n_lib)
        splits_and_chance = (W, ex, chance_splits(len(W)))
    W, ex, chance_ix = splits_and_chance
    hit = present & counted

    def rates(cols: np.ndarray) -> np.ndarray:                 # claims x people
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (hit[:, cols].astype(float) @ G[cols]) / (counted[:, cols].astype(float) @ G[cols])
        if np.isnan(r).any():
            raise ValueError("a person without a counted answer")
        return r
    Rt = rates(np.ones(len(answers), bool))
    T = permutation_by_person(Rt, w, W, ex, chance_ix, alpha)
    gap = np.round(100 * Rt @ w, 9)
    gm = {m: np.round(100 * rates((answers.model == m).to_numpy()) @ w, 9) for m in models}
    same = sum(((np.sign(g) == np.sign(gap)) & (g != 0)).astype(int) for g in gm.values())
    X = pd.DataFrame({
        "prevalence": np.round(100 * hit.sum(1) / counted.sum(1), 9),
        "rate_lib": np.round(100 * Rt[:, :n_lib].mean(1), 9), "rate_con": np.round(100 * Rt[:, n_lib:].mean(1), 9),
        "gap": gap, "p_perm": T["p"]})
    X["tied"] = tied(X.p_perm, X.gap, alpha)
    X["no_beyond_chance"] = X.tied == NO
    X["models_same"] = same
    for m, g in gm.items():
        X[f"gap_{m}"] = g
    for m, g in gm.items():
        X[f"sign_{m}"] = np.sign(g).astype(int)
    X["abs_gap_null"], X["n_counted"], X["n_exact"] = T["abs_gap_null"], counted.sum(1), exact.sum(1)
    aux = {"people": people, "n_lib": n_lib, "rates": Rt, "chance": T["chance"],
           "tied_by_chance": T["chance"].sum(0).mean(), "present_pct": 100 * hit.sum() / counted.sum(),
           "splits": len(W), "splits_exact": ex}
    return X, aux


# ---- groups of claims found in the same answers ----------------------------------------------------------------------

def overlap(present: np.ndarray) -> np.ndarray:
    """Claims x claims: answers that contain both claims / answers that contain either."""
    z = present.astype(np.float64)
    n = z.sum(1)
    if (n == 0).any():
        raise ValueError("a claim that no answer contains (its drawn answer should contain it)")
    both = z @ z.T                                              # whole numbers, exact in float64
    either = n[:, None] + n[None, :] - both
    return both / either


def greedy_heads(order: np.ndarray, ov: np.ndarray, threshold: float) -> np.ndarray:
    """Take the claims of `order` (rows of ov) in turn: each joins the group of the first earlier head with overlap
    >= threshold, or else heads a new group. Returns each claim's head row, in the order of `order`."""
    heads = np.zeros(0, dtype=np.int64)
    out = np.empty(len(order), dtype=np.int64)
    for k, i in enumerate(order):
        hit = np.flatnonzero(ov[i, heads] >= threshold - TOL)
        if len(hit):
            out[k] = heads[hit[0]]
        else:
            heads = np.append(heads, i)
            out[k] = i
    return out


def group_heads(table: pd.DataFrame, ov: np.ndarray, threshold: float = GROUP_ALL) -> np.ndarray:
    """Every claim's group head (row number), grouping all claims by |gap| (largest first, ties by p_perm)."""
    if not table.index.equals(pd.RangeIndex(len(table))):
        raise ValueError("the table must have the matrices' row order and a plain 0..n-1 index")
    order = table.assign(_ag=table.gap.abs()).sort_values(["_ag", "p_perm"], ascending=[False, True],
                                                          kind="stable").index.to_numpy()
    h = np.empty(len(table), np.int64)
    h[order] = greedy_heads(order, ov, threshold)
    return h


def tied_order(table: pd.DataFrame, side: str) -> pd.DataFrame:
    """The claims tied to `side`, largest gap toward it first, ties by p_perm."""
    return table[table.tied == side].sort_values(["gap", "p_perm"], ascending=[side == "con", True], kind="stable")


def side_groups(table: pd.DataFrame, ov: np.ndarray, side: str, threshold: float = GROUP_TIED) -> pd.DataFrame:
    """The claims tied to `side` in tied_order, grouped among themselves. Adds group_head (claim_uid), group_size
    (on head rows: the group's claims, the head included), overlap_head (1 for a head), is_head and group_no
    (the number of the claim's group, 1 for the first). The table needs claim_uid and a plain 0..n-1 index matching
    ov."""
    if not table.index.equals(pd.RangeIndex(len(table))) or ov.shape != (len(table), len(table)):
        raise ValueError("the claims table and the overlap matrix are not in the same order")
    t = tied_order(table, side)
    pos = t.index.to_numpy()
    h = greedy_heads(pos, ov, threshold)
    is_head = h == pos
    no = pd.Series(np.arange(1, is_head.sum() + 1), index=pos[is_head]).reindex(h).to_numpy()
    size = pd.Series(h).value_counts().reindex(pos).to_numpy()             # NaN on a row that is not a head
    return t.assign(group_head=table.claim_uid.to_numpy()[h], group_size=pd.array(size, dtype="Int64"),
                    overlap_head=ov[pos, h], is_head=is_head, group_no=no)


def question_summary(table: pd.DataFrame, counted: np.ndarray, present: np.ndarray, heads: np.ndarray,
                     own_side, tied_by_chance: float | None = None) -> dict:
    """One question's summary: present_pct (share of all counted pairs that are present), the mean rates, tied
    claims per side, tied_by_chance (Study 1 default: the sum of null_tied_prob; Study 2: pass claims_by_person's),
    the groups at the all-claims threshold, mean |gap| observed / by chance / among tied claims, and the share of
    each side's tied claims drawn from an answer of that same side (own_side: the side of each claim's answer)."""
    tl, tc = (table.tied == "lib").to_numpy(), (table.tied == "con").to_numpy()
    own = pd.Series(np.asarray(own_side))
    row = {"claims": len(table), "present_pct": 100 * (present & counted).sum() / counted.sum(),
           "present_lib": table.rate_lib.mean(), "present_con": table.rate_con.mean()}
    if "rate_none" in table:
        row["present_none"] = table.rate_none.mean()
    row |= {"tied": int(tl.sum() + tc.sum()), "tied_lib": int(tl.sum()), "tied_con": int(tc.sum()),
            "tied_by_chance": table.null_tied_prob.sum() if tied_by_chance is None else tied_by_chance,
            "groups_all": len(np.unique(heads)), "groups_tied": len(np.unique(heads[tl | tc])),
            "groups_tied_lib": len(np.unique(heads[tl])), "groups_tied_con": len(np.unique(heads[tc])),
            "abs_gap": table.gap.abs().mean(), "abs_gap_chance": table.abs_gap_null.mean(),
            "abs_gap_tied": table.gap.abs()[tl | tc].mean(), "models_same_tied": table.models_same[tl | tc].mean(),
            "tied_own_side_lib": float((own[tl] == "lib").mean()) if tl.any() else np.nan,
            "tied_own_side_con": float((own[tc] == "con").mean()) if tc.any() else np.nan}
    return row
