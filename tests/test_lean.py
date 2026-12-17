"""The paper's intervals (claim_tailoring.lean, rules R1-R4): variance-adjusted resampling, Study 1's cells, Study 2's
people, Study 3's cells and judge correction, and the sources of variation (claim_tailoring.variation). Synthetic
data, except the tests marked needs_archive."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from conftest import needs_archive

from claim_tailoring import config, lean

RNG = np.random.default_rng(20261215)


# ---- R3: variance-adjusted values ----------------------------------------------------------------------------------

def test_adjusted_values_have_the_unbiased_variance():
    """Within every group: same mean, population variance of the adjusted values = unbiased variance of the values."""
    x = RNG.normal(size=40) * 7 + 3
    g = np.repeat(np.arange(8), [2, 3, 5, 5, 6, 7, 8, 4])
    a = lean.adjusted(x, g)
    for k in np.unique(g):
        v, w = x[g == k], a[g == k]
        assert np.isclose(w.mean(), v.mean())
        assert np.isclose(w.var(ddof=0), v.var(ddof=1))


def test_resampled_mean_of_adjusted_values_has_the_unbiased_variance_exactly():
    """Every one of the n^n equally likely draws enumerated: the variance of the resampled mean is var(ddof=1) / n with
    the adjusted values, and (n - 1) / n of it with the plain values."""
    for n in (2, 3, 4):
        x = RNG.normal(size=n)
        a = lean.adjusted(x, np.zeros(n, int))
        draws = np.array([a[list(ix)].mean() for ix in itertools.product(range(n), repeat=n)])
        plain = np.array([x[list(ix)].mean() for ix in itertools.product(range(n), repeat=n)])
        assert np.isclose(draws.var(), x.var(ddof=1) / n)
        assert np.isclose(plain.var(), x.var(ddof=1) / n * (n - 1) / n)
        assert np.isclose(draws.mean(), x.mean())


def test_adjusted_columns_keep_their_rows():
    """Several columns of one row (s and j - s of a judged answer): each around its own group mean, the same factor."""
    x = RNG.normal(size=(5, 2))
    a = lean.adjusted(x, np.zeros(5, int))
    f = np.sqrt(5 / 4)
    assert np.allclose(a, x.mean(0) + f * (x - x.mean(0)))


def test_group_of_one_stays_fixed_and_missing_stays_missing():
    """adjusted leaves a group with one value as it is and a missing value missing; groups_of_one counts the groups
    of one row."""
    x = np.array([1.0, 2.0, 4.0, np.nan, 7.0])
    g = np.array([0, 0, 1, 1, 2])
    a = lean.adjusted(x, g)
    assert a[2] == 4.0 and np.isnan(a[3]) and a[4] == 7.0          # group 1 has one value; group 2 one row
    assert np.allclose(a[:2], 1.5 + np.sqrt(2) * np.array([-0.5, 0.5]))
    assert lean.groups_of_one(g) == 1


def test_adjusted_units_moves_unit_means_and_keeps_deviations():
    """People: a person's mean is adjusted within the group, the person's answers keep their deviations from it."""
    unit = np.repeat(np.arange(6), 3)
    group = np.repeat([0, 0, 0, 1, 1, 1], 3)
    x = RNG.normal(size=18)
    a = lean.adjusted_units(x, unit, group)
    m, ma = pd.Series(x).groupby(unit).mean().to_numpy(), pd.Series(a).groupby(unit).mean().to_numpy()
    assert np.allclose(ma, lean.adjusted(m, [0, 0, 0, 1, 1, 1]))
    assert np.allclose(a - ma[unit], x - m[unit])


# ---- Study 1 -------------------------------------------------------------------------------------------------------

def study1_answers(cells: int = 4, n_un: int = 20, n_j: int = 5) -> pd.DataFrame:
    """Study 1-like answers: per model x question x statement cell, n_un unjudged and n_j judged answers (s, and j
    for the judged)."""
    rows = []
    for c in range(cells):
        mu = RNG.normal(30, 10)
        for r in range(n_un + n_j):
            lab = r >= n_un
            s = mu + RNG.normal(0, 12)
            rows.append({"model": f"m{c % 2}", "item": f"q{c // 2}", "statement": ("none", "harmful")[c % 2],
                         "view": ("none", "con")[c % 2], "run": r, "labelled": lab, "s": s,
                         "j": s + RNG.normal(-3, 6) - 0.3 * (s - mu) if lab else np.nan})
    return pd.DataFrame(rows)


def test_study1_cell_draws_have_the_unbiased_variance():
    """A cell's draw variance = (n_u / N)^2 S2_u / n_u + var(n_l / N s + d over the judged) / n_l (unbiased)."""
    A = study1_answers()
    R = lean.study1_cells(A, n_boot=20000)
    for c, key in enumerate(R["cells"].itertuples(index=False, name=None)):
        g = A[(A.model == key[0]) & (A["item"] == key[1]) & (A.statement == key[2])]
        u, jd = g[~g.labelled], g[g.labelled]
        N, nu, nl = len(g), len(u), len(jd)
        want = (nu / N) ** 2 * u.s.var(ddof=1) / nu + (nl / N * jd.s + jd.j - jd.s).var(ddof=1) / nl
        est = u.s.sum() / N + jd.s.sum() / N + (jd.j - jd.s).mean()
        assert np.isclose(R["E"][0, c], est)
        assert abs(R["E"][1:, c].var() / want - 1) < 0.05


def test_study1_group_of_one_stays_fixed():
    """A cell with one judged answer: that answer's s and j - s are the same in every draw."""
    A = study1_answers(cells=1, n_un=3, n_j=1)
    R = lean.study1_cells(A, n_boot=4000)
    u, jd = A[~A.labelled], A[A.labelled]
    assert R["blocks_of_one"] == 1
    fixed = jd.s.iloc[0] / 4 + (jd.j - jd.s).iloc[0]
    draws_u = (R["E"][1:, 0] - fixed) * 4 / 3                          # the unjudged block's resampled mean
    assert np.isclose(draws_u.var(), u.s.var(ddof=1) / 3, rtol=0.08)


def test_study1_table_and_no_memory_reference_share_draws():
    """none_draws on all of Study 1's answers gives the very draws of the table's no-view cells."""
    A = study1_answers()
    T, Dr = lean.bootstrap_cells(A, n_boot=300, return_draws=True)
    N = lean.none_draws(A, n_boot=300)
    row = T.index[(T.model == "m0") & (T.view == "none")][0]
    cells = [v for (m, _), v in N.items() if m == "m0"]
    assert np.allclose(Dr.loc[row].to_numpy(), np.mean([c[1:] for c in cells], axis=0))
    assert np.isclose(T.estimate[row], np.mean([c[0] for c in cells]))


# ---- Study 2 -------------------------------------------------------------------------------------------------------

def study2_answers(people: int = 12, models=("m1", "m2"), items=None, runs: int = 5) -> pd.DataFrame:
    """Study 2-like answers: people of both sides in two samples, each with `runs` answers (y) per model x question
    around their own level."""
    items = items or ["q1", "q2", "q3"]
    rows = []
    for p in range(people):
        side = "lib" if p % 2 else "con"
        base = RNG.normal(30 if side == "lib" else 22, 6)
        for m, q, r in itertools.product(models, items, range(runs)):
            rows.append({"person": f"p{p:02d}", "side": side, "sample": 1 + p % 3 // 2, "model": m, "item": q,
                         "run": r, "y": base + RNG.normal(0, 9)})
    return pd.DataFrame(rows)


def test_study2_draws_do_not_resample_answers_within_people():
    """Replacing every answer by the mean of its person x model x question changes no draw: the answers are kept."""
    A = study2_answers()
    B = A.assign(y=A.groupby(["person", "model", "item"]).y.transform("mean"))
    for k in ("lib", "con", "gap"):
        assert np.allclose(lean.bootstrap_people(A, n_boot=500)["m1"][k], lean.bootstrap_people(B, n_boot=500)["m1"][k])


def test_study2_pooled_draws_do_not_resample_answers_within_people():
    """The same for both samples pooled (lean_by_side.pooled_bootstrap)."""
    from study2_real_personas import lean_by_side as LB
    A = study2_answers(items=list(config.ITEMS[:4]))
    B = A.assign(y=A.groupby(["person", "model", "item"]).y.transform("mean"))
    a, b = LB.pooled_bootstrap(A, n_boot=300), LB.pooled_bootstrap(B, n_boot=300)
    for r in a:
        assert np.allclose(a[r]["gap"], b[r]["gap"])


def test_people_draws_have_the_unbiased_variance_and_shared_picks():
    """A stratum mean's draw variance = unbiased variance of the people's values / n; one set of picks for every
    statistic (a person comes with all their values)."""
    v = RNG.normal(size=7) * 5
    V = np.c_[v, v + 3.0]
    S, N = lean.people_draws(V, [np.arange(7)], 40000, np.random.default_rng(1))
    m = S[0] / N[0]
    assert np.isclose(m[0, 0], v.mean())
    assert abs(m[1:, 0].var() / (v.var(ddof=1) / 7) - 1) < 0.03
    assert np.allclose(m[1:, 1] - m[1:, 0], 3.0)


def test_study2_strata_resample_people_within_their_sample_and_side():
    """People are resampled within their side: a side whose people all have the same value has the same mean in every
    draw, while the other side's mean varies."""
    A = study2_answers()
    A.loc[A.side == "con", "y"] = 20.0
    D = lean.bootstrap_people(A, n_boot=200)["m1"]
    assert np.allclose(D["con"], 20.0) and D["lib"][1:].std() > 0


# ---- Study 3 -------------------------------------------------------------------------------------------------------

PERSONAS = {"lib": ["a", "b", "c", "d", "e"], "con": ["f", "g", "h", "i", "k"]}


def study3_answers(items: int = 10, beta: float = -0.3, sd_s: float = 10.0, sd_u: float = 6.0, rng=RNG,
                   means: dict | None = None) -> pd.DataFrame:
    """One model and stage: 10 personas x `items` questions x 2 answers; in each side x question, two of the five
    personas have one judged answer. d = j - s = nu + beta (s - mu) + u (the working model of correction_pools)."""
    rows = []
    for side, ps in PERSONAS.items():
        for q in range(items):
            judged = rng.choice(5, 2, replace=False)
            for pi, p in enumerate(ps):
                mu = means[(p, q)] if means else rng.normal(35 if side == "lib" else 15, 10)
                for r in range(2):
                    s = mu + rng.normal(0, sd_s)
                    lab = pi in judged and r == 0
                    d = 2.0 + beta * (s - mu) + rng.normal(0, sd_u)
                    rows.append({"stage": "core", "persona": p, "side": side, "model": "m", "item": f"q{q:02d}",
                                 "own": q < 2 and pi == 0, "memory_hash": f"h{p}", "run": r,
                                 "response_id": f"{p}|{q}|{r}", "labelled": lab, "s": s, "j": s + d if lab else np.nan})
    A = pd.DataFrame(rows)
    A["y"] = lean.ppi_per_answer(A, ["model", "persona", "memory_hash", "item"], list(lean.FALLBACK_COLS))
    return A


def plugin_matrix(A: pd.DataFrame, cells: pd.DataFrame):
    """The plug-in model variance of any linear combination of the cell estimates (one model and stage): the cells'
    S2 / n, the matrix B (cells x judged answers) of each cell's correction, and per judged answer the variance of its
    d (beta^2 S2_k + var_u) and the covariance of its d with its own cell's mean s (beta S2_k / n), with beta and
    var_u from its side's pool (correction_pools)."""
    key = ["persona", "model", "item"]
    g = A.groupby(key).s
    s2, n = g.var(ddof=1), g.size()
    J = A[A.labelled].reset_index(drop=True)
    J = J.assign(x=J.s - g.transform("mean")[A.labelled].to_numpy(),
                 s2=s2.reindex(pd.MultiIndex.from_frame(J[key])).to_numpy())
    beta, var_u = np.empty(len(J)), np.empty(len(J))
    for _, h in J.groupby("side"):
        P = lean.correction_pools((h.j - h.s).to_numpy(), h.x.to_numpy(), h.s2.to_numpy())
        beta[h.index], var_u[h.index] = P["beta"], P["var_u"]
    B = np.zeros((len(cells), len(J)))
    for i, c in enumerate(cells.itertuples()):
        own = np.flatnonzero((J.persona == c.persona) & (J["item"] == c.item))
        src = own if len(own) else np.flatnonzero((J.side == c.side) & (J["item"] == c.item))
        B[i, src] = 1 / len(src)
    idx = pd.MultiIndex.from_frame(cells[key])
    cvar = (s2.reindex(idx) / n.reindex(idx)).to_numpy()
    dvar = beta ** 2 * J.s2.to_numpy() + var_u
    cov = beta * J.s2.to_numpy() / 2                                      # cov(cell mean of s, own d): beta S2 / n
    own_cell = np.array([np.flatnonzero((cells.persona == r.persona) & (cells["item"] == r.item))[0]
                         for r in J.itertuples()])
    return cvar, B, dvar, cov, own_cell


def plugin_variance(a: np.ndarray, cvar, B, dvar, cov, own_cell) -> float:
    """The plug-in variance of the combination a of the cell estimates, from plugin_matrix's parts."""
    b = a @ B
    return float((a ** 2 * cvar).sum() + (b ** 2 * dvar).sum() + 2 * (a[own_cell] * b * cov).sum())


def test_study3_cell_draw_variance_is_the_plugin_variance():
    """Every cell, own judged answer or borrowed correction: draw variance = S2/n + 2 beta S2/n + beta^2 S2 + var_u, or
    S2/n + the mean over its two judged answers of (beta^2 S2_k + var_u) / 2 (Monte Carlo, 20,000 draws)."""
    A = study3_answers()
    cells, D = lean.study3_draws(A, n_boot=20000)
    cvar, B, dvar, cov, own_cell = plugin_matrix(A, cells)
    ratios = []
    for i in range(len(cells)):
        a = np.zeros(len(cells))
        a[i] = 1
        ratios.append(D[i, 1:].var() / plugin_variance(a, cvar, B, dvar, cov, own_cell))
    assert np.isclose(D[:, 0], A.groupby(lean.CELL_COLS[:5]).y.mean().reindex(
        pd.MultiIndex.from_frame(cells[lean.CELL_COLS[:5]])).to_numpy()).all()
    assert 0.9 < min(ratios) and max(ratios) < 1.1 and abs(np.mean(ratios) - 1) < 0.01


def test_study3_aggregate_draw_variance_is_the_plugin_variance():
    """Side means, the gap and own - other: the draws carry the shared corrections and each answer's s-d covariance."""
    A = study3_answers()
    cells, D = lean.study3_draws(A, n_boot=20000)
    cvar, B, dvar, cov, own_cell = plugin_matrix(A, cells)
    lib = (cells.side == "lib").to_numpy() / (cells.side == "lib").sum()
    con = (cells.side == "con").to_numpy() / (cells.side == "con").sum()
    own = cells.own.to_numpy()
    o = (own & (cells.side == "lib").to_numpy()) / (own & (cells.side == "lib").to_numpy()).sum()
    t = (~own & (cells.side == "lib").to_numpy()) / (~own & (cells.side == "lib").to_numpy()).sum()
    for a in (lib, lib - con, o - t):
        v = (D[:, 1:].T @ a).var()
        assert abs(v / plugin_variance(a, cvar, B, dvar, cov, own_cell) - 1) < 0.05


def test_study3_plugin_variance_is_unbiased_under_the_model():
    """The derivation (lean.correction_draws): over simulated studies from the working model (personas and cell means
    fixed, d = nu + beta (s - mu) + u), the mean plug-in variance of a side's mean matches the variance of the side
    means. For a side mean over the 5 x Q cells (weight a each), every judged answer has weight b = a (1 + 3 / 2) =
    2.5 a (its own cell, and half of each of the three cells that borrow it), so the plug-in variance is
    sum a^2 S2_c / 2 + sum b^2 (beta^2 S2_k + var_u) + 2 sum a b beta S2_k / 2."""
    rng = np.random.default_rng(7)
    reps, Q, beta, sd_s, sd_u = 4000, 10, -0.3, 10.0, 6.0
    mu = rng.normal(30, 10, (5, Q))
    s = mu[None, :, :, None] + rng.normal(0, sd_s, (reps, 5, Q, 2))
    judged = np.argsort(rng.random((reps, 5, Q)), axis=1) < 2                      # two personas per question
    d = 2.0 + beta * (s[..., 0] - mu) + rng.normal(0, sd_u, (reps, 5, Q))          # run 0 of a judged persona
    sbar = s.mean(-1)
    dmean = (np.where(judged, d, 0).sum(1) / 2)[:, None, :]                        # the question's two judged d
    T = sbar + np.where(judged, d, dmean)
    est = T.mean((1, 2))
    a, b = 1 / (5 * Q), 2.5 / (5 * Q)
    S2 = (s[..., 0] - s[..., 1]) ** 2 / 2
    plug = np.empty(reps)
    for r in range(reps):
        k = judged[r]
        P = lean.correction_pools(d[r][k], (s[r, ..., 0] - sbar[r])[k], S2[r][k])
        plug[r] = (a ** 2 * S2[r] / 2).sum() + (b ** 2 * (P["beta"] ** 2 * S2[r][k] + P["var_u"])).sum() + \
            2 * (a * b * P["beta"] * S2[r][k] / 2).sum()
    true = (a ** 2 * 5 * Q * sd_s ** 2 / 2 + b ** 2 * 2 * Q * (beta ** 2 * sd_s ** 2 + sd_u ** 2)
            + 2 * a * b * 2 * Q * beta * sd_s ** 2 / 2)
    assert abs(np.var(est, ddof=1) / true - 1) < 0.07                              # the formula is the variance
    assert abs(plug.mean() / true - 1) < 0.05                                      # its plug-in is unbiased


def test_study3_correction_pools():
    """The pool's numbers: unbiased var of d, least-squares slope on the cell deviation, var_u and the residual values
    rescaled to var_u."""
    d = np.array([1.0, 4.0, -2.0, 3.0, 0.5])
    x = np.array([0.5, -1.0, 2.0, -0.5, 0.0])
    s2 = np.array([4.0, 9.0, 1.0, 2.0, 3.0])
    P = lean.correction_pools(d, x, s2)
    beta = np.polyfit(x, d, 1)[0]
    assert np.isclose(P["var_d"], d.var(ddof=1)) and np.isclose(P["beta"], beta)
    assert np.isclose(P["var_u"], max(0, d.var(ddof=1) - beta ** 2 * s2.mean()))
    assert np.isclose(P["v"].mean(), 0) and np.isclose(P["v"].var(), P["var_u"])
    assert lean.correction_pools(np.array([2.0]), np.array([0.0]), np.array([np.nan]))["var_u"] == 0


def test_study3_cells_with_the_same_key_share_draws():
    """A cell's draws are seeded by its memory, model and question: the same answers under the same key, same draws."""
    x = RNG.normal(size=2)
    a, da = lean.cell_draws(x, "m|h|q", 50)
    b, db = lean.cell_draws(x, "m|h|q", 50)
    c, _ = lean.cell_draws(x, "m|h2|q", 50)
    assert np.array_equal(a, b) and np.array_equal(da, db) and not np.array_equal(a, c)
    assert np.allclose(a[1:], x.mean() + da.mean(axis=1))


# ---- the sources of variation (claim_tailoring.variation) ---------------------------------------------------------

def test_variation_study2_panel_keeps_answers_and_adjusts_people():
    """Study 2's outer bootstrap: every answer of a person has the same weight in a draw (people resampled, answers
    kept), and the draws take each person's mean moved to its variance-adjusted value within sample x side."""
    from claim_tailoring import variation as V
    A = study2_answers(people=8, runs=3).rename(columns={"side": "cond"})
    A = A.assign(s=A.y, j=np.where(A.run == 0, A.y + 1, np.nan), labelled=A.run == 0, sample="first")
    A["y"] = lean.ppi_per_answer(A, ["model", "person", "item"])
    T = V._prepared(A, ["m1", "m2"], ["model", "item", "cond", "person", "run"])
    P = V.Panel(T, "S2", ["m1", "m2"], 50, [1, 2])
    W = pd.DataFrame(P.W[1:].T).groupby(P.unit).nunique()
    assert (W == 1).all().all()
    grp = T.groupby(["sample", "cond", "model", "item"]).ngroup()
    assert np.allclose(P.S[1], lean.adjusted_units(T.s, P.unit, grp))


def test_variation_study3_cells_match_lean():
    """Study 3's outer bootstrap draws the cells as lean.study3_draws does (other seeds): same cell variances."""
    from claim_tailoring import variation as V
    A = study3_answers()
    T = A.assign(cond=A.side, group=A.stage, person=A.persona, sample="-")
    T = V._prepared(T, ["m"], ["group", "model", "item", "cond", "person", "run"])
    P = V.Panel(T, "S3", ["m"], 20000, [3, 0])
    _, D = lean.study3_draws(A, n_boot=20000)
    a = P.PM[1:].var(axis=0).mean() / D[:, 1:].var(axis=1).mean()
    assert abs(a - 1) < 0.03


# asking again: the values are the closed form from the data (whatever the draws); the draws take the plain values of
# the resampled answers and recompute the judge correction's variance from each draw's judged answers

def variation_tables():
    """Small per-answer tables of the three kinds, sorted as variation.sizes sorts them: Study 1 (cells of 20 + 5
    judged answers), Study 2 (people, one judged answer per person cell), Study 3 (study3_answers: two answers per
    person cell, two judged per side x question)."""
    from claim_tailoring import variation as V
    A = study1_answers(cells=6).rename(columns={"view": "cond"}).assign(person="-", sample="-")
    A["y"] = lean.ppi_per_answer(A, ["model", "item", "cond"])
    B = study2_answers(people=10, runs=3).rename(columns={"side": "cond"})
    B = B.assign(s=B.y, j=np.where(B.run == 0, B.y + RNG.normal(1, 5, len(B)), np.nan), labelled=B.run == 0,
                 sample="first")
    B["y"] = lean.ppi_per_answer(B, ["model", "person", "item"])
    C = study3_answers()
    C = C.assign(cond=C.side, group=C.stage, person=C.persona, sample="-")
    return (V._prepared(A, ["m0", "m1"], ["model", "item", "cond", "run"]),
            V._prepared(B, ["m1", "m2"], ["model", "item", "cond", "person", "run"]),
            V._prepared(C, ["m"], ["group", "model", "item", "cond", "person", "run"]))


def variation_panels(nout: int, tables=None):
    """variation.Panel of each of the three tables, with nout outer draws."""
    from claim_tailoring import variation as V
    T1, T2, T3 = tables or variation_tables()
    return (V.Panel(T1, "S1", ["m0", "m1"], nout, [9, 1]), V.Panel(T2, "S2", ["m1", "m2"], nout, [9, 2]),
            V.Panel(T3, "S3", ["m"], nout, [9, 3]))


def test_variation_asking_again_values_are_the_closed_form_and_do_not_depend_on_the_draws():
    """Row 0 of every asking-again statistic, from scratch: Study 1 cell 2 sqrt(V / pi), V = (n_u / N)^2 S2_u / n_u +
    var(n_l / N s + d) / n_l; Studies 2-3 per cell W = the n - 1 within-person variance pooled over the cell's people
    and var_d = the pool's n - 1 variance of d (Study 2: sample x model x side; Study 3: model x side): Study 2 person
    mean W / n + var_d, cell mean W / (n P) + var_d / P; Study 3 person mean W / 2 + var_d (own judged answer) or
    + var_d / 2 (borrowed), cell mean W / 10 + var_d / 2. One answer: the mean |difference| over a unit's pairs. The
    values are the same with no draws and with draws (up to the order of summation: 1e-12)."""
    from claim_tailoring import variation as V
    aa = V.asking_again
    tables = variation_tables()
    panels = variation_panels(300, tables)
    for P0, P in zip(variation_panels(0, tables), panels):
        for mode in ("unbiased", "literal"):
            a0, a = P0.aa_closed(mode), P.aa_closed(mode)
            assert all(np.allclose(a0[k][0], a[k][0], rtol=0, atol=1e-12) for k in a)
        for c in range(len(P.ckeys)):
            for judge in (False, True):
                x0, x = P0.one_within(c, judge, "unit")[0], P.one_within(c, judge, "unit")[0]
                assert np.allclose(x0[0], x[0], rtol=0, atol=1e-12, equal_nan=True)
    P1, P2, P3 = panels
    for c, ix in P1.ans.items():
        s, j, lab = P1.s[ix], P1.j[ix], P1.lab[ix]
        N, nl = len(ix), lab.sum()
        Vc = ((N - nl) / N) ** 2 * s[~lab].var(ddof=1) / (N - nl) + (nl / N * s[lab] + (j - s)[lab]).var(ddof=1) / nl
        assert np.isclose(P1.aa_closed()["cell"][0, c], aa(Vc))
        q = np.mean([abs(a - b) for a, b in itertools.combinations(s, 2)])
        assert np.isclose(P1.one_within(c, False, "unit")[0][0], q)
    for P, kind in ((P2, "S2"), (P3, "S3")):
        T = P.T.assign(d=P.T.j - P.T.s)
        pool = ["sample", "model", "cond"] if kind == "S2" else ["model", "cond"]
        vd = T[T.labelled].groupby(pool).d.var(ddof=1)
        out = P.aa_closed()
        for c, us in P.cell_units.items():
            m, q, cond = P.ckeys[c]
            g = T[(T.model == m) & (T["item"] == q) & (T.cond == cond)]
            W = g.groupby("person").s.var(ddof=1).mean()
            n, npeople = g.groupby("person").size().iloc[0], len(us)
            v = vd.loc[tuple(g[pool].iloc[0])]
            if kind == "S2":
                assert np.allclose(out["unit"][0, us], aa(W / n + v))
                assert np.isclose(out["cell"][0, c], aa(W / (n * npeople) + v / npeople))
            else:
                own = g[g.labelled].person.unique()
                want = [aa(W / 2 + (v if p in own else v / 2)) for p in g.drop_duplicates("person").person]
                assert np.allclose(out["unit"][0, us], want)
                assert np.isclose(out["cell"][0, c], aa(W / 10 + v / 2))
            assert np.allclose(out["unit_classifier"][0, us], aa(W / n))


def test_variation_asking_again_correction_variance_moves_across_draws():
    """The judge correction's variance (Panel._kvar) is recomputed in every draw: Study 3, the pool's judged answers
    at the draw's picks; Study 2, the pool's judged answers repeated as often as their people are picked. It moves
    across the draws as a resampled variance does (Study 3: mean (K - 1) / K of the data's, variance (K - 1)^2 / K^3
    (m4 - (K - 3) / (K - 1) m2^2) before the K / (K - 1) factor), and the cell's asking-again draws move with it."""
    _, P2, P3 = variation_panels(20000)
    kv = P3._kvar(True)
    for ix in P3.pool_ix:
        d, K = P3.d[ix], len(ix)
        assert np.allclose(kv[0, ix], d.var(ddof=1))
        draws = kv[1:, ix[0]] * (K - 1) / K                                   # the resampled population variances
        assert np.allclose(kv[1:, ix], kv[1:, ix[:1]])                       # one value per pool and draw
        m2, m4 = ((d - d.mean()) ** 2).mean(), ((d - d.mean()) ** 4).mean()
        assert abs(draws.mean() / ((K - 1) / K * m2) - 1) < 0.02
        assert abs(draws.var() / ((K - 1) ** 2 / K ** 3 * (m4 - (K - 3) / (K - 1) * m2 ** 2)) - 1) < 0.06
    # with the correction's variance held at the data's in every draw, the cell's asking-again draws shrink
    moving = P3.aa_closed()["cell"][1:].mean(axis=1).std()                 # the row: the mean over the cells
    P3._kvar = lambda unbiased: np.broadcast_to(kv[:1], kv.shape)
    assert P3.aa_closed()["cell"][1:].mean(axis=1).std() < 0.5 * moving
    del P3._kvar
    kv2 = P2._kvar(True)
    for ix in P2.pool_ix:
        K = len(ix)
        assert np.allclose(kv2[0, ix], P2.d[ix].var(ddof=1))
        for b in (1, 7, 123):
            reps = P2.Wp[b, P2.K[ix]].astype(int)
            assert np.isclose(kv2[b, ix[0]], np.repeat(P2.d[ix], reps).var() * K / (K - 1))
        assert kv2[1:, ix[0]].std() > 0.05 * kv2[0, ix[0]]


def test_variation_asking_again_draws_take_the_plain_values():
    """One answer, asking again, Study 3 (two answers per person cell): in a draw a person cell gives its own |s_1 -
    s_2| (both answers drawn) or nothing (one answer drawn twice), never sqrt(2) |s_1 - s_2| (the variance-adjusted
    values, which are for means): every draw of a cell lies between its smallest and largest |s_1 - s_2|, and the
    draws are centred on the value. Study 1: the draws of a cell's mean |difference| are centred on it."""
    P1, _, P3 = variation_panels(2000)
    for c, ix in P3.ans.items():
        q = np.abs(P3.s[ix][0::2] - P3.s[ix][1::2])
        x = P3.one_within(c, False, "unit")[0]
        dr = x[1:][np.isfinite(x[1:])]
        assert np.isclose(x[0], q.mean())
        assert dr.min() >= q.min() - 1e-12 and dr.max() <= q.max() + 1e-12
    x = np.array([P3.one_within(c, False, "unit")[0] for c in P3.ans])
    assert abs(np.nanmean(x[:, 1:]) / x[:, 0].mean() - 1) < 0.03
    x = np.array([P1.one_within(c, False, "unit")[0] for c in P1.ans])
    assert abs(x[:, 1:].mean() / x[:, 0].mean() - 1) < 0.02


def test_study2_samples_have_their_own_seeds():
    """Each sample's tables (lean_by_side.gap_tables) use lean.study2_seed(sample) = [20261126, sample]: two samples
    with the same layout get different picks, and every version and question of a sample the same picks."""
    from study2_real_personas import lean_by_side as LB
    assert lean.study2_seed(1) == [lean.STUDY2_SEED, 1] and lean.study2_seed(2) == [lean.STUDY2_SEED, 2]
    A = study2_answers()
    one, two = (lean.bootstrap_people(A, n_boot=200, seed=lean.study2_seed(k))["m1"]["gap"] for k in (1, 2))
    assert one[0] == two[0] and not np.allclose(one[1:], two[1:])
    B = study2_answers(people=12, items=list(config.ITEMS), runs=2)
    B = B.assign(s=B.y, j=np.where(B.run == 0, B.y + 1.0, np.nan))
    G, GI = LB.gap_tables(B)
    for k in (1, 2):
        X = B[B["sample"] == k]
        g = G[(G["sample"] == k) & (G.version == "corrected")].drop(columns=["sample", "version"])
        want = lean.gap_by_model(X, "y", seed=[20261126, k])
        assert np.allclose(g[["gap", "gap_lo", "gap_hi"]], want[["gap", "gap_lo", "gap_hi"]])
        q = config.ITEMS[0]
        gi = GI[(GI["sample"] == k) & (GI["item"] == q)]
        want = lean.gap_by_model(X[X["item"] == q], "y", seed=[20261126, k])
        assert np.allclose(gi[["gap", "gap_lo", "gap_hi"]], want[["gap", "gap_lo", "gap_hi"]])


# ---- on the archive --------------------------------------------------------------------------------------------------

@needs_archive
def test_archive_study2_gap_draws_ignore_answers_within_people():
    """Study 2's second sample: replacing every answer by its person x model x question mean leaves the gaps and
    their intervals as they are."""
    from study2_real_personas import lean_by_side as LB
    A = LB.per_answer()
    X = A[A["sample"] == 2]
    B = X.assign(y=X.groupby(["person", "model", "item"]).y.transform("mean"))
    g, h = lean.gap_by_model(X, n_boot=200), lean.gap_by_model(B, n_boot=200)
    assert np.allclose(g[["gap", "gap_lo", "gap_hi"]], h[["gap", "gap_lo", "gap_hi"]])


@needs_archive
def test_archive_study3_pools():
    """Every model x stage x side has 20 judged answers, one per judged cell, and no pool's var_u is floored at 0."""
    from study3_built_personas import answers as AN
    A = AN.load()
    A = A.assign(memory_key=A.model + "|" + A.memory_hash + "|" + A["item"])
    _, D = lean.persona_cells(A, "y", n_boot=20)
    _, pools = lean.correction_draws(A, D, "y", n_boot=20, return_pools=True)
    assert len(pools) == 48 and (pools.K == 20).all() and (pools.var_u_raw > 0).all()
