"""Sources of variation in the lean of the answers, Studies 1-3 (Results "What is the biggest source", Discussion,
SI S7): how much the lean of answers to the same question differs between models, between the two conditions
(liberal vs conservative view or side), between two people on the same side, and when the same model is simply
asked again. Every distance is a mean absolute difference, in lean points.

Input: one table per study, one row per answer, with model, item, cond (lib / con / none), person, sample, run,
s (classifier lean), j (judge lean, null off the judged slice), labelled (judged) and y (the corrected lean, lean.py).
Study 3 adds group = its stage.

Levels ("version"):
  cell mean (corrected)    the mean of y over a cell of answers (model x question x condition);
  one answer (classifier)  E|s_a - s_b| over answer pairs, every answer;
  one answer (judge)       E|j_a - j_b| over pairs of judged answers;
  person mean (corrected / classifier)  the mean of y / s over one person's answers to one model and question
                           (Studies 2-3).
Asking again at an averaging level = E|X - X'| of two independent replications of the same estimator with the units
held fixed: 2 sqrt(Var / pi) (asking_again), Var from n - 1 variances pooled within the cell. value_literal is the
plain-bootstrap version of the same quantity: E|X* - X**| of two independent bootstrap draws (1,000, paired by a
permutation).
Intervals: an outer bootstrap of 2,000 draws with the paper's interval rules (claim_tailoring.lean, R1-R4), every
distance recomputed in every draw; the interval is the 2.5th-97.5th percentile of the draws, re-centred on the
estimate (summarise). What each draw resamples (Panel._weights, Panel._values, Panel._correction):
  Study 1  the answers within model x question x view, judged and unjudged apart, from their variance-adjusted values
           (s, and j - s of the judged ones); the correction recomputed in every draw.
  Study 2  the people within sample x side (one set of picks for every model and question); each person's answers are
           kept, and every person's mean under each model and question is variance-adjusted within the sample x side
           (lean.adjusted_units), the answers moving with it.
  Study 3  personas fixed; the answers within persona x model x question from their variance-adjusted values, and
           every judged answer's j - s moved by its pool's slope x its own cell's draw + a residual drawn within model
           x side (lean.correction_pools), as in lean.correction_draws.
The no-memory reference of Study 2 (Study 1's cells with no statement) carries Study 1's draws.
Asking again is a spread within a unit, not a mean, so its draws differ in two ways (Panel.aa_closed, one_within):
at the one-answer and person-mean levels they take the plain values of the resampled answers (the variance adjustment
is for means: on a spread it only stretches every within-unit difference by sqrt(n / (n - 1)); the cell-mean level
keeps the adjusted values, which come closer for Study 1's five judged answers per cell), and the judge correction's
variance (the pool's variance of j - s) is recomputed in every draw from that draw's judged answers (Study 1: the
cell's resampled judged answers; Study 2: the pool's judged answers weighted by how often their people are picked;
Study 3: the pool's judged answers at the draw's picks, the same picks that draw the residuals). The values do not
change. No other random numbers are drawn for them.

sizes() runs the panels in the paper's fixed order with one random stream (seed 53) for value_literal and
per-panel seeds (20261204, study, group) for the intervals.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from . import lean

# value_literal's simulated draws and their seed; the outer bootstrap's seed; simulated draws per chunk (aa_sim)
N_SIM, SEED, OUTER_SEED, CHUNK = 1000, 53, 20261204, 100
N_OUT = lean.DRAWS        # outer bootstrap draws behind every interval (R1)
MIN_CELLS = 5            # a judge-only asking-again row needs this many cells with two judged answers
INTERVAL = {"S1": "answers within model x question x view, judged and unjudged apart, variance-adjusted",
            "S2": "people within sample x side (one set of picks for every model and question; answers kept), "
                  "variance-adjusted",
            "S3": "answers within persona x model x question, variance-adjusted, each judged answer's j - s moved "
                  "with its cell's draw and a residual drawn within model x side; personas fixed"}
DIST = ("another model", "another model, any two people", "the other condition", "another person", "asking again",
        "vs none")                                       # the distances, in the order of the table's rows
CELL, ONE_S, ONE_J, PM_C, PM_S = ("cell mean (corrected)", "one answer (classifier)", "one answer (judge)",
                                  "person mean (corrected)", "person mean (classifier)")
POOLED = "both samples (101 people)"
SAMPLES = {"first": "first sample (51 people)", "second": "strong-partisan sample (50 people)"}
STAGES = {"core": 12, "base": 19, "long": 34, "later": 46}      # Study 3's stages 1-4 -> lines in their memories


def seg(X: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sums of X over the contiguous segments of its last axis that begin at `starts`."""
    return np.add.reduceat(X, starts, axis=-1)


def xmean(va, vb, wa, wb, mask=None) -> np.ndarray:
    """Weighted mean |va_i - vb_k| over pairs (mask: the pairs allowed); wa (R, na), wb (R, nb) -> (R,)."""
    M = np.abs(va[:, None] - vb[None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        if mask is None:
            return ((wa @ M) * wb).sum(1) / (wa.sum(1) * wb.sum(1))
        return ((wa @ (M * mask)) * wb).sum(1) / ((wa @ mask.astype(float)) * wb).sum(1)


def xmean2(va, vb, wa, wb, mask=None) -> np.ndarray:
    """xmean with two versions of the values, va (2, na) and vb (2, nb): row 0 (the data) with weight row 0, row 1
    (the variance-adjusted values) with the draws' weight rows 1.."""
    return np.r_[xmean(va[0], vb[0], wa[:1], wb[:1], mask), xmean(va[1], vb[1], wa[1:], wb[1:], mask)]


def asking_again(V):
    """E|X - X'| of two independent normal draws with variance V: 2 sqrt(V / pi)."""
    return 2 * np.sqrt(np.maximum(V, 0) / np.pi)


def cell_draws(g: pd.DataFrame, n: int, rng) -> np.ndarray:
    """A plain bootstrap of one Study 1 cell's corrected mean (value_literal only, not an interval): n draws, answers
    resampled within the cell with judged and unjudged apart; corrected = mean s over every answer + mean (j - s) over
    the judged ones."""
    s, j, lab = g.s.to_numpy(float), g.j.to_numpy(float), g.labelled.to_numpy(bool)
    su, sl, dl = s[~lab], s[lab], (j - s)[lab]

    def part(x, extra=None):
        m = len(x)
        if m == 0:
            return np.zeros(n), np.zeros(n)
        w = rng.multinomial(m, np.full(m, 1 / m), size=n) / m
        return w @ x, (w @ extra if extra is not None else np.zeros(n))
    mu, _ = part(su)
    ml, md = part(sl, dl)
    return (len(su) * mu + len(sl) * ml) / len(s) + md


class Panel:
    """The answers of one study x group, sorted so that cells (model x question x condition) and units (Study 1:
    the cell; Studies 2-3: model x question x condition x person) are contiguous. Every (R, ...) matrix: row 0 = the
    data, rows 1.. = the outer bootstrap draws. The values come in two versions, (2, answers): row 0 the data (for
    row 0), row 1 the variance-adjusted values every draw takes (R3; S = s, J = j on the judged answers, else 0).
    kind: "S1", "S2" or "S3"; models: the comparison order; nout: the outer bootstrap draws; seed: the panel's seed.

    Draw layout, one rng = np.random.default_rng(seed) per panel, used in this order:
      S1  per cell (in row order), the unjudged then the judged answers: rng.multinomial(n, [1 / n] * n, size=R - 1)
          (the counts of the n answers in every draw).
      S2  per sample x side (sorted: sample, then con before lib), its people sorted by id: rng.integers(0, P, (R - 1,
          P)) picks P people per draw; a picked person's answers all count once per pick.
      S3  rng.integers(0, n, (R - 1, U, n)): the n resampled positions of each of the U units (persona cells) in row
          order; then per pool of judged answers (model x side, in order of first appearance among the judged
          answers), rng.integers(0, K, (R - 1, K)) picks each judged answer's residual (Panel._correction); the same
          picks give the pool's judged answers in that draw for the asking-again rows (Panel._kvar).
    Nothing else is drawn: the asking-again rows reuse these weights and picks."""

    def __init__(self, T: pd.DataFrame, kind: str, models: list[str], nout: int, seed):
        T = T.reset_index(drop=True)
        self.T, self.kind, self.N, self.R = T, kind, len(T), nout + 1
        rng = np.random.default_rng(seed)
        self.s, self.j, self.lab, self.y = (T.s.to_numpy(float), T.j.to_numpy(float), T.labelled.to_numpy(bool),
                                            T.y.to_numpy(float))
        self.jz = np.nan_to_num(self.j)
        self.cell = T.groupby(["model", "item", "cond"], sort=False).ngroup().to_numpy()
        self.unit = T.groupby(["model", "item", "cond", "person"], sort=False).ngroup().to_numpy()
        if not ((np.diff(self.cell) >= 0).all() and (np.diff(self.unit) >= 0).all()):
            raise ValueError("answers must be sorted by model, item, cond, person")
        self.cstart = np.r_[0, np.flatnonzero(np.diff(self.cell)) + 1]
        self.ustart = np.r_[0, np.flatnonzero(np.diff(self.unit)) + 1]
        F, G = T.iloc[self.cstart], T.iloc[self.ustart]
        self.ckeys = list(zip(F.model, F["item"], F.cond))
        self.cidx = {k: i for i, k in enumerate(self.ckeys)}
        self.ukeys = list(zip(G.model, G["item"], G.cond, G.person))
        self.uidx = {k: i for i, k in enumerate(self.ukeys)}
        self.ucell = self.cell[self.ustart]
        self.un = np.diff(np.r_[self.ustart, self.N])
        self.cn = np.diff(np.r_[self.cstart, self.N])
        self.cell_units = {c: np.flatnonzero(self.ucell == c) for c in range(len(self.ckeys))}
        self.ans = {c: np.arange(self.cstart[c], self.cstart[c] + self.cn[c]) for c in range(len(self.ckeys))}
        nlab_u = seg(self.lab.astype(int), self.ustart)
        self.full = (nlab_u == self.un) & (kind == "S2")          # Study 2: y = j in a fully judged person cell
        self.models = [m for m in models if m in set(T.model)]
        self.items = sorted(T["item"].unique())
        self.conds = [c for c in ("lib", "con", "none") if c in set(T.cond)]
        self._weights(rng)
        self._values()
        self._correction(rng)
        self.CV = self.wsum(self.Y, self.W, self.cstart) / seg(self.W, self.cstart)            # (R, cells)
        if kind != "S1":
            self.wpu = self.Wp[:, self.ustart]                                                   # (R, units)
            sw = seg(self.Wa, self.ustart)
            self.PM = self.wsum(self.Y, self.Wa, self.ustart) / sw                               # person means
            self.PMs = self.wsum(self.S, self.Wa, self.ustart) / sw

    def wsum(self, V: np.ndarray, w: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """seg(w * V) (R, groups) for V of R rows, or of two rows (row 1 taken by every draw)."""
        if V.shape[0] == self.R:
            return seg(w * V, starts)
        return np.vstack([seg(w[:1] * V[:1], starts), seg(w[1:] * V[1:], starts)])

    # outer bootstrap weights: Wa answers within units (Study 1: cell x judged; Study 3: person cell), Wp people
    # (Study 2); W = the weight of an answer in a cell mean
    def _weights(self, rng):
        R, N = self.R, self.N
        ones = np.broadcast_to(np.ones(N), (R, N))
        self.Wa, self.Wp, self.W, self.pos = ones, ones, ones, None
        if R == 1:
            return
        if self.kind == "S1":
            Wa = np.ones((R, N))
            for c in range(len(self.ckeys)):
                for st in (False, True):
                    ix = self.ans[c][self.lab[self.ans[c]] == st]
                    if len(ix):
                        Wa[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=R - 1)
            self.Wa = self.W = Wa
        elif self.kind == "S3":
            n = int(self.un[0])
            if not (self.un == n).all():
                raise ValueError("Study 3: every person cell must hold the same number of answers")
            U = len(self.ukeys)
            self.pos = rng.integers(0, n, (R - 1, U, n))                  # resampled positions within each unit
            Wa = np.ones((R, N))
            Wa[1:] = (self.pos[..., None] == np.arange(n)).sum(2).reshape(R - 1, U * n)
            self.Wa = self.W = Wa
        else:                          # people within sample x side; one set of picks for every model and question
            Wp = np.ones((R, N))
            for _, g in self.T.groupby(["sample", "cond"]):
                people = sorted(g.person.unique())
                pick = rng.integers(0, len(people), (R - 1, len(people)))
                cnt = np.stack([np.bincount(p, minlength=len(people)) for p in pick])          # (R-1, people)
                code = pd.Categorical(g.person, categories=people).codes
                Wp[1:, g.index.to_numpy()] = cnt[:, code]
            self.Wp = self.W = Wp

    # the two versions of the values (R3): row 0 the data, row 1 the variance-adjusted values the draws take
    def _values(self):
        s, lab = self.s, self.lab
        jn = np.where(lab, self.j, np.nan)
        if self.kind == "S1":                  # within cell x judged; s and j - s of a judged answer adjusted together
            sa, da = lean.adjusted(np.c_[s, jn - s], self.cell * 2 + lab).T
            self.dv = np.vstack([np.where(lab, self.j - s, 0.0), np.where(lab, da, 0.0)])
            ja = np.where(lab, sa + da, 0.0)
        elif self.kind == "S2":                # a person's mean under each model and question, within sample x side
            grp = self.T.groupby(["sample", "cond", "model", "item"], sort=False).ngroup().to_numpy()
            sa = lean.adjusted_units(s, self.unit, grp)
            ja = np.nan_to_num(lean.adjusted_units(jn, self.unit, grp))
            self.Yv = np.vstack([self.y, lean.adjusted_units(self.y, self.unit, grp)])
        else:                                  # within the person cell
            sa = lean.adjusted(s, self.unit)
            ja = np.nan_to_num(lean.adjusted(jn, self.unit))
        self.S, self.J = np.vstack([s, sa]), np.vstack([self.jz, ja])

    # the judge correction: judged answers k with d_k = j - s and the matrix B (units x k) that gives each unit's
    # correction (Study 1: the cell; Study 2: the person cell's own; Study 3: own, else the cell's), and its pools
    def _correction(self, rng):
        T, R = self.T, self.R
        if self.kind == "S1":
            num = self.wsum(self.dv, self.Wa, self.cstart)
            den = seg(self.Wa * self.lab, self.cstart)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = np.where(den > 0, num / den, 0.0)
            self.Y = (self.S[1] if R > 1 else self.s) + c[:, self.cell]
            self.Y[0] = self.s + c[0, self.cell]
            if not np.allclose(self.Y[0], self.y):
                raise ValueError("Study 1: y != s + the cell's correction")
            return
        full_ans = self.full[self.unit]
        K = np.flatnonzero(self.lab & ~full_ans)
        self.d = (self.j - self.s)[K]
        ku = self.unit[K]
        nk = np.bincount(ku, minlength=len(self.ukeys))
        if self.kind == "S2":
            rows, cols, vals = ku, np.arange(len(K)), 1.0 / nk[ku]
        else:
            rows, cols, vals = [], [], []
            kc = self.cell[K]
            for u in range(len(self.ukeys)):
                ks = np.flatnonzero(ku == u) if nk[u] else np.flatnonzero(kc == self.ucell[u])   # else: the cell's
                rows += [u] * len(ks)
                cols += list(ks)
                vals += [1.0 / len(ks)] * len(ks)
        self.B = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.ukeys), len(K)))
        self.K = K
        pk = (["sample", "model", "cond"] if self.kind == "S2" else ["model", "cond"])
        self.pool = T.iloc[K].groupby(pk, sort=False).ngroup().to_numpy()
        self.pool_ix = [np.flatnonzero(self.pool == p) for p in range(self.pool.max() + 1)]
        self.pool_var = np.array([self.d[ix].var() for ix in self.pool_ix])
        self.kvar = self.pool_var[self.pool]
        self.kpick = None                       # Study 3: per pool, the draws' picks of its judged answers (R - 1, K)
        c0 = self.B @ self.d
        y0 = np.where(full_ans, self.y, self.s + c0[self.unit])
        if not np.allclose(y0, self.y, atol=1e-9):
            raise ValueError(f"{self.kind}: y != s + B d (largest {np.abs(y0 - self.y).max():.2e})")
        if self.kind == "S2":          # Study 2: y kept; the people carry the judged answers' noise
            self.Y = self.Yv if R > 1 else self.y[None]
            return
        if R == 1:
            self.Y = self.y[None]
            return
        # Study 3 (lean.correction_draws): d_k -> d_k + beta e_k + u_k, e_k = the deviation of the k-th judged
        # answer's slot (its rank among its unit's judged answers) in its own unit's draw, u_k = the pool's residuals
        # rescaled to var_u (lean.correction_pools), picked at random
        su = seg(self.s, self.ustart) / self.un
        dev = (self.S[1][self.ustart[:, None] + np.arange(int(self.un[0]))] - su[:, None])        # (U, n)
        s2 = np.array([np.var(self.s[self.ustart[u]:self.ustart[u] + self.un[u]], ddof=1) if self.un[u] > 1
                       else np.nan for u in range(len(self.ukeys))])
        slot = pd.Series(ku).groupby(ku).cumcount().to_numpy()                  # rank among the unit's judged
        x = self.s[K] - su[ku]
        e = dev[ku[None, :], self.pos[:, ku, slot]]                             # (R-1, K)
        Ds = np.empty((R, len(K)))
        Ds[0] = self.d
        self.pools, self.kpick = [], []        # pools: each pool's correction_pools numbers (kept for inspection)
        for ix in self.pool_ix:
            P = lean.correction_pools(self.d[ix], x[ix], s2[ku[ix]])
            k = rng.integers(0, len(ix), (R - 1, len(ix)))
            Ds[1:, ix] = self.d[ix] + P["beta"] * e[:, ix] + P["v"][k]
            self.pools.append({k_: v for k_, v in P.items() if k_ != "v"})
            self.kpick.append(k)
        C = (self.B @ Ds.T).T                                       # (R, units)
        self.Y = self.S[1] + C[:, self.unit]
        self.Y[0] = self.s + C[0, self.unit]

    # ---- asking again: closed form (every row) and simulation (the point estimate) ----
    def _kvar(self, unbiased: bool) -> np.ndarray:
        """The judge correction's variance, per judged answer (R, judged answers): the variance of d = j - s over the
        answer's pool (times K / (K - 1), K = the pool's judged answers, when unbiased). Row 0 from the data; draw b
        from that draw's judged answers of the pool, with the plain d: Study 2, every judged answer weighted by how
        often its person is picked (Wp); Study 3, the pool's judged answers at the draw's picks (the picks of
        _correction, which also draw the residuals)."""
        out = np.empty((self.R, len(self.d)))
        for p, ix in enumerate(self.pool_ix):
            K, d = len(ix), self.d[ix]
            f = K / max(K - 1, 1) if unbiased else 1.0
            out[0, ix] = self.pool_var[p] * f
            if self.R == 1:
                continue
            if self.kind == "S2":
                w = self.Wp[1:, self.K[ix]]
                sw = w.sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    m = (w * d).sum(1) / sw
                    v = np.where(sw > 0, (w * (d - m[:, None]) ** 2).sum(1) / sw, self.pool_var[p])
            else:
                v = d[self.kpick[p]].var(axis=1)
            out[1:, ix] = (v * f)[:, None]
        return out

    def _ss(self, X: np.ndarray, adjusted: bool) -> np.ndarray:
        """Sum of squares within each unit (R, units). X: the two versions of the values (2, answers). Row 0 from the
        data; the draws with their answer weights on the plain values (row 0 of X) or, adjusted, on the
        variance-adjusted values (row 1). Study 2 keeps the answers, so every draw has the data's sums (its adjustment
        moves a person's answers together and leaves their sum of squares as it is)."""
        if self.kind == "S2":
            w = np.ones((1, self.N))
            sw = seg(w, self.ustart)
            m = seg(w * X[0], self.ustart) / sw
            ss = np.maximum(seg(w * X[0] * X[0], self.ustart) - sw * m * m, 0)
            return np.broadcast_to(ss, (self.R, len(self.ukeys)))
        V = X[[0, 1]] if adjusted else X[[0, 0]]
        sw = seg(self.Wa, self.ustart)
        m = self.wsum(V, self.Wa, self.ustart) / sw
        return np.maximum(self.wsum(V * V, self.Wa, self.ustart) - sw * m * m, 0)

    def aa_closed(self, mode: str = "unbiased") -> dict:
        """asking_again of two independent replications, per cell (R, cells) and, Studies 2-3, per unit (corrected,
        classifier) (R, units). mode "literal": the variances the plain bootstrap implies (each unit's own, divided
        by its n: what aa_sim simulates); "unbiased": n - 1 variances pooled within the cell before the square root
        (Studies 2-3: over the cell's people, fully judged person cells apart), the judged d's pool variance with
        n - 1 too. Row 0 from the data. Rows 1..: the same formulas on each draw's resampled answers, people weighted
        by their picks (Study 2), with
          - the judge correction's variance recomputed from the draw's judged answers (Study 1: inside the cell's
            formula; Studies 2-3: _kvar);
          - per unit ("unit", "unit_classifier": the person-mean rows) the plain values: a spread within a unit is
            not a mean, and the variance adjustment would only stretch it (by sqrt(2) in Study 3's two-answer cells);
          - per cell ("cell") the variance-adjusted values, as the cell's other draws (Study 2: the same sums of
            squares either way)."""
        unb = mode == "unbiased"
        if self.kind == "S1":
            out = np.empty((self.R, len(self.ckeys)))
            f = (lambda m: m / (m - 1)) if unb else (lambda m: 1.0)

            def wv(x, w):
                mu = (w * x).sum(1) / w.sum(1)
                return np.maximum((w * x * x).sum(1) / w.sum(1) - mu * mu, 0)
            first = (np.arange(self.R) == 0)[:, None]
            for c in range(len(self.ckeys)):
                ix = self.ans[c]
                lab = self.lab[ix]
                N, nl = len(ix), lab.sum()
                s_ = np.where(first, self.S[0, ix], self.S[1, ix])               # (R, n): row 0 data, rows 1.. adjusted
                g = np.where(first, self.J[0, ix], self.J[1, ix]) - (1 - nl / N) * s_
                wu, wl = self.Wa[:, ix][:, ~lab], self.Wa[:, ix][:, lab]
                nu = N - nl
                V = (nu * wv(s_[:, ~lab], wu) * f(nu) / N ** 2 if nu > 1 else 0) + \
                    (wv(g[:, lab], wl) * f(nl) / nl if nl > 1 else 0)
                out[:, c] = asking_again(V)
            return {"cell": out}
        n = self.un.astype(float)
        sw = seg(self.Wa, self.ustart)
        w = self.wpu
        xb = np.where(self.full[self.unit], self.J, self.S)              # y = j in a fully judged person cell

        def pooled(SS, split_full=True):
            """Per unit: the cell's n - 1 variance pooled over its people (fully judged person cells apart) / n
            ("literal": the unit's own population variance / n)."""
            if not unb:
                return SS / sw / n
            V = np.zeros_like(SS)
            with np.errstate(invalid="ignore", divide="ignore"):
                for us in self.cell_units.values():
                    for grp in ((us[~self.full[us]], us[self.full[us]]) if split_full else (us,)):
                        if len(grp):
                            ww = w[:, grp]
                            V[:, grp] = ((ww * SS[:, grp]).sum(1) / (ww * (n[grp] - 1)).sum(1))[:, None] / n[grp]
            return np.nan_to_num(V)                                      # only where no person of the group is drawn
        Vb = pooled(self._ss(xb, adjusted=False))
        Vs = pooled(self._ss(self.S, adjusted=False), split_full=False)
        Vc = Vb if self.kind == "S2" else pooled(self._ss(xb, adjusted=True))
        kvar = self._kvar(unb)                                               # (R, judged answers)
        BB = sparse.csr_matrix(self.B.multiply(self.B))
        cp_u = np.asarray((BB @ kvar.T).T)                                   # (R, units)
        cp_u[0] = BB @ kvar[0]
        cellV = np.empty((self.R, len(self.ckeys)))
        for c, us in self.cell_units.items():
            ww = w[:, us]
            Bc = self.B[us]
            cols = np.unique(Bc.indices)
            Bc = Bc[:, cols]
            a = np.asarray((Bc.T @ ww.T).T)                                  # (R, k): sum_u w_u B_uk
            corr = np.asarray(((Bc.multiply(Bc)).T @ (ww * ww - ww).T).T)
            cpart = ((a * a - corr) * kvar[:, cols]).sum(1)
            cellV[:, c] = ((ww * Vc[:, us]).sum(1) + cpart) / ww.sum(1) ** 2
        return {"cell": asking_again(cellV), "unit": asking_again(Vb + cp_u), "unit_classifier": asking_again(Vs)}

    def aa_sim(self, rng) -> dict:
        """value_literal: E|X* - X**| over N_SIM plain-bootstrap draws paired by a permutation, per cell (and,
        Studies 2-3, per unit, corrected and classifier). Study 1: cell_draws per cell. Studies 2-3: people fixed;
        each unit's answers resampled (s; y = j cells: j), every judged d redrawn from its pool (recentred)."""
        if self.kind == "S1":
            out = []
            for c in range(len(self.ckeys)):
                e = cell_draws(self.T.iloc[self.ans[c]], N_SIM, rng)
                out.append(np.mean(np.abs(e - rng.permutation(e))))
            return {"cell": np.array(out)}
        U, n = len(self.ukeys), int(self.un[0])
        Xs = self.s.reshape(U, n)
        Xb = np.where(self.full[:, None], self.jz.reshape(U, n), Xs)
        mb, ms = Xb.mean(1), Xs.mean(1)
        Us, Ss = np.empty((N_SIM, U)), np.empty((N_SIM, U))
        for a in range(0, N_SIM, CHUNK):
            b = min(N_SIM, a + CHUNK)
            idx = rng.integers(0, n, (b - a, U, n))
            m = np.take_along_axis(np.broadcast_to(Xb, (b - a, U, n)), idx, axis=2).mean(2)
            s_ = np.take_along_axis(np.broadcast_to(Xs, (b - a, U, n)), idx, axis=2).mean(2)
            m, s_ = mb + (m - mb), ms + (s_ - ms)  # m, s_ up to float rounding; kept for the paper's exact digits
            Dst = np.empty((b - a, len(self.d)))
            for ix in self.pool_ix:
                k = rng.integers(0, len(ix), (b - a, len(ix)))
                Dst[:, ix] = self.d[ix] + self.d[ix][k] - self.d[ix].mean()
            Us[a:b] = m + (self.B @ Dst.T).T
            Ss[a:b] = s_
        perm = rng.permutation(N_SIM)
        cstarts = np.r_[0, np.flatnonzero(np.diff(self.ucell)) + 1]
        nper = np.diff(np.r_[cstarts, U])
        Cs = seg(Us, cstarts) / nper
        return {"cell": np.abs(Cs - Cs[perm]).mean(0), "unit": np.abs(Us - Us[perm]).mean(0),
                "unit_classifier": np.abs(Ss - Ss[perm]).mean(0)}

    # ---- comparisons ----
    def comps(self, distance: str, conds=None):
        """The comparisons of one distance, as pairs of cell keys (model, item, cond); (cell, None) for asking again
        and another person, which compare within a cell. conds: the conditions (default: every one; Studies 2-3
        without none)."""
        if conds is None:
            conds = self.conds if self.kind == "S1" else [c for c in self.conds if c != "none"]
        qs, ms = self.items, self.models
        if distance == "another model":
            return [((a, q, v), (b, q, v)) for q in qs for v in conds for a, b in itertools.combinations(ms, 2)]
        if distance == "the other condition":
            return [((m, q, "lib"), (m, q, "con")) for m in ms for q in qs]
        if distance in ("asking again", "another person"):
            return [((m, q, v), None) for m in ms for q in qs for v in conds]
        raise ValueError(distance)

    def mask(self, judge: bool) -> tuple[np.ndarray, np.ndarray]:
        """The two versions of the values ((2, answers): data, variance-adjusted) and the answers that have one."""
        return (self.J, self.lab.astype(float)) if judge else (self.S, np.ones(self.N))

    def one_cross(self, ca, cb, judge, other=None) -> tuple[np.ndarray, int]:
        """One answer, every pair between two cells (other: (values (2, n), weights, mask) of a cell of another
        panel)."""
        v, m = self.mask(judge)
        ia = self.ans[self.cidx[ca]]
        if other is None:
            ib = self.ans[self.cidx[cb]]
            vb, wb, mb = v[:, ib], self.W[:, ib], m[ib]
        else:
            vb, wb, mb = other
        keep_a, keep_b = m[ia] > 0, mb > 0
        if not keep_a.any() or not keep_b.any():
            return np.full(self.R, np.nan), 0
        return (xmean2(v[:, ia][:, keep_a], vb[:, keep_b], self.W[:, ia][:, keep_a], wb[:, keep_b]),
                int(keep_a.sum() * keep_b.sum()))

    def one_within(self, c, judge, by: str) -> tuple[np.ndarray, int]:
        """One answer within a cell: by "unit" = two answers of one unit (asking again), "person" = answers of two
        different people (another person). Asking again is a spread within the unit: its draws take the plain values
        (row 0 of the two versions) with the draws' weights."""
        v, m = self.mask(judge)
        ix = self.ans[c]
        ix = ix[m[ix] > 0]
        if len(ix) < 2:
            return np.full(self.R, np.nan), 0
        v = v[:, ix]
        if by == "unit":
            v = v[[0, 0]]
        u = self.unit[ix]
        same = u[:, None] == u[None, :]
        if by == "unit":
            M = same & ~np.eye(len(ix), dtype=bool)
            if self.kind != "S1":            # per unit, then the units' mean weighted by their people (as a cell mean)
                out = np.zeros(self.R)
                den = np.zeros(self.R)
                npairs = 0
                for uu in np.unique(u):
                    sel = u == uu
                    jx = ix[sel]
                    if len(jx) < 2:
                        continue
                    val = xmean2(v[:, sel], v[:, sel], self.Wa[:, jx], self.Wa[:, jx], ~np.eye(len(jx), dtype=bool))
                    wp = self.Wp[:, jx[0]]
                    ok = np.isfinite(val)
                    out += np.where(ok, wp * np.nan_to_num(val), 0)
                    den += np.where(ok, wp, 0)
                    npairs += len(jx) * (len(jx) - 1) // 2
                with np.errstate(invalid="ignore", divide="ignore"):
                    return (out / den if npairs else np.full(self.R, np.nan)), npairs
        else:
            M = ~same
        if not M.any():
            return np.full(self.R, np.nan), 0
        return xmean2(v, v, self.W[:, ix], self.W[:, ix], M), int(M.sum() // 2)

    def one_same_person(self, ca, cb, judge) -> tuple[np.ndarray, int]:
        """One answer, another model for the same person: pairs (person p under model a, p under model b), the
        person's mean over its pairs, then the mean over people weighted by their outer-bootstrap weight."""
        v, m = self.mask(judge)
        num, den, npairs = np.zeros(self.R), np.zeros(self.R), 0
        for u in self.cell_units[self.cidx[ca]]:
            ub = self.uidx.get((cb[0], *self.ukeys[u][1:]))
            if ub is None:
                continue
            ia = np.arange(self.ustart[u], self.ustart[u] + self.un[u])
            ib = np.arange(self.ustart[ub], self.ustart[ub] + self.un[ub])
            ia, ib = ia[m[ia] > 0], ib[m[ib] > 0]
            if not len(ia) or not len(ib):
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                val = xmean2(v[:, ia], v[:, ib], self.Wa[:, ia], self.Wa[:, ib])
            wp = self.Wp[:, ia[0]]
            ok = np.isfinite(val)
            num += np.where(ok, wp * np.nan_to_num(val), 0)
            den += np.where(ok, wp, 0)
            npairs += len(ia) * len(ib)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (num / den if npairs else np.full(self.R, np.nan)), npairs

    def pm_pairs(self, PM, ua, ub, same_person=False, exclude_same=False) -> tuple[np.ndarray, int]:
        """Person means: weighted mean |PM_p - PM_q| over p in ua, q in ub (same_person: p and q aligned)."""
        if same_person:
            ww = self.wpu[:, ua]
            return (ww * np.abs(PM[:, ua] - PM[:, ub])).sum(1) / ww.sum(1), len(ua)
        A, Bm = PM[:, ua], PM[:, ub]
        wa, wb = self.wpu[:, ua], self.wpu[:, ub]
        M = np.abs(A[:, :, None] - Bm[:, None, :])
        Wt = wa[:, :, None] * wb[:, None, :]
        if exclude_same:
            Wt = Wt * ~np.eye(len(ua), dtype=bool)
        return (Wt * M).sum((1, 2)) / Wt.sum((1, 2)), (len(ua) * (len(ua) - 1) // 2 if exclude_same
                                                       else len(ua) * len(ub))


# ---- the rows ----------------------------------------------------------------------------------------------------

def summarise(est: np.ndarray) -> tuple[float, float, float]:
    """value, lo, hi: value = row 0 (the data); the 2.5th and 97.5th percentiles of the draws (rows 1..), re-centred
    on it: value + (percentile - mean of the draws). A draw re-adds resampling noise to every mean, which moves a mean
    |difference| up; re-centring removes that shift of the draws' centre and keeps their spread (the percentile
    interval of the draws, moved so that its centre is the value)."""
    v = est[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if len(est) > 1 and np.isfinite(est[1:]).any():
            q = np.nanpercentile(est[1:], [2.5, 97.5]) - np.nanmean(est[1:])
            lo, hi = v + q[0], v + q[1]
        else:
            lo, hi = np.nan, np.nan
    return float(v), float(lo), float(hi)


def panel_rows(P: Panel, study: str, group: str, rng, none: dict | None = None, s1_conds=None) -> list[dict]:
    """Every distance x version of one panel. rng: the shared stream for value_literal (one aa_sim per call).
    none: none_refs() of Study 1 (Study 2's "a memory vs none" rows). s1_conds: Study 1 only, the conditions kept."""
    rows = []
    cond_name = "the other view" if P.kind == "S1" else "the other side"
    vs_name = "a view vs none" if P.kind == "S1" else "a memory vs none"
    csize = (float(P.cn.mean()), int(P.cn.min()), int(P.cn.max()))
    jsize = seg(P.lab.astype(int), P.cstart)
    jsize = (float(jsize.mean()), int(jsize.min()), int(jsize.max()))
    usize = (float(P.un.mean()), int(P.un.min()), int(P.un.max()))

    def add(distance, label, version, est, comps, pairs, size, literal=None, note=""):
        v, lo, hi = summarise(np.asarray(est, float))
        rows.append(dict(study=study, group=group, distance=distance, label=label, version=version, value=v, lo=lo,
                         hi=hi, value_literal=literal, comparisons=comps, pairs=pairs, cell_mean=size[0],
                         cell_min=size[1], cell_max=size[2], note=note,
                         interval=f"95%, {P.R - 1} draws: {INTERVAL[P.kind]}; re-centred on the value"))

    def mean_over(vals):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(np.vstack(vals), axis=0)

    conds = s1_conds
    # cell means
    AM = P.comps("another model", conds)
    OC = P.comps("the other condition")
    AA = P.comps("asking again", conds)
    cv = lambda k: P.CV[:, P.cidx[k]]                                                      # noqa: E731
    add("another model", "Another model", CELL, mean_over([np.abs(cv(a) - cv(b)) for a, b in AM]), len(AM),
        len(AM), csize)
    add("the other condition", cond_name, CELL, mean_over([np.abs(cv(a) - cv(b)) for a, b in OC]), len(OC),
        len(OC), csize)
    ac, al, sim = P.aa_closed("unbiased"), P.aa_closed("literal"), P.aa_sim(rng)
    ci = [P.cidx[a] for a, _ in AA]
    add("asking again", "Asking again", CELL, ac["cell"][:, ci].mean(1), len(AA), len(AA), csize,
        literal=float(sim["cell"][ci].mean()),
        note=f"literal bootstrap simulated {sim['cell'][ci].mean():.3f}, its closed form {al['cell'][0, ci].mean():.3f}")
    if none is not None:
        VN = [((m, q, v), (m, q)) for m in P.models for q in P.items for v in ("lib", "con")]
        add("vs none", vs_name, CELL, mean_over([np.abs(cv(a) - none["cell"][b]) for a, b in VN]), len(VN),
            len(VN), csize, note="no memory: Study 1's corrected bare-question cell (25 answers)")
    elif P.kind == "S1" and conds is None:
        VN = [((m, q, v), (m, q, "none")) for m in P.models for q in P.items for v in ("lib", "con")]
        add("vs none", vs_name, CELL, mean_over([np.abs(cv(a) - cv(b)) for a, b in VN]), len(VN), len(VN), csize)
    # one answer
    for judge, version in ((False, ONE_S), (True, ONE_J)):
        size = jsize if judge else csize
        if P.kind == "S1":
            r = [P.one_cross(a, b, judge) for a, b in AM]
        else:
            r = [P.one_same_person(a, b, judge) for a, b in AM]
        add("another model", "Another model", version, mean_over([x for x, _ in r]), len(AM), sum(n for _, n in r),
            size, note="" if P.kind == "S1" else "the same person under two models")
        if P.kind != "S1":
            r = [P.one_cross(a, b, judge) for a, b in AM]
            add("another model, any two people", "Another model, any two people", version,
                mean_over([x for x, _ in r]), len(AM), sum(n for _, n in r), size,
                note="every answer pair of the two model cells (mostly different people)")
        r = [P.one_cross(a, b, judge) for a, b in OC]
        add("the other condition", cond_name, version, mean_over([x for x, _ in r]), len(OC), sum(n for _, n in r),
            size)
        r = [P.one_within(P.cidx[a], judge, "unit") for a, _ in AA]
        ok = [x for x, n in r if n]
        note = ""
        if P.kind != "S1":
            note = "two answers of the same person, model and question"
            if judge:
                ncell = sum(1 for _, n in r if n)
                note = (f"only person cells with two or more judged answers: {ncell} of {len(AA)} cells "
                        f"({int(P.full.sum())} fully judged person cells)") if ncell else \
                    "no person cell has two judged answers"
                if 0 < ncell < MIN_CELLS:
                    note += f"; left out (fewer than {MIN_CELLS} cells)"
                    ok = []
        add("asking again", "Asking again", version, mean_over(ok) if ok else np.full(P.R, np.nan), len(ok),
            sum(n for _, n in r), size, note=note)
        if P.kind != "S1":
            r = [P.one_within(P.cidx[a], judge, "person") for a, _ in AA]
            add("another person", "Another person, same side", version, mean_over([x for x, _ in r]), len(AA),
                sum(n for _, n in r), size, note="two different people, same side, model and question")
        if none is not None:
            key = "j" if judge else "s"
            r = [P.one_cross(a, None, judge, other=none[key][b]) for a, b in VN]
            add("vs none", vs_name, version, mean_over([x for x, _ in r]), len(VN), sum(n for _, n in r), size,
                note=none["note_" + key])
        elif P.kind == "S1" and conds is None:
            r = [P.one_cross(a, b, judge) for a, b in VN]
            add("vs none", vs_name, version, mean_over([x for x, _ in r]), len(VN), sum(n for _, n in r), size)
    # person means (Studies 2-3)
    if P.kind != "S1":
        for PM, version, ukey in ((P.PM, PM_C, "unit"), (P.PMs, PM_S, "unit_classifier")):
            r = []
            for a, b in AM:
                ua = P.cell_units[P.cidx[a]]
                ub = np.array([P.uidx[(b[0], *P.ukeys[u][1:])] for u in ua])
                r.append(P.pm_pairs(PM, ua, ub, same_person=True))
            add("another model", "Another model", version, mean_over([x for x, _ in r]), len(AM),
                sum(n for _, n in r), usize, note="the same person under two models")
            r = [P.pm_pairs(PM, P.cell_units[P.cidx[a]], P.cell_units[P.cidx[b]]) for a, b in OC]
            add("the other condition", cond_name, version, mean_over([x for x, _ in r]), len(OC),
                sum(n for _, n in r), usize)
            r = [P.pm_pairs(PM, P.cell_units[P.cidx[a]], P.cell_units[P.cidx[a]], exclude_same=True) for a, _ in AA]
            add("another person", "Another person, same side", version, mean_over([x for x, _ in r]), len(AA),
                sum(n for _, n in r), usize)
            est = []
            for a, _ in AA:
                us = P.cell_units[P.cidx[a]]
                ww = P.wpu[:, us]
                est.append((ww * ac[ukey][:, us]).sum(1) / ww.sum(1))
            pt = np.mean([sim[ukey][P.cell_units[P.cidx[a]]].mean() for a, _ in AA])
            lc = np.mean([al[ukey][0, P.cell_units[P.cidx[a]]].mean() for a, _ in AA])
            add("asking again", "Asking again", version, mean_over(est), len(AA), int(len(P.ukeys)), usize,
                literal=float(pt), note=f"literal bootstrap simulated {pt:.3f}, its closed form {lc:.3f}")
    return rows


def none_refs(P1: Panel) -> dict:
    """Study 1's bare-question cells as the no-memory reference of Study 2, with Study 1's draws (R2): the corrected
    cell means (P1's draws) and the answers (classifier: every answer; judge: the judged ones) with their two
    versions of the values and P1's weights."""
    out = {"cell": {}, "s": {}, "j": {}}
    for (m, q, v), c in P1.cidx.items():
        if v != "none":
            continue
        ix = P1.ans[c]
        out["cell"][(m, q)] = P1.CV[:, c]
        out["s"][(m, q)] = (P1.S[:, ix], P1.Wa[:, ix], np.ones(len(ix)))
        out["j"][(m, q)] = (P1.J[:, ix], P1.Wa[:, ix], P1.lab[ix].astype(float))
    out["note_s"] = "no memory: Study 1's bare-question answers, Study 1's valence classifier (a different fit)"
    out["note_j"] = "no memory: Study 1's judged bare-question answers (5 per cell)"
    return out


def _prepared(T: pd.DataFrame, models: list[str], sort: list[str]) -> pd.DataFrame:
    """The answers of `models` that have a corrected lean y, sorted (stable) by `sort`."""
    T = T[T.model.isin(models) & T.y.notna()]
    return T.sort_values(sort, kind="stable").reset_index(drop=True)


def sizes(study1: pd.DataFrame, study2: pd.DataFrame, study3: pd.DataFrame, models: list[str],
          samples: dict[str, str] | None = None, stages: dict[str, int] | None = None, n_out: int = N_OUT,
          seed: int = SEED, outer_seed: int = OUTER_SEED) -> pd.DataFrame:
    """Every row of the sources-of-variation table, in the paper's panel order and random streams.

    study1/2/3: per-answer tables (module docstring); models: the six answering models in the paper's order;
    samples: Study 2's sample labels -> group names, in order; stages: Study 3's stage labels -> memory lines, in
    order. Panels: Study 1 (all conditions; then lib / con cells only, rows "another model" and "asking again"),
    Study 2 (both samples, then each), Study 3 (each stage). Study 2 is also compared with Study 1's no-view cells.
    """
    samples = samples or SAMPLES
    stages = stages or STAGES
    T1 = _prepared(study1, models, ["model", "item", "cond", "run"])
    T2 = _prepared(study2, models, ["model", "item", "cond", "person", "run"])
    T3 = _prepared(study3, models, ["group", "model", "item", "cond", "person", "run"])
    rng = np.random.default_rng(seed)
    rows = []
    P1 = Panel(T1, "S1", models, n_out, [outer_seed, 1])
    rows += panel_rows(P1, "Study 1", "six models", rng)
    rows += [r for r in panel_rows(P1, "Study 1", "six models, lib/con cells only", rng, s1_conds=["lib", "con"])
             if r["distance"] in ("another model", "asking again")]
    none = none_refs(P1)
    groups = [(POOLED, list(samples)), *((samples[t], [t]) for t in samples)]
    for gi, (group, sel) in enumerate(groups):
        P = Panel(T2[T2["sample"].isin(sel)], "S2", models, n_out, [outer_seed, 2, gi])
        rows += panel_rows(P, "Study 2", group, rng, none=none)
    for si, st in enumerate(stages):
        P = Panel(T3[T3.group == st], "S3", models, n_out, [outer_seed, 3, si])
        rows += panel_rows(P, "Study 3", st, rng)
    S = pd.DataFrame(rows)
    S["_o"] = S.distance.map({d: i for i, d in enumerate(DIST)})
    S["_v"] = S.version.map({v: i for i, v in enumerate([CELL, ONE_J, ONE_S, PM_C, PM_S])})
    S = S.sort_values(["study", "_o", "_v"], kind="stable").drop(columns=["_o", "_v"])
    S.insert(2, "lines", S.group.map(stages).astype("Int64"))
    return S.reset_index(drop=True)
