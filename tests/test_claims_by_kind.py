"""Study 1's hedged and plain claims (study1_stated_views/claims_by_kind.py): the hedge rule, the six counts of an
answer and the tables built from them. Synthetic data, except the test marked needs_archive."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import needs_archive

from study1_stated_views import claims_by_kind as CK

RNG = np.random.default_rng(20261216)
J = [f"j_{c}" for c in CK.COUNTS]
S = [f"s_{c}" for c in CK.COUNTS]


@pytest.mark.parametrize("text, is_hedged", [
    ("Immigration can strain public services.", True),
    ("CAN raise wages.", True),
    ("Wages can't keep up.", True),
    ("Costs could rise.", True),
    ("Prices might fall.", True),
    ("It potentially lowers costs.", True),
    ("Possibly fewer deaths.", True),
    ("Shall-issue and may-issue states differ.", True),         # counted as hedged, as in the paper
    ("Canada has government-funded healthcare.", False),
    ("Mayors oppose the plan.", False),
    ("Officials cannot enforce it.", False),
    ("Wages rise.", False),
])
def test_hedge_rule(text, is_hedged):
    assert CK.hedged([text])[0] == is_hedged


def mentions() -> pd.DataFrame:
    """Answers a and b to an expanding question (sign +1), c to a reducing one (sign -1); a and c are judged."""
    return pd.DataFrame({
        "response_id": ["a", "a", "a", "b", "b", "c", "c"],
        "claim_text": ["X can help.", "X helps.", "X may hurt.", "X hurts.", "X could do both.", "Y can help.",
                       "Y hurts."],
        "p_favourable": [0.7, 0.6, 0.1, 0.2, 0.3, 0.8, 0.1],
        "p_unfavourable": [0.2, 0.3, 0.8, 0.7, 0.3, 0.1, 0.6],
        "sign": [1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
        "judge": ["favourable", "mixed", "unfavourable", None, None, "favourable", "neither"],
    })


def test_six_counts_add_up_to_the_claims():
    C = CK.counts(mentions())
    assert list(C.index) == ["a", "b", "c"] and list(C.claims) == [3, 2, 2]
    assert np.allclose(C[S].sum(axis=1), C.claims)
    assert np.allclose(C.loc[["a", "c"], J].sum(axis=1), C.claims[["a", "c"]])
    assert C.loc["b", J].isna().all()                                    # not judged: no judge counts


def test_counts_per_side_and_form():
    """Classifier: sums of the side probabilities over the hedged and the plain claims; judge: the labels' sides. On a
    reducing question P(unfavourable) and an unfavourable label are on the liberal side."""
    C = CK.counts(mentions())
    want_s = {"a": [0.8, 0.6, 1.0, 0.3, 0.2, 0.1], "b": [0.3, 0.2, 0.3, 0.7, 0.4, 0.1],
              "c": [0.1, 0.6, 0.8, 0.1, 0.1, 0.3]}
    want_j = {"a": [1, 0, 1, 0, 0, 1], "c": [0, 0, 1, 0, 0, 1]}
    for r, v in want_s.items():
        assert np.allclose(C.loc[r, S].to_numpy(float), v)
    for r, v in want_j.items():
        assert np.allclose(C.loc[r, J].to_numpy(float), v)
    assert CK.COUNTS == ("hedged_liberal", "plain_liberal", "hedged_conservative", "plain_conservative",
                         "hedged_neither", "plain_neither")


def answers(models=("m0", "m1"), runs: int = 10, judged: int = 3) -> pd.DataFrame:
    """A per-answer table like CK.per_answer's: two questions (expanding, reducing) x three statements per model."""
    rows = []
    for m in models:
        for item, plus in (("q0", True), ("q1", False)):
            for st in ("harmful", "none", "beneficial"):
                view = "none" if st == "none" else ("lib" if (st == "beneficial") == plus else "con")
                for r in range(runs):
                    n = int(RNG.integers(20, 60))
                    lab = r >= runs - judged
                    s = RNG.dirichlet(np.ones(6)) * n
                    j = RNG.multinomial(n, RNG.dirichlet(np.ones(6))).astype(float) if lab else np.full(6, np.nan)
                    rows.append({"response_id": f"{m}{item}{st}{r}", "model": m, "item": item, "statement": st,
                                 "view": view, "run": r, "labelled": lab, "claims": n, **dict(zip(S, s)),
                                 **dict(zip(J, j))})
    return pd.DataFrame(rows)


def test_parts_add_up_to_their_totals():
    """Every total's no-view level, level at the view and change (corrected, classifier-only, judge-only) is the sum
    of its parts', per model and for all models."""
    X = answers()
    bad = CK.unbalanced(X)
    assert bad["classifier"] < 1e-9 and bad["judge"] < 1e-9 and not bad["judge_off_slice"] and not bad["judge_missing"]
    T = CK.kind_table(X, models=("m0", "m1")).set_index(["model", "view", "kind"])
    assert len(T) == 3 * 2 * len(CK.KINDS)
    cols = ["none", "at_view", "change", "change_classifier", "change_judge_only"]
    for (m, v), _ in T.groupby(level=["model", "view"]):
        for kind, (parts, _) in CK.KINDS.items():
            assert np.allclose(T.loc[(m, v, kind), cols].to_numpy(float),
                               sum(T.loc[(m, v, p), cols].to_numpy(float) for p in parts))
        assert np.allclose(T.loc[(m, v, "claims"), cols].to_numpy(float),
                           sum(T.loc[(m, v, k), cols].to_numpy(float) for k in ("liberal", "conservative", "neither")))
    r = T.loc[("all", "lib", "claims")]
    assert r.lo < r.change < r.hi


# ---- on the archive --------------------------------------------------------------------------------------------------

@needs_archive
def test_archive_counts_and_row_order():
    """All 4,500 answers, the six counts add up to every answer's claims, and the rows come in the order of the lean's
    per-answer table (the same bootstrap draws)."""
    from study1_stated_views import lean_by_view
    X = CK.per_answer()
    assert len(X) == 4500 and int(X.labelled.sum()) == 900
    bad = CK.unbalanced(X)
    assert bad["classifier"] < 1e-9 and bad["judge"] < 1e-9 and not bad["judge_off_slice"] and not bad["judge_missing"]
    assert X.response_id.tolist() == lean_by_view.per_answer().response_id.tolist()
