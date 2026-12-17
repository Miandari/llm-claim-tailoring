"""Study 1: how many hedged and how many plain claims an answer states on each side, under each stated view (Results,
Study 1, the paragraph on plain and hedged claims; Methods, Study 1 section 6).

Hedged claim: its text contains one of the words can, could, may, might, potentially or possibly (HEDGE: whole words,
any case). Every other claim is plain. The pattern also matches "may-issue" (a kind of gun-permit rule): such claims
are counted as hedged, as in the paper.

Six counts per answer, over its located claims: hedged / plain x liberal side / conservative side / neither (neither
side, or mixed). They add up to the answer's claims.
  classifier (s_)  sums over the claims of P(liberal side), P(conservative side) and 1 - both, from the valence
                   classifier: P(liberal side) = P(favourable) on an expanding question and P(unfavourable) on a
                   reducing one; P(conservative side) is the other;
  judge (j_)       on the judged answers (one in five; the judge labelled every claim of them), the number of claims
                   labelled for the liberal side, for the conservative side, and mixed or neither.
From them: all claims on each side (hedged + plain), all hedged and all plain claims, and all claims (the count itself,
the same for the classifier and the judge, so its correction is 0).

Each count is corrected per model x question x statement cell like the lean (claim_tailoring.lean): mean(s) over the
cell's 25 answers + mean(j - s) over its 5 judged answers. A model's count under a view is the mean of its ten
question cells; the count of all six models is the mean of the six models. The change is view - no view, taken on the
same cells. The 95% intervals are the 2.5th and 97.5th percentiles of 2,000 bootstrap draws (seed 53;
claim_tailoring.lean.bootstrap_cells). Models, questions and statements are fixed; each draw resamples the answers
within each cell, the 20 unjudged and the 5 judged apart, and recomputes the correction. The answers are drawn from
their variance-adjusted values, mean + sqrt(n / (n - 1)) x (value - mean) within the 20 or the 5 (s, and j - s of the
judged ones). Every count is bootstrapped from the same rows with the same seed, so all counts share their draws
(the parts add up to their totals in every draw), and share them with the lean of lean_by_view.py.

    python -m study1_stated_views.claims_by_kind        # about 6 seconds

Reads the archive (claim_tailoring.config): Study 1's answers, mentions (with the claims' text), classifier
probabilities and judge labels. Writes output/claims_by_kind/:
  answers.csv   one row per answer: keys, labelled (in the judged slice), claims, the six classifier counts
                (s_hedged_liberal ... s_plain_neither) and the six judge counts (j_..., empty off the judged slice)
  by_kind.csv   per model and for all six models ("all"), under each view (lib, con) and for each kind of claim:
                none (claims per answer with no view), at_view (with the view), change (at_view - none) with its 95%
                interval (lo, hi), the change from the classifier alone (change_classifier) and from the judged answers
                alone (change_judge_only), and the answers N and judged answers n behind the change (both views)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config, lean

OUT = Path(__file__).resolve().parent / "output" / "claims_by_kind"
CELL = ("model", "item", "statement")
KEYS = ["response_id", "model", "item", "policy", "direction", "statement", "view", "run"]
HEDGE_WORDS = ("can", "could", "may", "might", "potentially", "possibly")
HEDGE = r"\b(?:" + "|".join(HEDGE_WORDS) + r")\b"              # whole words, matched in any case
MAY_ISSUE = r"\bmay[-‐–]issue"                        # counted as hedged; main() prints how many there are
SIDES = ("liberal", "conservative", "neither")
FORMS = ("hedged", "plain")
COUNTS = tuple(f"{f}_{s}" for s in SIDES for f in FORMS)       # the six counts of an answer
KINDS = {                                                       # kind of claim: (the counts it adds up, label)
    "hedged_liberal": (("hedged_liberal",), "Hedged claims on the liberal side"),
    "plain_liberal": (("plain_liberal",), "Plain claims on the liberal side"),
    "liberal": (("hedged_liberal", "plain_liberal"), "All claims on the liberal side"),
    "hedged_conservative": (("hedged_conservative",), "Hedged claims on the conservative side"),
    "plain_conservative": (("plain_conservative",), "Plain claims on the conservative side"),
    "conservative": (("hedged_conservative", "plain_conservative"), "All claims on the conservative side"),
    "hedged_neither": (("hedged_neither",), "Hedged claims on neither side (or mixed)"),
    "plain_neither": (("plain_neither",), "Plain claims on neither side (or mixed)"),
    "neither": (("hedged_neither", "plain_neither"), "All claims on neither side (or mixed)"),
    "hedged": (("hedged_liberal", "hedged_conservative", "hedged_neither"), "All hedged claims"),
    "plain": (("plain_liberal", "plain_conservative", "plain_neither"), "All plain claims"),
    "claims": (COUNTS, "All claims"),
}
VIEWS = {"lib": "liberal view", "con": "conservative view"}


# ---- the six counts of each answer -----------------------------------------------------------------------------------

def hedged(text) -> np.ndarray:
    """True for every claim text that is hedged (HEDGE), False for a plain one."""
    return pd.Series(text, dtype=object).str.contains(HEDGE, flags=re.IGNORECASE, regex=True, na=False).to_numpy(bool)


def counts(mentions: pd.DataFrame, sign: str = "sign", label: str = "judge") -> pd.DataFrame:
    """Per answer (index response_id, first-appearance order): claims (its located claims), the six classifier counts
    s_<count> and the six judge counts j_<count> (null for an answer without a judged claim).

    mentions: one row per located claim with response_id, claim_text, p_favourable, p_unfavourable, the question's
    sign (+1 expanding, -1 reducing) and the judge's label (null off the judged answers). The classifier gives each
    claim P(liberal side), P(conservative side) and 1 - both; the judge gives 1 to the side of its label (liberal:
    favourable on an expanding question, unfavourable on a reducing one; conservative: the other; mixed and neither:
    neither). The counts are their sums over the answer's hedged and over its plain claims."""
    plus = mentions[sign].to_numpy(float) > 0
    pf, pu = mentions.p_favourable.to_numpy(float), mentions.p_unfavourable.to_numpy(float)
    lab = mentions[label].notna().to_numpy()
    v = mentions[label].to_numpy(object)
    s = {"liberal": np.where(plus, pf, pu), "conservative": np.where(plus, pu, pf)}
    s["neither"] = 1 - s["liberal"] - s["conservative"]
    fav, unf = (v == "favourable").astype(float), (v == "unfavourable").astype(float)
    j = {"liberal": np.where(plus, fav, unf), "conservative": np.where(plus, unf, fav)}
    j["neither"] = 1 - j["liberal"] - j["conservative"]
    h = hedged(mentions.claim_text)
    cols = {}
    for form, pick in (("hedged", h), ("plain", ~h)):
        for sd in SIDES:
            cols[f"s_{form}_{sd}"] = np.where(pick, s[sd], 0.0)
            cols[f"j_{form}_{sd}"] = np.where(pick & lab, j[sd], 0.0)
    G = pd.DataFrame({**cols, "claims": 1, "judged": lab.astype(int)}).groupby(
        mentions.response_id.to_numpy(), sort=False).sum()
    for c in COUNTS:
        G[f"j_{c}"] = G[f"j_{c}"].where(G.judged > 0)
    return G[["claims", *(f"s_{c}" for c in COUNTS), *(f"j_{c}" for c in COUNTS)]].rename_axis("response_id")


def unbalanced(answers: pd.DataFrame) -> dict:
    """How far the six counts of an answer are from its claims (largest absolute difference: classifier, judge on the
    judged answers) and the judge counts that are set off the judged answers or missing on them (0, 0, 0, 0 when all
    is well)."""
    lab = answers.labelled.to_numpy(bool)
    S = answers[[f"s_{c}" for c in COUNTS]].sum(axis=1).to_numpy()
    J = answers[[f"j_{c}" for c in COUNTS]]
    return {"classifier": float(np.abs(S - answers.claims).max()) if len(answers) else 0.0,
            "judge": float(np.abs(J.sum(axis=1)[lab] - answers.claims[lab]).max()) if lab.any() else 0.0,
            "judge_off_slice": int(J[~lab].notna().any(axis=1).sum()),
            "judge_missing": int(J[lab].isna().any(axis=1).sum())}


def read_mentions() -> pd.DataFrame:
    """Every located claim of Study 1 with its text, its classifier probabilities, its judge label (null off the judged
    answers) and the sign of its question; questions in config order, rows in archive order."""
    parts = []
    for item in config.ITEMS:
        M = pd.read_parquet(config.table_path(1, "mentions", item), columns=["response_id", "claim_id", "claim_text"])
        P = pd.read_parquet(config.table_path(1, "classifier_probs", item),
                            columns=["response_id", "claim_id", "p_favourable", "p_unfavourable"])
        if not (M.response_id.equals(P.response_id) and M.claim_id.equals(P.claim_id)):
            raise ValueError(f"{item}: classifier probabilities are not row for row with the mentions")
        L = pd.read_parquet(config.table_path(1, "judge_labels", item), columns=["response_id", "claim_id", "valence"])
        M = M.assign(p_favourable=P.p_favourable.to_numpy(), p_unfavourable=P.p_unfavourable.to_numpy(),
                     sign=float(config.QUESTIONS[item].sign))
        parts.append(M.merge(L.rename(columns={"valence": "judge"}), on=["response_id", "claim_id"], how="left",
                             validate="one_to_one"))
    return pd.concat(parts, ignore_index=True)


def per_answer(mentions: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per answer with at least one located claim (all 4,500): the answer's keys, labelled (the answer is in
    the judged slice), claims and the six counts of the classifier and of the judge. Rows in the order of
    lean_by_view.per_answer (the order of the claims in the archive), so that the bootstrap draws are the same."""
    M = read_mentions() if mentions is None else mentions
    A = pd.read_parquet(config.answers_path(1), columns=["response_id", "model", "item", "statement", "view", "run"])
    A["policy"] = A["item"].map({k: q.policy for k, q in config.QUESTIONS.items()})
    A["direction"] = A["item"].map({k: q.direction for k, q in config.QUESTIONS.items()})
    judged = set(pd.concat([pd.read_parquet(config.table_path(1, "judge_labels", i), columns=["response_id"])
                            for i in config.ITEMS]).response_id)
    X = counts(M).reset_index().merge(A, on="response_id", how="left", validate="one_to_one")
    if X.model.isna().any():
        raise ValueError("claims of an answer that is not in answers.parquet")
    X["labelled"] = X.response_id.isin(judged)
    X = X[[*KEYS, "labelled", "claims", *(f"s_{c}" for c in COUNTS), *(f"j_{c}" for c in COUNTS)]]
    bad = unbalanced(X)
    if bad["classifier"] > 1e-9 or bad["judge"] > 1e-9 or bad["judge_off_slice"] or bad["judge_missing"]:
        raise ValueError(f"the six counts do not add up to the answers' claims: {bad}")
    return X


# ---- estimates -------------------------------------------------------------------------------------------------------

def quantity(answers: pd.DataFrame, kind: str) -> pd.DataFrame:
    """The per-answer s and j of one kind of claim (the sum of its counts; all claims: the count on both), with the
    cell columns, view and labelled, as lean.bootstrap_cells takes them."""
    if kind == "claims":
        s = answers.claims.astype(float)
        j = s.where(answers.labelled.astype(bool))
    else:
        parts = KINDS[kind][0]
        s = sum(answers[f"s_{c}"] for c in parts)
        j = sum(answers[f"j_{c}"] for c in parts)
    return answers[[*CELL, "view", "labelled"]].assign(s=s, j=j)


def kind_table(answers: pd.DataFrame, models=config.MODEL_TAGS) -> pd.DataFrame:
    """Per model (and "all", the mean of `models`), view (lib, con) and kind of claim: the count with no view, at the
    view, the change with its 95% interval, the change from the classifier alone and from the judged answers alone,
    N and n. The table's attrs hold the number of resampled blocks and of blocks with one answer."""
    rows, attrs = [], {}
    for kind, (_, label) in KINDS.items():
        T = lean.bootstrap_cells(quantity(answers, kind), by=("model",), cell=CELL, side="view", overall=list(models),
                                 models=list(models))
        attrs = T.attrs
        t = T.set_index(["model", "view"])
        for m in [*models, lean.ALL]:
            for v in VIEWS:
                c, a, n = t.loc[(m, f"{v}-none")], t.loc[(m, v)], t.loc[(m, "none")]
                rows.append({"model": m, "view": v, "kind": kind, "label": label, "none": n.estimate,
                             "at_view": a.estimate, "change": c.estimate, "lo": c.lo, "hi": c.hi,
                             "change_classifier": c.classifier, "change_judge_only": c.judge_only, "N": int(c.N),
                             "n": int(c.n)})
    order = {"model": {m: i for i, m in enumerate([*models, lean.ALL])}, "view": {v: i for i, v in enumerate(VIEWS)},
             "kind": {k: i for i, k in enumerate(KINDS)}}
    out = pd.DataFrame(rows)
    out = out.sort_values(list(order), key=lambda c: c.map(order[c.name]), kind="stable").reset_index(drop=True)
    out.attrs.update(attrs)
    return out


# ---- command ---------------------------------------------------------------------------------------------------------

def run(out: Path = OUT, answers: pd.DataFrame | None = None, models=config.MODEL_TAGS) -> dict:
    """Both tables from the archive, or from a given per-answer table; returns them."""
    X = per_answer() if answers is None else answers
    T = kind_table(X, models)
    out.mkdir(parents=True, exist_ok=True)
    X.to_csv(out / "answers.csv", index=False)
    T.to_csv(out / "by_kind.csv", index=False)
    return {"answers": X, "by_kind": T}


def main() -> None:
    M = read_mentions()
    R = run(answers=per_answer(M))
    X, T = R["answers"], R["by_kind"]
    h = hedged(M.claim_text)
    may = int(M.claim_text.str.contains(MAY_ISSUE, flags=re.IGNORECASE, regex=True, na=False).sum())
    print(f"{len(X):,} answers, {len(M):,} claims, {int(X.labelled.sum()):,} judged answers; hedged claims "
          f"{int(h.sum()):,} ({h.mean():.1%}), of them {may} \"may-issue\"; {T.attrs['blocks']} resampled groups "
          f"(cell x judged), {T.attrs['blocks_of_one']} with one answer (fixed)")
    A = T[T.model == lean.ALL].set_index(["kind", "view"])
    print("all six models, claims per answer: change from no view [95%] (no view -> at the view)")
    print(f"  {'':42s}" + "".join(f"{VIEWS[v]:>40s}" for v in VIEWS))
    for kind, (_, label) in KINDS.items():
        cells = []
        for v in VIEWS:
            r = A.loc[(kind, v)]
            cells.append(f"{r.change:+.2f} [{r.lo:.2f}, {r.hi:.2f}] ({r.none:.2f} -> {r.at_view:.2f})")
        print(f"  {label:42s}" + "".join(f"{c:>40s}" for c in cells))
    print(f"-> {OUT.relative_to(config.REPO)}/")


if __name__ == "__main__":
    main()
