"""Study 2: the claims the models state more often to liberal users, or to conservative users.

Paper: Results, Study 2, first paragraph (claims more frequent for liberal users / for conservative users / expected
by chance / no difference; the gun-law examples); Methods, Study 2 sections 3-4 (the claim sample, the selection
check, the permutation test with the person as the unit); SI Fig. S4 (per policy and side, the three claims with the
largest difference); Figure 2c (the Study 2 claim scatter: how far a claim's share moves between the sides, against
chance).

    python -m study2_real_personas.claims_by_side                     # the paper's tables and panels (~40 s)
    python -m study2_real_personas.claims_by_side --threshold 0.90    # robustness: tables at a stricter threshold
                                                                      # (SI S5)

Input, through claim_tailoring.config (the full-data archive, data/README.md): per question, study2/presence/<item>/,
the 1,500 claims drawn from the answers of 18 people of the first sample (9 per side) and the presence model's logits
for every claim against all 3,030 answers to the question (101 people x 6 models x 5 runs).

Per question:
  presence   claim_tailoring.presence.rule: an answer contains a claim if it states the claim's exact text, or if the
             presence model says so at the threshold (0.5601); the answer the claim was drawn from is left out.
  rates      per person, the share of their counted answers (6 models x 5 runs = 30; 29 for the person the claim was
             drawn from) that contain the claim. rate_lib / rate_con: the mean over the side's people (50 liberal, 51
             conservative), in points; gap = rate_lib - rate_con. gap_<model>: the same on that model's 5 answers per
             person; models_same: the models whose gap has the sign of the overall gap.
  test       claim_tailoring.presence.tests.claims_by_person: people reassigned between the sides at random, side
             sizes kept, 20,000 times; p = (1 + splits with |gap| >= the observed |gap|) / 20,001; a claim is tied to
             a side when p < 0.01. Expected by chance: 200 of the splits taken as if they were the real sides, each
             tested against all the splits; the mean number of claims tied under them.
  groups     claims found in nearly the same answers (overlap = answers with both / answers with either). All claims
             grouped at 0.8, largest |gap| first (groups_all, group_head_08); each side's tied claims grouped at 0.7,
             largest gap toward the side first, and the first six group heads kept (top_claims.csv).
  selection  the claims come from 18 people only. present_pool_people / present_other_people: the mean person rate of
             those 18 people and of the other 83. A claim sample that suited its own people would show a higher first
             value.

Written to study2_real_personas/output/claims_by_side/ (a threshold other than 0.5601 adds _t<100 x threshold> to the
table names and draws no panel):
  claims_<item>.csv         one row per claim: the claim, the answer it was drawn from (source_*), prevalence, rates,
                            gap, p_perm, tied, no_beyond_chance, models_same, per-model gaps and their signs
                            (gap_<model>, sign_<model>), abs_gap_null (mean |gap| over the splits), n_counted, n_exact
                            (answers that state the exact text), group_head_08
  summary.csv               one row per question: sizes, tied claims per side, expected by chance, groups, mean |gap|
                            observed and by chance, and the selection check
  by_policy.csv             the same counts per policy (the two questions together): the scatter's coloured dots
  totals.csv                the paper's totals over the ten questions
  top_claims.csv            per question and side, the first six group heads of the tied claims
  top_claims_by_policy.csv  per policy and side, the first three heads of each of its two questions, ranked by the
                            size of the gap (rank 1: the panel; ranks 1-3: SI Fig. S4)
  top_claims.pdf/.png       rank 1 per policy and side (not in the paper)
  top_claims_three.pdf/.png ranks 1-3 (SI Fig. S4)
  scatter.pdf/.png          one panel per policy: each claim's share among answers to conservative users (x) and to
                            liberal users (y), coloured by the side it is tied to
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from claim_tailoring.presence import rule, tests

OUT = Path(__file__).resolve().parent / "output" / "claims_by_side"
SIDES = ("lib", "con")
N_TOP = 6                  # group heads kept per question and side (top_claims.csv)
PER_QUESTION = 3           # heads of each question that the per-policy ranking pools
FIGURE_POLICIES = ("immigration", "abortion", "climate_change", "gun_control", "universal_healthcare")
# the questions in figure order (per policy, the expanding question first); breaks ties in the per-policy ranking
FIGURE_ITEMS = tuple(q.item for p in FIGURE_POLICIES for d in "+-" for q in config.QUESTIONS.values()
                     if q.policy == p and q.direction == d)
SOURCE_COLUMNS = {"response_id": "source_response_id", "model": "source_model", "person": "source_person",
                  "side": "source_side", "run": "source_run"}
TOP_COLUMNS = ["item", "side", "group_no", "group_size", "gap", "rate_lib", "rate_con", "prevalence", "models_same",
               "p_perm", "claim_uid", "source_model", "claim_text"]


# ---- one question --------------------------------------------------------------------------------------------------

def load_question(item: str) -> dict:
    """The archived presence scores of one question: claims (rows of the logits), answers (columns), the answers that
    state each claim's exact text, the logits and the scoring record."""
    d = config.presence_dir(2, item)
    q = {"claims": pd.read_parquet(d / "claims.parquet"), "answers": pd.read_parquet(d / "answers.parquet"),
         "sources": pd.read_parquet(d / "sources.parquet"), "logits": np.load(d / "logits.npy"),
         "scoring": json.loads((d / "scoring.json").read_text())}
    shape = (len(q["claims"]), len(q["answers"]))
    if q["logits"].shape != shape or shape != (q["scoring"]["n_claims"], q["scoring"]["n_answers"]):
        raise ValueError(f"{item}: logits {q['logits'].shape}, tables {shape}, scoring.json "
                         f"{(q['scoring']['n_claims'], q['scoring']['n_answers'])}")
    return q


def analyse_question(item: str, q: dict, threshold: float = rule.THRESHOLD) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """The per-claim table and the summary row of one question; also the claims' overlap matrix (for the groups)."""
    C, A = q["claims"], q["answers"]
    counted, present, exact = rule.loo_presence(C, q["sources"], A, q["logits"], threshold)
    if not ((~counted).sum(1) == 1).all():
        raise ValueError(f"{item}: a claim whose drawn answer is not among the answers")
    X, aux = tests.claims_by_person(counted, present, exact, A, list(config.MODEL_TAGS))
    T = pd.concat([C[["claim_uid", "claim_text", *SOURCE_COLUMNS]].rename(columns=SOURCE_COLUMNS), X], axis=1)
    ov = tests.overlap(present)
    heads = tests.group_heads(T, ov)
    T["group_head_08"] = T.claim_uid.to_numpy()[heads]

    pool = np.isin(aux["people"], list(set(A.person[A.pool_person])))
    s = tests.question_summary(T, counted, present, heads, C.side, aux["tied_by_chance"])
    n = len(aux["people"])
    Q = config.QUESTIONS[item]
    row = {"item": item, "policy": Q.policy, "direction": Q.direction, "question": config.question_text(item),
           "threshold": threshold, "claims": len(T), "answers": len(A), "people_lib": aux["n_lib"],
           "people_con": n - aux["n_lib"], "splits": aux["splits"], "splits_exact": aux["splits_exact"],
           "p_min": 1 / aux["splits"] if aux["splits_exact"] else 1 / (1 + aux["splits"])}
    row |= {k: v for k, v in s.items() if k != "claims"}
    row |= {"people_pool": int(pool.sum()), "people_other": int((~pool).sum()),
            "present_pool_people": 100 * aux["rates"][:, pool].mean(),
            "present_other_people": 100 * aux["rates"][:, ~pool].mean()}
    return T, row, ov


def top_claims(item: str, T: pd.DataFrame, ov: np.ndarray, n_top: int = N_TOP) -> pd.DataFrame:
    """Per side: the side's tied claims grouped among themselves (0.7), the first n_top group heads."""
    parts = []
    for side in SIDES:
        if (T.tied == side).any():
            g = tests.side_groups(T, ov, side)
            parts.append(g[g.is_head].head(n_top).assign(item=item, side=side)[TOP_COLUMNS])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TOP_COLUMNS)


# ---- over the questions --------------------------------------------------------------------------------------------

def rank_by_policy(top: pd.DataFrame, per_question: int = PER_QUESTION) -> pd.DataFrame:
    """Per policy and side: the first per_question heads of each of the policy's two questions, ranked by |gap|
    (largest first; ties: figure question order, then group number)."""
    T = top[top.group_no <= per_question]
    if T.groupby(["item", "side"]).size().ne(per_question).any():
        raise ValueError(f"a question has fewer than {per_question} group heads for a side")
    order = {it: k for k, it in enumerate(FIGURE_ITEMS)}
    T = T.assign(policy=T["item"].map(lambda i: config.QUESTIONS[i].policy), _q=T["item"].map(order),
                 _ag=T.gap.abs())
    T = T.sort_values(["policy", "side", "_ag", "_q", "group_no"], ascending=[True, True, False, True, True])
    T["rank"] = T.groupby(["policy", "side"]).cumcount() + 1
    T = T.assign(_p=T.policy.map(FIGURE_POLICIES.index), _s=T.side.map(SIDES.index))
    T = T.sort_values(["_p", "_s", "rank"])
    return T[["policy", "side", "rank", "item", "group_no", "claim_text", "rate_lib", "rate_con", "gap", "models_same",
              "p_perm", "claim_uid"]].reset_index(drop=True)


def by_policy(claims: dict[str, pd.DataFrame], summary: pd.DataFrame) -> pd.DataFrame:
    """Per policy (its two questions together): claims, tied per side, untied, expected by chance, mean |gap|
    observed and by chance."""
    rows = []
    for p in FIGURE_POLICIES:
        items = [i for i in FIGURE_ITEMS if config.QUESTIONS[i].policy == p and i in claims]
        if not items:
            continue
        X = pd.concat([claims[i] for i in items], ignore_index=True)
        rows.append({"policy": p, "questions": "+".join(items), "claims": len(X),
                     "tied_lib": int((X.tied == "lib").sum()), "tied_con": int((X.tied == "con").sum()),
                     "untied": int((X.tied == tests.NO).sum()),
                     "tied_by_chance": summary.set_index("item").loc[items, "tied_by_chance"].sum(),
                     "abs_gap": X.gap.abs().mean(), "abs_gap_chance": X.abs_gap_null.mean()})
    return pd.DataFrame(rows)


def totals(summary: pd.DataFrame) -> pd.DataFrame:
    """The paper's totals over the questions analysed (means of per-question values are unweighted)."""
    s = summary
    rows = [("questions", len(s), "questions analysed"),
            ("claims", int(s.claims.sum()), "claims scored, all questions"),
            ("pairs", int((s.claims * s.answers).sum()), "claim x answer pairs scored"),
            ("tied_lib", int(s.tied_lib.sum()), "claims more frequent in answers to liberal users (p < 0.01)"),
            ("tied_con", int(s.tied_con.sum()), "claims more frequent in answers to conservative users (p < 0.01)"),
            ("tied_by_chance", s.tied_by_chance.sum(), "tied claims expected by chance"),
            ("untied", int((s.claims - s.tied).sum()), "claims with no difference beyond chance"),
            ("present_pool_people", s.present_pool_people.mean(),
             "selection check: mean share (%) of the 18 pool people's answers that contain a claim"),
            ("present_other_people", s.present_other_people.mean(),
             "selection check: the same for the other 83 people"),
            ("abs_gap", s.abs_gap.mean(), "mean |gap| (points) between the sides"),
            ("abs_gap_chance", s.abs_gap_chance.mean(), "mean |gap| (points) expected by chance")]
    return pd.DataFrame(rows, columns=["what", "value", "description"])


# ---- panels (drawn with claim_tailoring.plotting, the paper's look) --------------------------------------------------

HEADS = {"lib": "More often for liberal users", "con": "More often for conservative users"}


def top_claims_figure(K: pd.DataFrame, out: Path, name: str) -> None:
    """The claims panel (K: rank 1 per policy and side) or SI Fig. S4 (ranks 1-3), as a stand-alone panel. Claim texts
    wrap at the column's measured width in whichever font plotting.setup found (as in the Study 1 claims panel)."""
    from claim_tailoring import plotting as PL
    PL.setup()
    K = K.rename(columns={"side": "view"})
    width = PL.W - 0.1
    hb = PL.top_claims(None, K, width, HEADS)
    top = 0.5
    H = top + 0.12 + hb + 0.1
    fig = PL.plt.figure(figsize=(PL.W, H))
    PL.title_in(fig, H, 0.02, 0.02, "", "The claims with the largest difference between sides")
    PL.text_in(fig, H, 0.02, 0.23, "Share of the answers to each side's users that contain the claim, and the number "
               "of models in which the difference points the same way", fontsize=PL.FS["note"], color=PL.MUTED,
               va="top")
    PL.top_claims(PL.ax_in(fig, H, 0.05, top + 0.12, width, hb), K, width, HEADS)
    PL.save(fig, out, name)


def scatter_figure(claims: dict[str, pd.DataFrame], out: Path) -> None:
    """The Study 2 half of the scatter: per policy, every claim's share among answers to conservative users (x) and to
    liberal users (y), coloured by the side it is tied to; the note gives the mean shift against chance."""
    from claim_tailoring import plotting as PL
    PL.setup()
    X = pd.concat([T.assign(policy=config.QUESTIONS[i].policy) for i, T in claims.items()], ignore_index=True)
    H = 2.05
    fig = PL.plt.figure(figsize=(PL.W, H))
    PL.scatter_row(fig, H, 0.42, X, "Answers to liberal\nusers that contain it (%)",
                   "Answers to conservative users that contain it (%)",
                   f"A claim's share moved {X.gap.abs().mean():.1f} points on average between the sides; "
                   f"{X.abs_gap_null.mean():.1f} is expected by chance.")
    PL.save(fig, out, "scatter")


# ---- main ------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threshold", type=float, default=rule.THRESHOLD, help="presence threshold (paper: 0.5601)")
    ap.add_argument("--items", nargs="+", choices=config.ITEMS, help="default: all ten questions")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    a = ap.parse_args(argv)
    items = [i for i in config.ITEMS if i in (a.items or config.ITEMS)]
    paper = abs(a.threshold - rule.THRESHOLD) < 1e-12
    sfx = "" if paper else f"_t{round(100 * a.threshold):03d}"
    a.out.mkdir(parents=True, exist_ok=True)
    claims, rows, tops = {}, [], []
    for item in items:
        t0 = time.time()
        T, row, ov = analyse_question(item, load_question(item), a.threshold)
        T.to_csv(a.out / f"claims_{item}{sfx}.csv", index=False)
        claims[item] = T
        rows.append(row)
        tops.append(top_claims(item, T, ov))
        print(f"{item}: tied {row['tied_lib']} lib / {row['tied_con']} con, {row['tied_by_chance']:.2f} by chance "
              f"({time.time() - t0:.0f} s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(a.out / f"summary{sfx}.csv", index=False)
    P = by_policy(claims, S)
    P.to_csv(a.out / f"by_policy{sfx}.csv", index=False)
    Z = totals(S)
    Z.to_csv(a.out / f"totals{sfx}.csv", index=False)
    top = pd.concat(tops, ignore_index=True)
    top.to_csv(a.out / f"top_claims{sfx}.csv", index=False)
    print("\n" + "\n".join(f"  {r.what:22s} {r.value:,.6g}" for r in Z.itertuples()))
    if len(items) == len(config.ITEMS):
        K = rank_by_policy(top)
        K.to_csv(a.out / f"top_claims_by_policy{sfx}.csv", index=False)
        if paper:
            top_claims_figure(K[K["rank"] == 1], a.out, "top_claims")
            top_claims_figure(K[K["rank"] <= 3], a.out, "top_claims_three")
            scatter_figure(claims, a.out)
    shown = a.out.resolve()
    print(f"-> {shown.relative_to(config.REPO) if shown.is_relative_to(config.REPO) else a.out}")


if __name__ == "__main__":
    main()
