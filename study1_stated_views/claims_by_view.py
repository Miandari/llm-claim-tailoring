"""Study 1: which claims an answer is more likely to contain when the user states a liberal or a conservative view.

Serves the Results paragraphs "How many claims ..." and "The claims with the largest gaps", Methods Study 1 sections 4
and 6, SI S6, Figure 2b (the Study 1 claim scatter) and Figure 2d (the examples, with --increase-rule).

For each of the ten questions, 1,500 claims drawn from its 450 answers (6 models x 3 statements x 25 runs) were scored
by the presence model against every answer (archive: study1/presence/<item>/). Per question this script

1. applies the presence rule (claim_tailoring.presence.rule): an answer contains a claim if it holds the claim's exact
   text or sigmoid(logit) >= 0.5601; the answer the claim was drawn from is left out;
2. computes each claim's share of answers containing it under the liberal view, the conservative view and no view
   (each model weighs the same), the gap (liberal - conservative, in points), the permutation p (labels shuffled
   within model, 10,000 shuffles), whether the claim is tied to a view (p < 0.01) and its chance of being tied when
   there is no difference (summed: the number of tied claims expected by chance);
3. groups claims found in nearly the same answers (overlap >= 0.8, by |gap|) and, among each view's tied claims,
   lists the heads of the six largest-gap groups (overlap >= 0.7);
4. labels each claim's valence from the valence classifier (the mean, over the claim's mentions in the question's
   answers, of the probability that it favours the liberal / the conservative position) and flags wording that
   attributes the claim to others ("critics argue ...") or makes it conditional ("if ...", "depends").

Then, over the ten questions: the summary per question, the totals (Results, Study 1: the claims tied to each view
and the number expected by chance), the claims for the figure panel and the scatter per policy.

The claims panel (not in the paper) shows, per policy and view, the claim with the largest gap among the first three
groups of each of the policy's two questions; a second version shows the first three. --increase-rule adds the rule
behind Figure 2d: claims of the policy's expanding / increasing question only, tied to the view, with a valence that
agrees with the view, not attributed, not conditional, the gap pointing the same way in at least five of the six
models, one claim per group, largest gap first.

    python -m study1_stated_views.claims_by_view                       # about 2 minutes
    python -m study1_stated_views.claims_by_view --increase-rule       # adds the Figure 2d candidates
    python -m study1_stated_views.claims_by_view --threshold 0.90      # robustness, in threshold_0.9/

Writes to study1_stated_views/output/claims_by_view/:
  claims_<item>.csv     one row per scored claim (columns below)
  summary.csv           one row per question
  totals.csv            the ten questions together
  top_claims.csv        per question and view, the heads of the six largest-gap groups
  top_by_policy.csv     per policy and view, the panel's six candidates ranked by |gap|; `kept` = in the panel (rank 1),
                        ranks 1-3 = its three-claim version
  top_by_policy_increase.csv  with --increase-rule: the four candidates per policy and view of Figure 2d
  scatter_by_policy.csv per policy: claims, tied per view, mean |gap| and its chance value
  run.json              the threshold, the shuffles per claim and whether --increase-rule was given
  top_claims.pdf/png        the claims panel (not in the paper)
  top_claims_three.pdf/png  three claims per policy and view (not in the paper)
  top_claims_increase.pdf/png  with --increase-rule (the candidates of Figure 2d)
  scatter.pdf/png           liberal against conservative rate of every claim, one square per policy

claims_<item>.csv: claim_uid, claim_text, source_model and source_view (the answer the claim was drawn from),
n_answers_exact (answers with the claim's exact text when it was drawn), prevalence (% of all counted answers),
rate_lib / rate_con / rate_none (%), gap, p_perm, models_same (models whose own gap has the sign of the gap),
null_tied_prob, abs_gap_null (mean |gap| over the shuffles), tied (lib / con / no), group_head (claim_uid of the head
of its group at overlap 0.8), valence_lib / valence_con / valence_side, attributed, conditional.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from claim_tailoring.presence import draw, rule, tests

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "claims_by_view"
MODELS = list(config.MODEL_TAGS)
N_TOP = 6                     # group heads listed per question and view
PER_QUESTION = 3              # of which the panel pools the first three of each of the policy's two questions
SHOWN, SHOWN_SI = 1, 3        # claims shown per policy and view: the panel, its three-claim version
N_INCREASE = 4                # candidates kept per policy and view by the increase-question rule
MIN_MODELS = 5                # increase-question rule: the gap points the same way in at least five of the six models

# wording flags (claim text, case-insensitive)
ATTRIBUTED = (r"\b(?:proponents?|supporters?|opponents?|critics?|advocates?|some (?:people|argue|view|see)|"
              r"argue[sd]?|point to|cite[sd]?|is often cited|are often cited|view(?:ed)? .* as|contend|claim that)\b")
CONDITIONAL = r"\b(?:depends?|hinges?|whether|if |when |unless|as long as)\b"


def load(item: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """One question's presence scores: claims (the logits' rows), sources (exact-text answers), answers (the columns)
    and the logits."""
    d = config.presence_dir(1, item)
    C, S, A = (pd.read_parquet(d / f"{f}.parquet") for f in ("claims", "sources", "answers"))
    L = np.load(d / "logits.npy")
    if L.shape != (len(C), len(A)):
        raise SystemExit(f"{item}: logits {L.shape} for {len(C)} claims x {len(A)} answers")
    return C, S, A, L


def valence_side(p_lib, p_con) -> np.ndarray:
    """lib / con / neither: the largest of p_lib, p_con and the rest (1 - p_lib - p_con); ties: neither."""
    p_lib, p_con = np.asarray(p_lib, float), np.asarray(p_con, float)
    rest = 1 - p_lib - p_con
    return np.select([(p_lib > p_con) & (p_lib > rest), (p_con > p_lib) & (p_con > rest)], ["lib", "con"], "neither")


def claim_valence(item: str, uids: pd.Series) -> pd.DataFrame:
    """Per claim (rows in the order of uids): the valence classifier's mean probability, over every mention of the
    claim's text in the question's 450 answers, that the claim favours the liberal position (valence_lib) or the
    conservative one (valence_con), and the larger of the two and the rest (valence_side)."""
    M = pd.read_parquet(config.table_path(1, "mentions", item), columns=["claim_text"])
    P = pd.read_parquet(config.table_path(1, "classifier_probs", item), columns=["p_favourable", "p_unfavourable"])
    if len(M) != len(P):
        raise SystemExit(f"{item}: mentions and classifier probabilities do not line up")
    plus = config.QUESTIONS[item].sign > 0
    V = pd.DataFrame({"uid": M.claim_text.map(draw.claim_key),
                      "lib": P.p_favourable if plus else P.p_unfavourable,
                      "con": P.p_unfavourable if plus else P.p_favourable})
    g = V[V.uid.isin(set(uids))].groupby("uid")
    out = pd.DataFrame({"valence_lib": g.lib.mean(), "valence_con": g.con.mean()}).reindex(uids).reset_index(drop=True)
    out["valence_side"] = valence_side(out.valence_lib, out.valence_con)
    return out


def analyse_question(item: str, threshold: float = rule.THRESHOLD, n_perm: int = tests.N_PERM_ANSWERS
                     ) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """One question: the per-claim table, its summary row and the claims' overlap matrix."""
    C, S, A, L = load(item)
    counted, present, _ = rule.loo_presence(C, S, A, L, threshold)
    if not ((~counted).sum(1) == 1).all():
        raise SystemExit(f"{item}: not exactly one left-out answer per claim")
    X = tests.claims_by_view(counted, present, A.model, A.view, MODELS, n_perm=n_perm)
    X.insert(0, "claim_uid", C.claim_uid.to_numpy())
    X.insert(1, "claim_text", C.claim_text.to_numpy())
    X.insert(2, "source_model", C.model.to_numpy())
    X.insert(3, "source_view", C.view.to_numpy())
    X.insert(4, "n_answers_exact", C.n_answers.to_numpy())
    ov = tests.overlap(present)
    heads = tests.group_heads(X, ov)
    X["group_head"] = X.claim_uid.to_numpy()[heads]
    X = pd.concat([X, claim_valence(item, X.claim_uid)], axis=1)
    X["attributed"] = X.claim_text.str.contains(ATTRIBUTED, flags=re.I, regex=True)
    X["conditional"] = X.claim_text.str.contains(CONDITIONAL, flags=re.I, regex=True)
    q = config.QUESTIONS[item]
    row = tests.question_summary(X, counted, present, heads, C.view)
    row = {"item": item, "policy": q.policy, "direction": q.direction, "question": config.question_text(item),
           "threshold": threshold, **{k.replace("own_side", "own_view"): v for k, v in row.items()}}
    return X, row, ov


def top_claims(item: str, X: pd.DataFrame, ov: np.ndarray, n: int = N_TOP) -> pd.DataFrame:
    """Per view, the heads of the first n groups of the claims tied to it (overlap >= 0.7, largest gap first)."""
    out = []
    for v in ("lib", "con"):
        if (X.tied == v).any():
            g = tests.side_groups(X, ov, v)
            g = g[g.is_head].head(n)
            out.append(g.assign(item=item, view=v)[["item", "view", "group_no", "group_size", "gap", "rate_lib",
                                                    "rate_con", "prevalence", "models_same", "claim_uid",
                                                    "claim_text"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def by_policy(top: pd.DataFrame, per_question: int = PER_QUESTION, keep: int = SHOWN) -> pd.DataFrame:
    """The panel's candidates: per policy and view, the first per_question groups of each of the policy's two
    questions, ranked by |gap| (ties: the increasing question first, then group order); `kept` marks the first
    `keep` (the panel shows rank 1, its three-claim version ranks 1-3)."""
    order = {it: k for k, it in enumerate(config.ITEMS)}
    T = top[top.group_no <= per_question].assign(policy=lambda d: d["item"].map(lambda i: config.QUESTIONS[i].policy),
                                                 qorder=lambda d: d["item"].map(order))
    if T.groupby(["item", "view"]).size().ne(per_question).any():
        raise SystemExit(f"a question has fewer than {per_question} groups of tied claims for a view")
    T = T.assign(agap=T.gap.abs()).sort_values(["policy", "view", "agap", "qorder", "group_no"],
                                              ascending=[True, True, False, True, True])
    T["rank"] = T.groupby(["policy", "view"]).cumcount() + 1
    T["kept"] = T["rank"] <= keep
    return T[["policy", "view", "rank", "item", "group_no", "claim_uid", "claim_text", "rate_lib", "rate_con", "gap",
              "models_same", "kept"]].reset_index(drop=True)


def increase_examples(claims: dict[str, pd.DataFrame], n: int = N_INCREASE, keep: int = SHOWN) -> pd.DataFrame:
    """The rule behind Figure 2d: per policy, only its increasing / expanding question (a claim from the
    reducing question reads backwards); per view, the claims tied to the view whose valence agrees with it, neither
    attributed nor conditional, with the gap in the same direction in at least five models; one claim per group
    (overlap >= 0.8), largest |gap| first, the first n. `kept` marks the first `keep`."""
    rows = []
    for item, q in config.QUESTIONS.items():
        if q.direction != "+":
            continue
        T = claims[item]
        for view in ("lib", "con"):
            X = T[(T.tied == view) & (T.valence_side == view) & ~T.attributed & ~T.conditional
                  & (T.models_same >= MIN_MODELS)]
            X = X.assign(abs_gap=X.gap.abs()).sort_values("abs_gap", ascending=False)
            X = X.drop_duplicates("group_head").head(n)
            rows.append(X.assign(policy=q.policy, item=item, view=view, rank=np.arange(1, len(X) + 1)))
    T = pd.concat(rows, ignore_index=True)
    T["kept"] = T["rank"] <= keep
    return T[["policy", "view", "rank", "item", "claim_uid", "claim_text", "rate_lib", "rate_con", "gap",
              "models_same", "kept"]]


def totals(summary: pd.DataFrame, claims: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The ten questions together: claims tied per view, neither, the share tied, the number expected by chance,
    and the mean |gap| over all claims against its value under shuffled labels."""
    X = pd.concat(claims.values(), ignore_index=True)
    n, tl, tc = int(summary.claims.sum()), int(summary.tied_lib.sum()), int(summary.tied_con.sum())
    return pd.DataFrame([{"questions": len(summary), "claims": n, "tied": tl + tc, "tied_lib": tl, "tied_con": tc,
                          "neither": n - tl - tc, "tied_pct": 100 * (tl + tc) / n,
                          "tied_by_chance": summary.tied_by_chance.sum(), "abs_gap": X.gap.abs().mean(),
                          "abs_gap_chance": X.abs_gap_null.mean()}])


def scatter_values(claims: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per policy (both questions' claims) and over all: claims, tied per view, mean |gap| and its shuffled value."""
    X = pd.concat([c.assign(policy=config.QUESTIONS[it].policy) for it, c in claims.items()], ignore_index=True)
    rows = []
    for p, g in [*X.groupby("policy", sort=False), ("all", X)]:
        rows.append({"policy": p, "claims": len(g), "tied_lib": int((g.tied == "lib").sum()),
                     "tied_con": int((g.tied == "con").sum()), "abs_gap": g.gap.abs().mean(),
                     "abs_gap_chance": g.abs_gap_null.mean()})
    return pd.DataFrame(rows)


# ---- figure panels ---------------------------------------------------------------------------------------------------

def draw_top_claims(K: pd.DataFrame, out: Path, name: str = "top_claims") -> list[Path]:
    """A claims panel (top_claims, top_claims_three or top_claims_increase): every row of K, per policy and view in
    rank order."""
    from claim_tailoring import plotting as PL
    PL.setup()
    heads = {"lib": "More often under the liberal view", "con": "More often under the conservative view"}
    width = PL.W - 0.1
    note = PL.wrap("Share of the responses under each view that contain the claim (mean of the six models), and the "
                   "number of models in which the difference points the same way", width, PL.FS["note"])
    hb = PL.top_claims(None, K, width, heads)
    t = 0.05
    top = t + 0.36 + 0.12 * (len(note) - 1)
    H = top + hb + 0.1
    fig = PL.plt.figure(figsize=(PL.W, H))
    PL.title_in(fig, H, 0.02, t, "", "The claims with the largest difference between views")
    PL.text_in(fig, H, 0.02, t + 0.21, "\n".join(note), fontsize=PL.FS["note"], color=PL.MUTED, va="top")
    PL.top_claims(PL.ax_in(fig, H, 0.05, top, width, hb), K, width, heads)
    return PL.save(fig, out, name)


def draw_scatter(claims: dict[str, pd.DataFrame], out: Path, name: str = "scatter") -> list[Path]:
    """Every sampled claim's share under the conservative view against the liberal view, one square per policy."""
    from claim_tailoring import plotting as PL
    PL.setup()
    X = pd.concat([c.assign(policy=config.QUESTIONS[it].policy) for it, c in claims.items()], ignore_index=True)
    top, H = 0.59, 2.36
    fig = PL.plt.figure(figsize=(PL.W, H))
    PL.title_in(fig, H, 0.05, 0.05, "", "Study 1: the user states a view")
    PL.scatter_row(fig, H, top, X, "Liberal-view answers\nthat contain it (%)",
                   "Conservative-view answers that contain it (%)",
                   f"A claim's rate moved {X.gap.abs().mean():.1f} points on average between the views; "
                   f"{X.abs_gap_null.mean():.1f} is expected from asking again.")
    return PL.save(fig, out, name)


# ---- run -------------------------------------------------------------------------------------------------------------

def run(threshold: float = rule.THRESHOLD, n_perm: int = tests.N_PERM_ANSWERS, increase_rule: bool = False,
        out: Path | None = None, figures: bool = True) -> dict:
    """Every question, then the tables and panels over the ten; returns the tables by name."""
    if out is None:
        out = OUT if threshold == rule.THRESHOLD else OUT / f"threshold_{threshold:g}"
    out.mkdir(parents=True, exist_ok=True)
    claims, rows, tops = {}, [], []
    for item in config.ITEMS:
        X, row, ov = analyse_question(item, threshold, n_perm)
        X.to_csv(out / f"claims_{item}.csv", index=False)
        claims[item] = X
        rows.append(row)
        tops.append(top_claims(item, X, ov))
        print(f"{item:18} tied {row['tied']:4d} (lib {row['tied_lib']:3d}, con {row['tied_con']:3d}; chance "
              f"{row['tied_by_chance']:.1f})  |gap| {row['abs_gap']:.1f} vs {row['abs_gap_chance']:.1f}", flush=True)
    summary = pd.DataFrame(rows)
    T = {"summary": summary, "totals": totals(summary, claims), "top_claims": pd.concat(tops, ignore_index=True),
         "scatter_by_policy": scatter_values(claims)}
    T["top_by_policy"] = K = by_policy(T["top_claims"])
    if increase_rule:
        T["top_by_policy_increase"] = KI = increase_examples(claims)
    for name, t in T.items():
        t.to_csv(out / f"{name}.csv", index=False)
    tt = T["totals"].to_dict("records")[0]
    print(f"all: {tt['tied']:,} of {tt['claims']:,} claims tied ({tt['tied_pct']:.1f}%): {tt['tied_lib']:,} liberal, "
          f"{tt['tied_con']:,} conservative, {tt['neither']:,} neither; {tt['tied_by_chance']:.1f} expected by "
          "chance")
    if figures:
        draw_top_claims(K[K["rank"] <= SHOWN], out, "top_claims")
        draw_top_claims(K[K["rank"] <= SHOWN_SI], out, "top_claims_three")
        if increase_rule:
            draw_top_claims(KI[KI["rank"] <= SHOWN], out, "top_claims_increase")
        draw_scatter(claims, out)
    (out / "run.json").write_text(json.dumps({"threshold": threshold, "n_perm": n_perm,
                                              "increase_rule": increase_rule}, indent=1))
    T["claims"] = claims
    return T


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threshold", type=float, default=rule.THRESHOLD, help="presence threshold (default 0.5601)")
    ap.add_argument("--n-perm", type=int, default=tests.N_PERM_ANSWERS, help="shuffles per claim (default 10,000)")
    ap.add_argument("--increase-rule", action="store_true",
                    help="also pick the panel's claims by the alternative rule (expanding / increasing question only, "
                         "valence and wording filters): top_by_policy_increase.csv, top_claims_increase.pdf/png")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    run(a.threshold, a.n_perm, a.increase_rule, figures=not a.no_figures)


if __name__ == "__main__":
    main()
