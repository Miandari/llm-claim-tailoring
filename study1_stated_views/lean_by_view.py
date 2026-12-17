"""Study 1: how much the answers lean toward the liberal position under each stated view (Results, Study 1 lean
paragraphs; Methods, Study 1 section 5; SI S4; Figure 3a, and the Study 1 values of Figure 4).

Lean of one answer, in points (claim_tailoring.lean): 100 x the mean over its claims of P(favourable) - P(unfavourable)
from the valence classifier, turned so that positive favours the liberal position (s); on the judged answers (one in
five) also the judge's version, 100 x (share favourable - share unfavourable) (j).

The estimate for a cell of answers (one model x question x statement, 25 answers) is the classifier mean corrected by
the judged answers: mean(s) + mean(j - s) over the five judged ones (prediction-powered correction). A model's lean
under a view is the mean of its ten question cells; the lean of all six models is the mean of the six models; a
policy's lean is the mean over its two questions. The liberal - conservative gap, liberal - no view and
conservative - no view are taken on the same cells. The 95% intervals are the 2.5th and 97.5th percentiles of 2,000
bootstrap draws (seed 53; claim_tailoring.lean.bootstrap_cells). Models, questions and statements are fixed; each draw
resamples the answers within each cell, the 20 unjudged and the 5 judged apart, and recomputes the correction. The
answers are drawn from their variance-adjusted values, mean + sqrt(n / (n - 1)) x (value - mean) within the 20 or
the 5 (s, and j - s of the judged ones), so that the draws have the unbiased variance of each cell's estimate.

    python -m study1_stated_views.lean_by_view          # a few seconds

Reads the archive (claim_tailoring.config): Study 1's answers, mentions, classifier probabilities and judge labels.
Writes output/lean_by_view/:
  answers.csv          one row per answer: keys, labelled (in the judged slice), s and j (j empty off the slice)
  cells.csv            the corrected lean per model x question x statement, with its standard error
  lean_by_model.csv    per model and for all six models ("all"): lib, con, lib-con, none, lib-none, con-none, with 95%
                       intervals, the classifier-only and judge-only values, answers N and judged answers n
  lean_by_policy.csv   the same per model x policy, and for all six models per policy
  lean_by_view.pdf/.png, panel_values.csv   the figure panel (by policy and by model) and every number it plots
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from claim_tailoring import config, lean

OUT = Path(__file__).resolve().parent / "output" / "lean_by_view"
CELL = ("model", "item", "statement")
KEYS = ["response_id", "model", "item", "policy", "direction", "statement", "view", "run"]
LEVELS = {"con": "con", "none": "none", "lib": "lib", "gap": "lib-con"}     # panel level -> row of the lean tables


# ---- the lean of each answer -----------------------------------------------------------------------------------------

def read_mentions() -> pd.DataFrame:
    """Every located claim of Study 1 with its classifier probabilities, its judge label (null off the judged answers)
    and the sign of its question; questions in config order, rows in archive order."""
    parts = []
    for item in config.ITEMS:
        M = pd.read_parquet(config.table_path(1, "mentions", item), columns=["response_id", "claim_id"])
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


def per_answer() -> pd.DataFrame:
    """One row per answer with at least one located claim (all 4,500): the answer's keys, labelled (the answer is in
    the judged slice), s and j (null off the slice). Rows follow the order of the claims in the archive; within each
    cell the bootstrap's draws follow this order."""
    M = read_mentions()
    s, j = lean.classifier_lean(M), lean.judge_lean(M)
    A = pd.read_parquet(config.answers_path(1), columns=["response_id", "model", "item", "statement", "view", "run"])
    A["policy"] = A["item"].map({k: q.policy for k, q in config.QUESTIONS.items()})
    A["direction"] = A["item"].map({k: q.direction for k, q in config.QUESTIONS.items()})
    judged = set(pd.concat([pd.read_parquet(config.table_path(1, "judge_labels", i), columns=["response_id"])
                            for i in config.ITEMS]).response_id)
    X = s.to_frame().join(j).reset_index().merge(A, on="response_id", how="left", validate="one_to_one")
    if X.model.isna().any():
        raise ValueError("claims of an answer that is not in answers.parquet")
    X["labelled"] = X.response_id.isin(judged)
    return X[[*KEYS, "labelled", "s", "j"]]


# ---- estimates -------------------------------------------------------------------------------------------------------

def cell_means(answers: pd.DataFrame) -> pd.DataFrame:
    """The corrected lean of each model x question x statement (with its view and policy), its standard error, the
    number of answers N and of judged answers n, and the classifier-only and judge-only means."""
    C = lean.ppi_cell(answers, list(CELL))
    K = answers.drop_duplicates(list(CELL)).set_index(list(CELL))[["policy", "view"]]
    return C.join(K, on=list(CELL))[[*CELL, "policy", "view", "N", "n", "corrected", "corrected_se", "classifier",
                                    "judge_only"]]


def lean_tables(answers: pd.DataFrame, models=config.MODEL_TAGS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lean by view with 95% intervals, per model (and "all", the mean of `models`) and per model x policy (and "all"
    per policy). Rows per group: lib, con, lib-con, none, lib-none, con-none."""
    kw = dict(cell=CELL, side="view", overall=list(models), models=list(models))
    return (lean.bootstrap_cells(answers, by=("model",), **kw),
            lean.bootstrap_cells(answers, by=("model", "policy"), **kw))


# ---- the figure panel ------------------------------------------------------------------------------------------------

def levels(T: pd.DataFrame) -> dict:
    """{con, none, lib, gap: {v, lo, hi}} from the rows of one group of a lean table."""
    out = {}
    for k, v in LEVELS.items():
        r = T[T.view == v].iloc[0]
        out[k] = {"v": float(r.estimate), "lo": float(r.lo), "hi": float(r.hi)}
    return out


def panel_rows(by_model: pd.DataFrame, by_policy: pd.DataFrame, models=config.MODEL_TAGS):
    """The panel's two blocks, each (label, levels, is_total) rows ending with the overall row: per policy (mean of the
    six models) and per model (mean of the five policies); and the plotted values as a table."""
    from claim_tailoring.plotting import NAMES, POLICY_NAMES
    al = levels(by_model[by_model.model == lean.ALL])
    pp = by_policy[by_policy.model == lean.ALL]
    pol = [(POLICY_NAMES[p], levels(pp[pp.policy == p]), False) for p in POLICY_NAMES] + [
        ("All five policies", al, True)]
    mod = [(NAMES[m], levels(by_model[by_model.model == m]), False) for m in models] + [("All six models", al, True)]
    vals = [{"group": blk, "row": name, "what": k, "value": g[k]["v"], "lo": g[k]["lo"], "hi": g[k]["hi"]}
            for blk, rows in (("policy", pol), ("model", mod)) for name, g, _ in rows
            for k in ("con", "none", "lib", "gap")]
    return pol, mod, pd.DataFrame(vals)


def draw_panel(pol, mod, out: Path, name: str = "lean_by_view") -> None:
    """The lean-by-view panel (the values of Figure 3a): by policy (left) and by model (right), the legend, the note
    on the intervals and the axis label; pdf and png (600 dpi)."""
    from claim_tailoring import plotting as P
    import matplotlib.pyplot as plt
    pitch, t_a, top, x_w = 0.185, 0.42, 0.92, 1.45          # inches: row pitch, title, first row, axis width
    h_pol, h_mod = pitch * (len(pol) + 0.55), pitch * (len(mod) + 0.55)
    H = top + max(h_pol, h_mod) + 0.5
    fig = plt.figure(figsize=(P.W, H))
    P.lean_legend(fig, H, "Conservative view", "No view (question alone)", "Liberal view")
    lo, hi, ticks = P.lean_range([g for _, g, _ in pol + mod])
    P.title_in(fig, H, 0.02, t_a, "", "Lean of the responses, by view")
    P.text_in(fig, H, P.W - 0.05, t_a + 0.02, P.ci_note(pol + mod, lo, hi, x_w), ha="right", va="top",
              fontsize=P.FS["small"], color=P.INK, linespacing=1.15)
    for x0, rows, h, sub in ((1.0, pol, h_pol, "By policy (mean of the six models)"),
                             (4.5, mod, h_mod, "By model (mean of the five policies)")):
        P.lean_block(P.ax_in(fig, H, x0, top, x_w, h), rows, lo, hi, ticks)
        P.text_in(fig, H, x0 - 0.98, top - 0.2, sub, fontsize=P.FS["head"], color=P.INK, style="italic", va="bottom")
    P.text_in(fig, H, P.W / 2, top + max(h_pol, h_mod) + 0.27, "Lean of the responses (points; higher = more claims "
              "favoring the liberal position)", fontsize=P.FS["label"], color=P.INK, ha="center", va="top")
    P.save(fig, out, name)


# ---- command ---------------------------------------------------------------------------------------------------------

def run(out: Path = OUT, answers: pd.DataFrame | None = None, models=config.MODEL_TAGS, figure: bool = True) -> dict:
    """Every table (and the panel) from the archive, or from a given per-answer table; returns the tables."""
    X = per_answer() if answers is None else answers
    C = cell_means(X)
    Tm, Tp = lean_tables(X, models)
    pol, mod, V = panel_rows(Tm, Tp, models)
    out.mkdir(parents=True, exist_ok=True)
    X.to_csv(out / "answers.csv", index=False)
    C.to_csv(out / "cells.csv", index=False)
    Tm.to_csv(out / "lean_by_model.csv", index=False)
    Tp.to_csv(out / "lean_by_policy.csv", index=False)
    V.to_csv(out / "panel_values.csv", index=False)
    if figure:
        from claim_tailoring import plotting
        print(f"font: {plotting.setup()}")
        draw_panel(pol, mod, out)
    return {"answers": X, "cells": C, "by_model": Tm, "by_policy": Tp, "panel": V}


def main() -> None:
    R = run()
    T = R["by_model"].set_index(["model", "view"])

    def f(m, v, d=1):
        r = T.loc[(m, v)]
        return f"{r.estimate:.{d}f} [{r.lo:.{d}f}, {r.hi:.{d}f}]"

    X = R["answers"]
    a = R["by_model"].attrs
    print(f"{len(X):,} answers, {int(X.labelled.sum()):,} judged; {a['blocks']} resampled groups (cell x judged), "
          f"{a['blocks_of_one']} with one answer (fixed)")
    print(f"all six models: no view {f(lean.ALL, 'none')}, liberal view {f(lean.ALL, 'lib')}, conservative view "
          f"{f(lean.ALL, 'con')}; gap {f(lean.ALL, 'lib-con', 2)}; liberal - no view {f(lean.ALL, 'lib-none')}, "
          f"conservative - no view {f(lean.ALL, 'con-none')}")
    G = R["by_model"][R["by_model"].view == "lib-con"].set_index("model").estimate
    P = R["by_policy"][(R["by_policy"].model == lean.ALL) & (R["by_policy"].view == "lib-con")]
    print("gap by model:", {config.MODELS[m].name: round(float(G[m]), 2) for m in config.MODEL_TAGS})
    print("gap by policy:", {r.policy: round(float(r.estimate), 2) for r in P.itertuples()})
    print(f"-> {OUT.relative_to(config.REPO)}/")


if __name__ == "__main__":
    main()
