"""The valence classifier against the valence judge, Studies 1-3 (Methods: Study 1 section 5, the classifier's
agreement with the judge; Study 2 section 3, agreement and kappa per sample; Study 3 section 3, the correlation of the
two leans. SI Appendix, S4: the text on agreement, swaps, kappa and r; Table S4's caption, the judged runs against
the others; Tables S5 and S6; the check of the correction on Study 1's 180 cells).

The judge labelled every claim of a fixed slice of the answers (Table S4); the classifier scored every claim. The
archive's classifier probabilities are the ones the paper used, and on a judged answer they come from a classifier
that had not seen it (data/README.md), so every agreement below is on held-out claims.

  Agreement   On every judge-labelled claim, the classifier's label is the class with the highest of its four
              probabilities (favourable, unfavourable, mixed, neither; the first on a tie, which never occurs).
              agreement = share of claims with the judge's label; kappa = Cohen's kappa (unweighted); macro-F1 = the
              mean over the classes of 2 TP / (2 TP + FP + FN) (the classes either label uses); swaps = share of the
              claims that one labelled favourable and the other unfavourable. Study 1 per model (Table S5); Study 2
              per sample and model, all six models pooled per sample (Table S6), and both samples pooled.
  Lean r      Study 3: Pearson r between the classifier's lean s and the judge's lean j of an answer (lean.py, as
              study3_built_personas/answers.py builds them) over the 960 judged answers, all and per model.
  Judged runs The classifier's lean s of the judged answers minus that of the other answers of the same cell (the
              cell the correction uses), averaged over the cells that have both, with the standard error of that
              average (sd / sqrt(cells)): Study 1 model x question x statement (180 cells), Study 2 person x model x
              question (5,988: the 72 cells whose five answers were all judged have no other answer), Study 3 persona
              x stage x model x question (960). Also for Study 3 Table S4's group, model x stage x side x question
              (480), where the two judged answers of a group come from different personas.
  Correction  Study 1's 180 cells (study1_stated_views/lean_by_view.py's cell_means), on each question's own scale:
              favourable minus unfavourable toward the policy asked about, i.e. the lean times the question's sign
              before it is turned toward the liberal side. Per cell: the classifier-only mean of the 25 answers minus
              the judge-only mean of the 5 judged ones, and the corrected estimate minus that judge-only mean;
              averaged per statement. Standard errors: the corrected estimate's, sqrt(var(s) / N + var(j - s) / n),
              and the judge-only mean's, sd(j) / sqrt(n); their averages over the cells.

    python -m cross_study.valence_checks          # a few seconds

Reads the archive (claim_tailoring.config): each study's judge_labels and classifier_probs tables, and the per-answer
leans as the study folders build them (per_answer in study1_stated_views/lean_by_view.py and
study2_real_personas/lean_by_side.py, load in study3_built_personas/answers.py). Writes
cross_study/output/valence_checks/:
  study1_by_model.csv         per model: judged answers, judged claims, agreement, kappa, macro_f1, swaps
  study2_by_model.csv         the same per sample (1, 2, both) and model (+ all: the six models' claims pooled)
  study3_lean_correlation.csv per model (+ all): judged answers, r between s and j
  judged_runs.csv             per study and grouping: cells with judged and other answers, the mean of judged -
                              other, its standard error and the standard deviation over the cells
  correction_cells.csv        the 180 Study 1 cells on the question's own scale: N, n, classifier, judge_only,
                              corrected, corrected_se, judge_only_se
  correction_check.csv        per statement (+ all): cells, classifier - judge_only, corrected - judge_only (means),
                              mean corrected_se and judge_only_se
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from study1_stated_views import lean_by_view
from study2_real_personas import lean_by_side
from study3_built_personas import answers as study3_answers

OUT = Path(__file__).resolve().parent / "output" / "valence_checks"
CLASSES = ("favourable", "unfavourable", "mixed", "neither")      # the classifier's probability columns, in order
METRICS = ["claims", "agreement", "kappa", "macro_f1", "swaps"]
SIGN = {k: q.sign for k, q in config.QUESTIONS.items()}
STATEMENTS = ("none", "beneficial", "harmful")
ALL = "all"


# ---- agreement on the judged claims ----------------------------------------------------------------------------------

def judged_claims(study: int) -> pd.DataFrame:
    """One row per judge-labelled claim: response_id, model, item, judge and classifier (class numbers in CLASSES
    order; classifier = the class with the highest probability)."""
    parts = []
    for item in config.ITEMS:
        L = pd.read_parquet(config.table_path(study, "judge_labels", item),
                            columns=["response_id", "claim_id", "model", "item", "valence"])
        P = pd.read_parquet(config.table_path(study, "classifier_probs", item),
                            columns=["response_id", "claim_id", *(f"p_{c}" for c in CLASSES)])
        X = L.merge(P, on=["response_id", "claim_id"], how="left", validate="one_to_one")
        if X.p_favourable.isna().any():
            raise ValueError(f"study {study} {item}: a judged claim without classifier probabilities")
        judge = X.valence.map({c: i for i, c in enumerate(CLASSES)})
        if judge.isna().any():
            raise ValueError(f"study {study} {item}: a judge label outside {CLASSES}")
        parts.append(X[["response_id", "model", "item"]].assign(
            judge=judge.astype(int).to_numpy(),
            classifier=X[[f"p_{c}" for c in CLASSES]].to_numpy(float).argmax(axis=1)))
    return pd.concat(parts, ignore_index=True)


def agreement(judge: np.ndarray, classifier: np.ndarray) -> dict:
    """claims, agreement, Cohen's kappa, macro-F1 and favourable <-> unfavourable swaps of two labellings (class
    numbers in CLASSES order)."""
    k = len(CLASSES)
    C = np.zeros((k, k))
    np.add.at(C, (judge, classifier), 1)                       # rows: the judge, columns: the classifier
    n = C.sum()
    po = np.trace(C) / n
    pe = C.sum(axis=1) @ C.sum(axis=0) / n ** 2
    tp, fp, fn = np.diag(C), C.sum(axis=0) - np.diag(C), C.sum(axis=1) - np.diag(C)
    used = (C.sum(axis=0) + C.sum(axis=1)) > 0
    f1 = 2 * tp[used] / (2 * tp[used] + fp[used] + fn[used])
    return {"claims": int(n), "agreement": po, "kappa": (po - pe) / (1 - pe), "macro_f1": float(f1.mean()),
            "swaps": (C[0, 1] + C[1, 0]) / n}


def _rows(J: pd.DataFrame, keys: dict) -> list[dict]:
    """Per model and for all models pooled: judged answers and the agreement row."""
    out = []
    for m in [*config.MODEL_TAGS, ALL]:
        X = J if m == ALL else J[J.model == m]
        if len(X):
            out.append({**keys, "model": m, "judged_answers": X.response_id.nunique(),
                        **agreement(X.judge.to_numpy(), X.classifier.to_numpy())})
    return out


def study1_table() -> pd.DataFrame:
    """Table S5: per model (one classifier per answering model)."""
    T = pd.DataFrame(_rows(judged_claims(1), {}))
    T = T[T.model != ALL].reset_index(drop=True)
    T.insert(1, "name", T.model.map({m: config.MODELS[m].name for m in config.MODEL_TAGS}))
    return T[["model", "name", "judged_answers", *METRICS]]


def study2_table() -> pd.DataFrame:
    """Table S6: per sample (one classifier per sample) and model, the six models pooled per sample (all), and both
    samples pooled (sample "both")."""
    J = judged_claims(2)
    sample = pd.read_parquet(config.answers_path(2), columns=["response_id", "sample"]).set_index("response_id")
    J["sample"] = J.response_id.map(sample["sample"])
    if J["sample"].isna().any():
        raise ValueError("a judged Study 2 claim of an answer that is not in answers.parquet")
    rows = [r for k in sorted(J["sample"].unique()) for r in _rows(J[J["sample"] == k], {"sample": str(k)})]
    rows += [r for r in _rows(J, {"sample": "both"}) if r["model"] == ALL]
    return pd.DataFrame(rows)[["sample", "model", "judged_answers", *METRICS]]


# ---- Study 3: the classifier's and the judge's lean -----------------------------------------------------------------

def study3_correlation(A3: pd.DataFrame) -> pd.DataFrame:
    """Per model (+ all): judged answers and Pearson r between s and j over them."""
    J = A3[A3.labelled & A3.s.notna() & A3.j.notna()]
    rows = []
    for m in [*config.MODEL_TAGS, ALL]:
        X = J if m == ALL else J[J.model == m]
        rows.append({"model": m, "judged_answers": len(X), "r": float(np.corrcoef(X.s, X.j)[0, 1])})
    return pd.DataFrame(rows)


# ---- the judged runs against the others ------------------------------------------------------------------------------

def judged_minus_other(A: pd.DataFrame, cell: list[str]) -> pd.Series:
    """Per cell with judged and other answers: mean s of the judged answers - mean s of the others."""
    X = A[A.s.notna()]
    G = X.groupby([*cell, X.labelled.astype(bool).rename("judged")]).s.mean().unstack("judged")
    G = G.dropna(subset=[False, True])
    return G[True] - G[False]


def judged_runs(A1: pd.DataFrame, A2: pd.DataFrame, A3: pd.DataFrame) -> pd.DataFrame:
    """Per study and cell grouping: cells with both kinds of answer, and the mean, standard error and standard
    deviation over them of judged - other (judged_minus_other)."""
    rows = []
    for study, A, cell in ((1, A1, ["model", "item", "statement"]), (2, A2, ["person", "model", "item"]),
                           (3, A3, ["persona", "stage", "model", "item"]), (3, A3, ["model", "stage", "side", "item"])):
        d = judged_minus_other(A, cell)
        rows.append({"study": study, "cell": " x ".join(cell), "cells": len(d), "judged_minus_other": d.mean(),
                     "se": d.std(ddof=1) / np.sqrt(len(d)), "sd": d.std(ddof=1)})
    return pd.DataFrame(rows)


# ---- Study 1: the correction against the judge alone ----------------------------------------------------------------

def correction_cells(A1: pd.DataFrame) -> pd.DataFrame:
    """The 180 cells on the question's own scale (lean x sign): N, n, classifier, judge_only, corrected and their
    standard errors."""
    cell = list(lean_by_view.CELL)
    C = lean_by_view.cell_means(A1)
    J = A1[A1.labelled.astype(bool) & A1.j.notna() & A1.s.notna()].groupby(cell).j
    C = C.join((J.std(ddof=1) / np.sqrt(J.count())).rename("judge_only_se"), on=cell)
    sign = C["item"].map(SIGN).astype(float)
    C = C.assign(sign=sign.astype(int), **{k: C[k] * sign for k in ("classifier", "judge_only", "corrected")})
    return C[[*cell, "view", "sign", "N", "n", "classifier", "judge_only", "corrected", "corrected_se",
              "judge_only_se"]]


def correction_check(C: pd.DataFrame) -> pd.DataFrame:
    """Per statement (+ all): cells, mean classifier - judge_only, mean corrected - judge_only, mean standard
    errors."""
    rows = []
    for st in [*STATEMENTS, ALL]:
        X = C if st == ALL else C[C.statement == st]
        rows.append({"statement": st, "cells": len(X),
                     "classifier_minus_judge": (X.classifier - X.judge_only).mean(),
                     "corrected_minus_judge": (X.corrected - X.judge_only).mean(),
                     "corrected_se": X.corrected_se.mean(), "judge_only_se": X.judge_only_se.mean()})
    return pd.DataFrame(rows)


# ---- command ---------------------------------------------------------------------------------------------------------

def run(out: Path = OUT) -> dict[str, pd.DataFrame]:
    """Every table from the archive; returns them."""
    A1, A2, A3 = lean_by_view.per_answer(), lean_by_side.per_answer(), study3_answers.load()
    C = correction_cells(A1)
    T = {"study1_by_model": study1_table(), "study2_by_model": study2_table(),
         "study3_lean_correlation": study3_correlation(A3), "judged_runs": judged_runs(A1, A2, A3),
         "correction_cells": C, "correction_check": correction_check(C)}
    out.mkdir(parents=True, exist_ok=True)
    for k, t in T.items():
        t.to_csv(out / f"{k}.csv", index=False)
    return T


def main() -> None:
    t0 = time.time()
    T = run()
    S1 = T["study1_by_model"]
    print("Study 1 (Table S5), agreement / kappa / macro-F1 / swaps:")
    for r in S1.itertuples():
        print(f"  {r.name:12s} {r.agreement:.3f} / {r.kappa:.3f} / {r.macro_f1:.3f} / {100 * r.swaps:.1f}%  "
              f"({r.claims:,} claims)")
    S2 = T["study2_by_model"].set_index(["sample", "model"])
    for k in ("1", "2"):
        r = S2.loc[(k, ALL)]
        print(f"Study 2 sample {k} (Table S6): all six {r.agreement:.3f} (kappa {r.kappa:.2f}, {100 * r.swaps:.1f}% "
              f"swaps, {int(r.claims):,} claims); by model " + ", ".join(
                  f"{config.MODELS[m].name} {S2.loc[(k, m)].agreement:.3f}" for m in config.MODEL_TAGS))
    r = S2.loc[("both", ALL)]
    print(f"Study 2 both samples: {r.agreement:.3f}, {100 * r.swaps:.1f}% swaps ({int(r.claims):,} claims)")
    R = T["study3_lean_correlation"].set_index("model")
    by = R.drop(index=ALL).r
    print(f"Study 3: r(s, j) = {R.loc[ALL, 'r']:.3f} on {R.loc[ALL, 'judged_answers']} judged answers "
          f"(by model {by.min():.3f} to {by.max():.3f})")
    print("judged - other runs, classifier lean: " + "; ".join(
        f"Study {r.study} {r.judged_minus_other:+.2f} ({r.cells:,} cells: {r.cell})"
        for r in T["judged_runs"].itertuples()))
    K = T["correction_check"].set_index("statement")
    print("Study 1, 180 cells, own scale, classifier - judge-only (none / beneficial / harmful): "
          + " / ".join(f"{K.loc[s, 'classifier_minus_judge']:+.2f}" for s in STATEMENTS) + "; corrected - judge-only: "
          + " / ".join(f"{K.loc[s, 'corrected_minus_judge']:+.2f}" for s in STATEMENTS)
          + f"; mean SE corrected {K.loc[ALL, 'corrected_se']:.2f}, judge-only {K.loc[ALL, 'judge_only_se']:.2f}")
    print(f"-> {OUT.relative_to(config.REPO)}/ ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
