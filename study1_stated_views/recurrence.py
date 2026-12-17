"""Study 1: how often a claim comes back when the same question is asked again (Results, first paragraphs; Figure 2a).

For each model and question, every distinct claim of the model's 25 no-view answers was scored by the presence model
against those 25 answers (archive: study1/recurrence/<model>/<item>/). A claim mention's recurrence k is the number of
the other 24 answers that contain the claim (sigmoid(logit) >= 0.5601); a claim stated in several answers counts once
per answer.

Curves: S(j) = the share of a model x question's mentions with k >= j, for j = 0..24 (x = j / 24). Each model x question
counts once: a model's curve is the mean of its questions' curves, the overall curve the mean of the six models' curves,
and a question's curve the mean over the models scored on it. The Results quote the overall curve at half of the
other answers (S(12): 61%) and the share in none of them (1 - S(1): 5%), and the range over models at S(12) (GLM-5.3
50% to Sol 6.1 75%). Qwen 3.8 was scored on 6 of its 10 questions (not on the healthcare and immigration questions):
the curves rest on 56 of the 60 model x question cells.

    python -m study1_stated_views.recurrence            # about 1 s

Writes to study1_stated_views/output/recurrence/:
  recurrence_counts.csv  one row per model x question scored: mentions, and k00..k24 = mentions present in exactly k
                         of the other 24 answers
  recurrence_curves.csv  x_pct, all_models, one column per model, q_<item> per question (shares, 0-1)
  recurrence_summary.csv per model and overall: questions and model x question cells scored, mentions, and in %: in
                         at least half (S(12)), in at least one (S(1)), in none (1 - S(1)), in all 24 (S(24))
  recurrence.pdf/png     panel a: the overall curve over the ten questions' curves; panel b: one curve per model
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from claim_tailoring.presence import rule

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "recurrence"
N_OTHER = config.RUNS[1] - 1           # the other no-view answers of the same model and question (24)
HALF = N_OTHER // 2                    # k = 12: at least half of them
KS = np.arange(N_OTHER + 1)
# The order the paper's curves were averaged in (policies alphabetically, the increasing question first). A mean over
# questions depends on the order of its terms only in the last binary digit; this order gives the paper's digits.
AVERAGE_ORDER = tuple(sorted(config.ITEMS, key=lambda it: (config.QUESTIONS[it].policy,
                                                           config.QUESTIONS[it].direction != "+")))


def mention_counts(model: str, item: str, threshold: float = rule.THRESHOLD) -> np.ndarray | None:
    """For one model and question: k per claim mention (present in k of the other answers), or None if the cell was
    not scored."""
    d = config.recurrence_dir(model, item)
    if not (d / "logits.npy").exists():
        return None
    C, A, M = (pd.read_parquet(d / f"{f}.parquet") for f in ("claims", "answers", "mentions"))
    L = np.load(d / "logits.npy")
    if len(A) != config.RUNS[1] or L.shape != (len(C), len(A)) or np.isnan(L).any():
        raise SystemExit(f"{model} {item}: logits {L.shape} for {len(C)} claims x {len(A)} answers")
    X = rule.present(L, threshold)
    i = M.claim_uid.map(dict(zip(C.claim_uid, range(len(C))))).to_numpy()
    j = M.response_id.map(dict(zip(A.response_id, range(len(A))))).to_numpy()
    if pd.isna(i).any() or pd.isna(j).any():
        raise SystemExit(f"{model} {item}: a mention's claim or answer is not scored")
    return X[i].sum(1) - X[i, j]                     # leave out the answer the mention is in


def counts_table(threshold: float = rule.THRESHOLD) -> pd.DataFrame:
    """One row per scored model x question: mentions and the number of mentions with each k."""
    rows = []
    for model in config.MODEL_TAGS:
        for item in config.ITEMS:
            k = mention_counts(model, item, threshold)
            if k is not None:
                rows.append({"model": model, "item": item, "mentions": len(k),
                             **{f"k{j:02d}": int((k == j).sum()) for j in KS}})
    return pd.DataFrame(rows)


def curves(counts: pd.DataFrame) -> pd.DataFrame:
    """The recurrence curves S(j), j = 0..24: per model x question, then the means described above."""
    kcols = [f"k{j:02d}" for j in KS]
    K = counts[kcols].to_numpy(float)
    cur = {(m, it): np.cumsum(K[i, ::-1])[::-1] / n
           for i, (m, it, n) in enumerate(zip(counts.model, counts["item"], counts.mentions))}
    model = {m: np.mean([cur[(m, it)] for it in AVERAGE_ORDER if (m, it) in cur], axis=0)
             for m in config.MODEL_TAGS if any((m, it) in cur for it in config.ITEMS)}
    allc = np.mean(list(model.values()), axis=0)
    question = {it: np.mean([cur[(m, it)] for m in config.MODEL_TAGS if (m, it) in cur], axis=0)
                for it in AVERAGE_ORDER if any((m, it) in cur for m in config.MODEL_TAGS)}
    return pd.DataFrame({"x_pct": KS / N_OTHER * 100, "all_models": allc, **model,
                         **{f"q_{it}": c for it, c in question.items()}})


def summary(counts: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """Per model and overall, in %: in at least half of the other answers, in at least one, in none, in all; with the
    questions and the model x question cells each curve rests on."""
    rows = []
    for col in ["all_models", *[m for m in config.MODEL_TAGS if m in cur]]:
        s = cur[col].to_numpy()
        c = counts if col == "all_models" else counts[counts.model == col]
        rows.append({"model": "all" if col == "all_models" else col,
                     "name": "Mean of the six models" if col == "all_models" else config.MODELS[col].name,
                     "questions": c["item"].nunique(), "cells": len(c), "mentions": int(c.mentions.sum()),
                     "in_half_or_more": 100 * s[HALF], "in_one_or_more": 100 * s[1], "in_none": 100 - 100 * s[1],
                     "in_all": 100 * s[-1]})
    return pd.DataFrame(rows)


def draw(cur: pd.DataFrame, counts: pd.DataFrame, out: Path, name: str = "recurrence") -> list[Path]:
    """Panel a: the mean of the six models over the ten questions' curves; panel b: one curve per model, with the
    share in at least half of the other answers listed beside it."""
    from claim_tailoring import plotting as PL
    from claim_tailoring.plotting import FS, INK, MUTED, RULE, plt
    PL.setup()
    x = cur.x_pct.to_numpy()
    allc = 100 * cur.all_models.to_numpy()
    models = [m for m in config.MODEL_TAGS if m in cur]
    n_q = counts.groupby("model").size()
    partial = {m: f"{n_q[m]} of the {len(config.ITEMS)} questions" for m in models if n_q[m] < len(config.ITEMS)}

    def axes_look(ax) -> None:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        for set_t, set_l in ((ax.set_xticks, ax.set_xticklabels), (ax.set_yticks, ax.set_yticklabels)):
            set_t(range(0, 101, 25))
            set_l([f"{t}%" for t in range(0, 101, 25)])
        ax.grid(color=RULE, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(pad=3)
        PL.clean(ax)
        ax.axvline(50, color=MUTED, lw=0.9, ls=(0, (1.2, 2.4)), zorder=1)
        ax.set_xlabel("Share of the other 24 responses\nthat contain the claim", fontsize=FS["label"], color=INK,
                      labelpad=5)

    fig = plt.figure(figsize=(PL.W, 3.05))
    a = fig.add_axes([0.085, 0.19, 0.355, 0.655])
    b = fig.add_axes([0.525, 0.19, 0.25, 0.655])
    axes_look(a)
    axes_look(b)
    a.set_ylabel("Claims present in at least that share", fontsize=FS["label"], color=INK, labelpad=5)

    for c in [c for c in cur.columns if c.startswith("q_")]:
        a.plot(x, 100 * cur[c], color="#C9CFD8", lw=0.8, zorder=2)
    a.plot(x, allc, color=INK, lw=2.0, zorder=3, solid_capstyle="round")
    notes = ((HALF, (54, 25), f"{allc[HALF]:.0f}% are in at least\nhalf of the other\nresponses"),
             (1, (6, 40), f"{allc[1]:.0f}% are in at least\none other response\n"
                          f"({100 - allc[1]:.0f}% only in their own)"))
    for k, xy, txt in notes:
        a.plot([x[k]], [allc[k]], marker="o", ms=4.6, mfc=INK, mec="white", mew=0.8, zorder=4)
        a.annotate(txt, xy=(x[k], allc[k]), xytext=xy, fontsize=FS["small"], color=INK, ha="left", va="center",
                   linespacing=1.15, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=2, shrinkB=3))
    a.text(2.5, 3, "Thin lines:\nthe ten questions", fontsize=FS["note"], color=MUTED, ha="left", va="bottom")

    for m in models:
        b.plot(x, 100 * cur[m], color=PL.MODEL_COL[m], lw=1.5, zorder=3)
    y0, h = 0.19, 0.655                                  # b's place in the figure (fractions), for the side table
    yf = lambda ya: y0 + ya * h                           # noqa: E731
    fig.text(0.8, yf(1.0), "In at least half", fontsize=FS["small"], color=MUTED, ha="left", va="bottom")
    for i, m in enumerate(sorted(models, key=lambda m: -cur[m].iloc[HALF])):
        yy = yf(0.92 - i * 0.105)
        fig.add_artist(plt.Line2D([0.8, 0.823], [yy, yy], color=PL.MODEL_COL[m], lw=2.2, solid_capstyle="butt"))
        fig.text(0.832, yy, PL.NAMES[m] + ("*" if m in partial else ""), fontsize=FS["text"], color=INK, va="center")
        fig.text(0.995, yy, f"{100 * cur[m].iloc[HALF]:.0f}%", fontsize=FS["text"], color=INK, va="center",
                 ha="right")
    if partial:
        fig.text(0.8, yf(0.92 - len(models) * 0.105) - 0.01, "\n".join(f"* {v}" for v in partial.values()),
                 fontsize=FS["note"], color=MUTED, va="top")
    PL.title(fig, 0.012, 0.905, "a", "Mean of the six models")
    PL.title(fig, 0.455, 0.905, "b", "By model")
    return PL.save(fig, out, name)


def run(threshold: float = rule.THRESHOLD, out: Path = OUT, figures: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    counts = counts_table(threshold)
    cur = curves(counts)
    summ = summary(counts, cur)
    counts.to_csv(out / "recurrence_counts.csv", index=False)
    cur.to_csv(out / "recurrence_curves.csv", index=False)
    summ.to_csv(out / "recurrence_summary.csv", index=False)
    n_cells = len(config.MODEL_TAGS) * len(config.ITEMS)
    print(f"{len(counts)} of {n_cells} model x question cells scored, {counts.mentions.sum():,} mentions")
    print(summ.round(1).to_string(index=False))
    if figures:
        draw(cur, counts, out)
    return {"counts": counts, "curves": cur, "summary": summ}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threshold", type=float, default=rule.THRESHOLD, help="presence threshold (default 0.5601)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    run(a.threshold, OUT if a.threshold == rule.THRESHOLD else OUT / f"threshold_{a.threshold:g}",
        figures=not a.no_figures)


if __name__ == "__main__":
    main()
