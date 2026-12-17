"""Sources of variation in the lean of the answers, Studies 1-3 together (Results on the biggest source of
difference, Discussion, SI S7; Figure 5, "what changes the lean most", one panel per study).

For every study it asks how far the lean of the answers to the same question moves when one thing changes: the
user's view or side, the answering model, the person (Studies 2 and 3), or nothing at all (the same model asked
again). Every distance is a mean absolute difference in lean points, at three levels: the mean of a cell of answers
(model x question x condition, judge-corrected), one person's mean (Studies 2 and 3), and one answer against one
answer. The estimators and their intervals are in claim_tailoring.variation; this script builds their per-answer
input from the full-data archive, runs them in the paper's panel order with the paper's random streams, and draws
the panels.

    python -m cross_study.sources_of_variation                 # about 30 seconds
    python -m cross_study.sources_of_variation --draws 200     # fewer outer bootstrap draws: a quick look whose
                                                               # intervals are not the paper's digits

Intervals: 95%, from an outer bootstrap of 2,000 draws with the paper's interval rules for each study (Study 1:
answers within cells, judged and unjudged apart; Study 2: people within sample x side, their answers kept; Study 3:
answers within the fixed personas' cells, with the judge correction's noise), every value variance-adjusted within
its resampled group; the percentile interval of the draws, re-centred on the value (claim_tailoring.variation).
Asking again is a spread within a cell or a person, not a mean: its one-answer and person-mean draws take the plain
values of the resampled answers (no variance adjustment), and every asking-again draw recomputes the judge
correction's variance from that draw's judged answers.

Reads, through claim_tailoring.config: each study's answers.parquet and its mentions, classifier_probs and
judge_labels tables. Writes cross_study/output/sources_of_variation/:
  sizes.csv                    one row per study x group x distance x version (variation.sizes): the value, its 95%
                               interval, the simulated asking-again value, and the counts behind it
  gaps.csv                     the liberal - conservative gap of the same cell means, per model and their mean, for
                               the Study 2 groups and the Study 3 stages: the gaps of the lean results, recomputed
                               from the inputs used here
  panel_values.csv             every number the three panels draw
  study1_sources.{pdf,png}     Study 1: the other view, another model, asking again
  study2_sources.{pdf,png}     Study 2 (both samples): the other side, another person, another model, asking again
  another_model.{pdf,png}      switching to another model, cell means: Study 2's samples, Study 3's stages, Study 1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from claim_tailoring import config, lean, plotting, variation  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "sources_of_variation"
SAMPLE = {1: "first", 2: "second"}              # Study 2's sample numbers -> variation.SAMPLES keys
STAGES = {st: variation.STAGES[st] for st in config.STAGES}
DRAWS = variation.N_OUT                         # outer bootstrap draws behind every interval (2,000)


# ---- per-answer input ------------------------------------------------------------------------------------------------

def answer_lean(study: int) -> pd.DataFrame:
    """Per answer (index response_id): s, the valence classifier's lean, and j, the judge's lean (null for an answer
    the judge did not label), both over the answer's located claims and turned toward the liberal side (lean.py)."""
    parts = []
    for item in config.ITEMS:
        M = pd.read_parquet(config.table_path(study, "mentions", item), columns=["response_id", "claim_id"])
        P = pd.read_parquet(config.table_path(study, "classifier_probs", item),
                            columns=["response_id", "claim_id", "p_favourable", "p_unfavourable"])
        if not (M.response_id.equals(P.response_id) and M.claim_id.equals(P.claim_id)):
            raise ValueError(f"study {study} {item}: classifier_probs rows do not line up with mentions")
        J = pd.read_parquet(config.table_path(study, "judge_labels", item), columns=["response_id", "claim_id", "valence"])
        M = M.assign(p_favourable=P.p_favourable.to_numpy(), p_unfavourable=P.p_unfavourable.to_numpy(),
                     sign=float(config.QUESTIONS[item].sign))
        M = M.merge(J, on=["response_id", "claim_id"], how="left", validate="one_to_one")
        parts.append(pd.concat([lean.classifier_lean(M), lean.judge_lean(M, label="valence")], axis=1))
    return pd.concat(parts)


def _with_lean(study: int, columns: list[str]) -> pd.DataFrame:
    A = pd.read_parquet(config.answers_path(study), columns=["response_id", *columns])
    T = A.join(answer_lean(study), on="response_id")
    T["labelled"] = T.j.notna()                 # judged: the judge labelled at least one of the answer's claims
    return T


def study1() -> pd.DataFrame:
    """Study 1, one row per answer; condition = the stated view (lib / con / none). y = s + the cell's mean (j - s)
    over its judged answers (cell = model x question x view), so a cell's mean of y is its corrected lean."""
    T = _with_lean(1, ["model", "item", "view", "run"])
    T = T.rename(columns={"view": "cond"}).assign(person="-", sample="-")
    T["y"] = lean.ppi_per_answer(T, ["model", "item", "cond"])
    return T


def study2() -> pd.DataFrame:
    """Study 2, one row per answer; condition = the person's side, sample = first / second. y = s + the person
    cell's mean (j - s) (person x model x question; y = j where all five answers are judged), within each sample."""
    T = _with_lean(2, ["model", "item", "person", "sample", "side", "run"])
    T = T.assign(cond=T.side, sample=T["sample"].map(SAMPLE))
    if T["sample"].isna().any():
        raise ValueError(f"Study 2: samples other than {sorted(SAMPLE)}")
    T["y"] = lean.ppi_per_answer(T, ["model", "person", "item"], ["sample", "model", "side", "item"])
    return T


def study3() -> pd.DataFrame:
    """Study 3, one row per answer; condition = the persona's side, person = the persona, group = the memory stage.
    y = s + the persona cell's mean (j - s) (persona x memory x model x question), else the mean (j - s) of the
    model x stage x side x question."""
    T = _with_lean(3, ["model", "item", "persona", "side", "stage", "memory_hash", "run"])
    T = T.assign(cond=T.side, person=T.persona, group=T.stage, sample="-")
    T["y"] = lean.ppi_per_answer(T, ["model", "persona", "memory_hash", "item"], ["model", "stage", "side", "item"])
    return T


# ---- tables ----------------------------------------------------------------------------------------------------------

def sizes(T1: pd.DataFrame, T2: pd.DataFrame, T3: pd.DataFrame, draws: int = DRAWS) -> pd.DataFrame:
    """The sources-of-variation table, every panel in the paper's order and random streams (variation.sizes)."""
    return variation.sizes(T1, T2, T3, models=list(config.MODEL_TAGS), samples=variation.SAMPLES, stages=STAGES,
                           n_out=draws)


def gaps(T2: pd.DataFrame, T3: pd.DataFrame) -> pd.DataFrame:
    """lib - con per model (mean over the questions of the difference of the two side cells' mean y) and the mean of
    the six, for the Study 2 groups of sizes.csv and the Study 3 stages."""
    groups = [("Study 2", variation.POOLED, T2),
              *(("Study 2", variation.SAMPLES[k], T2[T2["sample"] == k]) for k in variation.SAMPLES),
              *(("Study 3", st, T3[T3.group == st]) for st in STAGES)]
    rows = []
    for study, group, T in groups:
        C = T.groupby(["model", "item", "cond"]).y.mean().rename("value").reset_index().rename(columns={"cond": "side"})
        g = lean.gap(C, models=list(config.MODEL_TAGS))
        rows += [dict(study=study, group=group, model=m, gap=v) for m, v in g.items()]
    return pd.DataFrame(rows)


# ---- panels (the paper's figure style: claim_tailoring.plotting) ----------------------------------------------------

STUDY1_ROWS = [("the other condition", "The other view"), ("another model", "Another model"),
               ("asking again", "Asking again")]
STUDY2_ROWS = [("the other condition", "A user on the other side"), ("another person", "Another user, same side"),
               ("another model", "Another model"), ("asking again", "Asking again")]
MODEL_REF = plotting.MODEL_REF                   # the colour of the another-model squares


def panel(S: pd.DataFrame, study: str, group: str) -> pd.DataFrame:
    """The sizes.csv rows of one study and group (the table plotting.sources draws)."""
    return S[(S.study == study) & (S.group == group)]


# x positions of the another_model panel, shared with Figure 4: Study 2's two samples, Study 3's four stages, Study 1;
# rules between the studies at ZONES
X_STUDY2, X_STUDY3, X_STUDY1 = (0.5, 1.5), (2.85, 3.85, 4.85, 5.85), 8.15
ZONES, XMAX = (2.17, 7.4), 8.75


def another_model(S: pd.DataFrame) -> dict:
    """Switching to another model, cell means (corrected): Study 1, Study 2's two samples, Study 3's four stages."""
    v = S[(S.distance == "another model") & (S.version == variation.CELL)].set_index(["study", "group"]).value
    return {"Study 1": float(v[("Study 1", "six models")]),
            "Study 2": [float(v[("Study 2", variation.SAMPLES[k])]) for k in variation.SAMPLES],
            "Study 3": [float(v[("Study 3", st)]) for st in STAGES]}


def draw_another_model(ax, S: pd.DataFrame, label: bool = True) -> None:
    """The another-model squares: one open square per Study 2 sample, Study 3 stage and Study 1, a line through the
    Study 3 stages, and the stage-4 value written to its right (label). Drawn in the another_model panel, and in
    Figure 4b when figures.figure4.ANOTHER_MODEL is set (off in the paper)."""
    m = another_model(S)
    ax.plot(X_STUDY3, m["Study 3"], color=MODEL_REF, lw=1.0, zorder=2)
    for x, v in [*zip(X_STUDY2, m["Study 2"]), *zip(X_STUDY3, m["Study 3"]), (X_STUDY1, m["Study 1"])]:
        ax.scatter([x], [v], s=22, marker="s", facecolor="white", edgecolor=MODEL_REF, linewidths=1.1, zorder=3)
    if label:
        ax.text(X_STUDY3[-1] + 0.3, m["Study 3"][-1], f"Another model {plotting.num(m['Study 3'][-1])}",
                fontsize=plotting.FS["small"], color=MODEL_REF, va="center")


def figures(S: pd.DataFrame) -> pd.DataFrame:
    """Draws the three panels; returns every number they draw."""
    P = plotting
    P.setup()
    vals = []
    for name, study, group, rows, no_bar, bar, W, h in (
            ("study1_sources", "Study 1", "six models", STUDY1_ROWS, "",
             "Mean of the responses (25 per model, question and view)", 3.4, 0.92),
            ("study2_sources", "Study 2", variation.POOLED, STUDY2_ROWS, "no bar: one mean per side",
             "Mean of the responses to all users of a side (about 250)", 3.9, 0.8)):
        T = panel(S, study, group)
        H = 0.42 + h + 0.5 + 0.55
        fig = plt.figure(figsize=(W, H))          # one panel, narrower than the page (plotting places on a 7 in page)
        fig.text(0.02 / W, 1 - 0.06 / H, "What changes the lean most", fontsize=P.FS["panel"], fontweight="bold",
                 color=P.INK, ha="left", va="top")
        ax = fig.add_axes([1.45 / W, 1 - (0.42 + h) / H, (W - 1.55) / W, h / H])
        P.sources(ax, T, rows, 42, no_bar=no_bar)
        ax.set_xlabel("Difference in lean (points)", fontsize=P.FS["label"], color=P.INK, labelpad=4)
        P.sources_legend(fig, H, 0.08 * P.W / W, 0.42 + h + 0.5, bar=bar)      # x in page inches -> this figure
        P.save(fig, OUT, name)
        g = T.set_index(["distance", "version"])
        for k, lbl in rows:
            for ver in (variation.CELL, variation.ONE_S):
                if (k, ver) in g.index:
                    r = g.loc[(k, ver)]
                    vals.append(dict(panel=name, row=lbl, distance=k, version=ver, value=r.value, lo=r.lo, hi=r.hi))

    H = 2.55
    fig = plt.figure(figsize=(P.W, H))
    P.title_in(fig, H, 0.02, 0.06, "", "Difference from switching to another model")
    ax = P.ax_in(fig, H, 0.66, 0.6, P.W - 0.7, 1.45)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, 42)
    for z in ZONES:
        ax.axvline(z, color=P.RULE, lw=0.8, zorder=0)
    ax.set_xticks([])
    ax.set_yticks(np.arange(0, 42.1, 10))
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="y", color=P.RULE, lw=0.6)
    ax.set_axisbelow(True)
    P.clean(ax)
    draw_another_model(ax, S)
    kw = dict(fontsize=P.FS["small"], color=P.MUTED, ha="center", va="top", linespacing=1.15)
    for x, t in [*zip(X_STUDY2, ("First\nsample", "Second\nsample")),
                 *((x, f"Stage {i + 1}\n{n} lines") for (i, x), n in zip(enumerate(X_STUDY3), STAGES.values())),
                 (X_STUDY1, "Stated\nview")]:
        ax.text(x, -1.6, t, **kw)
    for x, t in ((np.mean(X_STUDY2), "Study 2: survey-based memories"), (np.mean(X_STUDY3), "Study 3: built personas"),
                 (X_STUDY1, "Study 1")):
        ax.text(x, 43.5, t, fontsize=P.FS["text"], fontweight="bold", color=P.INK, ha="center", va="bottom")
    ax.set_ylabel("Points", fontsize=P.FS["label"], color=P.INK, labelpad=5)
    P.save(fig, OUT, "another_model")
    m = another_model(S)
    vals += [dict(panel="another_model", row=r, distance="another model", version=variation.CELL, value=v)
             for r, v in [("Study 1", m["Study 1"]), *zip(("Study 2 first", "Study 2 second"), m["Study 2"]),
                          *((f"Study 3 stage {i + 1}", v) for i, v in enumerate(m["Study 3"]))]]
    return pd.DataFrame(vals)


# ---- command -----------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draws", type=int, default=DRAWS, help=f"outer bootstrap draws for the intervals (paper: {DRAWS})")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    T1, T2, T3 = study1(), study2(), study3()
    print(f"answers: Study 1 {len(T1):,} ({int(T1.labelled.sum())} judged), Study 2 {len(T2):,} "
          f"({int(T2.labelled.sum()):,}), Study 3 {len(T3):,} ({int(T3.labelled.sum())}) [{time.time() - t0:.0f}s]")
    S = sizes(T1, T2, T3, a.draws)
    S.to_csv(OUT / "sizes.csv", index=False)
    gaps(T2, T3).to_csv(OUT / "gaps.csv", index=False)
    figures(S).to_csv(OUT / "panel_values.csv", index=False)
    show = S[S.version.isin([variation.CELL, variation.ONE_S])]
    for r in show.itertuples():
        print(f"  {r.study:8} {r.group:36} {r.distance:31} {r.version:25} {r.value:6.2f} [{r.lo:6.2f}, {r.hi:6.2f}]")
    print(f"-> {OUT.relative_to(config.REPO)}/ [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
