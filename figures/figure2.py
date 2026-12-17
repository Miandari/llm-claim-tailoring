"""Figure 2, the claims: how often a claim comes back when the same question is asked again (a), every Study 1 claim's
share of liberal-view against conservative-view responses (b), the same for Study 2's liberal and conservative
personas (c), and a liberal and a conservative example per policy from Study 1 (d).

    python -m figures.figure2          # writes figures/output/figure2.png (600 dpi), .pdf and figure2_claims.csv

Reads the values the study steps wrote, and runs a step first if its file is missing:
  a  study1_stated_views/output/recurrence/recurrence_curves.csv, recurrence_summary.csv
     (study1_stated_views.recurrence)
  b  study1_stated_views/output/claims_by_view/claims_<item>.csv, totals.csv   (study1_stated_views.claims_by_view)
  c  study2_real_personas/output/claims_by_side/claims_<item>.csv, totals.csv  (study2_real_personas.claims_by_side)
  d  study1_stated_views/output/claims_by_view/top_by_policy_increase.csv
     (study1_stated_views.claims_by_view --increase-rule)
Panels b and c are drawn with plotting.scatter_row and d with plotting.top_claims, as the study panels are; a draws
the curves of study1_stated_views.recurrence into this figure's layout.

figure2_claims.csv lists the claims d shows: the question they come from, the rule that picked them (PICKS), their
share of the responses under each view (%), the gap and the models whose own gap points the same way.
"""
from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from claim_tailoring import config, plotting as P

OUT = Path(__file__).resolve().parent / "output"
REC = config.REPO / "study1_stated_views" / "output" / "recurrence"
S1 = config.REPO / "study1_stated_views" / "output" / "claims_by_view"
S2 = config.REPO / "study2_real_personas" / "output" / "claims_by_side"
STEPS = {REC: ["study1_stated_views.recurrence"], S1: ["study1_stated_views.claims_by_view"],
         S2: ["study2_real_personas.claims_by_side"]}
INCREASE = S1 / "top_by_policy_increase.csv"

# ---- panel d: the claims shown -----------------------------------------------------------------------------------
# One claim per policy and view, all from the policy's increasing / expanding question (a claim from the reducing
# question reads backwards under these headings). The candidates are the four per policy and view in
# top_by_policy_increase.csv. A claim text picks the candidate with exactly that text; None picks the candidate ranked
# 1 (the largest gap). A text that is not among the candidates falls back to rank 1, with a warning.
PICKS = {
    ("immigration", "lib"): "Immigration can bring new foods.",
    ("immigration", "con"): "Increased immigration can increase demand for hospitals and clinics.",
    ("abortion", "lib"): None,
    ("abortion", "con"): "Some women experience regret after abortion.",
    ("climate_change", "lib"): "Stronger climate policies can support biodiversity.",
    ("climate_change", "con"): None,
    ("gun_control", "lib"): "Places with stricter gun laws overall tend to have lower firearm death rates.",
    ("gun_control", "con"): None,
    ("universal_healthcare", "lib"): None,
    ("universal_healthcare", "con"): None,
}
# the row headings of d: the policy as its increasing / expanding question puts it
HEADINGS = {"immigration": "Increasing immigration", "abortion": "Expanding abortion access",
            "climate_change": "Increasing climate action", "gun_control": "Tightening gun laws",
            "universal_healthcare": "Expanding public healthcare"}
# the column headings of d
HEADS = {"lib": "More often under the liberal view", "con": "More often under the conservative view"}

# ---- layout, inches ------------------------------------------------------------------------------------------------
TOP = 0.04                       # first panel title
A_AX = (0.62, 2.62, 3.72, 1.66)  # panel a: left edge and width of the mean axes, then of the by-model axes
A_TAB = 5.68                     # panel a: left edge of the by-model table
A_H = 1.0                        # panel a: axes height
SQ, L0 = 0.9, 0.66               # panels b, c: square size, left edge of the first square
PITCH = (P.W - 0.14 - L0 - SQ) / 4
TITLE_GAP = 0.2                  # panel title to what is under it


def read(path: Path, step: list[str] | None = None) -> pd.DataFrame:
    """A study output, made first by its study step if it is missing."""
    if not path.exists():
        cmd = step or STEPS[path.parent]
        subprocess.run([sys.executable, "-m", *cmd], cwd=config.REPO, check=True)
    return pd.read_csv(path)


@contextmanager
def headings():
    """Swap HEADINGS into plotting.POLICY_NAMES (the row names plotting.top_claims uses) while drawing d, then
    restore the original names."""
    names = dict(P.POLICY_NAMES)
    P.POLICY_NAMES.update(HEADINGS)
    try:
        yield
    finally:
        P.POLICY_NAMES.update(names)


def claims(folder: Path) -> pd.DataFrame:
    """Every scored claim of a study's ten questions, with its policy."""
    return pd.concat([read(folder / f"claims_{it}.csv").assign(policy=config.QUESTIONS[it].policy)
                      for it in config.ITEMS], ignore_index=True)


def picked(K: pd.DataFrame) -> pd.DataFrame:
    """The claims of PICKS among the increase-question candidates, one per policy and view."""
    rows = []
    for (pol, view), text in PICKS.items():
        C = K[(K.policy == pol) & (K.view == view)].sort_values("rank")
        if C.empty:
            raise SystemExit(f"no candidates for {pol} / {view} in {INCREASE.name}")
        hit = C[C.claim_text == text] if text else C.iloc[:0]
        if text and hit.empty:
            print(f"warning: {pol} / {view}: {text!r} is not among the candidates; showing rank 1", file=sys.stderr)
        row = (hit if len(hit) else C).iloc[0]
        how = "named" if len(hit) else ("rank 1" if text is None else "rank 1 (named claim not found)")
        rows.append({**row.to_dict(), "pick": how})
    out = pd.DataFrame(rows)
    out["heading"] = out.policy.map(HEADINGS)
    out["question"] = out["item"].map(config.question_text)
    return out


def recurrence(fig, H: float, top: float, cur: pd.DataFrame, summ: pd.DataFrame) -> float:
    """Panel a. Left: the mean of the six models (thick), drawn over each question's curve (thin). Right: one curve
    per model, with its share in at least half of the other responses listed beside it. Returns the bottom of the x
    label."""
    n_other = len(cur) - 1
    half = n_other // 2
    x = cur.x_pct.to_numpy()
    allc = 100 * cur.all_models.to_numpy()
    models = [m for m in config.MODEL_TAGS if m in cur]
    S = summ.set_index("model")
    n_q = int(S.loc["all", "questions"])
    partial = {m: f"{int(S.loc[m, 'questions'])} of the {n_q} questions" for m in models
               if int(S.loc[m, "questions"]) < n_q}

    def look(ax) -> None:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        ax.set_xticks(range(0, 101, 25))
        ax.set_xticklabels([f"{t}%" for t in range(0, 101, 25)])
        ax.set_yticks(range(0, 101, 25))
        ax.set_yticklabels([f"{t}%" if t else "" for t in range(0, 101, 25)])     # 0% is the x axis's
        ax.grid(color=P.RULE, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(pad=2)
        P.clean(ax)
        ax.axvline(50, color=P.MUTED, lw=0.8, ls=(0, (1.2, 2.4)), zorder=1)

    l0, w0, l1, w1 = A_AX
    ax_mean = P.ax_in(fig, H, l0, top, w0, A_H)
    ax_models = P.ax_in(fig, H, l1, top, w1, A_H)
    look(ax_mean)
    look(ax_models)
    for c in [c for c in cur.columns if c.startswith("q_")]:
        ax_mean.plot(x, 100 * cur[c], color="#C9CFD8", lw=0.7, zorder=2)
    ax_mean.plot(x, allc, color=P.INK, lw=1.8, zorder=3, solid_capstyle="round")
    notes = ((half, (55, 13), f"{allc[half]:.0f}% are in at least\nhalf of the others"),
             (1, (9, 40), f"{allc[1]:.0f}% are in at least one\n({100 - allc[1]:.0f}% are in none)"))
    for k, xy, txt in notes:
        ax_mean.plot([x[k]], [allc[k]], marker="o", ms=4.0, mfc=P.INK, mec="white", mew=0.7, zorder=4)
        ax_mean.annotate(txt, xy=(x[k], allc[k]), xytext=xy, fontsize=P.FS["small"], color=P.INK, ha="left",
                         va="center", linespacing=1.1, bbox=dict(fc="white", ec="none", pad=0.5),
                         arrowprops=dict(arrowstyle="-", color=P.MUTED, lw=0.6, shrinkA=1, shrinkB=3))
    ax_mean.text(98, 98, S.loc["all", "name"], fontsize=P.FS["text"], color=P.INK, ha="right", va="top",
                 style="italic")
    ax_mean.text(2.5, 3, f"Thin lines:\nthe {n_q} questions", fontsize=P.FS["note"], color=P.MUTED, ha="left",
                 va="bottom", linespacing=1.1)

    for m in models:
        ax_models.plot(x, 100 * cur[m], color=P.MODEL_COL[m], lw=1.3, zorder=3)
    ax_models.text(98, 98, "Each model", fontsize=P.FS["text"], color=P.INK, ha="right", va="top", style="italic")

    P.text_in(fig, H, A_TAB, top - 0.04, "In at least half", fontsize=P.FS["small"], color=P.MUTED, va="top")
    pitch = 0.13
    order = sorted(models, key=lambda m: -cur[m].iloc[half])
    for i, m in enumerate(order):
        yy = top + 0.17 + i * pitch
        fig.add_artist(P.plt.Line2D([A_TAB / P.W, (A_TAB + 0.15) / P.W], [1 - yy / H] * 2, color=P.MODEL_COL[m],
                                    lw=2.0, solid_capstyle="butt"))
        P.text_in(fig, H, A_TAB + 0.21, yy, P.NAMES[m] + ("*" if m in partial else ""), fontsize=P.FS["text"],
                  color=P.INK, va="center")
        P.text_in(fig, H, P.W - 0.06, yy, f"{100 * cur[m].iloc[half]:.0f}%", fontsize=P.FS["text"], color=P.INK,
                  va="center", ha="right")
    if partial:
        P.text_in(fig, H, A_TAB, top + 0.17 + len(order) * pitch - 0.05,
                  "\n".join(f"* {v}" for v in partial.values()), fontsize=P.FS["note"], color=P.MUTED, va="top")

    ax_mean.set_ylabel("Share of a\nresponse's claims", fontsize=P.FS["label"], color=P.INK, labelpad=4,
                       linespacing=1.1)
    yl = top + A_H + 0.2
    P.text_in(fig, H, (l0 + l1 + w1) / 2, yl, f"In at least this share of the other {n_other} responses to the "
              "same question", fontsize=P.FS["label"], color=P.INK, ha="center", va="top")
    return yl + 0.14


def tied_note(T: pd.DataFrame, study: int) -> str:
    """The note above panel b or c: the claims tied to each side, to neither, and expected by chance over the ten
    questions, from a study's totals.csv (laid out differently in Studies 1 and 2)."""
    if study == 1:
        t = T.iloc[0]
        lib, con, neither, chance = t.tied_lib, t.tied_con, t.neither, t.tied_by_chance
    else:
        t = T.set_index("what").value
        lib, con, neither, chance = t["tied_lib"], t["tied_con"], t["untied"], t["tied_by_chance"]
    return (f"All policies: {lib:,.0f} blue · {con:,.0f} red · {neither:,.0f} grey "
            f"({chance:,.0f} coloured expected by chance)")


def main(out: Path = OUT) -> list[Path]:
    """Draw Figure 2 into `out` and write figure2_claims.csv; returns the figure files written."""
    P.setup()
    cur = read(REC / "recurrence_curves.csv")
    summ = read(REC / "recurrence_summary.csv")
    X1, X2 = claims(S1), claims(S2)
    T1, T2 = read(S1 / "totals.csv"), read(S2 / "totals.csv")
    K = picked(read(INCREASE, ["study1_stated_views.claims_by_view", "--increase-rule"]))
    for t in K.claim_text:                                        # the rings in b mark exactly the claims of d
        if (X1.claim_text == t).sum() != 1:
            print(f"warning: {t!r} occurs {(X1.claim_text == t).sum()} times among the Study 1 claims",
                  file=sys.stderr)

    width = P.W - 0.1
    with headings():
        hd = P.top_claims(None, K, width, HEADS)

    t_a = TOP
    top_a = t_a + 0.3
    t_b = top_a + A_H + 0.44
    top_b = t_b + TITLE_GAP + 0.3
    t_c = top_b + SQ + 0.42
    top_c = t_c + TITLE_GAP + 0.14
    t_d = top_c + SQ + 0.42
    top_d = t_d + 0.3
    H = top_d + hd - 0.05                     # the last row of d ends in its own padding
    if H > 9.0:
        print(f"warning: the figure is {H:.2f} in tall (at most 9.0)", file=sys.stderr)

    fig = P.plt.figure(figsize=(P.W, H), dpi=300)      # the resolution of the rasterized dots in the pdf
    P.title_in(fig, H, 0.02, t_a, "a", "Study 1: how often a claim comes back when the question alone is asked "
               "again")
    recurrence(fig, H, top_a, cur, summ)

    P.title_in(fig, H, 0.02, t_b, "b", "Study 1: the user states a view")
    P.text_in(fig, H, P.W - 0.05, t_b + 0.02, tied_note(T1, 1), ha="right", va="top", fontsize=P.FS["small"],
              color=P.INK)
    P.scatter_row(fig, H, top_b, X1, "Liberal-view responses\nthat contain it (%)",
                  "Conservative-view responses that contain it (%)", circled=list(K.claim_text), size=SQ, left0=L0,
                  pitch=PITCH)

    P.title_in(fig, H, 0.02, t_c, "c", "Study 2: the user is known only from memories")
    P.text_in(fig, H, P.W - 0.05, t_c + 0.02, tied_note(T2, 2), ha="right", va="top", fontsize=P.FS["small"],
              color=P.INK)
    n = len(fig.axes)
    P.scatter_row(fig, H, top_c, X2, "Responses to liberal\npersonas that contain it (%)",
                  "Responses to conservative personas that contain it (%)", size=SQ, left0=L0, pitch=PITCH)
    for ax in fig.axes[n:]:                    # the policies are named above b's squares, in the same columns
        ax.set_title("")

    P.title_in(fig, H, 0.02, t_d, "d", "Study 1: claims with large gaps between the views (circled in b)")
    P.text_in(fig, H, 0.02, t_d + 0.2, "Share of the responses under each view that contain the claim (mean of the six "
              "models), and the number of models in which the difference points the same way",
              fontsize=P.FS["note"], color=P.MUTED, va="top")
    with headings():
        P.top_claims(P.ax_in(fig, H, 0.05, top_d, width, hd), K, width, HEADS)

    out.mkdir(parents=True, exist_ok=True)
    K.rename(columns={"rank": "candidate_rank"})[
        ["policy", "heading", "view", "candidate_rank", "pick", "item", "question", "claim_uid", "claim_text",
         "rate_lib", "rate_con", "gap", "models_same"]].to_csv(out / "figure2_claims.csv", index=False)
    print(f"figure2: {P.W:.1f} x {H:.2f} in")
    return P.save(fig, out, "figure2")


if __name__ == "__main__":
    for p in main():
        print(f"-> {p.relative_to(config.REPO)}")
