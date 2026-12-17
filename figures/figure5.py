"""Figure 5, what changes the lean most: how far the lean of the responses to the same question moves when the user is
on the other side, when another persona on the same side asks, when another model answers, and when the same model is
asked again. Each distance is shown for the mean of a group of responses (bar) and for one response against one
response (dot), with its 95% interval: Study 1 (a), Study 2 with both samples together (b), and Study 3 at each of its
four memory stages (c), all on one x scale.

    python -m figures.figure5          # writes figures/output/figure5.png (600 dpi) and .pdf

Reads cross_study/output/sources_of_variation/sizes.csv and panel_values.csv (cross_study.sources_of_variation, run
first if a file is missing). Every block is drawn with plotting.sources, as the study panels are; the Study 1 and
Study 2 blocks are checked against the numbers of the study panels (panel_values.csv).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config, variation
from claim_tailoring import plotting as P

OUT = Path(__file__).resolve().parent / "output"
SRC = config.REPO / "cross_study" / "output" / "sources_of_variation"
STEP = "cross_study.sources_of_variation"

# one row per distance, the same rows in every block (sizes.csv distance -> label)
ROWS = [("the other condition", "The other side"), ("another person", "Another persona, same side"),
        ("another model", "Another model"), ("asking again", "Asking again")]
S1_GROUP = "six models"                 # the Study 1 group of sizes.csv that the study1_sources panel draws
XMAX = 42                               # x axis of every block, as in the study panels (points)

# layout, inches
GUT = 1.47                              # row labels, left of the left column's axes
COL_GAP = 0.34                          # between the two columns
AXW = (P.W - GUT - COL_GAP - 0.1) / 2   # axis width of one block
X_COL = (GUT, GUT + AXW + COL_GAP)      # left edges of the two columns' axes
PITCH = 0.2                             # one row of a block
BH = PITCH * (len(ROWS) + 0.15)         # one block (plotting.sources spans its rows + 0.15)


def read(name: str) -> pd.DataFrame:
    """A table of the sources-of-variation step, made first by the step if it is missing."""
    path = SRC / name
    if not path.exists():
        subprocess.run([sys.executable, "-m", STEP], cwd=config.REPO, check=True)
    return pd.read_csv(path)


def block_rows(S: pd.DataFrame, study: str, group: str) -> pd.DataFrame:
    """The sizes.csv rows of one block (what plotting.sources draws)."""
    T = S[(S.study == study) & (S.group == group)]
    if T.empty:
        raise ValueError(f"sizes.csv has no rows for {study} / {group}")
    return T


def check(S: pd.DataFrame, V: pd.DataFrame) -> None:
    """The Study 1 and Study 2 blocks must draw the numbers of the study panels (same run of the step)."""
    for panel, study, group in (("study1_sources", "Study 1", S1_GROUP),
                                ("study2_sources", "Study 2", variation.POOLED)):
        g = block_rows(S, study, group).set_index(["distance", "version"])
        for r in V[V.panel == panel].itertuples():
            for col in ("value", "lo", "hi"):
                if not np.isclose(g.loc[(r.distance, r.version), col], getattr(r, col)):
                    raise ValueError(f"{panel} {r.distance} / {r.version}: sizes.csv and panel_values.csv differ")


def cell_size(T: pd.DataFrame) -> str:
    """Responses in one group (model x question x side) of a block, from the counts of its cell-mean rows."""
    C = T[T.version == variation.CELL]
    lo, hi = int(C.cell_min.min()), int(C.cell_max.max())
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def legend(fig, H: float) -> None:
    """One legend row at the top of the figure: the marks of plotting.sources_legend."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(facecolor="#64748B", label="Mean of a group of responses"),
          Line2D([], [], marker="o", ms=4.2, mfc=P.INK, mec="white", mew=0.6, ls="none",
                 label="One response against one response"),
          Line2D([], [], color=P.INK, lw=0.8, marker="|", ms=5, mew=0.8, label="95% confidence interval")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.06 / H), ncol=3, frameon=False,
               fontsize=P.FS["label"], handlelength=1.1, handletextpad=0.5, columnspacing=1.8, borderaxespad=0)


def heading(fig, H: float, col: int, y: float, text: str) -> None:
    """An italic heading over a block, its baseline `y` inches down, from the left edge of the block's axes."""
    P.text_in(fig, H, X_COL[col], y, text, fontsize=P.FS["head"], color=P.INK, style="italic", ha="left",
              va="bottom")


def block(fig, H: float, col: int, top: float, T: pd.DataFrame, no_bar: str = "", xlabel: bool = False):
    """One block: the four distances of one study, sample or stage, at column col (0, 1), `top` inches down."""
    ax = P.ax_in(fig, H, X_COL[col], top, AXW, BH)
    P.sources(ax, T, ROWS, XMAX, labels=col == 0, no_bar=no_bar)
    ax.tick_params(axis="x", pad=2)
    if xlabel:
        ax.set_xlabel("Difference in lean (points)", fontsize=P.FS["label"], color=P.INK, labelpad=3)
    return ax


def main(out: Path = OUT) -> list[Path]:
    """Draw Figure 5 into `out`; returns the files written."""
    P.setup()
    S = read("sizes.csv")
    check(S, read("panel_values.csv"))
    T1 = block_rows(S, "Study 1", S1_GROUP)
    T2 = block_rows(S, "Study 2", variation.POOLED)
    T3 = [block_rows(S, "Study 3", st) for st in config.STAGES]

    # vertical layout, inches from the top
    t_a = 0.40                                  # titles of a and b
    sub_a = t_a + 0.37                          # the heading over b
    top_a = sub_a + 0.07
    t_c = top_a + BH + 0.42                     # title of c
    sub = [t_c + 0.37]                          # stage headings, one per row of stages
    tops = [sub[0] + 0.07]
    sub.append(tops[0] + BH + 0.42)
    tops.append(sub[1] + 0.07)
    note_y = tops[1] + BH + 0.45
    H = note_y + 0.42

    fig = P.plt.figure(figsize=(P.W, H))
    legend(fig, H)

    P.title_in(fig, H, 0.02, t_a, "a", "Study 1: views stated in the question")
    P.title_in(fig, H, X_COL[1] - 0.05, t_a, "b", "Study 2: survey-based memories")
    pooled = variation.POOLED.replace("people", "personas")     # the group's name, in the paper's word
    heading(fig, H, 1, sub_a, pooled[0].upper() + pooled[1:])
    block(fig, H, 0, top_a, T1, no_bar="Study 1 has no personas")
    block(fig, H, 1, top_a, T2)

    P.title_in(fig, H, 0.02, t_c, "c", "Study 3: built personas, at each stage of their memory")
    for i, T in enumerate(T3):
        row, col = divmod(i, 2)
        lines = int(T["lines"].iloc[0])
        heading(fig, H, col, sub[row], f"Stage {i + 1}: {lines} lines of memory")
        block(fig, H, col, tops[row], T, xlabel=row == 1)

    note = ("Each value is the mean absolute difference in lean between responses to the same question that differ "
            "in one thing (the row). Bar: between the means of two groups of responses, one group being one model, "
            f"question and side ({cell_size(T1)} responses in Study 1, {cell_size(T2)} in Study 2, "
            f"{cell_size(T3[0])} in Study 3; judge-corrected); for asking again, between two draws of the same group. "
            "Dot: between two single responses. Another persona on the same side has no bar, as a group holds every "
            "persona of its side.")
    P.text_in(fig, H, 0.02, note_y, "\n".join(P.wrap(note, P.W - 0.1, P.FS["note"])), fontsize=P.FS["note"],
              color=P.MUTED, ha="left", va="top", linespacing=1.2)
    return P.save(fig, out, "figure5")


if __name__ == "__main__":
    for p in main():
        print(f"-> {p.relative_to(config.REPO)}")
