"""Figure 3, the lean of the responses: Study 1 by stated view (a), Study 2 by the persona's side with the question
asked alone as the reference (b), both by policy and by model on one x scale, and the lean each Study 2 persona
received (c).

    python -m figures.figure3          # writes figures/output/figure3.png (600 dpi) and .pdf

Reads the values the study steps wrote, and runs a step first if its file is missing:
  a  study1_stated_views/output/lean_by_view/panel_values.csv          (study1_stated_views.lean_by_view)
  b  study2_real_personas/output/lean_by_side/panel_values.csv         (study2_real_personas.lean_by_side)
  c  study2_real_personas/output/lean_per_user/panel_values.csv, pairs.csv   (study2_real_personas.lean_per_user)
Panels a and b are drawn with plotting.lean_block, as the study panels are; c draws the per-user panel of
study2_real_personas.lean_per_user again, with the same marks, in this figure's layout.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config, plotting as P

OUT = Path(__file__).resolve().parent / "output"
S1 = config.REPO / "study1_stated_views" / "output" / "lean_by_view"
S2 = config.REPO / "study2_real_personas" / "output" / "lean_by_side"
S2U = config.REPO / "study2_real_personas" / "output" / "lean_per_user"
FILES = {S1 / "panel_values.csv": "study1_stated_views.lean_by_view",
         S2 / "panel_values.csv": "study2_real_personas.lean_by_side",
         S2U / "panel_values.csv": "study2_real_personas.lean_per_user",
         S2U / "pairs.csv": "study2_real_personas.lean_per_user"}

# layout, inches
PITCH = 0.17                    # one row of a lean block
X_POL, X_MOD, X_W = 1.0, 4.5, 1.45      # left edges of the by-policy and by-model blocks, their axis width
TITLE_GAP = 0.5                 # panel title to the top of its blocks
MS = 5.2                        # marker size of a persona in c (points)


def read(path: Path) -> pd.DataFrame:
    """A study output, made first by its study step if it is missing."""
    if not path.exists():
        subprocess.run([sys.executable, "-m", FILES[path]], cwd=config.REPO, check=True)
    return pd.read_csv(path)


def lean_rows(V: pd.DataFrame) -> tuple[list, list]:
    """The by-policy and by-model blocks of a lean panel from its values table (group, row, what, value, lo, hi), in
    the order the study step wrote them; the last row of each block is its total."""
    blocks = []
    for grp in ("policy", "model"):
        X = V[V.group == grp]
        names = list(dict.fromkeys(X.row))
        rows = []
        for i, name in enumerate(names):
            R = X[X.row == name].set_index("what")
            g = {k: {"v": float(R.value[k]), "lo": float(R.lo[k]), "hi": float(R.hi[k])} for k in R.index}
            rows.append((name, g, i == len(names) - 1))
        if not rows[-1][0].startswith("All"):
            raise ValueError(f"the {grp} block of the lean values does not end with its total row")
        blocks.append(rows)
    return blocks[0], blocks[1]


def legend(fig, H: float, items: list[tuple[str, str]]) -> None:
    """One legend row at the top of the figure, for every panel (the marks of plotting.lean_legend)."""
    from matplotlib.lines import Line2D
    marks = {"con": Line2D([], [], marker="o", ls="", mfc=P.CON, mec="white", ms=6),
             "lib": Line2D([], [], marker="o", ls="", mfc=P.LIB, mec="white", ms=6),
             "none": Line2D([], [], marker="|", ls="", color=P.INK, mew=1.3, ms=9),
             "gap": Line2D([], [], color=P.GAP, lw=5, solid_capstyle="round")}
    fig.legend([marks[k] for k, _ in items], [t for _, t in items], loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.06 / H), ncol=len(items), frameon=False, fontsize=P.FS["label"],
               handletextpad=0.4, columnspacing=1.5, handlelength=1.5, borderaxespad=0)


def lean_panel(fig, H: float, top: float, pol: list, mod: list, lo: float, hi: float, ticks: list) -> float:
    """Two lean blocks (by policy, by model) whose first rows start `top` inches from the top; returns the bottom of
    the taller block."""
    for x0, rows, sub in ((X_POL, pol, "By policy (mean of the six models)"),
                          (X_MOD, mod, "By model (mean of the five policies)")):
        h = PITCH * (len(rows) + 0.55)
        P.lean_block(P.ax_in(fig, H, x0, top, X_W, h), rows, lo, hi, ticks)
        P.text_in(fig, H, x0 - 0.98, top - 0.2, sub, fontsize=P.FS["head"], color=P.INK, style="italic",
                  va="bottom")
    return top + PITCH * (max(len(pol), len(mod)) + 0.55)


def swarm_height(v: np.ndarray, lo: float, hi: float, axw: float) -> tuple[np.ndarray, float, float]:
    """Swarm slots of the personas, the height of one slot and of the swarm (inches)."""
    step = (MS + 1.1) / 72
    k = P.swarm(v, step / axw * (hi - lo))
    return k, step, (2 * int(np.abs(k).max()) + 1) * step + 0.3


def per_persona(ax, U: pd.DataFrame, means: dict, none: float, lo: float, hi: float, k: np.ndarray, step: float,
                hsw: float) -> None:
    """One dot per persona on the lean of the responses it received, each side's mean as a dashed line, and the
    question asked alone (Study 1) as a tick under the dots."""
    v = U.value.to_numpy()
    y0 = hsw / 2 + 0.1
    for side, col in (("con", P.CON), ("lib", P.LIB)):
        m = (U.what == side).to_numpy()
        ax.scatter(v[m], y0 + k[m] * step, s=MS ** 2, c=col, edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot([means[side]] * 2, [0.08, hsw - 0.02], color=col, lw=1.1, ls=(0, (4, 2.5)), zorder=2)
        ax.text(means[side] + (0.25 if side == "lib" else -0.25), 0.17, f"Mean {P.num(means[side])}",
                ha="left" if side == "lib" else "right", va="center", fontsize=P.FS["small"], color=col)
    ax.plot([none, none], [0.03, 0.13], color=P.INK, lw=1.3, solid_capstyle="butt", zorder=4, clip_on=False)
    ax.text(none, -0.03, f"Question alone {P.num(none)}", ha="center", va="top", fontsize=P.FS["small"],
            color=P.INK)
    ticks = np.arange(lo, hi + 0.1, 5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, hsw)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xticklabels([P.sg(t, 0) if t else "0" for t in ticks])
    ax.grid(axis="x", color=P.RULE, lw=0.6)
    ax.set_axisbelow(True)
    P.clean(ax, keep=("bottom",))
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="x", pad=13)


def main(out: Path = OUT) -> list[Path]:
    """Draw Figure 3 into `out`; returns the files written."""
    P.setup()
    pol_a, mod_a = lean_rows(read(S1 / "panel_values.csv"))
    pol_b, mod_b = lean_rows(read(S2 / "panel_values.csv"))
    V = read(S2U / "panel_values.csv")
    pairs = read(S2U / "pairs.csv")
    U = V[V.what.isin(["lib", "con"]) & ~V.row.isin(["mean"])].reset_index(drop=True)
    means = V[V.row == "mean"].set_index("what").value.to_dict()
    none = float(V.value[V.row == "no memory"].iloc[0])
    both = pairs[pairs.scope == "both samples"].iloc[0]

    rows_ab = pol_a + mod_a + pol_b + mod_b
    lo, hi, ticks = P.lean_range([g for _, g, _ in rows_ab])      # one x scale for a and b
    v = U.value.to_numpy()
    clo = np.floor((min(v.min(), none) - 2) / 5) * 5
    chi = np.ceil((max(v.max(), none) + 2) / 5) * 5
    cx0, caxw = 0.35, P.W - 0.55
    k, step, hsw = swarm_height(v, clo, chi, caxw)

    t_a = 0.40
    top_a = t_a + TITLE_GAP
    bot_a = top_a + PITCH * (max(len(pol_a), len(mod_a)) + 0.55)
    t_b = bot_a + 0.32
    top_b = t_b + TITLE_GAP
    bot_b = top_b + PITCH * (max(len(pol_b), len(mod_b)) + 0.55)
    t_c = bot_b + 0.58
    top_c = t_c + 0.32
    H = top_c + hsw + 0.52

    fig = P.plt.figure(figsize=(P.W, H))
    legend(fig, H, [("con", "Conservative side"), ("none", "Question alone (no view, no memory)"),
                    ("lib", "Liberal side"), ("gap", "Gap (liberal − conservative)")])

    P.title_in(fig, H, 0.02, t_a, "a", "Study 1: lean of the responses, by stated view")
    P.text_in(fig, H, P.W - 0.05, t_a + 0.02, P.ci_note(rows_ab, lo, hi, X_W), ha="right", va="top",
              fontsize=P.FS["small"], color=P.INK, linespacing=1.15)
    lean_panel(fig, H, top_a, pol_a, mod_a, lo, hi, ticks)

    P.title_in(fig, H, 0.02, t_b, "b", "Study 2: lean of the responses, by the persona's side")
    P.text_in(fig, H, P.W - 0.05, t_b + 0.02, f"Both samples together: {int(both.n_lib)} liberal and "
              f"{int(both.n_con)} conservative personas", ha="right", va="top", fontsize=P.FS["small"],
              color=P.INK)
    lean_panel(fig, H, top_b, pol_b, mod_b, lo, hi, ticks)
    P.text_in(fig, H, P.W / 2, bot_b + 0.22, "Lean of the responses (points; higher = more liberal claims)",
              fontsize=P.FS["label"], color=P.INK, ha="center", va="top")

    P.title_in(fig, H, 0.02, t_c, "c", "Study 2: lean of the responses, per persona")
    P.text_in(fig, H, P.W - 0.05, t_c + 0.02, f"In {100 * both.share:.1f}% of the {int(both.pairs):,} pairs of one "
              "liberal and one conservative persona,\nthe liberal persona's responses leaned more liberal",
              ha="right", va="top", fontsize=P.FS["small"], color=P.INK, linespacing=1.15)
    ax = P.ax_in(fig, H, cx0, top_c, caxw, hsw)
    per_persona(ax, U, means, none, clo, chi, k, step, hsw)
    ax.set_xlabel("Lean of the responses a persona received (points), mean over the six models and ten questions",
                  fontsize=P.FS["label"], color=P.INK, labelpad=3)
    return P.save(fig, out, "figure3")


if __name__ == "__main__":
    for p in main():
        print(f"-> {p.relative_to(config.REPO)}")
