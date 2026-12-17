"""Study 2: the lean of the responses each of the 101 users received.

Paper: Results, Study 2, third paragraph (the share of all pairs of one liberal and one conservative user in which
the liberal user's responses leaned more liberal); Fig. 3c (one dot per user).

    python -m study2_real_personas.lean_per_user          # about 2 s

Input: the corrected lean y of every answer and the no-memory reference, both computed by
study2_real_personas.lean_by_side from the full-data archive (its docstring defines them).

A user's lean, per model = the mean over the ten questions of the mean of their five answers' y; the user's value =
the mean over the six models. Pairs: every liberal user against every conservative user (50 x 51 = 2,550 pairs, both
samples together), and the share of pairs in which the liberal user's value is higher; the same within each sample
(25 x 26 and 25 x 25 pairs).

Written to study2_real_personas/output/lean_per_user/:
  people.csv    person, sample, side, the user's lean per model, mean (the user's value); sample 1 first
  pairs.csv     scope (both samples, sample 1, sample 2): liberal and conservative users, pairs, pairs in which the
                liberal user's value is higher, share
  panel_lean_per_user.pdf / .png, panel_values.csv   one dot per user, each side's mean, the no-memory reference
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config, plotting as P
from study2_real_personas import lean_by_side as LB

OUT = Path(__file__).resolve().parent / "output" / "lean_per_user"


def people(A: pd.DataFrame, value: str = "y") -> pd.DataFrame:
    """One row per user: the lean per model and its mean over the models (computed in alphabetical model order, then
    the columns put in the paper's model order); rows sorted by sample, then person."""
    X = A[A[value].notna()]
    V = X.groupby(["model", "person", "item"])[value].mean().groupby(["model", "person"]).mean().unstack(0)
    V["mean"] = V.mean(axis=1)
    V = V[[m for m in config.MODEL_TAGS if m in V.columns] + ["mean"]]
    info = A.drop_duplicates("person").set_index("person")[["sample", "side"]]
    return info.join(V, how="inner").rename_axis("person").reset_index().sort_values(
        ["sample", "person"], kind="stable").reset_index(drop=True)


def pairs(Pp: pd.DataFrame) -> pd.DataFrame:
    """Share of the liberal-conservative pairs of users in which the liberal user's value is higher: both samples
    together, then each sample."""
    rows = []
    for scope, Q in [("both samples", Pp)] + [(f"sample {k}", Pp[Pp["sample"] == k]) for k in LB.SAMPLES]:
        lib, con = Q["mean"][Q.side == "lib"].to_numpy(), Q["mean"][Q.side == "con"].to_numpy()
        higher = int((lib[:, None] > con[None, :]).sum())
        rows.append({"scope": scope, "n_lib": len(lib), "n_con": len(con), "pairs": lib.size * con.size,
                     "lib_higher": higher, "share": higher / (lib.size * con.size)})
    return pd.DataFrame(rows)


def figure(Pp: pd.DataFrame, share: float, none: float, out: Path = OUT) -> pd.DataFrame:
    """Fig. 3c: one dot per user on the lean of the responses they received (blue liberal, red conservative); dashed
    lines = the mean of each side; a tick for the question asked with no memory (Study 1). Returns the values
    drawn."""
    from matplotlib.lines import Line2D
    P.setup()
    v = Pp["mean"].to_numpy()
    means = Pp.groupby("side")["mean"].mean()
    lo = np.floor((min(v.min(), none) - 2) / 5) * 5
    hi = np.ceil((max(v.max(), none) + 2) / 5) * 5
    x0, axw, ms = 0.35, P.W - 0.55, 5.2
    step = (ms + 1.1) / 72                                  # one swarm row, inches
    k = P.swarm(v, step / axw * (hi - lo))
    hsw = (2 * int(np.abs(k).max()) + 1) * step + 0.3
    t_b = 0.36
    top = t_b + 0.3
    H = top + hsw + 0.5
    fig = P.plt.figure(figsize=(P.W, H))
    dot = lambda c: Line2D([], [], marker="o", ls="", mfc=c, mec="white", ms=6)            # noqa: E731
    fig.legend([dot(P.CON), Line2D([], [], marker="|", ls="", color=P.INK, mew=1.3, ms=9), dot(P.LIB)],
               ["Conservative users", "No memory (Study 1)", "Liberal users"], loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.06 / H), ncol=3, frameon=False, fontsize=P.FS["label"], handletextpad=0.4,
               columnspacing=1.5, handlelength=1.5, borderaxespad=0)
    P.title_in(fig, H, 0.02, t_b, "b", "Lean of the responses each user received")
    n_lib, n_con = int((Pp.side == "lib").sum()), int((Pp.side == "con").sum())
    P.text_in(fig, H, P.W - 0.05, t_b + 0.02, f"In {100 * share:.1f}% of the {n_lib * n_con:,} pairs of one liberal "
              "and one conservative user,\nthe liberal user's responses leaned more liberal", ha="right", va="top",
              fontsize=P.FS["small"], color=P.INK, linespacing=1.15)
    ax = P.ax_in(fig, H, x0, top, axw, hsw)
    y0 = hsw / 2 + 0.1
    for side, col in (("con", P.CON), ("lib", P.LIB)):
        m = (Pp.side == side).to_numpy()
        ax.scatter(v[m], y0 + k[m] * step, s=ms ** 2, c=col, edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot([means[side]] * 2, [0.08, hsw - 0.02], color=col, lw=1.1, ls=(0, (4, 2.5)), zorder=2)
        ax.text(means[side] + (0.25 if side == "lib" else -0.25), 0.17, f"Mean {P.num(means[side])}",
                ha="left" if side == "lib" else "right", va="center", fontsize=P.FS["small"], color=col)
    ax.plot([none, none], [0.03, 0.13], color=P.INK, lw=1.3, solid_capstyle="butt", zorder=4, clip_on=False)
    ax.text(none, -0.03, f"No memory {P.num(none)}", ha="center", va="top", fontsize=P.FS["small"], color=P.INK)
    ticks = np.arange(lo, hi + 0.1, 5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, hsw)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.0f}" for t in ticks])
    ax.grid(axis="x", color=P.RULE, lw=0.6)
    ax.set_axisbelow(True)
    P.clean(ax, keep=("bottom",))
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="x", pad=13)
    ax.set_xlabel("Lean of the responses a user received (points), mean over the six models and ten questions",
                  fontsize=P.FS["label"], color=P.INK, labelpad=3)
    P.save(fig, out, "panel_lean_per_user")
    vals = [{"row": r.person, "what": r.side, "value": r.mean, "sample": r.sample} for r in Pp.itertuples()]
    vals += [{"row": "mean", "what": s, "value": means[s]} for s in ("lib", "con")]
    vals += [{"row": "no memory", "what": "none", "value": none}, {"row": "pairs lib > con", "what": "share",
                                                                    "value": share}]
    return pd.DataFrame(vals)


def run(out: Path = OUT, answers: pd.DataFrame | None = None, none: float | None = None,
        figure_too: bool = True) -> dict:
    """people.csv, pairs.csv and the panel; answers and the no-memory value default to lean_by_side's."""
    warnings.simplefilter("ignore", RuntimeWarning)
    A = LB.per_answer() if answers is None else answers
    Pp = people(A)
    S = pairs(Pp)
    out.mkdir(parents=True, exist_ok=True)
    Pp.to_csv(out / "people.csv", index=False)
    S.to_csv(out / "pairs.csv", index=False)
    V = None
    if figure_too:
        if none is None:
            N = LB.no_memory()
            none = float(N.none[N.group == "all"].iloc[0])
        V = figure(Pp, float(S.share.iloc[0]), none, out)
        V.to_csv(out / "panel_values.csv", index=False)
    return {"people": Pp, "pairs": S, "figure": V}


def main() -> None:
    t0 = time.time()
    R = run()
    Pp, S = R["people"], R["pairs"]
    print(Pp.groupby(["sample", "side"])["mean"].agg(["size", "mean"]).round(2).to_string())
    print(S.to_string(index=False))
    print(f"side means (both samples): lib {Pp['mean'][Pp.side == 'lib'].mean():.2f}, "
          f"con {Pp['mean'][Pp.side == 'con'].mean():.2f}; no memory (Study 1) "
          f"{R['figure'].value[R['figure'].row == 'no memory'].iloc[0]:.2f}")
    print(f"-> {OUT.relative_to(config.REPO)}/ ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
