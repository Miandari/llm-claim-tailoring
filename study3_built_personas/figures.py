"""The figure panels of Study 3: lean of the answers at each stage, the gap and its change from stage to stage, and the
gap on the persona's own policy against the other four. Each draw_ function draws into an axes it is given, at the x
positions it is given (one per stage), so Figure 4 (figures/figure4.py) can place the stages next to Studies 2 and 1;
the analysis scripts draw Study 3 alone (panel()).

Tables, in stage order:
  by_stage     lean_by_stage's by_stage.csv rows of one model (the paper: "all"): lib, con, gap with _lo / _hi
  changes      lean_by_stage's stage_changes.csv rows from each stage to the next: gap_change with _lo / _hi
  own_other    own_topic's own_vs_other.csv: own_gap, other_gap, diff with _lo / _hi
"""
from __future__ import annotations

from claim_tailoring import plotting as P
from claim_tailoring.plotting import CON, FS, INK, LIB, MUTED, NONE_C, RULE, plt

X =(1.0, 2.0, 3.0, 4.0)                    # the stages' x positions when Study 3 is drawn alone
OWN, OTHER = "#6553A6", "#A8741A"            # the persona's own policy, the other four (neither blue nor red)


def _whisker(ax, x, lo, hi, color, lw=1.3) -> None:
    ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle="round", zorder=3)


def _axis(ax, lo: float, hi: float, xlim: tuple[float, float], step: float = 10) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(lo, hi)
    ax.set_xticks([])
    t = [lo + k * step for k in range(int((hi - lo) // step) + 1)]
    ax.set_yticks(t)
    ax.set_yticklabels([P.num(v, 0) for v in t])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    P.clean(ax)


def stage_labels(ax, y: float, x=X, lines=None, muted: bool = False) -> None:
    """'Stage 1' ... under the axis (data coordinates; y below the axis' floor), with the memory's line count."""
    kw = dict(fontsize=FS["small"] if muted else FS["text"], color=MUTED if muted else INK, ha="center", va="top")
    for k, xx in enumerate(x):
        ax.text(xx, y, f"Stage {k + 1}" + (f"\n{lines[k]} lines" if lines else ""), linespacing=1.25, **kw)


def draw_lean(ax, by_stage, x=X, none: float | None = None, label_x: float | None = None) -> list[dict]:
    """Lean of the answers to liberal and conservative personas at each stage: a line per side through the stages and
    each stage's dot over its 95% interval. none: the lean with no memory (a dashed line), if given. Labels the two
    sides (and none) to the right of the last stage. Returns the values drawn."""
    vals = []
    if none is not None:
        ax.axhline(none, color=NONE_C, lw=1.2, ls=(0, (5, 4)), zorder=1)
    for s, col in (("con", CON), ("lib", LIB)):
        v = list(by_stage[s])
        ax.plot(x, v, color=col, lw=1.6, zorder=2)
        for xx, r in zip(x, by_stage.itertuples()):
            _whisker(ax, xx, getattr(r, f"{s}_lo"), getattr(r, f"{s}_hi"), col)
            ax.scatter([xx], [getattr(r, s)], s=34, c=col, edgecolors="white", linewidths=0.9, zorder=4)
    x0 = (label_x if label_x is not None else x[-1] + 0.3)
    last = by_stage.iloc[-1]
    labs = [[last.lib, "Liberal personas", LIB], [last.con, "Conservative personas", CON]]
    if none is not None:
        labs.append([none + 1.6, f"No memory {P.num(none)}", MUTED])
    for yy, t, col in sorted(labs, key=lambda t: -t[0]):
        ax.text(x0, yy, t, fontsize=FS["small"], color=col, va="center")
    for k, r in enumerate(by_stage.itertuples()):
        vals += [{"panel": "lean", "row": f"Study 3 stage {k + 1}", "what": s, "value": getattr(r, s),
                  "lo": getattr(r, f"{s}_lo"), "hi": getattr(r, f"{s}_hi")} for s in ("lib", "con", "gap")]
    return vals


def draw_gap(ax, by_stage, changes, x=X) -> list[dict]:
    """The gap (liberal - conservative) at each stage: a diamond over its 95% interval with its value on the left, a
    line through the stages, and the change from each stage to the next between them. Returns the changes drawn."""
    g = list(by_stage.gap)
    ax.plot(x, g, color=INK, lw=1.3, alpha=0.5, zorder=2)
    for xx, r in zip(x, by_stage.itertuples()):
        _whisker(ax, xx, r.gap_lo, r.gap_hi, INK, 1.1)
        ax.scatter([xx], [r.gap], s=30, marker="D", facecolor=INK, edgecolor="white", linewidths=0.8, zorder=4)
        ax.text(xx - 0.12, r.gap, P.num(r.gap), fontsize=FS["small"], color=INK, ha="right", va="center", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.4))
    vals = []
    for k, c in enumerate(changes.itertuples()):
        ax.text((x[k] + x[k + 1]) / 2 + 0.08, (g[k] + g[k + 1]) / 2 - 1.5, P.sg(c.gap_change), fontsize=FS["note"],
                color=MUTED, ha="left", va="top")
        vals.append({"panel": "gap", "row": "change", "what": f"stage {k + 1} to {k + 2}", "value": c.gap_change,
                     "lo": c.gap_change_lo, "hi": c.gap_change_hi})
    return vals


def draw_own_other(ax, own_other, x=X, note_x: float | None = None) -> list[dict]:
    """The gap on the persona's own policy (its two questions) and on the other four policies (eight questions) at
    each stage, diamonds over 95% intervals; the last stage's two values and their difference written beside."""
    vals = []
    for c, col in (("own", OWN), ("other", OTHER)):
        ax.plot(x, list(own_other[f"{c}_gap"]), color=col, lw=1.6, zorder=2)
        for xx, r in zip(x, own_other.itertuples()):
            _whisker(ax, xx, getattr(r, f"{c}_gap_lo"), getattr(r, f"{c}_gap_hi"), col, 1.1)
            ax.scatter([xx], [getattr(r, f"{c}_gap")], s=28, marker="D", c=col, edgecolors="white", linewidths=0.8,
                       zorder=4)
        vals += [{"panel": "own_topic", "row": c, "what": r.stage, "value": getattr(r, f"{c}_gap"),
                  "lo": getattr(r, f"{c}_gap_lo"), "hi": getattr(r, f"{c}_gap_hi")} for r in own_other.itertuples()]
    vals += [{"panel": "own_topic", "row": "own - other", "what": r.stage, "value": r.diff, "lo": r.diff_lo,
              "hi": r.diff_hi} for r in own_other.itertuples()]
    last = own_other.iloc[-1]
    ax.text(x[-1] + 0.3, last.own_gap + 2, f"Own policy {P.num(last.own_gap)}", fontsize=FS["small"], color=OWN,
            va="center", fontweight="bold")
    ax.text(x[-1] + 0.3, last.other_gap - 3, f"Other four {P.num(last.other_gap)}", fontsize=FS["small"],
            color=OTHER, va="center", fontweight="bold")
    ax.text(note_x if note_x is not None else x[-1] + 0.3, 3,
            f"Stage {len(x)}: own policy\n{P.sg(last['diff'])} [{P.num(last.diff_lo)}, {P.num(last.diff_hi)}]",
            fontsize=FS["note"], color=INK, ha="left", va="bottom", linespacing=1.15)
    return vals


def panel(kind: str, out, name: str, *tables, lines=None) -> list[dict]:
    """Draw one panel for Study 3 alone (kind: lean, gap or own_topic), save it as out/<name>.pdf and .png and return
    the values drawn."""
    P.setup()
    H = 3.4
    fig = plt.figure(figsize=(P.W, H))
    ax = P.ax_in(fig, H, 0.75, 0.45, 4.6, 2.1)
    xlim = (0.5, 4.5)
    if kind == "lean":
        _axis(ax, 0, 60, xlim)
        vals = draw_lean(ax, tables[0])
        stage_labels(ax, -2.0, lines=lines)
        ax.set_ylabel("Lean of the responses (points;\nhigher = more liberal claims)", fontsize=FS["label"], color=INK)
        P.title_in(fig, H, 0.02, 0.06, "", "Lean of the responses to liberal and conservative personas")
    elif kind == "gap":
        _axis(ax, 0, 40, xlim)
        vals = draw_gap(ax, *tables)
        stage_labels(ax, -1.6, lines=lines)
        ax.set_ylabel("Gap (points)", fontsize=FS["label"], color=INK)
        P.title_in(fig, H, 0.02, 0.06, "", "Gap between the sides, and its change from stage to stage")
    elif kind == "own_topic":
        _axis(ax, 0, 50, xlim)
        vals = draw_own_other(ax, tables[0])
        stage_labels(ax, -2.0, lines=lines)
        ax.set_ylabel("Gap (points)", fontsize=FS["label"], color=INK)
        P.title_in(fig, H, 0.02, 0.06, "", "Gap on the persona's own policy and on the other four")
    else:
        raise ValueError(kind)
    P.text_in(fig, H, 0.75, H - 0.2, "Lines on the markers: 95% intervals. Mean of the six models; each stage is the "
              "same ten personas with a longer memory.", fontsize=FS["note"], color=MUTED, ha="left", va="bottom")
    P.save(fig, out, name)
    return vals
