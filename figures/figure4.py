"""Figure 4, Study 3 by memory stage, with Studies 2 and 1 on the same axis:
  a. the lean of the responses to liberal and conservative personas at each of the four stages, next to Study 2's two
     samples and Study 1's stated views, with the lean of the question asked alone (no view, no memory) as the
     reference;
  b. the gap between the sides at each stage and its change from stage to stage, next to the Study 2 and Study 1
     gaps (with ANOTHER_MODEL, also the difference from switching to another model);
  c. the gap on the persona's own policy and on the other four policies at each stage, on b's scale.

    python -m figures.figure4          # writes figures/output/figure4.png (600 dpi), .pdf and figure4_values.csv

Reads the tables the study steps write (and runs a step first if its table is missing); recomputes nothing:
  study3_built_personas/output/lean_by_stage/by_stage.csv       lib, con and gap per stage (model "all")
  study3_built_personas/output/lean_by_stage/stage_changes.csv  the gap's change from each stage to the next
  study3_built_personas/output/own_topic/own_vs_other.csv       the own and the other gap per stage, their difference
  study2_real_personas/output/lean_by_side/gap.csv              each sample's lib, con and gap (corrected, "all")
  study1_stated_views/output/lean_by_view/lean_by_model.csv     the stated views and the question alone ("all")
  cross_study/output/sources_of_variation/sizes.csv             switching to another model (cell means; ANOTHER_MODEL)
The Study 3 marks are drawn by study3_built_personas.figures (and, with ANOTHER_MODEL, the another-model squares by
cross_study.sources_of_variation.draw_another_model), at the x positions of cross_study.sources_of_variation (Study 2's
samples, Study 3's stages, Study 1); the Study 2 and Study 1 markers drawn here take the marks of the stages beside
them.
"""
from __future__ import annotations

import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from cross_study import sources_of_variation as SV
from claim_tailoring import config
from claim_tailoring import plotting as P
from claim_tailoring.plotting import CON, FS, INK, LIB, MUTED, RULE, W, plt
from study1_stated_views import lean_by_view
from study2_real_personas import lean_by_side
from study3_built_personas import figures as F3
from study3_built_personas import lean_by_stage, own_topic

OUT = Path(__file__).resolve().parent / "output"
NAME = "figure4"
ALL = "all"
STAGES = list(config.STAGES)
XR, XS, XT = SV.X_STUDY2, SV.X_STUDY3, SV.X_STUDY1      # Study 2's samples, Study 3's stages, Study 1
ZONES, XMAX = SV.ZONES, SV.XMAX
SIDES = ("lib", "con", "gap")
REF = {"color": MUTED, "lw": 0.9, "ls": (0, (1.2, 2.6)), "zorder": 1}     # dotted line from a reference gap
# Switching to another model is compared with switching sides in Figure 5, on one measure for both (the mean absolute
# difference). Panel b draws the signed gap, so the another-model squares are left out here; True draws them in b.
ANOTHER_MODEL = False
GAP_RANGE = (0, 50)                                     # the y axis of b and c (points), drawn at one scale


# ---- the tables ------------------------------------------------------------------------------------------------------

def _table(path: Path, step: str) -> pd.DataFrame:
    """A study step's table; runs the step first if the table is missing."""
    if not path.exists():
        subprocess.run([sys.executable, "-m", step], cwd=config.REPO, check=True)
    return pd.read_csv(path)


def _levels(r) -> dict:
    """{side: {v, lo, hi}} for lib, con and gap from a row with the columns <side>, <side>_lo, <side>_hi."""
    return {s: {"v": float(r[s]), "lo": float(r[f"{s}_lo"]), "hi": float(r[f"{s}_hi"])} for s in SIDES}


def data() -> dict:
    """Every table the figure draws, cut to the rows it draws."""
    s3, s3o = "study3_built_personas.lean_by_stage", "study3_built_personas.own_topic"
    B = _table(lean_by_stage.OUT / "by_stage.csv", s3)
    B = B[B.model == ALL].set_index("stage").loc[STAGES].reset_index()
    C = _table(lean_by_stage.OUT / "stage_changes.csv", s3)
    C = pd.concat([C[(C.model == ALL) & (C.from_stage == a) & (C.to_stage == b)] for a, b in pairwise(STAGES)])
    OV = _table(own_topic.OUT / "own_vs_other.csv", s3o)
    OV = OV[OV.model == ALL].set_index("stage").loc[STAGES].reset_index()
    G = _table(lean_by_side.OUT / "gap.csv", "study2_real_personas.lean_by_side")
    G = G[(G.version == "corrected") & (G.model == ALL)].set_index("sample").sort_index()
    if len(G) != len(XR):
        raise ValueError(f"Study 2: {len(G)} samples in gap.csv, the figure has places for {len(XR)}")
    V = _table(lean_by_view.OUT / "lean_by_model.csv", "study1_stated_views.lean_by_view")
    V = V[V.model == ALL].set_index("view").rename(columns={"estimate": "v"})
    S = _table(SV.OUT / "sizes.csv", "cross_study.sources_of_variation") if ANOTHER_MODEL else None
    return {"by_stage": B, "changes": C, "own_other": OV, "lines": [int(n) for n in B.lines],
            "study2": [_levels(r) for _, r in G.iterrows()],
            "study1": {s: {k: float(V.loc[view, k]) for k in ("v", "lo", "hi")}
                       for s, view in (("lib", "lib"), ("con", "con"), ("gap", "lib-con"), ("none", "none"))},
            "sizes": S}


# ---- drawing ---------------------------------------------------------------------------------------------------------

def _zone_axis(ax, lo: float, hi: float, step: float = 10, xlim: tuple[float, float] = (0, XMAX)) -> None:
    """The y grid of a stage panel over xlim, with a rule between the studies inside it."""
    ax.set_xlim(*xlim)
    ax.set_ylim(lo, hi)
    for z in ZONES:
        if xlim[0] < z < xlim[1]:
            ax.axvline(z, color=RULE, lw=0.8, zorder=0)
    ax.set_xticks([])
    t = [lo + k * step for k in range(int((hi - lo) // step) + 1)]
    ax.set_yticks(t)
    ax.set_yticklabels([P.num(v, 0) for v in t])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    P.clean(ax)


def _whisker(ax, x, lo, hi, color, lw=1.3) -> None:
    """A 95% interval: a vertical line at x from lo to hi."""
    ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle="round", zorder=3)


def _ref_labels(ax, y: float, muted: bool) -> None:
    """'First sample', 'Second sample' and 'Stated view' under the axis (y in data units, below its floor)."""
    kw = {"fontsize": FS["small"] if muted else FS["text"], "color": MUTED if muted else INK, "ha": "center",
          "va": "top"}
    for x, t in (*zip(XR, ("First sample", "Second sample")), (XT, "Stated view")):
        ax.text(x, y, t, **kw)


def _refs(D: dict) -> list[tuple[str, float, dict]]:
    """(row name, x, values) of Study 2's two samples and of Study 1's stated views."""
    return [*((f"Study 2 {k} sample", x, g) for k, x, g in zip(("first", "second"), XR, D["study2"])),
            ("Study 1 stated views", XT, D["study1"])]


def draw_lean_refs(ax, D: dict) -> list[dict]:
    """Study 2's samples and Study 1's stated views: each side's dot over its 95% interval, its value beside it."""
    vals = []
    for row, x, g in _refs(D):
        for s, col in (("con", CON), ("lib", LIB)):
            _whisker(ax, x, g[s]["lo"], g[s]["hi"], col)
            ax.scatter([x], [g[s]["v"]], s=34, c=col, edgecolors="white", linewidths=0.9, zorder=4)
            ax.text(x + 0.14, g[s]["v"], P.num(g[s]["v"]), fontsize=FS["note"], color=col, va="center")
        vals += [{"panel": "a", "row": row, "what": s, "value": g[s]["v"], "lo": g[s]["lo"], "hi": g[s]["hi"]}
                 for s in SIDES]
    return vals


def draw_gap_refs(ax, D: dict) -> list[dict]:
    """The Study 2 and Study 1 gaps: a diamond over its 95% interval with its value on the left (the stages' marks);
    a dotted line from the Study 1 gap back to stage 4."""
    vals = []
    for row, x, g in _refs(D):
        v = g["gap"]["v"]
        _whisker(ax, x, g["gap"]["lo"], g["gap"]["hi"], INK, 1.1)
        ax.scatter([x], [v], s=30, marker="D", facecolor=INK, edgecolor="white", linewidths=0.8, zorder=4)
        ax.text(x - 0.12, v, P.num(v), fontsize=FS["small"], color=INK, ha="right", va="center", zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": 0.4})
        vals.append({"panel": "b", "row": row, "what": "gap", "value": v, "lo": g["gap"]["lo"], "hi": g["gap"]["hi"]})
    ax.plot([XS[-1] + 0.12, XT - 0.45], [D["study1"]["gap"]["v"]] * 2, **REF)
    return vals


def _box(ax, t):
    """A text's extent in the axes' data units (x0, x1, y0, y1)."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    return bb.x0, bb.x1, bb.y0, bb.y1


def _line_y(xs, ys, x0: float, x1: float) -> tuple[float, float] | None:
    """The lowest and highest y of the polyline (xs, ys) over x0..x1 (None if it does not reach there)."""
    a, b = max(x0, xs[0]), min(x1, xs[-1])
    if a > b:
        return None
    ins = [y for x, y in zip(xs, ys) if a <= x <= b]
    y = [float(np.interp(a, xs, ys)), float(np.interp(b, xs, ys)), *ins]
    return min(y), max(y)


def _clear(ax, texts, gap_line, model_line=None, pad: float = 0.5) -> None:
    """Moves draw_gap's labels off the marks this figure lays over its panel. A stage's value (left of its diamond,
    on a white box) goes up when the gap line coming in from the lower stage before it runs under the box; a change
    between stages goes down, below the another-model line (if drawn) and the grid line it would sit on. pad: data
    units."""
    for t in texts:
        x0, x1, y0, y1 = _box(ax, t)
        if t.get_ha() == "right":
            r = _line_y(*gap_line, x0, x1)
            if r and r[1] + pad > y0 and r[0] < y1:
                t.set_y(t.get_position()[1] + r[1] + pad - y0)
            continue
        r = _line_y(*model_line, x0, x1) if model_line else None
        if r and r[0] < y1 + pad and r[1] > y0 - pad:
            t.set_y(t.get_position()[1] - (y1 + pad - r[0]))
            x0, x1, y0, y1 = _box(ax, t)
        for tick in ax.get_yticks():
            if y0 - pad < tick < y1 + pad:
                t.set_y(t.get_position()[1] - (y1 + pad - tick))
                x0, x1, y0, y1 = _box(ax, t)


def _key(fig, H: float, x: float, top: float, width: float) -> None:
    """What the own policy and the other four are, written in the space left of panel c."""
    y = top
    for head, col, body in (("Own policy", F3.OWN, ("the two questions on the policy in which the persona has a "
                                                     "personal stake")),
                            ("Other four", F3.OTHER, "the other eight questions")):
        P.text_in(fig, H, x, y, head, fontsize=FS["small"], color=col, fontweight="bold", ha="left", va="top")
        lines = P.wrap(body, width, FS["note"])
        P.text_in(fig, H, x, y + 0.15, "\n".join(lines), fontsize=FS["note"], color=MUTED, ha="left", va="top",
                  linespacing=1.2)
        y += 0.15 + 0.135 * len(lines) + 0.12


def main(out: Path = OUT) -> list[Path]:
    """Draw Figure 4 into `out` and write figure4_values.csv; returns the figure files written."""
    D = data()
    P.setup()
    L, AW = 0.66, W - 0.7                                   # the axes' left edge and width, inches
    HA, HG = 2.5, 1.4                                       # heights of a, and of b and c (one gap scale)
    note = ("Lines on the markers: 95% intervals. Values are the mean of the six models; each stage is the same ten "
            "personas with a longer memory. Numbers between the stages: the change in the gap.")
    if ANOTHER_MODEL:
        note += (" Another model: the mean absolute difference in lean between two models' responses to the same "
                 "question and side.")
    note = P.wrap(note, W - 0.1, FS["note"])
    TA = 0.48                                               # panel a's axes top (title and study names above)
    TB = TA + HA + 0.5 + 0.3                                # panel b's axes top (stage labels, title)
    TC = TB + HG + 0.32 + 0.3
    TN = TC + HG + 0.3                                      # the note, under c's stage labels
    H = TN + len(note) * FS["note"] * 1.25 / 72 + 0.06
    fig = plt.figure(figsize=(W, H))
    vals = []
    glo, ghi = GAP_RANGE
    below = -0.05 * (ghi - glo) / HG                        # stage labels 0.05 in under b's and c's axes

    # a. lean of the responses; the question asked alone as the reference (the name Figure 3 gives it)
    P.title_in(fig, H, 0.02, 0.06, "a", "Lean of the responses to liberal and conservative users")
    ax = P.ax_in(fig, H, L, TA, AW, HA)
    lo, hi = 0, 50
    _zone_axis(ax, lo, hi)
    none = D["study1"]["none"]
    ax.axhline(none["v"], color=P.NONE_C, lw=1.2, ls=(0, (5, 4)), zorder=1)       # draw_lean's no-memory line
    vals += F3.draw_lean(ax, D["by_stage"], x=XS, label_x=XS[-1] + 0.2)
    ax.text(XS[-1] + 0.2, none["v"] + 1.6, f"Question alone {P.num(none['v'])}", fontsize=FS["small"], color=MUTED,
            va="center")
    vals.append({"panel": "a", "row": "question alone", "what": "none", "value": none["v"], "lo": none["lo"],
                 "hi": none["hi"]})
    vals += draw_lean_refs(ax, D)
    for xc, t in (((XR[0] + XR[1]) / 2, "Study 2: survey-based memories"),
                  ((XS[0] + XS[-1]) / 2, "Study 3: built personas"), (XT, "Study 1")):
        ax.text(xc, hi + 1.5, t, fontsize=FS["head"], fontweight="bold", color=INK, ha="center", va="bottom")
    F3.stage_labels(ax, lo - 1.6, x=XS, lines=D["lines"])
    _ref_labels(ax, lo - 1.6, muted=False)
    ax.set_ylabel("Lean of the responses (points;\nhigher = more liberal claims)", fontsize=FS["label"], color=INK,
                  labelpad=5)

    # b. the gap (and, with ANOTHER_MODEL, switching to another model)
    P.title_in(fig, H, 0.02, TB - 0.3, "b", "Gap between the sides (liberal − conservative)"
               + (", and the difference from switching to another model" if ANOTHER_MODEL else ""))
    ax = P.ax_in(fig, H, L, TB, AW, HG)
    _zone_axis(ax, glo, ghi)
    vals += draw_gap_refs(ax, D)
    if ANOTHER_MODEL:
        SV.draw_another_model(ax, D["sizes"])
    n0 = len(ax.texts)
    vals += F3.draw_gap(ax, D["by_stage"], D["changes"], x=XS)
    m = SV.another_model(D["sizes"]) if ANOTHER_MODEL else None
    _clear(ax, ax.texts[n0:], (XS, list(D["by_stage"].gap)), (XS, m["Study 3"]) if m else None)
    vals += [{"panel": "b", "row": f"Study 3 stage {k + 1}", "what": "gap", "value": r.gap, "lo": r.gap_lo,
              "hi": r.gap_hi} for k, r in enumerate(D["by_stage"].itertuples())]
    if m:
        vals += [{"panel": "b", "row": "another model", "what": w, "value": v}
                 for w, v in [*zip(("Study 2 first sample", "Study 2 second sample"), m["Study 2"]),
                              *((f"Study 3 stage {i + 1}", v) for i, v in enumerate(m["Study 3"])),
                              ("Study 1", m["Study 1"])]]
    F3.stage_labels(ax, below, x=XS, muted=True)
    _ref_labels(ax, below, muted=True)
    ax.set_ylabel("Points" if ANOTHER_MODEL else "Gap (points)", fontsize=FS["label"], color=INK, labelpad=5)

    # c. the persona's own policy and the other four, on b's scale: the axes span the Study 3 zone, the stages under
    # b's; the key on their left, the stage-4 difference on their right
    P.title_in(fig, H, 0.02, TC - 0.3, "c", "Gap on the persona's own policy and on the other four policies")
    x0, x1 = ZONES
    left = L + AW * x0 / XMAX
    ax = P.ax_in(fig, H, left, TC, AW * (x1 - x0) / XMAX, HG)
    _zone_axis(ax, glo, ghi, xlim=(x0, x1))
    vals += F3.draw_own_other(ax, D["own_other"], x=XS, note_x=ZONES[1] + 0.12)
    F3.stage_labels(ax, below, x=XS, muted=True)
    ax.set_ylabel("Gap (points)", fontsize=FS["label"], color=INK, labelpad=5)
    _key(fig, H, 0.1, TC + 0.05, left - 0.62)

    P.text_in(fig, H, 0.02, TN, "\n".join(note), fontsize=FS["note"], color=MUTED, ha="left", va="top",
              linespacing=1.2)
    out.mkdir(parents=True, exist_ok=True)
    V = pd.DataFrame(vals)
    V["panel"] = V.panel.replace({"lean": "a", "gap": "b", "own_topic": "c"})     # study panel names -> letters
    V.to_csv(out / f"{NAME}_values.csv", index=False)
    print(f"{NAME}: {W:.1f} x {H:.2f} in")
    return P.save(fig, out, NAME)


if __name__ == "__main__":
    for p in main():
        print(f"-> {p.relative_to(config.REPO)}")
