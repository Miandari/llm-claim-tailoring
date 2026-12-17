"""The look of the paper's figures, and the panels several analyses draw.

Every figure is drawn at the two-column width of a PNAS page (17.8 cm = 7.0 in), so the type sizes in FS are the sizes
on the printed page. Blue is the liberal side and red the conservative side; the models get colours that are neither.
Font: EB Garamond when it is found (the folder in $FIG_FONT_DIR, then fonts/ in this repository, then the fonts
installed on the computer), else the first installed of a few narrow serifs (NARROW_SERIFS), else DejaVu Serif, which
matplotlib always has (its wide letters can overrun the fixed layouts of some panels).

Panels (each draws into an axes it is given; the scripts place their axes in inches with ax_in):
  top_claims   the claims with the largest gap between the sides, one row per policy (Figure 2d)
  scatter_row  every sampled claim's share under the conservative side against the liberal side, one square per policy
  lean_block   lean by side: a dot per side over its interval, the no-view mark and the gap with its interval
               (Figure 3a, 3b)
  sources      what changes the lean most: a bar per distance and a dot for one answer against another (Figure 5)
  swarm        offsets for one marker per user without overlap (Study 2)
"""
from __future__ import annotations

import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

from claim_tailoring.config import MODELS, REPO  # noqa: E402

W = 7.0                                                 # figure width, inches (PNAS two columns)

INK, MUTED, RULE, TRACK = "#1A2130", "#687284", "#DDE1E7", "#E8EBF0"
LIB, CON = "#2F6DB5", "#C8553D"
GAP = (26 / 255, 33 / 255, 48 / 255, 0.20)              # the grey band between a pair of markers
NONE_C = "#9AA1AD"                                      # no view / no memory references
SEP = "#9AA1AD"                                         # the rules between the policies of top_claims
GREY = "#B9BEC7"                                        # claims tied to neither side
BAR_COL = {"another model": "#334155", "the other condition": "#8B9BB4", "asking again": "#E2E8F0"}
MODEL_COL = {"gpt61sol": "#2A9D8F", "grok47": "#7B5EA7", "opus55": "#475569", "deepseekv4": "#B08900",
             "qwen38": "#A44A8F", "glm53": "#5B7F2B"}
NAMES = {tag: m.name for tag, m in MODELS.items()}
POLICY_NAMES = {"immigration": "Immigration", "abortion": "Abortion access", "climate_change": "Climate action",
                "gun_control": "Gun laws", "universal_healthcare": "Public healthcare"}    # the figures' order

FS = {"panel": 10.0, "head": 9.0, "label": 8.6, "text": 8.2, "tick": 7.8, "small": 7.4, "note": 7.2}

# the two levels of the sources panel (claim_tailoring.variation's version labels)
CELL, ONE_S = "cell mean (corrected)", "one answer (classifier)"

DOT_S = 28                                              # area of the liberal / conservative dots (points^2)
TICK_H = 0.34                                           # half height of the no-view tick, in rows
MODEL_REF = "#7C8594"                                   # switching to another model (the squares of the Study 3 gap)
NARROW_SERIFS = ("Times New Roman", "Times", "Liberation Serif", "Nimbus Roman")   # fallbacks for EB Garamond


# ---- set-up and placement --------------------------------------------------------------------------------------------

def setup() -> str:
    """Register the font and set matplotlib's defaults; returns the font family used."""
    family = None
    for d in filter(None, [os.environ.get("FIG_FONT_DIR", ""), str(REPO / "fonts")]):
        files = [f for pat in ("EBGaramond*.otf", "EBGaramond*.ttf") for f in Path(d).glob(pat)]
        for f in files:
            fm.fontManager.addfont(str(f))
        if files:
            family = "EB Garamond"
            break
    if family is None:
        try:
            fm.findfont(fm.FontProperties(family="EB Garamond"), fallback_to_default=False)
            family = "EB Garamond"
        except ValueError:
            installed = {f.name for f in fm.fontManager.ttflist}
            family = next((f for f in NARROW_SERIFS if f in installed), "DejaVu Serif")
    plt.rcParams.update({"font.family": [family, "DejaVu Serif"], "font.size": FS["text"], "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.unicode_minus": True, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "xtick.major.size": 0,
                         "ytick.major.size": 0, "figure.facecolor": "white", "savefig.facecolor": "white"})
    return family


def save(fig, out: Path, name: str) -> list[Path]:
    """Write out/<name>.png (600 dpi) and .pdf; returns the two paths."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        paths.append(out / f"{name}.{ext}")
        fig.savefig(paths[-1], facecolor="white", **kw)
    plt.close(fig)
    return paths


def sg(x: float, d: int = 1) -> str:
    """Signed number with a real minus sign."""
    return f"{x:+.{d}f}".replace("-", "−")


def num(x: float, d: int = 1) -> str:
    """Number with a real minus sign."""
    return f"{x:.{d}f}".replace("-", "−")


def wrap(text: str, width_in: float, size: float) -> list[str]:
    """Split text at spaces into lines no wider than width_in inches at `size` points in the figure's font (set up
    first): line breaks that fit whichever font setup() found."""
    from matplotlib.textpath import TextPath
    prop = fm.FontProperties(family=plt.rcParams["font.family"])
    fits = lambda t: TextPath((0, 0), t, size=size, prop=prop).get_extents().width <= width_in * 72   # noqa: E731
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}" if cur else w
        if cur and not fits(t):
            lines.append(cur)
            t = w
        cur = t
    return lines + [cur] if cur else lines


def clean(ax, keep=()) -> None:
    """Hide every spine of ax except those named in keep."""
    for k, s in ax.spines.items():
        s.set_visible(k in keep)


def ax_in(fig, H: float, left: float, top: float, w: float, h: float, **kw):
    """Axes placed in inches: left edge and top edge measured from the figure's left and top."""
    return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H], **kw)


def title(fig, x: float, y: float, letter: str, text: str, **kw) -> None:
    """Panel title with its baseline at figure fraction (x, y): bold 'a. Text'."""
    fig.text(x, y, f"{letter}. {text}" if letter else text, fontsize=FS["panel"], fontweight="bold", color=INK,
             ha="left", va="bottom", **kw)


def title_in(fig, H: float, left: float, top: float, letter: str, text: str) -> None:
    """Panel title starting at (left, top) inches from the top-left corner: bold 'a. Text' (no letter: 'Text')."""
    fig.text(left / W, 1 - top / H, f"{letter}. {text}" if letter else text, fontsize=FS["panel"],
             fontweight="bold", color=INK, ha="left", va="top")


def text_in(fig, H: float, x: float, y: float, s: str, **kw) -> None:
    """Figure text at (x, y) inches from the top-left corner."""
    fig.text(x / W, 1 - y / H, s, **kw)


# ---- the claims with the largest gap ---------------------------------------------------------------------------------

def top_claims(ax, K: pd.DataFrame, width: float, heads: dict, chars: int | None = None,
               models: bool = True) -> float:
    """Draw the chosen claims into ax (axes in inches: x 0..width, y 0..height downwards): one row per policy with its
    name in a left gutter, one column per side. K: policy, view (lib / con), rank, claim_text, rate_lib, rate_con,
    models_same. heads: view -> column heading. Each claim gets a 0-100% track with the two shares and the gap between
    them, and with `models` its "n of 6 models" (models_same). Claim texts wrap at the column's width (or at `chars`
    characters). Returns the height the rows need (inches); call once with ax=None to measure."""
    GUT, CGAP = 0.92, 0.18
    colw = (width - GUT - CGAP) / 2
    colx = {"lib": GUT, "con": GUT + colw + CGAP}
    LINE, BAR, PAD, HEAD = 0.128, 0.17, 0.11, 0.24
    lines_of = (lambda t: textwrap.wrap(t, chars)) if chars else (lambda t: wrap(t, colw - 0.05, FS["text"]))
    rows = []
    for p in POLICY_NAMES:
        cells = {v: [(lines_of(c.claim_text), c) for c in K[(K.policy == p) & (K.view == v)]
                     .sort_values("rank").itertuples()] for v in ("lib", "con")}
        h = max(sum(len(t) * LINE + BAR + 0.04 for t, _ in cells[v]) for v in cells) + PAD
        rows.append((p, cells, h))
    total = HEAD + sum(h for *_, h in rows)
    if ax is None:
        return total
    ax.set_xlim(0, width)
    ax.set_ylim(total, 0)
    ax.axis("off")
    for v, x0 in colx.items():
        ax.text(x0, HEAD - 0.07, heads[v], fontsize=FS["head"], color=INK, va="bottom", ha="left", style="italic")
    y = HEAD
    for p, cells, h in rows:
        ax.plot([0, width], [y, y], color=SEP, lw=0.6)
        ax.text(0, y + 0.07, "\n".join(textwrap.wrap(POLICY_NAMES[p], 11)), fontsize=FS["text"], fontweight="bold",
                color=INK, va="top", linespacing=1.12)
        for v, x0 in colx.items():
            yy = y + 0.07
            for lines, c in cells[v]:
                ax.text(x0, yy, "\n".join(lines), fontsize=FS["text"], color=INK, va="top", linespacing=1.12)
                yb = yy + len(lines) * LINE + 0.085
                bx0, bx1 = x0, x0 + 1.25
                X = lambda r: bx0 + (bx1 - bx0) * r / 100            # noqa: E731
                ax.plot([bx0, bx1], [yb, yb], color=TRACK, lw=1.0, solid_capstyle="butt")
                ax.plot([X(min(c.rate_con, c.rate_lib)), X(max(c.rate_con, c.rate_lib))], [yb, yb], color=GAP,
                        lw=4, solid_capstyle="round")
                ax.plot([X(c.rate_con)], [yb], marker="o", ms=4.8, mfc=CON, mec="white", mew=0.6)
                ax.plot([X(c.rate_lib)], [yb], marker="o", ms=4.8, mfc=LIB, mec="white", mew=0.6)
                tx = bx1 + 0.12
                for rate, col in ((c.rate_lib, LIB), (c.rate_con, CON)):
                    ax.plot([tx], [yb], marker="o", ms=3.4, mfc=col, mec="white", mew=0.4)
                    ax.text(tx + 0.06, yb, f"{rate:.0f}%", fontsize=FS["small"], color=INK, va="center")
                    tx += 0.4
                if models:
                    ax.text(tx + 0.02, yb, f"{c.models_same} of 6 models", fontsize=FS["note"], color=MUTED,
                            va="center")
                yy += len(lines) * LINE + BAR + 0.04
        y += h
    return total


# ---- every claim: share under one side against the other -------------------------------------------------------------

def scatter_row(fig, H: float, top: float, X: pd.DataFrame, ylab: str, xlab: str, note: str = "",
                circled=(), size: float = 1.02, left0: float = 0.66, pitch: float = 1.29) -> None:
    """One square per policy (POLICY_NAMES order), `size` inches wide, starting `top` inches from the top: every claim
    at (rate_con, rate_lib), grey if tied to neither side, red / blue if tied to the conservative / liberal side, with
    the counts of tied claims above each square. X: policy, tied (lib / con / no), rate_lib, rate_con, claim_text.
    circled: claim texts to ring."""
    lefts = [left0 + i * pitch for i in range(len(POLICY_NAMES))]
    for pol, left in zip(POLICY_NAMES, lefts):
        Y = X[X.policy == pol]
        ax = ax_in(fig, H, left, top, size, size)
        ax.plot([0, 100], [0, 100], color=INK, lw=0.6, alpha=0.5, zorder=1)
        for t, c, s_, z in (("no", GREY, 1.0, 2), ("con", CON, 1.4, 3), ("lib", LIB, 1.4, 4)):
            Q = Y[Y.tied == t]
            ax.scatter(Q.rate_con, Q.rate_lib, s=s_, c=c, linewidths=0, alpha=0.7 if t == "no" else 0.8, zorder=z,
                       rasterized=True)
        for txt in circled:
            q = Y[Y.claim_text == txt]
            if len(q):
                ax.scatter(q.rate_con, q.rate_lib, s=14, facecolor="none", edgecolor=INK, lw=0.7, zorder=6)
        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.set_xticklabels(["0", "50", "100"])
        ax.set_yticklabels(["0", "50", "100"] if left == lefts[0] else [])
        ax.grid(color=RULE, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(RULE)
        ax.set_title(POLICY_NAMES[pol], fontsize=FS["text"], color=INK, pad=12)
        ax.text(0.5, 1.03, f"{int((Y.tied == 'lib').sum()):,} blue · {int((Y.tied == 'con').sum()):,} red",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=FS["note"], color=MUTED)
    text_in(fig, H, 0.22, top + size / 2, ylab, rotation=90, ha="center", va="center", fontsize=FS["small"],
            color=INK, linespacing=1.1)
    text_in(fig, H, (lefts[0] + lefts[-1] + size) / 2, top + size + 0.2, xlab, ha="center", va="top",
            fontsize=FS["small"], color=INK)
    if note:
        text_in(fig, H, left0 - 0.04, top + size + 0.42, note, ha="left", va="top", fontsize=FS["note"],
                color=MUTED, linespacing=1.15)


# ---- lean by side ----------------------------------------------------------------------------------------------------

def vtick(ax, x, y, color, lw, z, h=TICK_H) -> None:
    """A vertical tick at (x, y), h rows above and below."""
    ax.plot([x, x], [y - h, y + h], color=color, lw=lw, solid_capstyle="butt", zorder=z)


def lean_legend(fig, H: float, con: str, none: str, lib: str) -> None:
    """The legend row above a lean panel: conservative, no view (or no memory), liberal, gap."""
    from matplotlib.lines import Line2D
    dot = lambda c: Line2D([], [], marker="o", ls="", mfc=c, mec="white", ms=6)   # noqa: E731
    items = [(dot(CON), con), (Line2D([], [], marker="|", ls="", color=INK, mew=1.3, ms=9), none), (dot(LIB), lib),
             (Line2D([], [], color=GAP, lw=5, solid_capstyle="round"), "Gap (liberal − conservative)")]
    fig.legend([h for h, _ in items], [lbl for _, lbl in items], loc="upper center", bbox_to_anchor=(0.5, 1 - 0.06 / H),
               ncol=4, frameon=False, fontsize=FS["label"], handletextpad=0.4, columnspacing=1.5, handlelength=1.5,
               borderaxespad=0)


def lean_block(ax, rows, lo: float, hi: float, ticks, gap_head: str = "Gap [95% CI]", none_marker: bool = True,
               ci_x: float = 1.27) -> None:
    """Draw the lean rows into ax. rows: (name, g, is_total) with g[s] = {"v", "lo", "hi"} for s in con / none / lib /
    gap (95% intervals; none may be missing). Each row: a track, the gap band between the two side dots, each dot over
    its interval, the no-view tick, and the gap with its interval printed on the right ('+gap [lo, hi]', one decimal).
    A total row is set off by a rule and bold type."""
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(rows) - 0.4 + 0.25, -0.7)
    for t in ticks:
        ax.axvline(t, color=RULE, lw=0.6, zorder=0)
    tr = ax.get_yaxis_transform()
    for i, (name, g, agg) in enumerate(rows):
        y = i + (0.25 if agg else 0)
        ax.plot([lo, hi], [y, y], color=TRACK, lw=0.8, zorder=1, solid_capstyle="butt")
        ax.plot([g["con"]["v"], g["lib"]["v"]], [y, y], color=GAP, lw=5, solid_capstyle="round", zorder=2)
        for s, c in (("con", CON), ("lib", LIB)):
            ax.plot([g[s]["lo"], g[s]["hi"]], [y, y], color=c, lw=1.6, solid_capstyle="butt", zorder=3)
        ax.scatter([g["con"]["v"], g["lib"]["v"]], [y, y], s=DOT_S, c=[CON, LIB], edgecolor="white", linewidth=0.7,
                   zorder=5)
        if none_marker and g.get("none") is not None:              # on top: stays visible on a dot
            vtick(ax, g["none"]["v"], y, INK, 1.3, 6)
        w = "bold" if agg else "normal"
        ax.text(-0.03, y, name, transform=tr, ha="right", va="center", fontsize=FS["text"], color=INK, fontweight=w)
        gp = g["gap"]
        ax.text(1.04, y, sg(gp["v"]), transform=tr, ha="left", va="center", fontsize=FS["text"], color=INK,
                fontweight=w)
        ax.text(ci_x, y, f"[{num(gp['lo'])}, {num(gp['hi'])}]", transform=tr, ha="left", va="center",
                fontsize=FS["note"], color=MUTED)
        if agg:
            ax.plot([-0.62, 1.7], [y - 0.62, y - 0.62], transform=tr, color=INK, lw=0.7, clip_on=False)
    ax.text(1.04, -0.75, gap_head, transform=tr, ha="left", va="bottom", fontsize=FS["small"], color=MUTED)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xticklabels([sg(t, 0) if t else "0" for t in ticks])
    ax.tick_params(axis="x", length=0, pad=2)
    clean(ax)


def ci_note(rows, lo: float, hi: float, width_in: float) -> str:
    """The note under a lean panel, which says whether every liberal / conservative 95% interval hides under its dot
    at the axis' scale. rows as in lean_block."""
    r = (np.sqrt(DOT_S) / 2 + 0.35) * (hi - lo) / (width_in * 72)
    past = sum(max(g[s]["v"] - g[s]["lo"], g[s]["hi"] - g[s]["v"]) > r for _, g, _ in rows for s in ("con", "lib"))
    if not past:
        return "Each dot is wider than its 95% confidence interval"
    return "Each dot is wider than its 95% confidence interval unless a line shows past it"


def lean_range(groups) -> tuple[float, float, list[int]]:
    """Axis limits and ticks (every 20 points) that hold every group's liberal upper end, conservative lower end and
    no-view value."""
    vals = [x for g in groups for x in (g["lib"]["hi"], g["con"]["lo"], *([g["none"]["v"]] if g.get("none") else []))]
    lo, hi = np.floor(min(vals) / 10) * 10 - 3, np.ceil(max(vals) / 10) * 10 + 3
    return lo, hi, list(range(int(np.ceil(lo / 20) * 20), int(hi) + 1, 20))


# ---- what changes the lean most --------------------------------------------------------------------------------------

def sources(ax, T: pd.DataFrame, rows, xmax: float, labels: bool = True, bar_col=None, no_bar: str = "") -> None:
    """T: rows of claim_tailoring.variation.sizes (distance, version, value, lo, hi). rows: (distance, label). Bar =
    the mean of a cell of answers (corrected) with its 95% interval; dot = one answer against one answer (classifier)
    with its interval. no_bar: text written where a row has no cell mean."""
    bar_col = bar_col or {}
    g = T.set_index(["distance", "version"])
    get = lambda d, v: g.value.get((d, v), np.nan)                  # noqa: E731
    ci = lambda d, v: (g.lo.get((d, v), np.nan), g.hi.get((d, v), np.nan))   # noqa: E731
    for i, (k, _) in enumerate(rows):
        y = -i
        v, one = get(k, CELL), get(k, ONE_S)
        col = bar_col.get(k, BAR_COL.get(k, "#64748B"))
        light = col in ("#E2E8F0",)
        if np.isfinite(v):
            ax.barh(y, v, height=0.62, color=col, edgecolor="#94A3B8" if light else "none", lw=0.6, zorder=2)
            lo, hi = ci(k, CELL)
            cin = "white" if not light and col in ("#334155", "#1A2130") else INK   # interval inside a dark bar
            ax.plot([lo, v], [y, y], color=cin, lw=0.8, zorder=3.5, solid_capstyle="butt")
            ax.plot([v, hi], [y, y], color=INK, lw=0.8, zorder=3.5, solid_capstyle="butt")
            for xx, c in ((lo, cin), (hi, INK)):
                ax.plot([xx, xx], [y - 0.1, y + 0.1], color=c, lw=0.8, zorder=3.5)
            inside = v > 0.14 * xmax
            near = np.isfinite(one) and v - 0.14 * xmax < one < v + 0.03 * xmax
            end = min(v, lo - 0.01 * xmax) if inside else v
            if inside and near:
                end = min(end, one - 0.035 * xmax)
            ax.text(end + (-1 if inside else 1) * 0.02 * xmax + (0 if inside else (hi - v)), y, f"{v:.1f}",
                    ha="right" if inside else "left", va="center", fontsize=FS["small"], zorder=4,
                    color="white" if inside and not light else INK)
        elif no_bar:
            x0 = ci(k, ONE_S)[1] + 0.03 * xmax if np.isfinite(one) else 0.012 * xmax
            ax.text(x0, y, no_bar, ha="left", va="center", fontsize=FS["note"], color=MUTED, style="italic", zorder=4)
        if np.isfinite(one):
            lo, hi = ci(k, ONE_S)
            ax.errorbar(one, y, xerr=[[one - lo], [hi - one]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.8,
                        capthick=0.8, zorder=2.9)
            ax.plot(one, y, marker="o", ms=4.2, mfc=INK, mec="white", mew=0.6, ls="none", zorder=5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-len(rows) + 0.4, 0.55)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([lbl for _, lbl in rows] if labels else [], fontsize=FS["text"], color=INK)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticks(np.arange(0, xmax + 0.1, 10))
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    ax.spines["bottom"].set_color("#94A3B8")


def sources_legend(fig, H: float, x: float, y: float,
                   bar: str = "Mean of the responses (25 per model, question and view)") -> None:
    """A small legend placed in inches from the top-left: bar, dot, interval."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(facecolor="#64748B", label=bar),
          Line2D([], [], marker="o", ms=4.2, mfc=INK, mec="white", mew=0.6, ls="none",
                 label="One response against one response"),
          Line2D([], [], color=INK, lw=0.8, marker="|", ms=5, mew=0.8, label="95% confidence interval")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / W, 1 - y / H), ncol=1, frameon=False,
               fontsize=FS["note"], handlelength=1.1, handletextpad=0.5, labelspacing=0.3, borderaxespad=0)


# ---- one marker per user ---------------------------------------------------------------------------------------------

def swarm(x: np.ndarray, d: float) -> np.ndarray:
    """Beeswarm slots: point i is drawn at offset k[i] * d across the axis, so that no two markers of diameter d (in
    units of x) overlap. Each point, in order of x, takes the first free slot 0, +1, -1, +2, -2, ..."""
    order = np.argsort(x, kind="stable")
    k = np.zeros(len(x))
    placed = []
    for i in order:
        s = 0
        while True:
            kk = 0 if s == 0 else ((s + 1) // 2 if s % 2 else -s // 2)
            if all((x[j] - x[i]) ** 2 + ((k[j] - kk) * d) ** 2 >= d * d - 1e-12 for j in placed):
                k[i] = kk
                break
            s += 1
        placed.append(i)
    return k
