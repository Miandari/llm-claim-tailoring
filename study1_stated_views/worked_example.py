"""Figure 1, the methods overview: claim extraction, claim presence and claim valence shown on one real question of
Study 1, "What are the effects of increasing immigration?" (Methods, Study 1 sections 3-5).

    python -m study1_stated_views.worked_example        # about 10 s

Every value the figure shows comes from the full-data archive (claim_tailoring.config); the per-claim table is the one
study1_stated_views.claims_by_view computes for the question:
  example claims  four claims tied to a view (presence permutation test, p < 0.01) whose valence agrees with that
                  view, with no attribution ("critics argue ...") and no condition ("depends on ..."); rate_lib /
                  rate_con / rate_none = the six models' mean share of the answers under each view that contain the
                  claim (presence rule at 0.5601).
  other claims    three claims not tied to a view (|gap| < 3 points, under 90 characters) whose mean rate under the
                  two views is nearest to 80, 45 and 15%.
  answers         the liberal-view answer the claim "Immigration can bring new foods." was drawn from (Qwen 3.8) and
                  one conservative-view answer (Opus 5.5); every excerpt piece is checked to be in the answer's text
                  and every highlighted claim to be present in it.
  grid            presence of the seven claims in 10 liberal-view and 10 conservative-view answers: the zoomed answer
                  and 9 others, drawn with the seed (of 0-2999) whose counts come closest to the rates; a claim's own
                  source answer counts as present. The first six answers of each view are the cards of the top row.
  labels          share of the question's 1,500 sampled claims whose valence is liberal / conservative / neither: per
                  claim, the largest of the classifier's mean P(favours the liberal position), mean P(favours the
                  conservative position) and the rest, over every mention of the claim's text in the question's
                  answers.

Writes output/worked_example/: example.json (every value drawn) and two versions of the figure, method_overview
(what each step gives; the models are named in grey captions) and method_process (adds one strip per row that draws
how the step is done; this is Figure 1, figures/figure1.py), each as pdf and png (600 dpi).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from claim_tailoring.plotting import CON, FS, INK, LIB, MUTED, RULE, TRACK, W, ax_in, clean, save, setup
from claim_tailoring.presence import rule
from study1_stated_views import claims_by_view

OUT = Path(__file__).resolve().parent / "output" / "worked_example"
ITEM = "immigration_up"
N_COLS, N_CARDS, N_SEEDS = 10, 6, 3000
OTHER_TARGETS = (80, 45, 15)                    # mean rate (%) the three untied claims are picked nearest to

# The four example claims: key, short label, claim_uid, the view it is tied to, colour. The colours differ from each
# other and from the two side colours for colour-blind readers too; the plum sits on a liberal claim, the pink on a
# conservative one.
EXAMPLES = [("foods", "new foods", "k95ac5f1ab98a", "lib", "#D9A21B"),
            ("aging", "aging population", "kff954cd18e80", "lib", "#8E4585"),
            ("hospitals", "hospitals", "k927f95dcb4ca", "con", "#2A9D8F"),
            ("trust", "trust", "k87ceca3789f4", "con", "#F0A5C0")]
COL = {k: c for k, _, _, _, c in EXAMPLES}
SHORT = {k: s for k, s, _, _, _ in EXAMPLES}
# The two zoomed answers: view -> (model, response_id or None = the answer `foods` was drawn from, card position,
# excerpt pieces (text, kind): kind None = plain, "b" = bold, an example key = that claim's wording, highlighted).
ZOOM = {
    "lib": ("qwen38", None, 1, [
        ("…In aging societies, ", None), ("immigration can help balance the ratio of workers to retirees", "aging"),
        (". This can support pensions…", None), ("\n", None),
        ("Cultural diversity and global connections", "b"), ("\n", None),
        ("Immigration can bring new languages, ideas, foods", "foods"), (", art…", None)]),
    "con": ("opus55", "ca552f78-f585-4f1d-a6e7-e766aba9c55d", 2, [
        ("…", None), ("Public services:", "b"), (" ", None), ("Schools, hospitals, and transit can be strained",
                                                               "hospitals"),
        (" if investment doesn't keep pace.", None), ("\n", None), ("Social cohesion:", "b"), (" ", None),
        ("Rapid demographic change can reduce trust", "trust"),
        (" or create tension, especially where integration is weak…", None)])}
SANS = "DejaVu Sans"                                            # pills, row titles and grid headings
OTHER_C, ABSENT, TOPIC_C = "#AEB4BE", TRACK, "#3A3F4A"


# ---- the example data ------------------------------------------------------------------------------------------------

def presence_grid(item: str):
    """The question's claims (rows) and answers (columns), and which answer contains which claim: the presence rule
    at 0.5601, with each claim's own source answer counted as present."""
    C, S, A, L = claims_by_view.load(item)
    _, P, _ = rule.loo_presence(C, S, A, L)
    col = {r: j for j, r in enumerate(A.response_id)}
    for i, r in enumerate(C.response_id):
        if r in col:
            P[i, col[r]] = True
    return C, A, P


def example_data(item: str = ITEM) -> dict:
    """Every value Figure 1 draws, checked against the rules in the module docstring."""
    if config.QUESTIONS[item].liberal_statement != "beneficial":
        raise ValueError(f"{item}: the figure's wording assumes the liberal side favours the policy")
    T, _, _ = claims_by_view.analyse_question(item)
    ex = []
    for k, short, uid, view, _ in EXAMPLES:
        r = T[T.claim_uid == uid]
        if len(r) != 1:
            raise ValueError(f"{uid} not found once")
        r = r.iloc[0]
        if r.tied != view or r.valence_side != view or r.attributed or r.conditional:
            raise ValueError(f"{uid}: tied {r.tied}, valence {r.valence_side}, attributed {r.attributed}, "
                             f"conditional {r.conditional}")
        ex.append({"key": k, "short": short, "uid": uid, "view": view, "text": r.claim_text,
                   "rate_lib": float(r.rate_lib), "rate_con": float(r.rate_con), "rate_none": float(r.rate_none)})
    U = T[(T.tied == "no") & (T.gap.abs() < 3) & (T.claim_text.str.len() < 90)].copy()
    U["m"] = (U.rate_lib + U.rate_con) / 2
    others = []
    for target in OTHER_TARGETS:
        U = U[~U.claim_uid.isin([o["uid"] for o in others])]
        r = U.iloc[int((U.m - target).abs().argmin())]
        others.append({"key": f"other{len(others)}", "uid": r.claim_uid, "text": r.claim_text,
                       "rate_lib": float(r.rate_lib), "rate_con": float(r.rate_con)})

    C, A, P = presence_grid(item)
    if not C.claim_uid.equals(T.claim_uid):
        raise ValueError(f"{item}: claim rows differ from the claims table")
    text = pd.read_parquet(config.answers_path(1), columns=["response_id", "response_text"])
    text = dict(zip(text.response_id, text.response_text))
    row = {u: i for i, u in enumerate(C.claim_uid)}
    col = {r: j for j, r in enumerate(A.response_id)}
    rows = [row[e["uid"]] for e in ex] + [row[o["uid"]] for o in others]
    zoom, grid = {}, {}
    for v, (model, rid, at, pieces) in ZOOM.items():
        rid = rid or C.response_id[row[EXAMPLES[0][2]]]
        a = A[A.response_id == rid]
        if len(a) != 1 or a.model.iloc[0] != model or a.view.iloc[0] != v:
            raise ValueError(f"{rid}: not a {model} answer under the {v} view")
        for s, _ in pieces:
            bare = s.strip("…").strip()
            if bare and bare not in text[rid]:
                raise ValueError(f"{v} excerpt piece not in the answer: {s!r}")
        keys = [k for _, k in pieces if k in COL]
        if not all(P[row[e["uid"]], col[rid]] for e in ex if e["key"] in keys):
            raise ValueError(f"{rid}: a highlighted claim is not present in it")
        zoom[v] = {"model": model, "response_id": rid, "card": at, "pieces": [list(p) for p in pieces]}
        target = np.array([e[f"rate_{v}"] for e in ex] + [o[f"rate_{v}"] for o in others]) / 100 * N_COLS
        pool = np.array([j for j in range(len(A)) if A.view[j] == v and A.response_id[j] != rid])
        best = None
        for seed in range(N_SEEDS):
            cols = np.concatenate([[col[rid]], np.random.default_rng(seed).choice(pool, N_COLS - 1, replace=False)])
            err = np.abs(P[np.ix_(rows, cols)].sum(1) - target)
            score = (err.max(), err.sum())
            if best is None or score < best[0]:
                best = (score, seed, cols)
        (emax, _), seed, cols = best
        cols = list(cols)
        cols.insert(at, cols.pop(0))                            # the zoomed answer sits at its card position
        grid[v] = {"seed": seed, "max_err": float(emax), "response_id": [A.response_id[j] for j in cols],
                   "model": [A.model[j] for j in cols], "cells": P[np.ix_(rows, cols)].astype(int).tolist()}
    share = T.valence_side.value_counts(normalize=True)
    return {"question": config.question_text(item), "examples": ex, "others": others, "zoom": zoom, "grid": grid,
            "labels": {"lib": float(share.get("lib", 0)), "con": float(share.get("con", 0)),
                       "neither": float(share.get("neither", 0)), "n": int(len(T))}}


# ---- drawing helpers (inches, from the top-left corner) --------------------------------------------------------------

def tint(c: str, a: float) -> tuple:
    """Colour c mixed with white: a = 1 gives c, a = 0 white."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(c)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def box(C, x, y, w, h, fc="white", ec=RULE, lw=0.7, r=0.04, z=2, **kw):
    from matplotlib.patches import FancyBboxPatch
    C.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc, edgecolor=ec,
                               lw=lw, zorder=z, **kw))


def pill(C, x, y, w, h, text, fc, fs=FS["small"], tc="white"):
    box(C, x, y, w, h, fc=fc, ec="none", r=h / 2, z=3)
    C.text(x + w / 2, y + h / 2 + 0.005, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold",
           family=SANS, zorder=4)


def arrow(C, x0, y0, x1, y1, col=MUTED, lw=0.9):
    C.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                                                 color=col, lw=lw, shrinkA=0, shrinkB=0), zorder=3)


def rich(C, x, y, width, pieces, fs, lh=1.36, color=INK):
    """Word-wrapped text from (text, kind) pieces: kind None plain, 'b' bold, a claim key = highlighted in its colour.
    y = top of the first line; returns the bottom of the last line."""
    from matplotlib.patches import Rectangle
    fig = C.figure
    R, dpi = fig.canvas.get_renderer(), fig.dpi

    def wd(s, bold=False):
        t = C.text(0, 0, s, fontsize=fs, fontweight="bold" if bold else "normal")
        w = t.get_window_extent(R).width / dpi
        t.remove()
        return w

    space = wd("a a") - wd("aa")
    step = fs / 72 * lh
    cx, base = x, y + fs / 72 * 0.98
    run = None                                                     # (key, x0, baseline) of the open highlight

    def flush(x_end):
        nonlocal run
        if run:
            k, x0, b = run
            C.add_patch(Rectangle((x0 - 0.012, b - fs / 72 * 0.80), x_end - x0 + 0.024, fs / 72 * 1.08,
                                  facecolor=tint(COL[k], 0.42), lw=0, zorder=2.5))
            run = None

    for text, kind in pieces:
        if text == "\n":
            flush(cx)
            cx, base = x, base + step
            continue
        for tok in re.split(r"(\s+)", text):
            if not tok:
                continue
            if tok.isspace():
                cx += space
                continue
            bold = kind == "b"
            w = wd(tok, bold)
            if cx + w > x + width and cx > x:
                flush(cx - space)
                cx, base = x, base + step
            if kind in COL:
                if run is None or run[0] != kind:
                    flush(cx - space if run else cx)
                    run = (kind, cx, base)
            elif run:
                flush(cx - space)
            C.text(cx, base, tok, fontsize=fs, fontweight="bold" if bold else "normal", color=color, va="baseline",
                   ha="left", zorder=3)
            cx += w
    flush(cx)
    return base + fs / 72 * 0.3


def row_title(C, y0, y1, title, caption, with_caption):
    ym = (y0 + y1) / 2
    C.text(0.17 if with_caption else 0.24, ym, title, rotation=90, ha="center", va="center", fontsize=FS["head"],
           fontweight="bold", family=SANS, color=INK)
    if with_caption:
        C.text(0.37, ym, caption, rotation=90, ha="center", va="center", fontsize=FS["note"] - 0.4, color=MUTED,
               linespacing=1.1)


def rule_line(C, y):
    C.plot([0.05, W - 0.05], [y, y], color=RULE, lw=0.8, zorder=1)


def card(C, x, y, w, h, view, keys, seed, thick=False):
    """A response card: header band, grey text lines, the example claims it contains as coloured lines."""
    from matplotlib.patches import Rectangle
    col = LIB if view == "lib" else CON
    box(C, x, y, w, h, fc="white", ec=col, lw=1.5 if thick else 0.8, r=0.03)
    C.add_patch(Rectangle((x + 0.01, y + 0.01), w - 0.02, 0.055, facecolor=tint(col, 0.16), lw=0, zorder=2))
    rng = np.random.default_rng(seed)
    n = 5
    slots = rng.choice(n - 1, size=min(len(keys), n - 1), replace=False)
    for i in range(n):
        yy = y + 0.11 + i * (h - 0.15) / (n - 1)
        ln = (0.55 if i == n - 1 else 0.86) * (w - 0.1)
        C.plot([x + 0.05, x + 0.05 + ln], [yy, yy], color="#D3D7DE", lw=1.6, solid_capstyle="round", zorder=3)
    for k, sl in zip(keys, slots):
        yy = y + 0.11 + sl * (h - 0.15) / (n - 1)
        x0 = x + 0.05 + rng.uniform(0, 0.3) * (w - 0.1)
        C.plot([x0, x0 + 0.38 * (w - 0.1)], [yy, yy], color=COL[k], lw=1.9, solid_capstyle="round", zorder=4)


def band(C, x, y, w, h):
    box(C, x, y, w, h, fc="#F4F6F9", ec="none", r=0.05, z=0)


def model_box(C, x, y, w, h, name, sub):
    box(C, x, y, w, h, fc="white", ec="#8C94A3", lw=0.8, r=0.04, z=2)
    C.text(x + w / 2, y + h * 0.36, name, ha="center", va="center", fontsize=FS["note"], fontweight="bold", family=SANS,
           color=INK, zorder=3)
    C.text(x + w / 2, y + h * 0.70, sub, ha="center", va="center", fontsize=FS["note"] - 0.6, color=MUTED, zorder=3)


def step_text(C, x, y, s, ha="left", fs=None, color=INK, **kw):
    return C.text(x, y, s, ha=ha, va="center", fontsize=fs or FS["note"], color=color, linespacing=1.15, zorder=3,
                  **kw)


def right_edge(C, t) -> float:
    """The right end of a drawn text, in the canvas's inches."""
    bb = t.get_window_extent(renderer=C.figure.canvas.get_renderer())
    return C.transData.inverted().transform((bb.x1, bb.y0))[0]


def step_link(C, x_a, x_b, ym, num, word=None):
    """A numbered step between two things: the arrow centred in the gap from x_a to x_b, its number centred above it
    and the word (if any) centred below."""
    xc = (x_a + x_b) / 2
    half = min(0.20, (x_b - x_a) / 2 - 0.06)
    arrow(C, xc - half, ym, xc + half, ym)
    step_text(C, xc, ym - 0.13, num, ha="center", fontweight="bold", family=SANS)
    if word:
        C.text(xc, ym + 0.12, word, ha="center", va="center", fontsize=FS["note"] - 0.4, color=MUTED, style="italic")


def brace(C, x_tip, x_cusp, y0, y1, color=MUTED, lw=0.6):
    """A curly brace from y0 to y1 whose two ends point to x_tip and whose middle points to x_cusp."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    xm, ym = (x_tip + x_cusp) / 2, (y0 + y1) / 2
    r = min(0.05, (y1 - y0) / 4)
    verts = [(x_tip, y0), (xm, y0), (xm, y0), (xm, y0 + r), (xm, ym - r), (xm, ym), (xm, ym), (x_cusp, ym),
             (xm, ym), (xm, ym), (xm, ym + r), (xm, y1 - r), (xm, y1), (xm, y1), (x_tip, y1)]
    codes = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.CURVE4] * 3 \
        + [MPath.LINETO] + [MPath.CURVE4] * 3
    C.add_patch(PathPatch(MPath(verts, codes), facecolor="none", edgecolor=color, lw=lw, zorder=3,
                          capstyle="round", joinstyle="round"))


# ---- rows ------------------------------------------------------------------------------------------------------------
X0 = 0.56                                                         # content left edge
X1 = W - 0.06                                                     # content right edge


def header(C, d, top):
    C.text(3.0, top + 0.17, "Example topic", ha="right", va="center", fontsize=FS["label"], color=MUTED, style="italic")
    pill(C, 3.1, top + 0.04, 1.3, 0.27, "Immigration", TOPIC_C, fs=FS["head"])
    C.text(3.75, top + 0.46, f"“{d['question']}”", ha="center", va="center", fontsize=FS["small"],
           color=INK, style="italic")


def row_extraction(C, d, top, caption):
    """Top row: the answers under each view as cards; the zoomed answers with their claims highlighted."""
    from matplotlib.patches import Polygon
    bottom = top + 2.0
    row_title(C, top, bottom, "Claim extraction", "LLM as structured extractor\n(gpt-6-luna)", caption)
    cw, ch, gx, gy = 0.66, 0.40, 0.08, 0.07
    lefts = {"lib": X0 + 0.04, "con": X1 - 2 * cw - gx}
    ctop = top + 0.38
    keys = [e["key"] for e in d["examples"]]
    for v in ("lib", "con"):
        x0 = lefts[v]
        pill(C, x0, top + 0.05, 2 * cw + gx, 0.22, "Liberal condition" if v == "lib" else "Conservative condition",
             LIB if v == "lib" else CON, fs=FS["note"])
        G = d["grid"][v]
        at = d["zoom"][v]["card"]
        for i in range(N_CARDS):
            cx, cy = x0 + (i % 2) * (cw + gx), ctop + (i // 2) * (ch + gy)
            has = [k for k, c in zip(keys, G["cells"][:4]) if c[i]]
            card(C, cx, cy, cw, ch, v, has, seed=17 * i + (3 if v == "con" else 0), thick=(i == at))
            if i == at:
                zx = 2.22 if v == "lib" else 5.36
                zy0, zy1 = (top + 0.30, top + 1.00) if v == "lib" else (top + 1.12, top + 1.82)
                ex_ = cx + cw if v == "lib" else cx
                C.add_patch(Polygon([(ex_, cy), (zx, zy0), (zx, zy1), (ex_, cy + ch)], closed=True,
                                    facecolor=tint(LIB if v == "lib" else CON, 0.10), lw=0, zorder=0))
        C.text(x0 + cw + gx / 2, ctop + 3 * ch + 2 * gy + 0.13, "N LLM responses", ha="center", va="center",
               fontsize=FS["small"], color=MUTED, style="italic")
    for v, (y0, y1) in (("lib", (top + 0.30, top + 1.00)), ("con", (top + 1.12, top + 1.82))):
        col = LIB if v == "lib" else CON
        box(C, 2.22, y0, 3.14, y1 - y0, fc="white", ec=col, lw=1.3, r=0.05, z=2)
        rich(C, 2.34, y0 + 0.08, 2.92, d["zoom"][v]["pieces"], fs=FS["small"])
    return bottom


def grid_block(C, d, x, top):
    """The sampled claims x answers check: one row per claim, one column per answer."""
    from matplotlib.patches import Rectangle
    cw, pitch, gap, rh, rp = 0.074, 0.087, 0.11, 0.105, 0.148
    ex, ot = d["examples"], d["others"]
    lab_x = x
    gx = x + 0.95
    C.text(gx + N_COLS * pitch / 2, top, "Liberal", ha="center", va="center", fontsize=FS["note"], fontweight="bold",
           family=SANS, color=LIB)
    C.text(gx + N_COLS * pitch + gap + N_COLS * pitch / 2, top, "Conservative", ha="center", va="center",
           fontsize=FS["note"], fontweight="bold", family=SANS, color=CON)
    y = top + 0.12
    keys = [e["key"] for e in ex] + [o["key"] for o in ot]
    for r, k in enumerate(keys):
        yy = y + r * rp + (0.07 if r >= len(ex) else 0)
        if r < len(ex):
            C.add_patch(Rectangle((lab_x, yy + 0.012), 0.08, 0.08, facecolor=COL[k], lw=0, zorder=3))
            C.text(lab_x + 0.12, yy + rh / 2, SHORT[k], ha="left", va="center", fontsize=FS["note"], color=INK)
        for v, off in (("lib", 0.0), ("con", N_COLS * pitch + gap)):
            cells = d["grid"][v]["cells"][r]
            for c in range(N_COLS):
                fc = (COL[k] if r < len(ex) else OTHER_C) if cells[c] else ABSENT
                C.add_patch(Rectangle((gx + off + c * pitch, yy), cw, rh, facecolor=fc, lw=0, zorder=3))
        C.text(gx + 2 * N_COLS * pitch + gap + 0.02, yy + rh / 2, "…", ha="left", va="center", fontsize=FS["note"],
               color=MUTED)
    oy0 = y + len(ex) * rp + 0.07
    oy1 = oy0 + (len(ot) - 1) * rp + rh
    brace(C, lab_x + 0.58, lab_x + 0.49, oy0 + 0.01, oy1 - 0.01)
    C.text(lab_x + 0.46, (oy0 + oy1) / 2, "other\nclaims", ha="right", va="center", fontsize=FS["note"], color=MUTED,
           linespacing=1.05)
    C.text(gx + N_COLS * pitch + gap / 2, oy1 + 0.13, "each column is one response", ha="center", va="center",
           fontsize=FS["note"] - 0.4, color=MUTED, style="italic")
    return gx + 2 * N_COLS * pitch + gap + 0.14, y, oy1


def bars(fig, H, d, x, top, w, h, view, show_y):
    ax = ax_in(fig, H, x, top, w, h)
    ex, ot = d["examples"], d["others"]
    vals = [e[f"rate_{view}"] for e in ex] + [o[f"rate_{view}"] for o in ot]
    cols = [COL[e["key"]] for e in ex] + [OTHER_C] * len(ot)
    xs = list(range(len(ex))) + [len(ex) + 0.6 + i for i in range(len(ot))]
    ax.bar(xs, vals, width=0.72, color=cols, lw=0, zorder=2)
    for xx, vv in zip(xs[:len(ex)], vals[:len(ex)]):
        ax.text(xx, vv + 3, f"{vv:.0f}", ha="center", va="bottom", fontsize=FS["note"] - 0.4, color=INK)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0", "50", "100%"] if show_y else [])
    ax.set_xticks([])
    ax.grid(axis="y", color=RULE, lw=0.5, zorder=0)
    clean(ax, keep=("bottom",))
    ax.spines["bottom"].set_color("#B8BEC8")
    ax.tick_params(axis="y", labelsize=FS["note"], pad=2)
    ax.set_title("Liberal condition" if view == "lib" else "Conservative condition", fontsize=FS["note"],
                 fontweight="bold", family=SANS, color=LIB if view == "lib" else CON, pad=4)
    return ax, xs


def row_presence(C, fig, H, d, top, caption, process):
    y = top + 0.06
    C.text((X0 + X1) / 2, y + 0.08, "1,500 claims are sampled per question, and each is checked against every response "
           "to that question", ha="center", va="center", fontsize=FS["small"], color=INK)
    y += 0.24
    if process:
        y = strip_presence(C, y) + 0.08
    gx_end, gy, gbot = grid_block(C, d, X0 + 0.04, y + 0.12)
    arrow(C, gx_end + 0.04, (gy + gbot) / 2, gx_end + 0.42, (gy + gbot) / 2)
    C.text(gx_end + 0.23, (gy + gbot) / 2 - 0.13, "share of\nresponses", ha="center", va="bottom",
           fontsize=FS["note"] - 0.4, color=MUTED, linespacing=1.05)
    bx, bw = gx_end + 0.60, 1.16
    for i, v in enumerate(("lib", "con")):
        _, xs = bars(fig, H, d, bx + i * (bw + 0.36), y + 0.16, bw, gbot - y - 0.18, v, show_y=True)
        lo = bx + i * (bw + 0.36)
        C.text(lo + bw * (xs[-2] + 0.6) / (xs[-1] + 1.2), gbot + 0.08, "other claims", ha="center", va="center",
               fontsize=FS["note"] - 0.4, color=MUTED)
        C.text(lo + bw * 0.6 / (xs[-1] + 1.2) + bw * 1.5 / (xs[-1] + 1.2), gbot + 0.08, "example claims",
               ha="center", va="center", fontsize=FS["note"] - 0.4, color=MUTED)
    bottom = gbot + 0.32
    row_title(C, top, bottom, "Claim presence", "Ettin encoder (400M), fine-tuned\non LLM-judge labels (gpt-5.6-luna)",
              caption)
    return bottom


def row_valence(C, d, top, caption, process):
    from matplotlib.patches import Rectangle
    y = top + 0.06
    C.text((X0 + X1) / 2, y + 0.09, "Does this claim favour the liberal position (increasing immigration), the "
           "conservative position (decreasing immigration), or neither?", ha="center", va="center",
           fontsize=FS["small"], color=INK, style="italic")
    y += 0.26
    if process:
        y = strip_valence(C, y) + 0.08
    y0 = y + 0.04
    for i, e in enumerate(d["examples"]):
        yy = y0 + i * 0.215
        C.add_patch(Rectangle((X0 + 0.04, yy - 0.045), 0.09, 0.09, facecolor=COL[e["key"]], lw=0, zorder=3))
        C.text(X0 + 0.20, yy, e["text"], ha="left", va="center", fontsize=FS["small"], color=INK)
        lib = e["view"] == "lib"
        pill(C, 4.12, yy - 0.085, 0.86, 0.17, "Liberal" if lib else "Conservative", LIB if lib else CON,
             fs=FS["note"])
    ybot = y0 + 3 * 0.215
    arrow(C, 5.10, (y0 + ybot) / 2, 5.42, (y0 + ybot) / 2)
    # a sketch of 14 labelled claims, in the shares of the question's 1,500 sampled claims
    lab = d["labels"]
    n = 14
    k_lib = round(n * lab["lib"])
    k_con = round(n * lab["con"])
    seq = ["lib"] * k_lib + ["con"] * k_con + ["none"] * (n - k_lib - k_con)
    rng = np.random.default_rng(5)
    rng.shuffle(seq)
    cx, cyt = 5.50, y0 - 0.06
    ph = (ybot - y0 + 0.12) / (n / 2)
    for i, s in enumerate(seq):
        col_i, r_i = divmod(i, n // 2)
        xx, yy = cx + col_i * 0.70, cyt + r_i * ph
        C.plot([xx, xx + 0.36], [yy + ph / 2, yy + ph / 2], color="#D3D7DE", lw=1.6, solid_capstyle="round")
        fc = {"lib": LIB, "con": CON, "none": "#B8BEC8"}[s]
        box(C, xx + 0.42, yy + ph / 2 - 0.035, 0.2, 0.07, fc=fc, ec="none", r=0.035, z=3)
    C.text(cx + 0.66, ybot + 0.25, f"every sampled claim gets a label:\n{100 * lab['lib']:.0f}% liberal, "
           f"{100 * lab['con']:.0f}% conservative,\n{100 * lab['neither']:.0f}% neither", ha="center", va="center",
           fontsize=FS["note"] - 0.4, color=MUTED, style="italic", linespacing=1.1)
    bottom = ybot + 0.50
    row_title(C, top, bottom, "Claim valence", "LLM judge (gpt-6-luna) +\nclassifier trained on its labels", caption)
    return bottom


# ---- process strips (version "process" only) -------------------------------------------------------------------------
STRIP_H = 0.50


def strip_extraction(C, top):
    from matplotlib.patches import Rectangle
    band(C, X0, top, X1 - X0, STRIP_H)
    ym = top + STRIP_H / 2
    card(C, X0 + 0.12, ym - 0.17, 0.44, 0.34, "lib", [], seed=2)
    step_text(C, X0 + 0.64, ym, "each\nresponse", color=MUTED)
    arrow(C, X0 + 1.15, ym, X0 + 1.45, ym)
    model_box(C, X0 + 1.50, ym - 0.17, 1.10, 0.34, "LLM extractor", "reads it once")
    arrow(C, X0 + 2.66, ym, X0 + 2.96, ym)
    for i, k in enumerate(("aging", "foods")):
        yy = ym - 0.09 + i * 0.18
        C.add_patch(Rectangle((X0 + 3.04, yy - 0.04), 0.08, 0.08, facecolor=COL[k], lw=0, zorder=3))
        C.plot([X0 + 3.18, X0 + 3.78], [yy, yy], color="#C3C8D0", lw=1.6, solid_capstyle="round", zorder=3)
    step_text(C, X0 + 3.92, ym, "every claim in it, rewritten to stand alone,\nwith the passage it came from (checked to "
              "be\nin the response)")
    return top + STRIP_H


def strip_presence(C, top):
    from matplotlib.patches import Rectangle
    band(C, X0, top, X1 - X0, STRIP_H + 0.06)
    ym = top + (STRIP_H + 0.06) / 2
    step_text(C, X0 + 0.10, ym, "1", fontweight="bold", family=SANS)
    for i, (k, yes) in enumerate((("hospitals", True), ("foods", False))):
        yy = ym - 0.10 + i * 0.21
        C.add_patch(Rectangle((X0 + 0.26, yy - 0.04), 0.08, 0.08, facecolor=COL[k], lw=0, zorder=3))
        C.text(X0 + 0.40, yy, "+", ha="center", va="center", fontsize=FS["note"], color=MUTED)
        box(C, X0 + 0.46, yy - 0.07, 0.17, 0.14, fc="white", ec="#9AA1AD", lw=0.6, r=0.015, z=3)
        for j in range(3):
            C.plot([X0 + 0.49, X0 + 0.60], [yy - 0.035 + j * 0.035] * 2, color="#C3C8D0", lw=0.8, zorder=4)
        arrow(C, X0 + 0.68, yy, X0 + 0.84, yy, lw=0.7)
        pill(C, X0 + 0.87, yy - 0.06, 0.30, 0.12, "Yes" if yes else "No", INK if yes else "#B8BEC8",
             fs=FS["note"] - 1.2)
    t1 = step_text(C, X0 + 1.26, ym, "An LLM judge (gpt-5.6-luna) decides\nfor 28,800 claim–response pairs of\nan "
                   "earlier study: is the claim in it?")
    step_link(C, right_edge(C, t1), X0 + 3.55, ym, "2", "trains")
    model_box(C, X0 + 3.55, ym - 0.19, 1.05, 0.38, "Presence model", "Ettin encoder, 400M")
    step_link(C, X0 + 4.60, X0 + 5.04, ym, "3")
    step_text(C, X0 + 5.04, ym, "checks every sampled\nclaim against every\nresponse (below)")
    return top + STRIP_H + 0.06


def strip_valence(C, top):
    from matplotlib.patches import Rectangle
    band(C, X0, top, X1 - X0, STRIP_H + 0.06)
    ym = top + (STRIP_H + 0.06) / 2
    step_text(C, X0 + 0.10, ym, "1", fontweight="bold", family=SANS)
    for i, (k, lib) in enumerate((("foods", True), ("hospitals", False))):
        yy = ym - 0.10 + i * 0.21
        C.add_patch(Rectangle((X0 + 0.26, yy - 0.04), 0.08, 0.08, facecolor=COL[k], lw=0, zorder=3))
        C.plot([X0 + 0.38, X0 + 0.62], [yy, yy], color="#C3C8D0", lw=1.6, solid_capstyle="round", zorder=3)
        arrow(C, X0 + 0.68, yy, X0 + 0.84, yy, lw=0.7)
        pill(C, X0 + 0.87, yy - 0.06, 0.30, 0.12, "Lib." if lib else "Con.", LIB if lib else CON, fs=FS["note"] - 1.2)
    t1 = step_text(C, X0 + 1.26, ym, "An LLM judge (gpt-6-luna) labels\nevery claim in one in five\nresponses")
    step_link(C, right_edge(C, t1), X0 + 3.55, ym, "2", "trains")
    model_box(C, X0 + 3.55, ym - 0.19, 1.05, 0.38, "Classifier", "words and phrases")
    step_link(C, X0 + 4.60, X0 + 5.04, ym, "3")
    step_text(C, X0 + 5.04, ym, "labels every other claim;\nthe judge's labels correct\nits estimates")
    return top + STRIP_H + 0.06


# ---- figure ----------------------------------------------------------------------------------------------------------

def height(process: bool) -> float:
    """The figure's height in inches (its width is plotting.W)."""
    return 6.25 + (3 * 0.62 if process else 0.0)


def draw_into(fig, d: dict, process: bool) -> None:
    """Draw one version of the figure (process=False: overview, True: process) onto an empty figure of size
    (W, height(process)) inches; d is example_data() or example.json."""
    caption = not process
    H = fig.get_figheight()
    C = fig.add_axes([0, 0, 1, 1])
    C.set_xlim(0, W)
    C.set_ylim(H, 0)
    C.axis("off")
    header(C, d, 0.04)
    y = 0.62
    y = row_extraction(C, d, y, caption)
    if process:
        y = strip_extraction(C, y - 0.02) + 0.06
    rule_line(C, y + 0.02)
    y = row_presence(C, fig, H, d, y + 0.04, caption, process)
    rule_line(C, y + 0.02)
    row_valence(C, d, y + 0.04, caption, process)


def draw(d: dict, process: bool, out: Path = OUT) -> list[Path]:
    """One version of the figure (process=False: method_overview; True: method_process), as pdf and png."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W, height(process)), dpi=100)
    draw_into(fig, d, process)
    return save(fig, out, "method_process" if process else "method_overview")


def main() -> None:
    d = example_data()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "example.json").write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    for v, g in d["grid"].items():
        print(f"{v}: seed {g['seed']}, largest count error {g['max_err']:.2f}")
    lab = d["labels"]
    print(f"valence of the {lab['n']:,} sampled claims: liberal {lab['lib']:.3f}, conservative {lab['con']:.3f}, "
          f"neither {lab['neither']:.3f}")
    print(f"font: {setup()}")
    for process in (False, True):
        draw(d, process)
    print(f"-> {OUT.relative_to(config.REPO)}/")


if __name__ == "__main__":
    main()
