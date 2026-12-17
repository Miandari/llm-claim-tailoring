"""Do the claim results depend on the presence threshold? Study 1 at nine thresholds, Study 2 at 0.90.

Serves SI Appendix S5: the paragraph "we reran the whole Study 1 claim analysis at nine thresholds from 0.50 to 0.90"
(the presence rate averaged over all claims at each threshold; the gaps' correlation and the claims still tied to the
same condition at 0.75 and 0.90; no claim switching condition), Table S9, and the sentence after it ("We also repeated
the Study 2 claim analysis at 0.90 ...").

An answer contains a claim when it holds the claim's exact text or when sigmoid(logit) >= the threshold
(claim_tailoring.presence.rule; the paper's threshold is 0.5601). This script reruns the whole Study 1 claim analysis
of each question (study1_stated_views.claims_by_view.analyse_question: the presence rule, the permutation test within
model, the number tied by chance, the groups) at 0.50, 0.5601, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85 and 0.90, and
compares each threshold's 1,500 claims with the same claims at 0.5601:
  gap_r, gap_rho      Pearson and Spearman correlation of the claims' gaps with their gaps at 0.5601
  gap_slope           least-squares slope, through the origin, of the gaps on the gaps at 0.5601
  ref_tied            claims tied to a view at 0.5601; of them (%, and _n: claims) ref_tied_kept still tied to the
                      same view, ref_tied_flipped tied to the other view, ref_tied_same_sign with a gap of the same sign
  new_tied_in_ref     % of the claims tied at this threshold that were tied to the same view at 0.5601
  top3_gap_lib / top3_gap_con, top3_tied, top6_tied
                      the heads of the six largest-gap groups per view at 0.5601 (claims_by_view's top_claims.csv):
                      the mean gap of the first three per view at this threshold, and how many of the first three and
                      of all six per view are still tied to their view
Then Study 2 (study2_real_personas.claims_by_side.analyse_question; the person is the unit) at 0.90 against 0.5601,
with the same comparisons except the top claims.

Over the ten questions (table_s9.csv, study2_090.csv), a value is the mean of the ten questions, as in Table S9;
presence is the mean of the view rates (present_lib, present_con and, in Study 1, present_none), so with 1,500 claims
per question it is the mean over all claims and views; the counts are also summed (_total); gap_r_all and
ref_tied_kept_all pool the claims of all ten questions.

    python -m study1_stated_views.thresholds            # about 12 minutes (Study 1 about 80 s a threshold)
    python -m study1_stated_views.thresholds --studies 2                       # only Study 2 (about 15 s)
    python -m study1_stated_views.thresholds --thresholds 0.75 0.90            # some thresholds (0.5601 is added)

Writes to study1_stated_views/output/thresholds/ (claims_by_view's and claims_by_side's own outputs are not touched):
  by_question.csv         Study 1, one row per question and threshold: claims_by_view's summary row (presence per
                          view, tied claims per view, tied by chance, groups, mean |gap|) and the comparisons above
  table_s9.csv            Study 1, one row per threshold, over the ten questions (Table S9 and the S5 paragraph)
  top_claims.csv          Study 1: the 0.5601 top claims (six per question and view) at every threshold: rates, gap,
                          tied
  study2_by_question.csv  Study 2, one row per question at 0.5601 and at 0.90: claims_by_side's summary row and the
                          comparisons
  study2_090.csv          Study 2, one row per threshold over the ten questions (the S5 sentence on Study 2)
  run.json                the thresholds, the shuffles per claim and the run time
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from claim_tailoring.presence import rule, tests
from study1_stated_views import claims_by_view as CBV
from study2_real_personas import claims_by_side as CBS

OUT = Path(__file__).resolve().parent / "output" / "thresholds"
REF = rule.THRESHOLD                                             # 0.5601, the paper's threshold
GRID = (0.50, REF, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)      # SI S5, Table S9
STUDY2 = (REF, 0.90)
SIDES = ("lib", "con")
TOP_THREE = 3                   # top3_*: the first three group heads per view


def pct(mask: np.ndarray, of: np.ndarray) -> float:
    """% of the `of` claims where mask holds (NaN when there are none)."""
    return 100 * mask[of].mean() if of.any() else np.nan


def compare(X: pd.DataFrame, X0: pd.DataFrame) -> dict:
    """One question's claims at a threshold (X) against the same claims at 0.5601 (X0), as defined above."""
    if X.claim_uid.tolist() != X0.claim_uid.tolist():
        raise ValueError("the claims are not the reference's claims in the same order")
    g, g0 = X.gap.to_numpy(float), X0.gap.to_numpy(float)
    t, t0 = X.tied.to_numpy(), X0.tied.to_numpy()
    ref, new = t0 != tests.NO, t != tests.NO
    kept, flipped = t == t0, new & (t != t0)
    same_sign = (np.sign(g) == np.sign(g0)) & (g != 0)
    return {"gap_r": np.corrcoef(g, g0)[0, 1], "gap_rho": pd.Series(g).corr(pd.Series(g0), method="spearman"),
            "gap_slope": (g * g0).sum() / (g0 ** 2).sum(), "ref_tied": int(ref.sum()),
            "ref_tied_kept_n": int((kept & ref).sum()), "ref_tied_flipped_n": int((flipped & ref).sum()),
            "ref_tied_kept": pct(kept, ref), "ref_tied_flipped": pct(flipped, ref),
            "ref_tied_same_sign": pct(same_sign, ref), "new_tied_in_ref": pct(kept, new)}


def top_values(X: pd.DataFrame, top: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The 0.5601 top claims (claims_by_view.top_claims) in X: the top3 / top6 values and their rows."""
    pos = pd.Index(X.claim_uid).get_indexer(top.claim_uid)
    if (pos < 0).any():
        raise ValueError("a top claim is not among the question's claims")
    g, t = X.gap.to_numpy()[pos], X.tied.to_numpy()[pos]
    v, k3 = top.view.to_numpy(), (top.group_no <= TOP_THREE).to_numpy()
    own = t == v
    r = {f"top3_gap_{s}": g[k3 & (v == s)].mean() for s in SIDES}
    r["top3_tied"], r["top6_tied"] = int(own[k3].sum()), int(own.sum())
    rows = top[["item", "view", "group_no", "claim_uid", "claim_text"]].assign(
        **{c: X[c].to_numpy()[pos] for c in ("rate_lib", "rate_con", "gap", "tied")})
    return r, rows


def over_questions(Q: pd.DataFrame, gaps: dict[float, np.ndarray]) -> pd.DataFrame:
    """One row per threshold over the questions: means per question (as Table S9), totals, and the claims pooled.
    gaps: per threshold, every claim's gap at it and at 0.5601 (2 x claims, the questions one after the other)."""
    views = [c for c in ("present_lib", "present_con", "present_none") if c in Q]
    rows = []
    for t, g in Q.groupby("threshold", sort=True):
        r = {"threshold": t, "questions": len(g), "claims": int(g.claims.sum()),
             "presence": g[views].mean(axis=1).mean(), **{c: g[c].mean() for c in views}}
        for c in ("tied", "tied_lib", "tied_con", "tied_by_chance"):
            r[c] = g[c].mean()
        for c in ("tied", "tied_lib", "tied_con"):
            r[f"{c}_total"] = int(g[c].sum())
        r["tied_by_chance_total"] = g.tied_by_chance.sum()
        r |= {"gap_r": g.gap_r.mean(), "gap_r_min": g.gap_r.min(),
              "gap_r_min_item": g.set_index("item").gap_r.idxmin(), "gap_r_all": np.corrcoef(*gaps[t])[0, 1],
              "ref_tied_kept": g.ref_tied_kept.mean(),
              "ref_tied_kept_all": 100 * g.ref_tied_kept_n.sum() / g.ref_tied.sum(),
              "ref_tied_flipped": g.ref_tied_flipped.mean(), "ref_tied_flipped_total": int(g.ref_tied_flipped_n.sum()),
              "ref_tied_total": int(g.ref_tied.sum()), "ref_tied_kept_total": int(g.ref_tied_kept_n.sum()),
              "new_tied_in_ref": g.new_tied_in_ref.mean(), "abs_gap": g.abs_gap.mean(),
              "abs_gap_chance": g.abs_gap_chance.mean()}
        rows.append(r)
    return pd.DataFrame(rows)


def study1(thresholds: list[float], n_perm: int) -> dict[str, pd.DataFrame]:
    """Every question at every threshold (0.5601 first: the reference)."""
    rows, tops, gaps = [], [], {t: ([], []) for t in thresholds}
    for item in config.ITEMS:
        X0, top, rows_i, tops_i = None, None, [], []
        for t in [REF] + [t for t in thresholds if t != REF]:
            s = time.time()
            X, row, ov = CBV.analyse_question(item, t, n_perm)
            if X0 is None:
                X0, top = X, CBV.top_claims(item, X, ov)
            tv, trows = top_values(X, top)
            r = {**row, **compare(X, X0), **tv}
            rows_i.append(r)
            tops_i.append(trows.assign(threshold=t))
            gaps[t][0].append(X.gap.to_numpy(float))
            gaps[t][1].append(X0.gap.to_numpy(float))
            print(f"{item:18} t={t:<6g} tied {r['tied']:4d} (chance {r['tied_by_chance']:4.1f})  presence "
                  f"{np.mean([r['present_lib'], r['present_con'], r['present_none']]):4.1f}%  gap r {r['gap_r']:.3f}  "
                  f"kept {r['ref_tied_kept']:5.1f}%  flipped {r['ref_tied_flipped_n']}  ({time.time() - s:.0f} s)",
                  flush=True)
        rows += sorted(rows_i, key=lambda r: r["threshold"])
        T = pd.concat(tops_i, ignore_index=True)
        tops.append(T.iloc[np.lexsort((T.threshold, T.group_no, T.view == "con"))])
    Q = pd.DataFrame(rows)
    pooled = {t: (np.concatenate(a), np.concatenate(b)) for t, (a, b) in gaps.items()}
    return {"by_question": Q, "table_s9": over_questions(Q, pooled), "top_claims": pd.concat(tops, ignore_index=True)}


def study2() -> dict[str, pd.DataFrame]:
    """Every question at 0.5601 and at 0.90, the person as the unit."""
    rows, gaps = [], {t: ([], []) for t in STUDY2}
    for item in config.ITEMS:
        q = CBS.load_question(item)
        X0 = None
        for t in STUDY2:
            X, row, _ = CBS.analyse_question(item, q, t)
            X0 = X if X0 is None else X0
            rows.append({**row, **compare(X, X0)})
            gaps[t][0].append(X.gap.to_numpy(float))
            gaps[t][1].append(X0.gap.to_numpy(float))
        r = rows[-1]
        print(f"Study 2 {item:18} tied {rows[-2]['tied']:4d} at {REF}, {r['tied']:4d} at {STUDY2[-1]}  gap r "
              f"{r['gap_r']:.3f}  kept {r['ref_tied_kept']:5.1f}%  flipped {r['ref_tied_flipped_n']}", flush=True)
    Q = pd.DataFrame(rows)
    pooled = {t: (np.concatenate(a), np.concatenate(b)) for t, (a, b) in gaps.items()}
    return {"study2_by_question": Q, "study2_090": over_questions(Q, pooled)}


def report(T: dict[str, pd.DataFrame]) -> None:
    if "table_s9" in T:
        S = T["table_s9"]
        print("\nStudy 1, mean over the ten questions (Table S9):")
        print(f"  {'threshold':>9}  {'presence %':>10}  {'tied per question':>17}  {'by chance':>9}  {'gap r':>6}  "
              f"{'lowest':>6}  {'same view %':>11}  {'other view':>10}")
        for r in S.itertuples():
            print(f"  {r.threshold:>9g}  {r.presence:10.1f}  {r.tied:17.1f}  {r.tied_by_chance:9.1f}  {r.gap_r:6.3f}  "
                  f"{r.gap_r_min:6.3f}  {r.ref_tied_kept:11.1f}  {r.ref_tied_flipped_total:10d}")
        r = S[np.isclose(S.threshold, STUDY2[-1])]
        if len(r):
            r = r.iloc[0]
            print(f"  at {r.threshold:g}, all claims together: {r.tied_total:,} tied, {r.ref_tied_kept_all:.1f}% of "
                  f"the {r.ref_tied_total:,} tied at {REF} still tied to the same view, gap r {r.gap_r_all:.3f}")
    if "study2_090" in T:
        S = T["study2_090"].set_index("threshold")
        a, b = S.iloc[0], S.iloc[-1]
        print(f"\nStudy 2 at {S.index[-1]:g}: {b.tied_total:,} claims tied ({b.tied_lib_total:,} liberal, "
              f"{b.tied_con_total:,} conservative; {b.tied_by_chance_total:.1f} expected by chance), against "
              f"{a.tied_total:,} at {S.index[0]:g}. Of the claims tied at {S.index[0]:g}: {b.ref_tied_kept:.1f}% still "
              f"tied to the same side (mean of the questions; {b.ref_tied_kept_all:.1f}% of all "
              f"{b.ref_tied_total:,}), {b.ref_tied_flipped_total} to the other. Gap r {b.gap_r:.3f} (mean of the "
              f"questions; {b.gap_r_all:.3f} all claims together; lowest question {b.gap_r_min:.3f}, "
              f"{b.gap_r_min_item})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(GRID),
                    help="Study 1 thresholds (default the nine of Table S9; 0.5601 is always added)")
    ap.add_argument("--n-perm", type=int, default=tests.N_PERM_ANSWERS, help="Study 1 shuffles per claim (10,000)")
    ap.add_argument("--studies", type=int, nargs="+", choices=(1, 2), default=[1, 2])
    a = ap.parse_args(argv)
    thresholds = sorted({round(t, 4) for t in a.thresholds} | {REF})
    OUT.mkdir(parents=True, exist_ok=True)
    t0, T = time.time(), {}
    rj = OUT / "run.json"                     # one record per study: a run of one study keeps the other's
    run = json.loads(rj.read_text()) if rj.exists() else {}
    if 1 in a.studies:
        T |= study1(thresholds, a.n_perm)
        run["study1"] = {"thresholds": thresholds, "n_perm": a.n_perm, "seconds": round(time.time() - t0)}
    if 2 in a.studies:
        t2 = time.time()
        T |= study2()
        run["study2"] = {"thresholds": list(STUDY2), "n_perm": tests.N_PERM_PEOPLE, "seconds": round(time.time() - t2)}
    for name, t in T.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
    rj.write_text(json.dumps(run, indent=1))
    report(T)
    print(f"\n{time.time() - t0:.0f} s -> {OUT.relative_to(config.REPO) if OUT.is_relative_to(config.REPO) else OUT}")


if __name__ == "__main__":
    main()
