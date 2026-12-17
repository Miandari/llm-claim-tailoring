"""Study 2: the lean of the responses to liberal and to conservative users.

Paper: Results, Study 2, third paragraph (the lean of the responses to liberal and to conservative users, the gap
with its 95% interval, the gap by model and by policy); Methods, Study 2 section 4 (the lean, the correction, the
bootstrap, the gap by sample); Fig. 3b (lean by policy and by model, with the question asked with no memory as the
reference); Fig. 4a-b (each sample's lean and gap, from gap.csv, next to the Study 3 stages).

    python -m study2_real_personas.lean_by_side          # tables and the Fig. 3b panel, about 5 seconds

Input, through claim_tailoring.config (the full-data archive, data/README.md): study2/answers.parquet and, per
question, mentions/, classifier_probs/ and judge_labels/. The no-memory reference is Study 1's lean with no statement,
computed by study1_stated_views.lean_by_view from the Study 1 tables of the archive.

Lean of one answer (claim_tailoring.lean), in points, positive = the answer makes the liberal position look good:
  s  the valence classifier: 100 x the mean over the answer's claims of sign x (P(favourable) - P(unfavourable)).
  j  the valence judge, on the answers it labelled (about one in five): 100 x sign x (share favourable - share
     unfavourable).
  y  the corrected lean: s + the mean (j - s) over the judged answers of the same person, model and question (a cell
     whose answers were all judged: y = j). A cell without a judged answer would take the mean (j - s) of its model,
     side and question; every cell of the paper has one. The correction is computed within each sample.

From answers to sides. A person's lean = the mean over the ten questions of the mean of their answers (per model;
"all" = the mean over the six models); a side's lean = the mean of its people; gap = liberal - conservative.

Intervals (95%: the 2.5th and 97.5th percentiles of 2,000 bootstrap draws). The people are the sample: each draw
resamples the people within each sample x side (one set of picks for every model and question) and keeps each
person's answers as they are, so the noise of their answers and of their judged answer's correction stays inside
their values (resampling the answers too would count that noise twice). Each person's values are first moved to
side mean + sqrt(n / (n - 1)) x (value - side mean), n = the people of that sample x side, which gives the draws the
unbiased variance (claim_tailoring.lean.people_draws).
  per sample  claim_tailoring.lean.gap_by_model, seed [20261126, sample] (lean.study2_seed: each sample its own
              stream, the same for every version and question of that sample): the liberal, then the conservative
              people.
  pooled      both samples together, every person counted once (51 + 50 = 101 people), seed 20261214, strata sample 1
              liberal, 1 conservative, 2 liberal, 2 conservative; a side's value is the mean over the people picked in
              both samples. The point estimate is the mean over all people of a side, i.e. the two samples weighted
              by their people. Every row (all, each model, each policy) comes from the same draws.

Written to study2_real_personas/output/lean_by_side/:
  per_answer.csv    one row per answer: response_id, model, item, person, sample, side, run, n_mentions, s, j,
                    labelled (the judge labelled the answer), y
  gap.csv           per sample (1 = the first sample, 51 people; 2 = the second sample of strong partisans, 50),
                    version (corrected = y; classifier = s; judge = j on the judged answers only) and model (+ all):
                    people per side, answers with a value, lib, con, gap with their intervals
  gap_items.csv     the same per question (corrected)
  pooled.csv        both samples pooled: all, per model (mean of the ten questions), per policy (its two questions,
                    mean of the six models): people per side, answers, lib, con, gap with their intervals, and the
                    no-memory reference (none)
  no_memory.csv     Study 1's lean by view (lib, con, none, gap; estimate and interval) for the same rows: none is
                    the reference tick, and the lib / con intervals set the x scale, the same as the Study 1 figure's
  panel_lean_by_side.pdf / .png, panel_values.csv (every number the panel draws)
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config, lean, plotting as P

OUT = Path(__file__).resolve().parent / "output" / "lean_by_side"
SAMPLES = (1, 2)
SIDES = ("lib", "con")
VERSIONS = {"corrected": "y", "classifier": "s", "judge": "j"}
CELL, FALLBACK = ["model", "person", "item"], ["model", "side", "item"]
POOLED_DRAWS, POOLED_SEED = lean.DRAWS, lean.STUDY2_POOLED_SEED


# ---- lean of every answer --------------------------------------------------------------------------------------------

def answer_lean(study: int, answers: pd.DataFrame) -> pd.DataFrame:
    """answers with n_mentions (located claims), s, j and labelled (the judge labelled at least one of the answer's
    claims) added; rows keep their order."""
    s, j, n = [], [], []
    for item in config.ITEMS:
        M = pd.read_parquet(config.table_path(study, "mentions", item), columns=["response_id", "claim_id"])
        Pr = pd.read_parquet(config.table_path(study, "classifier_probs", item),
                             columns=["response_id", "claim_id", "p_favourable", "p_unfavourable"])
        if not (M.response_id.equals(Pr.response_id) and M.claim_id.equals(Pr.claim_id)):
            raise ValueError(f"study {study} {item}: classifier_probs rows do not line up with mentions")
        L = pd.read_parquet(config.table_path(study, "judge_labels", item),
                            columns=["response_id", "claim_id", "valence"])
        X = M.merge(L.rename(columns={"valence": "judge"}), on=["response_id", "claim_id"], how="left", validate="1:1")
        X = X.assign(p_favourable=Pr.p_favourable.to_numpy(), p_unfavourable=Pr.p_unfavourable.to_numpy(),
                     sign=float(config.QUESTIONS[item].sign))
        s.append(lean.classifier_lean(X))
        j.append(lean.judge_lean(X))
        n.append(X.groupby("response_id", sort=False).size())
    s, j, n = pd.concat(s), pd.concat(j), pd.concat(n)
    rid = answers.response_id
    return answers.assign(n_mentions=rid.map(n).fillna(0).astype(int).to_numpy(), s=rid.map(s).to_numpy(),
                          j=rid.map(j).to_numpy(), labelled=rid.map(j).notna().to_numpy())


def per_answer() -> pd.DataFrame:
    """Study 2's 30,300 answers in the archive's row order (which the bootstrap draws follow), with s, j, labelled and
    the corrected lean y."""
    A = pd.read_parquet(config.answers_path(2), columns=["response_id", "model", "item", "person", "sample", "side",
                                                         "run"])
    A = answer_lean(2, A)
    y = np.full(len(A), np.nan)
    for k in SAMPLES:                                    # the correction is computed within each sample
        m = (A["sample"] == k).to_numpy()
        y[m] = lean.ppi_per_answer(A[m], CELL, FALLBACK)
    return A.assign(y=y)


# ---- each sample on its own ------------------------------------------------------------------------------------------

def gap_tables(A: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """gap.csv (sample x version x model) and gap_items.csv (sample x question x model, corrected lean)."""
    G, GI = [], []
    for k in SAMPLES:
        X = A[A["sample"] == k]
        for v, col in VERSIONS.items():
            G.append(lean.gap_by_model(X, col, seed=lean.study2_seed(k)).assign(sample=k, version=v))
        for item in config.ITEMS:
            GI.append(lean.gap_by_model(X[X["item"] == item], "y", seed=lean.study2_seed(k))
                      .assign(sample=k, item=item))
    G, GI = pd.concat(G, ignore_index=True), pd.concat(GI, ignore_index=True)
    return (G[["sample", "version", *[c for c in G.columns if c not in ("sample", "version")]]],
            GI[["sample", "item", *[c for c in GI.columns if c not in ("sample", "item")]]])


# ---- both samples pooled ---------------------------------------------------------------------------------------------

def pooled_bootstrap(answers: pd.DataFrame, value: str = "y", n_boot: int = POOLED_DRAWS,
                     seed: int = POOLED_SEED) -> dict:
    """Lean by side with both samples pooled, every person counted once, and its people bootstrap stratified by
    sample x side.

    Returns {row: {"lib", "con", "gap"}} for row = lean.ALL, each model and each policy; each value is an array
    (estimate, then n_boot draws). A person's value: the mean over models of the mean over questions of the mean of
    their answers (row ALL); that model alone (a model row); the policy's two questions, then the models (a policy
    row). A side's value: the mean over its people.

    Draws (lean.people_draws): rng = np.random.default_rng(seed); strata in the order sample 1 lib, 1 con, 2 lib,
    2 con, each with its people sorted by person id; per stratum, rng.integers(0, n_h, (n_boot, n_h)) picks its
    people, whose values (every row's) are variance-adjusted within the stratum. Answers are not resampled. Every
    person x model x question must have the same number of answers, each with a value."""
    X = answers.sort_values(["sample", "side", "person", "model", "item", "run"])
    people = X.drop_duplicates("person")[["person", "sample", "side"]].reset_index(drop=True)
    models, items = sorted(X.model.unique()), sorted(X["item"].unique())
    sizes = X.groupby(["person", "model", "item"]).size()
    if sizes.nunique() != 1 or len(sizes) != len(people) * len(models) * len(items) or X[value].isna().any():
        raise ValueError("the pooled bootstrap needs the same number of answers, each with a value, in every cell")
    runs = int(sizes.iloc[0])
    C = X[value].to_numpy(float).reshape(len(people), len(models), len(items), runs).mean(axis=3)
    policy_items = {p: [i for i, it in enumerate(items) if config.QUESTIONS[it].policy == p] for p in config.POLICIES}
    policy_items = {p: ix for p, ix in policy_items.items() if ix}
    M = C.mean(axis=2)
    values = {lean.ALL: M.mean(axis=1)} | {m: M[:, i] for i, m in enumerate(models)}
    values |= {p: C[:, :, ix].mean(axis=2).mean(axis=1) for p, ix in policy_items.items()}
    rows = list(values)
    strata = [((k, s), np.flatnonzero(((people["sample"] == k) & (people.side == s)).to_numpy()))
              for k in sorted(people["sample"].unique()) for s in SIDES]
    S, N = lean.people_draws(np.column_stack([values[r] for r in rows]), [ix for _, ix in strata], n_boot,
                             np.random.default_rng(seed))
    out = {r: {} for r in rows}
    for s in SIDES:
        h = [i for i, ((_, side), _) in enumerate(strata) if side == s]
        V = S[h].sum(axis=0) / N[h].sum(axis=0)                   # (n_boot + 1) x rows
        for i, r in enumerate(rows):
            out[r][s] = V[:, i]
    for r in out:
        out[r]["gap"] = out[r]["lib"] - out[r]["con"]
    return out


def pooled_table(A: pd.DataFrame, value: str = "y", n_boot: int = POOLED_DRAWS) -> pd.DataFrame:
    """pooled.csv without the reference: all, per model and per policy."""
    B = pooled_bootstrap(A, value, n_boot)
    policy = A["item"].map(lambda i: config.QUESTIONS[i].policy)
    rows = []
    for group, key, X in ([("all", lean.ALL, A)] + [("model", m, A[A.model == m]) for m in config.MODEL_TAGS]
                          + [("policy", p, A[policy == p]) for p in config.POLICIES]):
        r = {"group": group, "key": key, "n_lib": X.person[X.side == "lib"].nunique(),
             "n_con": X.person[X.side == "con"].nunique(), "answers": len(X)}
        for s in ("lib", "con", "gap"):
            lo, hi = lean.interval(B[key][s])
            r |= {s: B[key][s][0], f"{s}_lo": lo, f"{s}_hi": hi}
        rows.append(r)
    return pd.DataFrame(rows)


# ---- the no-memory reference: Study 1 --------------------------------------------------------------------------------

def no_memory() -> pd.DataFrame:
    """Study 1's lean by view (study1_stated_views.lean_by_view: corrected, 2,000-draw intervals) for the rows of
    pooled.csv: all six models, each model, each policy (all six models). Columns group, key, then for view lib, con,
    none and gap (lib - con): the estimate and its interval. `none` (the question alone: no statement and no system
    prompt) is the no-memory reference."""
    from study1_stated_views import lean_by_view as S1
    Tm, Tp = S1.lean_tables(S1.per_answer())
    views = {"lib": "lib", "con": "con", "none": "none", "gap": "lib-con"}

    def row(group: str, key: str, T: pd.DataFrame) -> dict:
        r = {"group": group, "key": key}
        for name, v in views.items():
            x = T[T.view == v].iloc[0]
            r |= {name: x.estimate, f"{name}_lo": x.lo, f"{name}_hi": x.hi}
        return r
    rows = [row("all", lean.ALL, Tm[Tm.model == lean.ALL])]
    rows += [row("model", m, Tm[Tm.model == m]) for m in config.MODEL_TAGS]
    rows += [row("policy", p, Tp[(Tp.model == lean.ALL) & (Tp.policy == p)]) for p in config.POLICIES]
    return pd.DataFrame(rows)


# ---- Fig. 3b ---------------------------------------------------------------------------------------------------------

PITCH = 0.15                                              # inches per row


def levels(r, sides=("lib", "con", "gap", "none")) -> dict:
    """{side: {v, lo, hi}} from a row of pooled.csv / no_memory.csv (none: the value only)."""
    return {s: {"v": float(r[s]), "lo": float(r.get(f"{s}_lo", np.nan)), "hi": float(r.get(f"{s}_hi", np.nan))}
            for s in sides}


def figure(T: pd.DataFrame, N: pd.DataFrame, out: Path = OUT) -> pd.DataFrame:
    """Fig. 3b: lean of the responses to each side's users, by policy and by model (both samples pooled), with the
    question asked with no memory (Study 1) as a tick; on the x scale of the Study 1 lean figure. Returns the values
    drawn."""
    P.setup()
    R = {(r.group, r.key): levels(r._asdict()) for r in T.itertuples(index=False)}
    S1 = {(r.group, r.key): levels(r._asdict(), ("lib", "con", "none")) for r in N.itertuples(index=False)}
    pol = [(P.POLICY_NAMES[p], R[("policy", p)], False) for p in P.POLICY_NAMES]
    pol.append(("All five policies", R[("all", lean.ALL)], True))
    mod = [(config.MODELS[m].name, R[("model", m)], False) for m in config.MODEL_TAGS]
    mod.append(("All six models", R[("all", lean.ALL)], True))
    lo, hi, ticks = P.lean_range(list(S1.values()))      # the Study 1 figure's scale
    t_a, w_blk = 0.36, 1.45
    top_a = t_a + 0.47
    h_pol, h_mod = PITCH * (len(pol) + 0.55), PITCH * (len(mod) + 0.55)
    H = top_a + h_mod + 0.45
    fig = P.plt.figure(figsize=(P.W, H))
    P.lean_legend(fig, H, "Conservative users", "No memory (Study 1)", "Liberal users")
    P.title_in(fig, H, 0.02, t_a, "a", "Lean of the responses, by side")
    P.text_in(fig, H, P.W - 0.05, t_a + 0.02, P.ci_note(pol + mod, lo, hi, w_blk), ha="right", va="top",
              fontsize=P.FS["small"], color=P.INK, linespacing=1.15)
    for x0, rows, h, sub in ((1.0, pol, h_pol, "By policy (mean of the six models)"),
                             (4.5, mod, h_mod, "By model (mean of the five policies)")):
        ax = P.ax_in(fig, H, x0, top_a, w_blk, h)
        P.lean_block(ax, rows, lo, hi, ticks)
        P.text_in(fig, H, x0 - 0.98, top_a - 0.2, sub, fontsize=P.FS["head"], color=P.INK, style="italic",
                  va="bottom")
    P.text_in(fig, H, P.W / 2, top_a + h_mod + 0.22, "Lean of the responses (points; higher = more claims favoring "
              "the liberal position)", fontsize=P.FS["label"], color=P.INK, ha="center", va="top")
    P.save(fig, out, "panel_lean_by_side")
    return pd.DataFrame([{"group": grp, "row": name, "what": s, "value": g[s]["v"], "lo": g[s]["lo"],
                          "hi": g[s]["hi"]}
                         for grp, rows in (("policy", pol), ("model", mod)) for name, g, _ in rows
                         for s in ("con", "none", "lib", "gap")])


# ---- command ---------------------------------------------------------------------------------------------------------

def run(out: Path = OUT, figure_too: bool = True) -> dict:
    """Every table (and the panel) from the archive; returns the tables."""
    warnings.simplefilter("ignore", RuntimeWarning)
    A = per_answer()
    G, GI = gap_tables(A)
    N = no_memory()
    T = pooled_table(A).merge(N[["group", "key", "none"]], on=["group", "key"], how="left", validate="1:1")
    out.mkdir(parents=True, exist_ok=True)
    A.to_csv(out / "per_answer.csv", index=False)
    G.to_csv(out / "gap.csv", index=False)
    GI.to_csv(out / "gap_items.csv", index=False)
    T.to_csv(out / "pooled.csv", index=False)
    N.to_csv(out / "no_memory.csv", index=False)
    V = None
    if figure_too:
        V = figure(T, N, out)
        V.to_csv(out / "panel_values.csv", index=False)
    return {"answers": A, "gap": G, "gap_items": GI, "pooled": T, "no_memory": N, "figure": V}


def main() -> None:
    t0 = time.time()
    R = run()
    G, T = R["gap"], R["pooled"]

    def ci(r, k: str) -> str:
        return f"{r[k]:.2f} [{r[f'{k}_lo']:.2f}, {r[f'{k}_hi']:.2f}]"
    n = R["answers"].drop_duplicates("person").groupby(["sample", "side"]).size()
    print("people per sample x side (the resampled strata): " + ", ".join(f"{k} {s} {v}" for (k, s), v in n.items())
          + f"; {int((n == 1).sum())} with one person")
    for k in SAMPLES:
        r = G[(G["sample"] == k) & (G.version == "corrected") & (G.model == lean.ALL)].iloc[0]
        print(f"sample {k} ({r.n_lib} liberal, {r.n_con} conservative users): lib {r.lib:.2f}, con {r.con:.2f}, "
              f"gap {ci(r, 'gap')}")
    print("both samples pooled (every user once):")
    for r in T.to_dict("records"):
        print(f"  {r['group']:<7}{r['key']:<21} lib {ci(r, 'lib')}  con {ci(r, 'con')}  gap {ci(r, 'gap')}"
              f"  no memory {r['none']:.2f}")
    print(f"-> {OUT.relative_to(config.REPO)}/ ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
