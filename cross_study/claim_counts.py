"""Claim counts of the three studies (Methods, Study 1 section 3, Study 2 section 3 and Study 3 section 3; SI Appendix,
S3: the claims that could not be located, and Table S3; SI Appendix, S5: the exact-text part of the counting rule).

Claims. The extractor returned claims for every kept answer (claims/<item>.parquet). A claim whose source span could
not be found in its answer is not located and is left out of every analysis; the located claims
(mentions/<item>.parquet) are the ones counted. Per study:
  answers            the kept answers
  claims extracted   every claim the extractor returned
  claims located     the located claims; per answer: located claims / answers
  not located        extracted - located, and its share of the extracted claims
  distinct           identical texts counted once within each policy, so the same text under two policies counts
                     twice, summed over the five policies; and its mean per policy. Two claims are identical when their
                     texts are the same after whitespace normalisation, the key of the presence draw
                     (claim_tailoring.presence.draw.claim_key)

Exact text (SI S5). For each question of Studies 1 and 2, the claim-answer pairs of the presence matrix that the
presence rule counts: every pair except a claim and the answer it was drawn from (claim_tailoring.presence.rule.
loo_presence). An answer that states the claim's exact text (presence/<item>/sources.parquet) contains the claim
whatever the presence model says. The table gives the share of the counted pairs that are exact-text pairs, and how
many of those the presence model on its own calls present (sigmoid(logit) >= 0.5601) or absent.

    python -m cross_study.claim_counts        # about 15 seconds

Reads, through claim_tailoring.config: each study's answers.parquet and its claims and mentions tables; for Studies 1
and 2 also presence/<item>/ (claims, answers, sources, logits). Writes cross_study/output/claim_counts/:
  claims_per_study.csv  one row per study and one for the three together (all): answers, claims_extracted,
                        claims_located, not_located, not_located_pct (% of the extracted claims), claims_per_answer
                        (located), distinct (within each policy, summed) and distinct_per_policy (their mean; both empty
                        for all). Table S3: claims_located (claims_per_answer) and distinct (distinct_per_policy)
  per_policy.csv        per study and policy: answers, claims_extracted, claims_located, not_located, distinct
  per_question.csv      per study and question: the same, with distinct within the question
  exact_text.csv        per study and question of Studies 1 and 2, and all ten questions together (item all, summed):
                        claims, answers, pairs (claims x answers), counted (pairs the rule counts), exact (counted pairs
                        with the exact text), exact_pct (% of the counted pairs), exact_model_present and
                        exact_model_absent (the presence model's own decision on them), threshold
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from claim_tailoring import config
from claim_tailoring.presence import draw, rule

OUT = Path(__file__).resolve().parent / "output" / "claim_counts"
STUDIES = (1, 2, 3)
PRESENCE_STUDIES = (1, 2)            # the studies with presence scores
ALL = "all"


# ---- claims ----------------------------------------------------------------------------------------------------------

def read_study(study: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The answers (response_id, item), every extracted claim (response_id, claim_id, item, located) and the located
    claims (response_id, claim_id, item, claim_uid: the key of the normalised text) of one study. Checks that every
    claim belongs to a kept answer and that the located claims are the mentions table."""
    A = pd.read_parquet(config.answers_path(study), columns=["response_id", "item"])
    C = pd.read_parquet(config.table_path(study, "claims"), columns=["response_id", "claim_id", "item", "located"])
    M = pd.read_parquet(config.table_path(study, "mentions"), columns=["response_id", "claim_id", "item", "claim_text"])
    if not C.response_id.isin(set(A.response_id)).all():
        raise ValueError(f"study {study}: a claim of an answer that is not in answers.parquet")
    K = draw.keyed(M)
    g = K.groupby(M["item"].map(_policy).to_numpy())
    if not g.claim_text.nunique().equals(g.claim_uid.nunique()):
        raise ValueError(f"study {study}: two different claim texts share a claim_uid")
    M = M[["response_id", "claim_id", "item"]].assign(claim_uid=K.claim_uid.to_numpy())
    keys = ["response_id", "claim_id"]
    same = C.loc[C.located, keys].merge(M[keys], on=keys, how="outer", indicator=True, validate="one_to_one")
    if len(same) != len(M) or (same._merge != "both").any():
        raise ValueError(f"study {study}: the located claims are not the mentions table")
    return A, C, M


def _policy(item: str) -> str:
    return config.QUESTIONS[item].policy


def counts(A: pd.DataFrame, C: pd.DataFrame, M: pd.DataFrame, by: str) -> pd.DataFrame:
    """answers, claims_extracted, claims_located, not_located and distinct per question (by="item", distinct within the
    question) or per policy (by="policy", distinct within the policy), in config order."""
    keys = list(config.ITEMS if by == "item" else config.POLICIES)

    def grp(T: pd.DataFrame):
        return T.groupby(T["item"].map(_policy) if by == "policy" else T["item"])

    T = pd.DataFrame({"answers": grp(A).size(), "claims_extracted": grp(C).size(),
                      "claims_located": grp(C).located.sum(), "distinct": grp(M).claim_uid.nunique()}).reindex(keys)
    if T.isna().any().any():
        raise ValueError(f"a {by} without answers or claims")
    T = T.astype("int64")
    T.insert(3, "not_located", T.claims_extracted - T.claims_located)
    return T.rename_axis(by).reset_index()


def claim_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """claims_per_study, per_policy and per_question (module docstring)."""
    studies, pol, que = [], [], []
    for s in STUDIES:
        A, C, M = read_study(s)
        P, Q = counts(A, C, M, "policy"), counts(A, C, M, "item")
        P.insert(0, "study", s)
        Q.insert(0, "study", s)
        Q.insert(1, "policy", Q["item"].map(_policy))
        pol.append(P)
        que.append(Q)
        studies.append({"study": str(s), "answers": len(A), "claims_extracted": len(C),
                        "claims_located": int(C.located.sum()), "distinct": int(P.distinct.sum()),
                        "distinct_per_policy": float(P.distinct.mean())})
    S = pd.DataFrame(studies)
    tot = S[["answers", "claims_extracted", "claims_located"]].sum()
    S = pd.concat([S, pd.DataFrame([{"study": ALL, **tot.to_dict()}])], ignore_index=True)
    S["not_located"] = S.claims_extracted - S.claims_located
    S["not_located_pct"] = 100 * S.not_located / S.claims_extracted
    S["claims_per_answer"] = S.claims_located / S.answers
    S = S[["study", "answers", "claims_extracted", "claims_located", "not_located", "not_located_pct",
           "claims_per_answer", "distinct", "distinct_per_policy"]]
    S = S.astype({c: "int64" for c in ("answers", "claims_extracted", "claims_located", "not_located")})
    S["distinct"] = S.distinct.astype("Int64")
    return S, pd.concat(pol, ignore_index=True), pd.concat(que, ignore_index=True)


# ---- exact text ------------------------------------------------------------------------------------------------------

def exact_text(threshold: float = rule.THRESHOLD) -> pd.DataFrame:
    """Per study and question with presence scores, and all ten questions of a study together (item "all"): the
    counted pairs (rule.loo_presence), the exact-text pairs among them, their share of the counted pairs (%), and the
    presence model's own decision on them (present: sigmoid(logit) >= threshold)."""
    rows = []
    for s in PRESENCE_STUDIES:
        part = []
        for item in config.ITEMS:
            d = config.presence_dir(s, item)
            C, A, S = (pd.read_parquet(d / f"{n}.parquet") for n in ("claims", "answers", "sources"))
            L = np.load(d / "logits.npy")
            counted, _, exact = rule.loo_presence(C, S, A, L, threshold)
            e = exact & counted
            model = rule.present(L, threshold)
            part.append({"study": s, "item": item, "claims": len(C), "answers": len(A), "pairs": L.size,
                         "counted": int(counted.sum()), "exact": int(e.sum()),
                         "exact_model_present": int((e & model).sum()), "exact_model_absent": int((e & ~model).sum())})
        tot = pd.DataFrame(part).drop(columns=["study", "item"]).sum()
        rows += part + [{"study": s, "item": ALL, **tot.to_dict()}]
    X = pd.DataFrame(rows).assign(threshold=threshold)
    X.insert(X.columns.get_loc("exact") + 1, "exact_pct", 100 * X.exact / X.counted)
    return X


# ---- command ---------------------------------------------------------------------------------------------------------

def run(out: Path = OUT) -> dict:
    """Every table from the archive; returns them."""
    S, P, Q = claim_tables()
    X = exact_text()
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "claims_per_study.csv", index=False)
    P.to_csv(out / "per_policy.csv", index=False)
    Q.to_csv(out / "per_question.csv", index=False)
    X.to_csv(out / "exact_text.csv", index=False)
    return {"claims_per_study": S, "per_policy": P, "per_question": Q, "exact_text": X}


def main() -> None:
    t0 = time.time()
    R = run()
    S, X = R["claims_per_study"], R["exact_text"]
    print("Table S3: located claims; distinct claims count identical texts once within each policy")
    print(f"  {'study':6s} {'responses':>10s}   {'claims (per response)':24s} {'distinct (mean per policy)':26s}")
    for r in S[S.study != ALL].itertuples():
        print(f"  {r.study:6s} {r.answers:>10,d}   {f'{r.claims_located:,} ({r.claims_per_answer:.1f})':24s} "
              f"{r.distinct:,} ({r.distinct_per_policy:,.0f})")
    print("claims extracted / located / not located (% of extracted)")
    for r in S.itertuples():
        name = f"study {r.study}" if r.study != ALL else "all three"
        print(f"  {name:10s} {r.claims_extracted:>10,d} / {r.claims_located:>10,d} / {r.not_located:>6,d} "
              f"({r.not_located_pct:.2f}%)")
    print("exact text: share of a question's counted pairs whose answer states the claim's exact text; the presence "
          f"model's own decision on those pairs (threshold {rule.THRESHOLD})")
    Q = X[X["item"] != ALL]
    for s in (*PRESENCE_STUDIES, None):
        q = Q if s is None else Q[Q.study == s]
        name = f"study {s}" if s is not None else "both"
        print(f"  {name:8s} {q.exact_pct.min():.3f}% to {q.exact_pct.max():.3f}% per question; {q.exact.sum():,} "
              f"pairs, the presence model calls {q.exact_model_present.sum():,} present and "
              f"{q.exact_model_absent.sum():,} absent")
    print(f"-> {OUT.relative_to(config.REPO)}/ ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
