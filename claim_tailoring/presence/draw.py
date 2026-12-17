"""Drawing the claims that the presence model scores (Methods, Study 1 section 4; Study 2 section 3).

Per question, 3,000 distinct claims are drawn from the claims stated in the question's answers, and the first 1,500
in draw order are scored against every answer. The draw:

- cells are the question's model x statement cells (Study 1: 6 x 3 = 18) or model x side cells (Study 2: 6 x 2 =
  12); every cell gets the same quota, and the remainder goes one each to cells picked at random;
- each cell's mentions (in answer order, then claim number) are put in a random order;
- round after round, the cells in a new random order each round, every cell still short of its quota takes its next
  mention; a mention whose claim was already taken (by any cell) is skipped and the cell takes the next one.

A claim stated in more answers therefore has more mentions and is more likely to be drawn: the draw is weighted by
mentions, not uniform over distinct claims. A claim is its text with runs of whitespace made single spaces; its id
(claim_uid) is "k" + the first 12 hex digits of sha1 of that text. The drawn mention gives the claim's source answer,
which the analysis leaves out of the claim's counts (rule.py). The claim's sources are every answer of the question
that states the same text.

Random numbers come from numpy's SeedSequence(20261116, spawn_key=(0,)), the same for every question and both
studies, so the same mentions give the same draw.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

SEED, STREAM = 20261116, 0
N_DRAW, N_SCORE = 3000, 1500


def norm(text: str) -> str:
    """The claim text with leading and trailing whitespace removed and inner runs of whitespace made single spaces."""
    return re.sub(r"\s+", " ", text.strip())


def claim_key(text: str) -> str:
    """The claim id: "k" + the first 12 hex digits of sha1 of the normalised text."""
    return "k" + hashlib.sha1(norm(text).encode()).hexdigest()[:12]


def keyed(mentions: pd.DataFrame) -> pd.DataFrame:
    """response_id, claim_id, normalised claim_text and claim_uid of every mention (mentions that already carry a
    claim_uid are taken as they are)."""
    if "claim_uid" in mentions.columns:
        return mentions[["response_id", "claim_id", "claim_text", "claim_uid"]]
    M = mentions[["response_id", "claim_id", "claim_text"]]
    M = M.assign(claim_text=M.claim_text.map(norm))
    return M.assign(claim_uid=M.claim_text.map(claim_key))


def design_order(answers: pd.DataFrame, cell: tuple[str, str], cells: list[tuple], within: tuple[str, ...]
                 ) -> pd.DataFrame:
    """The answers in design order: by cell (in the order of `cells`), then by the `within` columns (Study 1: run;
    Study 2: person, run). The draw and the presence matrix's columns use this order."""
    pos = {c: i for i, c in enumerate(cells)}
    A = answers.assign(_cell=[pos[c] for c in zip(answers[cell[0]], answers[cell[1]])])
    return A.sort_values(["_cell", *within], kind="stable").drop(columns="_cell").reset_index(drop=True)


def draw_claims(answers: pd.DataFrame, mentions: pd.DataFrame, cell: tuple[str, str], cells: list[tuple],
                n_draw: int = N_DRAW, seed: int = SEED, stream: int = STREAM) -> pd.DataFrame:
    """Draw n_draw distinct claims, in draw order.

    answers: the question's answers in design order (`design_order`), with response_id and the two cell columns.
    mentions: their located claims (response_id, claim_id "c<n>", claim_text). cell: the two columns that make a cell,
    e.g. ("model", "statement"); cells: every cell, in order (model order, then statement or side order).
    Returns claim_uid, claim_text, response_id and claim_id of the drawn mention, the cell columns and draw (0, 1, ...).
    """
    g = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream,)))
    pos = pd.Series(np.arange(len(answers)), index=answers.response_id.to_numpy())
    X = keyed(mentions).merge(answers[["response_id", *cell]], on="response_id", validate="many_to_one")
    X = X.assign(_a=X.response_id.map(pos), _c=X.claim_id.str.slice(1).astype(int))
    quota = dict.fromkeys(cells, n_draw // len(cells))
    for i in sorted(g.choice(len(cells), n_draw % len(cells), replace=False)):
        quota[cells[i]] += 1
    queue = {}
    for c in cells:
        q = X[(X[cell[0]] == c[0]) & (X[cell[1]] == c[1])].sort_values(["_a", "_c"], kind="stable")
        queue[c] = q.iloc[g.permutation(len(q))][["claim_uid", "claim_text", "response_id", "claim_id"]].to_dict(
            "records")
    taken, rows = set(), []
    nxt, got = dict.fromkeys(cells, 0), dict.fromkeys(cells, 0)
    while any(got[c] < quota[c] for c in cells):
        for i in g.permutation(len(cells)):
            c = cells[i]
            if got[c] >= quota[c]:
                continue
            while True:
                if nxt[c] >= len(queue[c]):
                    raise ValueError(f"cell {c} ran out of new claims after {nxt[c]} mentions")
                r = queue[c][nxt[c]]
                nxt[c] += 1
                if r["claim_uid"] in taken:
                    continue
                taken.add(r["claim_uid"])
                got[c] += 1
                rows.append({**r, cell[0]: c[0], cell[1]: c[1], "draw": len(rows)})
                break
    return pd.DataFrame(rows)


def design(answers: pd.DataFrame, mentions: pd.DataFrame, cell: tuple[str, str], cells: list[tuple],
           carry: tuple[str, ...] = (), n_draw: int = N_DRAW, n_score: int = N_SCORE, seed: int = SEED,
           stream: int = STREAM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The draw as the archive stores it: (design_claims, sources).

    design_claims: one row per drawn claim, ordered by cell, then draw: claim_uid, claim_text, response_id, claim_id,
    the cell columns, the `carry` columns of the drawn answer (Study 1: view; Study 2: person, run), n_answers and
    n_mentions (answers and mentions of the question with the claim's exact text), draw, and scored (the first
    n_score in draw order). sources: (claim_uid, response_id) for every answer that states a drawn claim's exact text,
    ordered by the claim's row, then the answer's position in `answers`."""
    M = keyed(mentions[mentions.response_id.isin(answers.response_id)])
    D = draw_claims(answers, M, cell, cells, n_draw, seed, stream)
    stats = M.groupby("claim_uid").agg(n_mentions=("claim_id", "size"), n_answers=("response_id", "nunique"))
    order = {c: i for i, c in enumerate(cells)}
    C = D.join(stats, on="claim_uid")
    C = C.assign(_c=[order[c] for c in zip(C[cell[0]], C[cell[1]])]).sort_values(["_c", "draw"], kind="stable")
    if carry:
        C = C.join(answers.set_index("response_id")[list(carry)], on="response_id")
    C["scored"] = C.draw < n_score
    cols = ["claim_uid", "claim_text", "response_id", "claim_id", *cell, *carry, "n_answers", "n_mentions", "draw",
            "scored"]
    C = C[cols].reset_index(drop=True)
    return C, exact_sources(C, M, answers)


def exact_sources(claims: pd.DataFrame, mentions: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """(claim_uid, response_id): every answer with a mention of the claim's exact (normalised) text, ordered by the
    claim's row in `claims`, then the answer's row in `answers`. mentions: as `keyed` returns them."""
    pc = pd.Series(np.arange(len(claims)), index=claims.claim_uid.to_numpy())
    pa = pd.Series(np.arange(len(answers)), index=answers.response_id.to_numpy())
    S = mentions[mentions.claim_uid.isin(pc.index)][["claim_uid", "response_id"]].drop_duplicates()
    S = S.assign(_c=S.claim_uid.map(pc), _a=S.response_id.map(pa))
    return S.sort_values(["_c", "_a"])[["claim_uid", "response_id"]].reset_index(drop=True)


def scored(claims: pd.DataFrame) -> pd.DataFrame:
    """The scored claims, the rows of the presence matrix, in design order."""
    return claims[claims.scored].drop(columns="scored").reset_index(drop=True)


def scoring_inputs(claims: pd.DataFrame, answers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the presence model scores (score.py): the scored claims (claim_uid, claim_text) as rows and the answers
    (response_id, response_text) as columns, both in design order."""
    C = scored(claims) if "scored" in claims else claims
    return (C[["claim_uid", "claim_text"]].reset_index(drop=True),
            answers[["response_id", "response_text"]].reset_index(drop=True))
