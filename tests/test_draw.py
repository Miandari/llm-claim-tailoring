"""The claim draw reproduces the paper's presence designs."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from conftest import FIX, needs_archive

from claim_tailoring import config
from claim_tailoring.presence import draw

STATEMENTS = ("none", "beneficial", "harmful")
CELLS1 = [(m, s) for m in config.MODEL_TAGS for s in STATEMENTS]


def test_claim_key():
    """claim_key gives the stored claim_uid of a claim text, also with whitespace around the text."""
    for r in json.loads((FIX / "claim_keys.json").read_text()):
        assert draw.claim_key(r["claim_text"]) == r["claim_uid"]
        assert draw.claim_key(f"  {r['claim_text']}\n") == r["claim_uid"]


def test_draw_reproduces_study1_uhc_expand():
    """The fixture holds every mention of uhc_expand with claims coded by number instead of text; the draw over
    them gives the stored design (3,000 claims, their drawn mention, cell, draw order and counts) and sources."""
    A = pd.read_parquet(FIX / "draw_uhc_expand_answers.parquet")
    A.insert(0, "response_id", [f"a{i}" for i in range(len(A))])
    X = pd.read_parquet(FIX / "draw_uhc_expand_mentions.parquet")
    code = X.code.map(lambda c: f"u{c}")
    M = pd.DataFrame({"response_id": "a" + X.answer.astype(str), "claim_id": "c" + X.claim.astype(str),
                      "claim_text": code, "claim_uid": code})
    C, S = draw.design(A, M, ("model", "statement"), CELLS1, carry=("view",))
    D = pd.read_parquet(FIX / "draw_uhc_expand_design.parquet")
    assert len(C) == 3000 and int(C.scored.sum()) == 1500
    assert C.claim_uid.tolist() == [f"u{c}" for c in D.code]
    assert C.response_id.tolist() == [f"a{a}" for a in D.answer]
    assert C.claim_id.tolist() == [f"c{c}" for c in D.claim]
    for col in ("n_answers", "n_mentions", "draw", "scored"):
        assert C[col].tolist() == D[col].tolist()
    pos = {f"a{i}": i for i in range(len(A))}
    assert (C.model.to_numpy() == A.model.to_numpy()[C.response_id.map(pos)]).all()
    Sx = pd.read_parquet(FIX / "draw_uhc_expand_sources.parquet")
    assert S.claim_uid.tolist() == [f"u{c}" for c in Sx.code]
    assert S.response_id.tolist() == [f"a{a}" for a in Sx.answer]
    # every cell gets 1,500 / 18 = 83 or 84 of the scored claims
    per = C[C.scored].groupby(["model", "statement"]).size()
    assert len(per) == 18 and set(per) == {83, 84}


@needs_archive
@pytest.mark.parametrize("item", config.ITEMS)
def test_draw_reproduces_study1_designs(item):
    """All ten Study 1 designs. The nine answers whose claims were extracted again after the draw (refilled) enter
    the draw without claims, as they did."""
    A = pd.read_parquet(config.answers_path(1))
    A = draw.design_order(A[A["item"] == item], ("model", "statement"), CELLS1, ("run",))
    M = pd.read_parquet(config.table_path(1, "mentions", item))
    M = M[~M.response_id.isin(A.response_id[A.refilled])]
    C, S = draw.design(A, M, ("model", "statement"), CELLS1, carry=("view",))
    d = config.presence_dir(1, item)
    assert C.equals(pd.read_parquet(d / "design_claims.parquet"))
    assert S.equals(pd.read_parquet(d / "sources.parquet"))
    assert pd.read_parquet(d / "answers.parquet").response_id.tolist() == A.response_id.tolist()


@needs_archive
@pytest.mark.parametrize("item", ["uhc_expand", "climate_down", "guns_tighten"])
def test_draw_reproduces_study2_designs(item):
    """Study 2 drew from the answers of the 18 people collected first (pool_person), cells model x side. (Three
    questions also drew from seven answers set aside later, whose claims are not in the archive.)"""
    cells = [(m, s) for m in config.MODEL_TAGS for s in ("lib", "con")]
    P = pd.read_parquet(config.presence_dir(2, item) / "answers.parquet")
    A = draw.design_order(P[P.pool_person], ("model", "side"), cells, ("person", "run"))
    M = pd.read_parquet(config.table_path(2, "mentions", item))
    C, _ = draw.design(A, M, ("model", "side"), cells, carry=("person", "run"))
    assert C.equals(pd.read_parquet(config.presence_dir(2, item) / "design_claims.parquet"))
