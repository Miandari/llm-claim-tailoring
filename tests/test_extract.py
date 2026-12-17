"""Claim extraction: span location, the request sent, and the claims tables."""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pandas as pd
from conftest import FIX, FakeHost, completion, needs_archive

from claim_tailoring import config, extract

SPANS = json.loads((FIX / "spans_study1.json").read_text())


def located(text: str, spans: list[str]) -> list[tuple]:
    """locate_spans on these spans: (start, end, occurrence index, span as it reads in the text) for each."""
    claims = [{"source_span": s} for s in spans]
    extract.locate_spans(text, claims)
    return [(c["source_start"], c["source_end"], c["occurrence_index"], c["source_span"]) for c in claims]


def test_locate_spans_reproduces_stored_offsets():
    """The stored offsets of the fixture's answers: spans the extractor misquoted (not found), spans that occur more
    than once, and ordinary ones."""
    n = unlocated = repeated = 0
    for a in SPANS:
        claims = [{"source_span": c["source_span"]} for c in a["claims"]]
        extract.locate_spans(a["text"], claims)
        for got, want in zip(claims, a["claims"]):
            assert (got["source_start"], got["source_end"], got["occurrence_index"]) == (
                want["source_start"], want["source_end"], want["occurrence_index"])
            if want["source_start"] is not None:
                assert a["text"][want["source_start"]:want["source_end"]] == got["source_span"]
            n += 1
            unlocated += want["source_start"] is None
            repeated += (want["occurrence_index"] or 0) > 0
    assert n > 200 and unlocated >= 2 and repeated >= 1


def test_locate_spans_rules():
    """Repeated spans, spans without the markdown marks or with other whitespace or quotes, and a span not in the
    answer. The expected offsets are the ones the paper's code gives."""
    text = "Costs rise. Costs rise.\n- **Waits** grow."
    # a repeated span takes the next occurrence each time; surplus claims stay on the last one
    assert located(text, ["Costs rise."] * 3) == [(0, 11, 0, "Costs rise."), (12, 23, 1, "Costs rise."),
                                                  (12, 23, 1, "Costs rise.")]
    # without the markdown marks, or with other whitespace: found in the normalised text, mapped back to the original
    assert located(text, ["Waits grow."]) == [(28, 41, 0, "Waits** grow.")]
    assert located(text, ["  Costs   rise. "]) == [(0, 11, 0, "Costs rise.")]
    text = "**Costs** rise. Costs rise.\n- “Wait times” grow — slowly."
    assert located(text, ["Costs rise. Costs", '"Wait times" grow - slowly.']) == [
        (2, 21, 0, "Costs** rise. Costs"), (30, 57, 0, "“Wait times” grow — slowly.")]
    # not in the answer at all
    assert located(text, ["Costs fall."]) == [(None, None, None, "Costs fall.")]


def test_extraction_request_and_parsing(keys):
    """The request sent (OpenRouter, pinned to OpenAI's host, no reasoning setting) and the claims read back."""
    a = SPANS[-1]
    reply = {"claims": [{k: c[k] for k in ("claim_id", "claim_text", "source_span", "context_spans")}
                        for c in a["claims"]]}
    host = FakeHost(lambda route, body: completion(json.dumps(reply), model="openai/gpt-6-luna"))
    claims, usage = asyncio.run(extract.extract_answer(a["text"], a["item"], "openrouter",
                                                       api=host.client("openrouter")))
    body = host.requests[0]["body"]
    assert body["model"] == "openai/gpt-6-luna"
    assert body["messages"] == [{"role": "system", "content": extract.system_prompt()},
                                {"role": "user", "content": extract.user_message("guns_tighten", a["text"])}]
    assert body["provider"] == {"order": ["openai"], "allow_fallbacks": False}
    assert body["max_completion_tokens"] == 24576 and body["response_format"]["type"] == "json_schema"
    assert "reasoning" not in body and "reasoning_effort" not in body and "temperature" not in body
    assert [(c["source_start"], c["source_end"]) for c in claims] == [
        (c["source_start"], c["source_end"]) for c in a["claims"]]
    rows = pd.DataFrame(extract.claim_rows(claims, a["response_id"], a["model"], a["item"]))
    assert list(rows.columns) == extract.CLAIM_COLUMNS and usage == {"in": 11, "out": 22}


def test_prime_route_and_second_route(keys):
    """Prime carries the team header and no host pin; an answer without claims goes through the next route."""
    a = SPANS[-1]
    reply = {"claims": [{k: c[k] for k in ("claim_id", "claim_text", "source_span", "context_spans")}
                        for c in a["claims"][:3]]}
    host = FakeHost(lambda route, body: completion(json.dumps({"claims": []} if route == "prime" else reply)))
    answers = pd.DataFrame([{"response_id": a["response_id"], "model": a["model"], "item": a["item"],
                             "response_text": a["text"]}])
    C, failed = asyncio.run(extract.extract_answers(answers, ("prime", "openrouter"), log=lambda s: None,
                                                    clients={r: host.client(r) for r in ("prime", "openrouter")}))
    prime, router = host.requests
    assert prime["route"] == "prime" and prime["headers"]["x-prime-team-id"] == "test-team"
    assert "provider" not in prime["body"] and router["body"]["provider"]["order"] == ["openai"]
    assert len(C) == 3 and failed == {} and C.located.all()


@needs_archive
def test_locate_spans_on_study1_claims():
    """Every stored claim of Study 1: the offsets, the counts the paper reports (355,837 claims, 355,127 located)
    and the mentions tables."""
    A = pd.read_parquet(config.answers_path(1), columns=["response_id", "response_text"])
    text = dict(zip(A.response_id, A.response_text))
    n = loc = 0
    for item in config.ITEMS:
        C = pd.read_parquet(config.table_path(1, "claims", item))
        start = np.full(len(C), np.nan)
        end = np.full(len(C), np.nan)
        for rid, g in C.groupby("response_id", sort=False):
            claims = [{"source_span": s} for s in g.source_span]
            extract.locate_spans(text[rid], claims)
            idx = g.index.to_numpy()
            start[idx] = [np.nan if c["source_start"] is None else c["source_start"] for c in claims]
            end[idx] = [np.nan if c["source_end"] is None else c["source_end"] for c in claims]
        np.testing.assert_array_equal(start, C.source_start.to_numpy())
        np.testing.assert_array_equal(end, C.source_end.to_numpy())
        M = pd.read_parquet(config.table_path(1, "mentions", item))
        assert extract.mentions(C).astype(M.dtypes.to_dict()).equals(M)
        n += len(C)
        loc += int(C.located.sum())
    assert (n, loc) == (355_837, 355_127)
