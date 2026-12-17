"""The valence judge: which answers were judged, the passage it reads, and the request sent."""
from __future__ import annotations

import asyncio
import json

import pandas as pd
from conftest import FIX, FakeHost, completion, needs_archive

from claim_tailoring import config
from claim_tailoring.valence import judge


def test_judged_slice_study1():
    """One answer in five per model x question x statement: the paper's 900 judged answers, runs 5, 6, 10, 13, 24."""
    A = pd.read_parquet(FIX / "judged_study1.parquet")
    A.insert(0, "response_id", A.model + "|" + A["item"] + "|" + A.statement + "|" + A.run.astype(str))
    got = judge.judged_slice(A, 0.2, 43, ("model", "item", "statement"))
    assert got == set(A.response_id[A.judged]) and len(got) == 900
    assert sorted(A[A.response_id.isin(got)].run.unique()) == [5, 6, 10, 13, 24]


def test_judge_share_study3():
    """Two in ten per model x stage x side x question, spread over the personas (one model's 800 answers)."""
    A = pd.read_parquet(FIX / "judged_study3_grok47.parquet")
    got, table = judge.judge_share(A.drop(columns="judged"))
    assert got == set(A.response_id[A.judged]) and len(got) == 160
    assert (table.judged == table.n).all() and set(table.n) == {2}
    per = A[A.response_id.isin(got)].groupby(["stage", "persona"]).size()
    assert per.max() - per.min() <= 1


def test_passage():
    """The paragraph or bullet holding the claim, the heading above it, long paragraphs cut around the claim."""
    text = ("# Effects\n\nIntro line.\n\n**Costs:**\n- Premiums rise for some.\n- Taxes rise.\n\n## Access\n"
            "More people get care.")
    s = text.index("Taxes rise")
    assert judge.passage(text, s, s + 10) == ("Costs", "- Taxes rise.")
    s = text.index("More people")
    assert judge.passage(text, s, s + 11) == ("Access", "More people get care.")
    s = text.index("Intro")
    assert judge.passage(text, s, s + 5) == ("Effects", "Intro line.")
    long = " ".join(f"Sentence {i} is here." for i in range(60))
    s = long.index("Sentence 30")
    assert judge.passage(long, s, s + 20) == ("", "… Sentence 29 is here. Sentence 30 is here. Sentence 31 is here. …")


def test_judge_requests(keys, tmp_path):
    """OpenRouter: pinned to OpenAI's host, reasoning effort low, usage asked; Prime: reasoning_effort low and the
    team header. A request Prime refuses goes through OpenRouter; labels land in the cache with their route."""
    rows = pd.DataFrame([{"response_id": "r1", "model": "grok47", "item": "guns_tighten", "claim_id": f"c{i}",
                          "claim_text": f"Claim {i}.", "heading": "Costs", "passage": f"Claim {i}."} for i in (1, 2)])

    def reply(route, body):
        if route == "prime" and "Claim 2." in body["messages"][1]["content"]:
            return completion("", finish_reason="content_filter")
        return completion(json.dumps({"reason": "It names a cost.", "valence": "unfavourable"}))

    host = FakeHost(reply)
    L = asyncio.run(judge.judge(rows, tmp_path / "labels.jsonl", ("prime", "openrouter"), log=lambda s: None,
                                clients={r: host.client(r) for r in ("prime", "openrouter")}))
    assert L.route.tolist() == ["prime", "openrouter"] and set(L.valence) == {"unfavourable"}
    prime = [r for r in host.requests if r["route"] == "prime"]
    router = [r for r in host.requests if r["route"] == "openrouter"]
    assert len(prime) == 2 and len(router) == 1
    b = prime[0]["body"]
    assert b["model"] == "openai/gpt-6-luna" and b["reasoning_effort"] == "low" and "provider" not in b
    assert prime[0]["headers"]["x-prime-team-id"] == "test-team"
    assert b["messages"][0]["content"] == judge.system_prompt("guns_tighten")
    assert b["messages"][1]["content"] == "Heading: Costs\nPassage: Claim 1.\n\nClaim: Claim 1."
    b = router[0]["body"]
    assert b["provider"] == {"order": ["openai"], "allow_fallbacks": False}
    assert b["reasoning"] == {"effort": "low"} and b["usage"] == {"include": True}


@needs_archive
def test_judged_answers_in_archive():
    """Study 1: the slice is exactly the judged answers. Study 2: the slice is inside them (plus 289 from a pilot).
    Study 3: the judged share is exactly the judged answers."""
    def judged(s):
        return set(pd.read_parquet(config.table_path(s, "judge_labels"), columns=["response_id"]).response_id)

    A = pd.read_parquet(config.answers_path(1))
    assert judge.judged_slice(A) == judged(1)
    A = pd.read_parquet(config.answers_path(2))
    got, j = judge.judged_slice(A, cell=("model", "item", "person")), judged(2)
    assert len(got) == 6060 and got <= j and len(j - got) == 289
    A = pd.read_parquet(config.answers_path(3))
    M = pd.read_parquet(config.table_path(3, "mentions"), columns=["response_id"])
    got, _ = judge.judge_share(A[A.response_id.isin(set(M.response_id))])
    assert got == judged(3) and len(got) == 960
