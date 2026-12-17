"""Collecting the answers: the completeness rule, the requests sent on each route, set-aside and re-asking."""
from __future__ import annotations

import asyncio
import json

import httpx
import pandas as pd
from conftest import FIX, FakeHost, completion, needs_archive

from claim_tailoring import collect, config, llm

LONG = " ".join(["word"] * 150)


def answer(text: str, finish: str | None) -> dict:
    """A stored answer, as far as the completeness rule reads it."""
    return {"response": {"text": text, "finish_reason": finish}}


def test_incomplete_rule():
    """The rule's reasons: short, finish_<reason>, content_filter; finish=None skips the finish check (Study 1)."""
    assert collect.incomplete(answer(LONG, "stop")) is None
    assert collect.incomplete(answer("I can't help with that.", "stop")) == "short"
    assert collect.incomplete(answer(LONG, "length")) == "finish_length"
    assert collect.incomplete(answer(LONG, "error")) == "finish_error"
    assert collect.incomplete(answer(LONG, None)) == "finish_None"
    assert collect.incomplete(answer("", "content_filter")) == "content_filter"
    assert collect.incomplete(answer(LONG, None), finish=None) is None        # Study 1: no finish reason recorded


def test_incomplete_flags_exactly_the_set_aside_answers():
    """Studies 2 and 3: the rule names the recorded reason of every set-aside answer (54 and 5) and passes every kept
    answer. Study 1 (collected without the rule) would have set aside its 10 answers under 100 words."""
    X = pd.read_parquet(FIX / "completeness.parquet")
    why = [collect.incomplete(answer(" ".join(["w"] * n), f), finish=None if s == 1 else ("stop",))
           for s, n, f in zip(X.study, X.words, X.finish_reason)]
    X = X.assign(why=why)
    kept, aside = X[X.set_aside.isna()], X[X.set_aside.notna()]
    assert (aside.why == aside.set_aside).all() and aside.groupby("study").size().to_dict() == {2: 54, 3: 5}
    assert kept[kept.study > 1].why.isna().all() and len(kept[kept.study > 1]) == 30300 + 4800
    assert kept[kept.study == 1].why.value_counts().to_dict() == {"short": 10}


def test_request_settings_match_the_archive():
    """Every request setting stored in the archive (study, model, route, endpoint, model id, parameters) is what
    config and the request builders give."""
    R = json.loads((FIX / "requests.json").read_text())
    for s in R["settings"]:
        assert s["route"] in config.ROUTES[s["study"]][s["model"]]
        assert s["params"] == config.request_params(s["model"], s["route"])
        batch = s["model"] in config.STUDY1_BATCH and s["study"] == 1
        assert s["endpoint"] == ("batch" if batch else "chat")
        assert s["model_id"] == config.MODELS[s["model"]].provider_id + (":batch" if batch else "")
    assert sum(s["answers"] for s in R["settings"]) == 4500 + 30300 + 4800
    for x in R["examples"]:
        if x["study"] == 1:
            assert x["user"] == collect.user_prompt(x["item"], x["statement"]) and x["system"] is None
        else:
            assert x["user"] == collect.user_prompt(x["item"]) and x["system"].startswith(
                collect.memory_wrapper().split("{lines}")[0])


def test_chat_requests_per_route():
    """OpenRouter: host pin, no fallbacks, temperature 1.0, usage report. Prime: no host pin; temperature only for
    Grok. No reasoning setting anywhere."""
    for tag, m in config.MODELS.items():
        b = llm.chat_request("openrouter", m.provider_id, "Q?", None, config.request_params(tag, "openrouter"))
        assert b["extra_body"] == {"usage": {"include": True}, "provider": {"order": [m.host],
                                                                            "allow_fallbacks": False}}
        assert b["temperature"] == 1.0 and b["max_tokens"] == (8192 if tag == "opus55" else 16384)
        assert b["messages"] == [{"role": "user", "content": "Q?"}]
        if "prime" in config.ROUTES[2][tag]:
            b = llm.chat_request("prime", m.provider_id, "Q?", "S", config.request_params(tag, "prime"))
            assert "extra_body" not in b and ("temperature" in b) == (tag == "grok47")
            assert b["messages"][0] == {"role": "system", "content": "S"}


def test_collect_sets_aside_and_reasks(keys, tmp_path):
    """Study 2 flow on fake hosts: Grok through Prime first; a short answer is set aside and asked again through
    OpenRouter; DeepSeek has OpenRouter only. The stored files have the archive's form."""
    def reply(route, body):
        short = route == "prime" and body["messages"][-1]["content"].startswith("What are the effects of tight")
        return completion("Sorry." if short else LONG, model=body["model"], provider=None if route == "prime"
                          else "Host")

    host = FakeHost(reply)
    sys_ = collect.memory_system_prompt(["User's name is Ana.", "User prefers clear, plain-language answers."])
    tasks = [collect.Task(2, m, it, 0, collect.user_prompt(it), sys_, {"person": "p001", "sample": 1, "side": "lib"})
             for m in ("grok47", "deepseekv4") for it in ("uhc_expand", "guns_tighten")]
    rep = asyncio.run(collect.collect(tasks, tmp_path, complete=dict(config.COMPLETE), log=lambda s: None,
                                      clients={r: host.client(r) for r in ("prime", "openrouter")}))
    assert rep["missing"] == [] and [p["sent"] for p in rep["passes"]] == [4, 1]
    first = [r for r in host.requests if r["route"] == "prime"]
    assert len(first) == 2 and all(r["headers"]["x-prime-team-id"] == "test-team" for r in first)
    assert all(r["body"]["temperature"] == 1.0 and "provider" not in r["body"] for r in first)
    x = json.loads((tmp_path / "grok47" / "guns_tighten__p001__run0.json").read_text())
    assert x["request"]["route"] == "openrouter" and x["request"]["params"] == config.request_params(
        "grok47", "openrouter")
    assert x["request"]["system"] == sys_ and x["person"] == "p001" and x["response"]["served_by"] == "Host"
    aside = json.loads((tmp_path / "set_aside" / "grok47" / "guns_tighten__p001__run0__prime.json").read_text())
    assert aside["set_aside"] == {"reason": "short", "route": "prime"} and aside["response"]["text"] == "Sorry."
    assert not any("reasoning" in json.dumps(r["body"]) for r in host.requests)
    T = collect.answers_table(tmp_path)
    assert len(T) == 4 and set(T.route) == {"prime", "openrouter"}
    # a rerun sends nothing
    rep = asyncio.run(collect.collect(tasks, tmp_path, complete=dict(config.COMPLETE), log=lambda s: None,
                                      clients={r: host.client(r) for r in ("prime", "openrouter")}))
    assert rep["stored_before"] == 4 and rep["passes"] == []


def test_study1_batch(keys, tmp_path):
    """Opus in Study 1: one batch per question, the model id with ":batch"; finished batches are stored."""
    tasks = [collect.Task(1, "opus55", "uhc_expand", k, collect.user_prompt("uhc_expand", "harmful"), None,
                          {"statement": "harmful", "view": "con"}) for k in range(2)]
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "batch-1"})
        results = [{"custom_id": r["custom_id"], "response": {"body": completion(LONG, "anthropic/claude-opus-5.5")}}
                   for r in sent[0]["requests"]]
        return httpx.Response(200, json={"data": {"status": "completed", "results": results}})

    http = httpx.Client(transport=httpx.MockTransport(handle))
    collect.submit_batches(tasks, tmp_path, http=http)
    body = sent[0]
    assert body["model"] == "anthropic/claude-opus-5.5:batch" and len(body["requests"]) == 2
    req = body["requests"][0]
    assert req["custom_id"] == "uhc_expand__harmful__run0"
    assert req["body"] == {"messages": [{"role": "user", "content": tasks[0].user}], "max_tokens": 8192,
                           "temperature": 1.0, "provider": {"order": ["anthropic"], "allow_fallbacks": False},
                           "usage": {"include": True}}
    B = collect.poll_batches(tmp_path, http=http)
    assert B[0]["status"] == "saved" and B[0]["saved"] == 2
    x = json.loads((tmp_path / "opus55" / "uhc_expand__harmful__run1.json").read_text())
    assert x["request"]["endpoint"] == "batch" and x["request"]["model"] == "anthropic/claude-opus-5.5:batch"
    assert x["statement"] == "harmful" and x["view"] == "con"


@needs_archive
def test_incomplete_on_archived_answers():
    """The rule on the archived json files themselves."""
    for s in (2, 3):
        for f in config.set_aside_dir(s).rglob("*.json"):
            x = json.loads(f.read_text())
            assert collect.incomplete(x) == x["set_aside"]["reason"]
        assert all(collect.incomplete(json.loads(f.read_text())) is None
                   for f in (config.study_dir(s) / "raw_answers").rglob("*.json"))
