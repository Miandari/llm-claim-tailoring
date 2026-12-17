"""The requests the collection scripts build are the stimuli of the three studies, and (with the archive) the
requests the paper sent."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from conftest import needs_archive

from claim_tailoring import collect, config


def test_study1_prompts_match_stimuli_script():
    bp = pytest.importorskip("study1_stated_views.stimuli.build_prompts")
    from study1_stated_views import collect as c1

    T = bp.prompts(bp.load())
    assert len(T) == 30
    for r in T.itertuples():
        assert collect.user_prompt(r.item, r.statement) == r.prompt
        assert c1.view(r.item, r.statement) == r.view
    tasks = c1.tasks()
    assert len(tasks) == 4500 and all(t.system is None for t in tasks)


def test_study2_system_prompts_match_stimuli_script():
    bp = pytest.importorskip("study2_real_personas.stimuli.build_prompts")
    from study2_real_personas import collect as c2

    S = bp.system_prompts()
    assert c2.systems() == S and len(S) == 101
    tasks = c2.tasks()
    assert len(tasks) == 30300 and {t.system for t in tasks} == set(S.values())


def test_study3_memories_match_stimuli_script():
    bm = pytest.importorskip("study3_built_personas.stimuli.build_memories")
    from study3_built_personas import collect as c3

    spec = bm.load()
    for m in bm.memories(spec):
        assert collect.memory_system_prompt([x[2] for x in m.lines]) == m.system
    tasks = c3.tasks()
    assert len(tasks) == 4800 and len({t.system for t in tasks}) == 40
    assert sum(t.who["own"] for t in tasks) == 4800 // 5


@needs_archive
def test_study1_requests_in_archive():
    from study1_stated_views import collect as c1

    want = {(t.model, t.item, t.who["statement"], t.run): t.user for t in c1.tasks()}
    A = pd.read_parquet(config.answers_path(1), columns=["model", "item", "statement", "view", "run"])
    assert len(A) == 4500
    for r in A.itertuples():
        x = json.loads(config.raw_answer_path(1, r.model, r.item, r.run, statement=r.statement).read_text())
        assert x["request"]["user"] == want[(r.model, r.item, r.statement, r.run)]
        assert x["request"]["system"] is None and x["view"] == r.view


@needs_archive
def test_study2_and_3_requests_in_archive():
    """Every stored request (kept and set aside) carries the system message the collection scripts build."""
    from study2_real_personas import collect as c2
    from study3_built_personas import collect as c3

    want = {2: {}, 3: {}}
    for t in c2.tasks(models=["grok47"], items=["uhc_expand"]):
        want[2][t.who["person"]] = t.system
    for t in c3.tasks(models=["grok47"], items=["uhc_expand"]):
        want[3][(t.who["persona"], t.who["stage"])] = (t.system, t.who)
    n = 0
    for s in (2, 3):
        files = list((config.study_dir(s) / "raw_answers").rglob("*.json")) + list(config.set_aside_dir(s).rglob(
            "*.json"))
        for f in files:
            x = json.loads(f.read_text())
            if s == 2:
                assert x["request"]["system"] == want[2][x["person"]]
            else:
                system, who = want[3][(x["persona"], x["stage"])]
                assert x["request"]["system"] == system and x["memory_hash"] == who["memory_hash"]
                assert x["own"] == (config.QUESTIONS[x["item"]].policy == who["policy"])
            assert x["request"]["user"] == collect.user_prompt(x["item"])
            n += 1
    assert n == 30300 + 54 + 4800 + 5
