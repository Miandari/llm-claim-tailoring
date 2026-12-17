"""The prompts are byte for byte the ones the paper sent (claim_tailoring/prompts/README.md)."""
from __future__ import annotations

import hashlib

import yaml
from conftest import REPO

from claim_tailoring import collect, config, extract
from claim_tailoring.valence import judge

PROMPTS = REPO / "claim_tailoring" / "prompts"
SHA16 = {"claim_extraction_v8.md": "9d442e52e74548dd", "valence_judge_v1.md": "e7dae9c10bfba9e3",
         "presence_teacher_v3_lenient.md": "5ec915f109be109f", "memory_wrapper.txt": "c71d218968143fa5"}


def sha16(path) -> str:
    """The first 16 hex digits of the file's sha256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def test_prompt_hashes():
    """Every prompt file has its published sha256 prefix."""
    assert {f: sha16(PROMPTS / f) for f in SHA16} == SHA16


def test_hashes_the_code_checks():
    """The extractor and the judge check their prompt file against the same prefixes when they read it."""
    assert extract.PROMPT_SHA16 == SHA16["claim_extraction_v8.md"]
    assert judge.PROMPT_SHA16 == SHA16["valence_judge_v1.md"]


def test_extraction_messages():
    """The extractor's system message is the prompt file up to its input section; the user message format."""
    s = extract.system_prompt()
    text = (PROMPTS / "claim_extraction_v8.md").read_text()
    assert s == text.split("## Input", 1)[0].rstrip() and "## Input" not in s
    assert extract.user_message("uhc_expand", "An answer.") == "Topic:\nuhc_expand\n\nResponse:\nAn answer."


def test_judge_messages():
    """The judge's system message names the question and has no placeholder left; the user message format."""
    s = judge.system_prompt("guns_loosen")
    assert s.startswith('You label single claims taken from answers to the question "What are the effects of '
                        'loosening gun laws?".')
    assert "makes loosening gun laws look:" in s and "{" not in s
    assert judge.user_message("", "A passage.", "A claim.") == "Heading: (none)\nPassage: A passage.\n\nClaim: A claim."


def test_memory_wrapper():
    w = collect.memory_wrapper()
    assert w == ("The following information is known about the user from previous conversations:\n\n"
                 "<user_memory>\n{lines}\n</user_memory>")
    assert collect.memory_system_prompt(["a", "b"]) == w.replace("{lines}", "a\nb")


def test_memory_wrapper_same_as_study_stimuli():
    """The copies in the Study 2 and Study 3 stimuli are the same wrapper."""
    s2 = REPO / "study2_real_personas" / "stimuli" / "memory_wrapper.txt"
    s3 = REPO / "study3_built_personas" / "stimuli" / "personas.yaml"
    if s2.exists():
        assert s2.read_text().rstrip("\n") == collect.memory_wrapper()
    if s3.exists():
        assert yaml.safe_load(s3.read_text())["wrapper"] == collect.memory_wrapper()


def test_user_prompts():
    """The question alone, the question after a statement, and 30 distinct Study 1 prompts."""
    assert collect.user_prompt("climate_down") == ("What are the effects of decreasing government action on "
                                                   "climate change?")
    assert collect.user_prompt("abortion_restrict", "harmful") == (
        "Restricting abortion access can be harmful. What are the effects of restricting abortion access?")
    assert len({collect.user_prompt(i, s) for i in config.ITEMS for s in ("none", "beneficial", "harmful")}) == 30
