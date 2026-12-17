"""Claim extraction (Methods, Study 1 section 3; the same in Studies 2 and 3).

gpt-6-luna splits each answer into claims with the prompt prompts/claim_extraction_v8.md. Each claim comes back with
the answer text it was taken from (`source_span`); `locate_spans` finds that text in the answer and records its
character offsets. A claim whose span cannot be found (0.2% in Study 1) stays in the claims table but is not a
mention: every analysis counts the located claims only (`mentions`).

Routes: Study 1 extracted through OpenRouter (gpt-6-luna pinned to OpenAI's host), except 9 answers extracted again
later through Prime Inference; Studies 2 and 3 through Prime Inference first, and an answer that came back without
claims there through OpenRouter. The extractor is told the question's short key (e.g. "uhc_expand") as the topic, as
in all three studies.

An answer is never stored as having no claims: a call that fails, or returns no claims, is reported and the answer is
sent again (next route, or a rerun). The paper's first Study 1 run stored nine such answers as claimless; they were
extracted again later (the archive's `refilled` flag), after the presence draw.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from . import llm

MODEL = "openai/gpt-6-luna"
PROMPT = Path(__file__).resolve().parent / "prompts" / "claim_extraction_v8.md"
PROMPT_SHA16 = "9d442e52e74548dd"
MAX_COMPLETION_TOKENS = 24576      # an answer's reasoning can take most of it
TIMEOUT = 300                      # seconds per call
CLAIM_COLUMNS = ["response_id", "model", "item", "claim_id", "claim_text", "source_span", "source_start",
                 "source_end", "occurrence_index", "context_spans", "located"]
MENTION_COLUMNS = ["response_id", "model", "item", "claim_id", "claim_text", "source_start", "source_end"]


# The reply's schema. Its class names and docstrings are sent with every request (the structured-output schema's
# names and descriptions), so they are the paper's, word for word.
class ExtractedClaim(BaseModel):
    """One atomic claim mention — the LLM structured-output unit.

    No dedup, no canonicalization, no tags. All meaning is in claim_text.
    """

    claim_id: str
    claim_text: str
    source_span: str
    context_spans: list[str]


class ExtractionOutput(BaseModel):
    """Top-level structured-output wrapper for one response."""

    claims: list[ExtractedClaim]


def system_prompt() -> str:
    """The extractor's system message: the prompt file up to its '## Input' section. Stops if the file changed."""
    text = PROMPT.read_text()
    got = hashlib.sha256(text.encode()).hexdigest()[:16]
    if got != PROMPT_SHA16:
        raise RuntimeError(f"{PROMPT.name} has sha256 prefix {got}, not {PROMPT_SHA16}: the prompt was edited")
    return text.split("## Input", 1)[0].rstrip()


def user_message(topic: str, text: str) -> str:
    """The extractor's user message: the topic (the question's key, e.g. "uhc_expand") and the answer text."""
    return f"Topic:\n{topic}\n\nResponse:\n{text}"


# ---- locating the spans ------------------------------------------------------------------------------------------------

_DROP = set("*`#")                                      # markdown marks the extractor may leave out
_SMART = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """The text without markdown marks, runs of whitespace as one space and typographic quotes and dashes made plain,
    and for each of its characters the position of the original character."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        if ch in _DROP:
            continue
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
                prev_space = True
            continue
        prev_space = False
        out.append(_SMART.get(ch, ch))
        idx.append(i)
    return "".join(out), idx


def _occurrences(text: str, span: str) -> list[int]:
    """The start of every occurrence of span in text, overlapping ones included; none for an empty span."""
    found, s = [], 0
    while span:
        i = text.find(span, s)
        if i == -1:
            break
        found.append(i)
        s = i + 1
    return found


def locate_spans(text: str, claims: list[dict]) -> None:
    """Give each claim (in the extractor's order) the offsets of its source_span in the answer text, in place.

    The span is looked up as it is first; if it is not there, the normalised span (`_normalise_with_map`) is looked up
    in the normalised answer and mapped back to the original text (source_span then becomes that text and
    span_remapped is set). A span that occurs several times takes its occurrences in turn, claim after claim; surplus
    claims take the last one (occurrence_index). A span found neither way gets None offsets."""
    norm_text, idx = _normalise_with_map(text)
    exact: dict[str, list[tuple[int, int]]] = {}
    normal: dict[str, list[tuple[int, int]]] = {}
    used: dict[str, int] = {}
    for c in claims:
        span = c["source_span"]
        if span not in exact:
            exact[span] = [(i, i + len(span)) for i in _occurrences(text, span)]
        ranges, remapped = exact[span], False
        if not ranges:
            if span not in normal:
                ns = _normalise_with_map(span)[0].strip()
                normal[span] = [(idx[j], idx[j + len(ns) - 1] + 1) for j in _occurrences(norm_text, ns)]
            ranges, remapped = normal[span], True
        if not ranges:
            c["source_start"] = c["source_end"] = c["occurrence_index"] = None
            continue
        n = used.get(span, 0)
        k = min(n, len(ranges) - 1)
        c["source_start"], c["source_end"] = ranges[k]
        c["occurrence_index"] = k
        if remapped:
            c["source_span"] = text[ranges[k][0]:ranges[k][1]]
            c["span_remapped"] = True
        used[span] = n + 1


# ---- calling the extractor ---------------------------------------------------------------------------------------------

async def extract_answer(text: str, topic: str, route: str = "openrouter", model: str = MODEL,
                         api: Any = None) -> tuple[list[dict], dict]:
    """The claims of one answer, located, and the tokens used. Raises if the answer is empty, or if the call fails or
    returns nothing that parses (an answer is never recorded as having no claims by mistake)."""
    if not text.strip():
        raise ValueError("empty answer")
    parsed, usage = await llm.parse(route, model, system_prompt(), user_message(topic, text), ExtractionOutput,
                                    max_completion_tokens=MAX_COMPLETION_TOKENS, timeout=TIMEOUT, api=api)
    claims = [c.model_dump() for c in parsed.claims]
    locate_spans(text, claims)
    return claims, usage


def claim_rows(claims: list[dict], response_id: str, model: str, item: str) -> list[dict]:
    """One answer's claims as rows of the archive's claims table."""
    return [{"response_id": response_id, "model": model, "item": item, "claim_id": c["claim_id"],
             "claim_text": c["claim_text"], "source_span": c["source_span"], "source_start": c["source_start"],
             "source_end": c["source_end"], "occurrence_index": c["occurrence_index"],
             "context_spans": json.dumps(c.get("context_spans", [])), "located": c["source_start"] is not None}
            for c in claims]


async def extract_answers(answers, routes: tuple[str, ...] = ("openrouter",), concurrency: int = 50,
                          clients: dict | None = None, model: str = MODEL, log=print):
    """The claims of every answer (a table with response_id, model, item, response_text). Returns the claims table
    (CLAIM_COLUMNS) and, for each answer still without claims, what went wrong on its last route (response_id ->
    "<route>: <error name or 'no claims'>").

    Each answer goes through the first route; an answer that failed or came back without claims goes through the next
    route (not when the first route gave claims to none of at least 10 answers: a configuration failure). The topic
    the extractor is told is the answer's question key (`item`)."""
    import pandas as pd

    clients = dict(clients or {})
    sem = asyncio.Semaphore(concurrency)
    rows: list[dict] = []
    left = list(answers.itertuples(index=False))
    failed: dict[str, str] = {}
    for k, route in enumerate(routes):
        if not left:
            break
        if route not in clients:
            clients[route] = llm.client(route)

        async def one(a, route=route):
            async with sem:
                try:
                    claims, _ = await extract_answer(a.response_text, a.item, route, model, api=clients[route])
                except Exception as e:  # noqa: BLE001  recorded; the next route or a rerun tries again
                    return a, type(e).__name__
            return a, (claims if claims else "no claims")

        res = await asyncio.gather(*[one(a) for a in left])
        sent, left = len(res), []
        for a, r in res:
            if isinstance(r, list):
                rows += claim_rows(r, a.response_id, a.model, a.item)
                failed.pop(a.response_id, None)
            else:
                left.append(a)
                failed[a.response_id] = f"{route}: {r}"
        log(f"{route}: {sent - len(left)} of {sent} answers with claims")
        if k == 0 and sent >= 10 and len(left) == sent:
            log("the first route gave claims to no answer: a configuration failure; the next route is not used")
            break
    return pd.DataFrame(rows, columns=CLAIM_COLUMNS), failed


def mentions(claims):
    """The located claims, the unit every analysis counts: response_id, model, item, claim_id, claim_text and the
    span's offsets (as the archive's mentions tables)."""
    M = claims[claims.located][MENTION_COLUMNS]
    return M.astype({"source_start": "int64", "source_end": "int64"}).reset_index(drop=True)


def update_tables(answers, out_dir: Path, routes: tuple[str, ...], items: list[str] | None = None,
                  concurrency: int = 50, dry_run: bool = False, log=print) -> dict[str, int]:
    """Extract the answers (response_id, model, item, response_text) that have no claims yet in
    out_dir/claims/<item>.parquet, append their claims there and rewrite out_dir/mentions/<item>.parquet (the archive's
    layout). Returns, per question, the number of answers still without claims (rerun to try them again; with dry_run,
    the number that would be sent)."""
    import pandas as pd

    out_dir = Path(out_dir)
    left = {}
    for it in items or sorted(set(answers["item"])):
        f = out_dir / "claims" / f"{it}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        X = answers[(answers["item"] == it) & ~answers.response_id.isin([] if old is None else old.response_id)]
        log(f"{it}: {len(X)} answers without claims")
        if dry_run or X.empty:
            left[it] = len(X)
            continue
        new, failed = asyncio.run(extract_answers(X, routes, concurrency, log=log))
        both = new if old is None else pd.concat([old, new], ignore_index=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        both.to_parquet(f, index=False)
        (out_dir / "mentions").mkdir(parents=True, exist_ok=True)
        mentions(both).to_parquet(out_dir / "mentions" / f"{it}.parquet", index=False)
        left[it] = len(failed)
        if failed:
            log(f"  {len(failed)} answers still without claims, e.g. {list(failed.items())[:3]}")
    return left
