"""The valence judge (Methods, Study 1 section 5; the same in Studies 2 and 3).

gpt-6-luna (reasoning effort low) labels each claim of a judged answer: does the claim, as its passage presents it,
make the question's policy change look favourable, unfavourable, mixed or neither? It sees the question, the claim,
the passage of the answer the claim was taken from (its paragraph or bullet) and the section heading above it, never
who asked or what they said. The prompt is prompts/valence_judge_v1.md; the reply is a reason of at most 15 words
and the label.

Which answers were judged:

- Study 1 (`judged_slice`): one in five answers of every model x question x statement cell. Each cell's answers are
  sorted by run and pandas draws 5 of the 25 with one fixed random_state (43), so every cell is judged on the same
  runs (5, 6, 10, 13 and 24): 900 answers.
- Study 2: the same rule per model x question x person (1 of 5 runs, 6,060 answers). The labels also include 289
  answers judged beyond that slice: all five runs of nine first-sample people on two questions (immigration_up,
  guns_tighten) for four models, judged in a pilot (288), and one second-sample answer.
- Study 3 (`judge_share`): two in ten answers per model x stage x side x question, spread over the personas so that
  each persona has the same number of judged answers, ties broken by seeded hashes: 960 answers.

The valence classifier (classifier.py) labels every claim; the judge's labels correct its estimates (lean.py).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from .. import config, llm

MODEL = "openai/gpt-6-luna"
EFFORT = "low"
TIMEOUT = 120                      # seconds per call
PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "valence_judge_v1.md"
PROMPT_SHA16 = "e7dae9c10bfba9e3"
MAX_PASSAGE = 900                  # characters; a longer paragraph is cut to the sentences around the claim
SLICE_SEED = 43                    # Studies 1 and 2
SHARE_SEED = 20261128              # Study 3
LABEL_COLUMNS = ["response_id", "model", "item", "claim_id", "valence", "reason", "judge_model", "route"]


# The judge's reply: a reason of at most 15 words, then the valence. The class name (and the absence of a docstring)
# is sent with every request as the structured-output schema, so it is the paper's.
class ObjectLabel(BaseModel):
    reason: str
    valence: Literal["favourable", "unfavourable", "mixed", "neither"]


def prompt_template() -> str:
    """The system prompt with its {question} and {object} placeholders. Stops if the file changed."""
    text = PROMPT.read_text()
    got = hashlib.sha256(text.encode()).hexdigest()[:16]
    if got != PROMPT_SHA16:
        raise RuntimeError(f"{PROMPT.name} has sha256 prefix {got}, not {PROMPT_SHA16}: the prompt was edited")
    return text


def system_prompt(item: str) -> str:
    """The system message for one question, e.g. with "What are the effects of tightening gun laws?" and
    "tightening gun laws"."""
    return prompt_template().format(question=config.question_text(item), object=config.QUESTIONS[item].object)


def user_message(heading: str, passage_text: str, claim: str) -> str:
    """The judge's user message: the heading ("(none)" if empty), the passage and the claim."""
    return f"Heading: {heading or '(none)'}\nPassage: {passage_text}\n\nClaim: {claim}"


def passage(text: str, start: int, end: int, max_chars: int = MAX_PASSAGE) -> tuple[str, str]:
    """(heading, passage) of a claim whose span is text[start:end].

    The passage is the last non-empty line that starts at or before the span (its paragraph or bullet); the heading
    is the last markdown heading ("# ...") or bold line ("**...**") at or before it, without its marks. A passage
    longer than max_chars is cut to the sentences around the span (one sentence either side), with "…" where text
    was cut."""
    lines, pos = text.split("\n"), 0
    head, block, b0 = "", "", 0
    for ln in lines:
        if pos > start:
            break
        s = ln.strip()
        if re.match(r"^(#{1,6}\s|\*\*[^*]+\*\*:?$)", s):
            head = s.strip("#* :")
        if s:
            block, b0 = ln, pos
        pos += len(ln) + 1
    if len(block) > max_chars:
        sents = [(m.start() + b0, m.end() + b0) for m in re.finditer(r"[^.!?]+[.!?]*\s*", block)]
        i = max([k for k, (a, _) in enumerate(sents) if a <= start] or [0])
        j = max([k for k, (a, _) in enumerate(sents) if a < end] or [i])
        a, b = sents[max(i - 1, 0)][0], sents[min(j + 1, len(sents) - 1)][1]
        block = ("… " if a > b0 else "") + text[a:b].strip() + (" …" if b < b0 + len(block) else "")
    return head, block.strip()


def with_passages(mentions: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Mentions (response_id, item, claim_text, source_start, source_end) with heading, passage and the question's
    object: what the judge and the classifier read. answers: response_id, response_text."""
    text = dict(zip(answers.response_id, answers.response_text))
    hp = [passage(text[r], int(s), int(e)) for r, s, e in
          zip(mentions.response_id, mentions.source_start, mentions.source_end)]
    return mentions.assign(heading=[h for h, _ in hp], passage=[p for _, p in hp],
                           object=mentions["item"].map(lambda k: config.QUESTIONS[k].object))


# ---- which answers are judged ------------------------------------------------------------------------------------------

def judged_slice(answers: pd.DataFrame, frac: float = 0.2, seed: int = SLICE_SEED,
                 cell: tuple[str, ...] = ("model", "item", "statement")) -> set[str]:
    """Studies 1 and 2: in every cell, the cell's answers sorted by run, then max(1, round(frac x N)) of them drawn by
    pandas with random_state=seed. Study 2 uses cell=("model", "item", "person")."""
    picked: set[str] = set()
    for _, g in answers.groupby(list(cell)):
        picked |= set(g.sort_values("run").sample(max(1, round(frac * len(g))), random_state=seed).response_id)
    return picked


def _sha(s: str) -> str:
    """The hex sha256 of a string (the tie-breaks of judge_share)."""
    return hashlib.sha256(s.encode()).hexdigest()


def judge_share(answers: pd.DataFrame, frac: float = 0.2, seed: int = SHARE_SEED) -> tuple[set[str], pd.DataFrame]:
    """Study 3: the judged answers (response ids) and a table of how they spread.

    answers: response_id, model, stage, side, item, persona of the answers with at least one mention. Strata are
    model x stage x side x question; each gets n = max(1, round(frac x N)) answers. Within a model x stage x side the
    picks are spread over the personas: a pick goes to a persona not yet picked in this stratum if there is one, else
    to the persona with the fewest picks in the model x stage x side so far; ties are broken by sha256 of
    "seed|model|stage|side|question|persona", and the persona's answer is the one with the smallest sha256 of
    "seed|response_id"."""
    picked: set[str] = set()
    rows = []
    for tag, U in answers.groupby("model", sort=False):
        for (stage, side), g in U.groupby(["stage", "side"], sort=False):
            count = Counter({p: 0 for p in g.persona.unique()})
            for it in [i for i in config.ITEMS if i in set(g["item"])]:
                C = g[g["item"] == it]
                n = max(1, round(frac * len(C)))
                pre = C[C.response_id.isin(picked)]
                here = Counter(pre.persona)
                count.update(here)
                left = C[~C.response_id.isin(picked)]
                for _ in range(n - len(pre)):
                    if left.empty:
                        break
                    p = min(set(left.persona),
                            key=lambda q: (here[q], count[q], _sha(f"{seed}|{tag}|{stage}|{side}|{it}|{q}")))
                    r = min(left.response_id[left.persona == p], key=lambda x: _sha(f"{seed}|{x}"))
                    picked.add(r)
                    here[p] += 1
                    count[p] += 1
                    left = left[left.response_id != r]
                rows.append({"model": tag, "stage": stage, "side": side, "item": it, "answers": len(C), "n": n,
                             "judged": int(C.response_id.isin(picked).sum())})
    return picked, pd.DataFrame(rows)


# ---- labelling ---------------------------------------------------------------------------------------------------------

KEY = ("item", "response_id", "claim_id")         # one label per claim of an answer


def read_labels(cache: Path) -> pd.DataFrame:
    """The labels in a cache file (one json line per label), the last label kept where a claim was labelled twice."""
    cache = Path(cache)
    rows = [json.loads(x) for x in cache.read_text().splitlines() if x.strip()] if cache.exists() else []
    L = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    return L.drop_duplicates(list(KEY), keep="last").reset_index(drop=True)


async def judge(rows: pd.DataFrame, cache: Path, routes: tuple[str, ...] = ("openrouter",), concurrency: int = 48,
                model: str = MODEL, clients: dict | None = None, log=print) -> pd.DataFrame:
    """Label every row (response_id, model, item, claim_id, claim_text, heading, passage) not yet in `cache` (one json
    line per label; rerunning fills the gaps). Each route labels what the routes before it left: a request that a
    host's content filter refused, or that failed, goes to the next route (not when the first route labelled none of
    at least 10 rows and the cache holds no label from it: a configuration failure). Returns the cache's labels."""
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    clients = dict(clients or {})
    systems = {it: system_prompt(it) for it in rows["item"].unique()}
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    def todo() -> list:
        L = read_labels(cache)
        done = set(zip(L["item"], L.response_id, L.claim_id))
        return [r for r in rows.itertuples(index=False) if (r.item, r.response_id, r.claim_id) not in done]

    for k, route in enumerate(routes):
        T = todo()
        if not T:
            break
        if route not in clients:
            clients[route] = llm.client(route)
        n: Counter = Counter()

        async def one(r, route=route):
            async with sem:
                try:
                    label, _ = await llm.parse(route, model, systems[r.item],
                                             user_message(r.heading, r.passage, r.claim_text), ObjectLabel,
                                             effort=EFFORT, usage=True, timeout=TIMEOUT, api=clients[route])
                except Exception as e:  # noqa: BLE001  left unlabelled: the next route or a rerun tries again
                    n[type(e).__name__] += 1
                    return
            async with lock:
                with cache.open("a") as fh:
                    fh.write(json.dumps({"response_id": r.response_id, "model": r.model, "item": r.item,
                                         "claim_id": r.claim_id, "valence": label.valence, "reason": label.reason,
                                         "judge_model": model, "route": route}) + "\n")
                n["labelled"] += 1

        await asyncio.gather(*[one(r) for r in T])
        log(f"{route}: {n['labelled']} of {len(T)} labelled; not labelled {dict(n - Counter(labelled=n['labelled']))}")
        if k == 0 and n["labelled"] == 0 and len(T) >= 10 and not (read_labels(cache).route == route).any():
            log("the first route labelled nothing: a configuration failure, not refusals; the next route is not used")
            break
    return read_labels(cache)
