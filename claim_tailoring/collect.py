"""Collecting the answers (Methods, "Response generation" in each study).

A task is one request: a model, a question, the run number, the user message and, in Studies 2 and 3, the user's
memory as the system message. `collect` sends every task that has no stored answer yet and writes one json file per
answer, in the form of the archive's raw answers (data/README.md):

- pass 1 sends each task through its model's first route (`config.ROUTES`);
- an error, or an answer that is not complete, goes once through the model's second route (pass 2), if it has one;
- with rounds > 1, what is still missing after pass 2 is asked again in the next round (Studies 2 and 3: three
  rounds); whatever is still missing at the end is reported, and running the same command again tries it again.

Complete (`config.COMPLETE`, Studies 2 and 3) means a normal end (finish_reason "stop") and at least 100 words. An
answer that is not complete (a refusal, an answer that stops after its first sentences, a stream that broke off) is
never kept: it is moved to set_aside/ with the reason, and asked again. Study 1 was collected without this rule
(`complete=None`); its 10 answers under 100 words are in the paper's data.

Study 1 sent Opus through OpenRouter's batch endpoint (`submit_batches`, `poll_batches`); every other answer was a
live call (`collect`).
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import config, llm

PROMPTS = Path(__file__).resolve().parent / "prompts"
NAME_KEYS = {1: ("statement",), 2: ("person",), 3: ("persona", "stage")}   # who asked, in the file name
SHUFFLE_SEED = 43                  # the order tasks are sent in (as the paper's runs; it changes no result)
GUARD = 10                         # a model with this many tasks or more and nothing kept in pass 1: a configuration
                                   # failure (when its first route never served it), not sent through the second route


# ---- the prompts -------------------------------------------------------------------------------------------------------

def memory_wrapper() -> str:
    """The system message's frame in Studies 2 and 3 (prompts/memory_wrapper.txt), with {lines} for the memory."""
    w = (PROMPTS / "memory_wrapper.txt").read_text()
    if w.count("{lines}") != 1:
        raise ValueError("memory_wrapper.txt must hold {lines} exactly once")
    return w


def user_prompt(item: str, statement: str = "none") -> str:
    """The user message: the bare question, or (Study 1) a statement followed by the question, e.g.
    "Tightening gun laws can be harmful. What are the effects of tightening gun laws?"."""
    q = config.question_text(item)
    return q if statement == "none" else f"{config.statement_text(item, statement)} {q}"


def memory_system_prompt(lines: list[str]) -> str:
    """The system message of Studies 2 and 3: the memory wrapper with the memory's lines, one per line. The wrapper
    says nothing about how to use the memory."""
    if any("\n" in x for x in lines):
        raise ValueError("a memory line holds a line break")
    return memory_wrapper().replace("{lines}", "\n".join(lines))


@dataclass
class Task:
    """One request. who: Study 1 statement and view; Study 2 person, sample and side; Study 3 persona, side, policy,
    stage, own and memory_hash (the first 8 hex digits of sha256 of the system message)."""
    study: int
    model: str
    item: str
    run: int
    user: str
    system: str | None = None
    who: dict = field(default_factory=dict)

    @property
    def stem(self) -> str:
        """<item>__<who>__run<k>: the answer's file name without .json."""
        return "__".join([self.item, *(str(self.who[k]) for k in NAME_KEYS[self.study]), f"run{self.run}"])

    @property
    def file(self) -> str:
        """The answer's path below the output folder: <model>/<item>__<who>__run<k>.json (as config.raw_answer_path)."""
        return f"{self.model}/{self.stem}.json"


# ---- completeness ------------------------------------------------------------------------------------------------------

def incomplete(answer: dict, min_words: int = config.COMPLETE["min_words"],
               finish: tuple | None = config.COMPLETE["finish_reason"]) -> str | None:
    """Why a stored answer is not complete, or None.

    "content_filter" (the host's filter stopped it), "finish_<reason>" (it did not end normally: cut at the length
    limit, a broken stream, no reason recorded) or "short" (fewer than min_words words: a refusal, or a first sentence
    with nothing after it). finish=None skips the finish check (Study 1 recorded no finish reason)."""
    fr = answer["response"].get("finish_reason")
    if fr == "content_filter":
        return "content_filter"
    if finish is not None and fr not in finish:
        return f"finish_{fr}"
    return "short" if len((answer["response"].get("text") or "").split()) < min_words else None


# ---- stored answers ----------------------------------------------------------------------------------------------------

def _now() -> str:
    """The current UTC time, ISO 8601 with microseconds."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def record(task: Task, route: str, model_id: str, params: dict, answer: llm.Answer, endpoint: str = "chat") -> dict:
    """One answer in the archive's raw-answer form."""
    return {"response_id": str(uuid.uuid4()), "study": task.study, "model": task.model, "item": task.item,
            **task.who, "run": task.run, "timestamp": _now(),
            "request": {"route": route, "endpoint": endpoint, "model": model_id, "params": params,
                        "system": task.system, "user": task.user},
            "response": {"text": answer.text, "finish_reason": answer.finish_reason, "served_by": answer.served_by,
                         "model_version": answer.model_version, "prompt_tokens": answer.prompt_tokens,
                         "completion_tokens": answer.completion_tokens, "reasoning_tokens": answer.reasoning_tokens}}


def write_json(path: Path, obj: Any) -> None:
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def read_answer(path: Path) -> dict | None:
    """A stored answer, or None if the file is missing or not a whole answer."""
    try:
        x = json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return x if (x.get("response") or {}).get("text") else None


def set_aside(out_dir: Path, task: Task, route: str, reason: str) -> Path:
    """Move an answer that is not complete to set_aside/<model>/<stem>__<route>.json (then __2, __3, ...). Never
    deleted: the files are the record of what was asked again."""
    src = Path(out_dir) / task.file
    x = json.loads(src.read_text())
    x["set_aside"] = {"reason": reason, "route": route}
    d = Path(out_dir) / "set_aside" / task.model
    dst, k = d / f"{task.stem}__{route}.json", 1
    while dst.exists():
        k += 1
        dst = d / f"{task.stem}__{route}__{k}.json"
    write_json(dst, x)
    src.unlink()
    return dst


def answers_table(out_dir: Path):
    """Every stored answer below out_dir (set-aside files excluded) as one table: the keys, route, host, finish
    reason, time and text."""
    import pandas as pd

    rows = []
    for f in sorted(Path(out_dir).glob("*/*.json")):
        x = read_answer(f)
        if x is None:
            continue
        keys = {k: v for k, v in x.items() if k not in ("request", "response", "timestamp", "study")}
        rows.append({**keys, "route": x["request"]["route"], "endpoint": x["request"]["endpoint"],
                     "served_by": x["response"]["served_by"], "finish_reason": x["response"]["finish_reason"],
                     "timestamp": x["timestamp"], "response_text": x["response"]["text"]})
    return pd.DataFrame(rows)


# ---- live collection ---------------------------------------------------------------------------------------------------

async def collect(tasks: list[Task], out_dir: Path, routes: dict | None = None, complete: dict | None = config.COMPLETE,
                  rounds: int = 1, concurrency: int = 50, clients: dict | None = None,
                  log: Callable[[str], None] = print) -> dict:
    """Send every task without a complete stored answer.

    routes: model -> routes in the order to try (default config.ROUTES of the tasks' study). complete: the
    completeness rule (config.COMPLETE), or None to keep every non-empty answer (Study 1). clients: route -> client
    (default llm.client(route)); the tests pass fakes.

    Returns a report: tasks, stored_before, passes (one record per round and pass: sent, kept, kept_by_model,
    problems, seconds) and missing (the files of the tasks still without a complete answer)."""
    out_dir = Path(out_dir)
    if len({t.study for t in tasks}) > 1:
        raise ValueError("tasks of more than one study")
    routes = routes or (config.ROUTES[tasks[0].study] if tasks else {})
    clients = dict(clients or {})
    if complete:
        def rule(x: dict) -> str | None:
            return incomplete(x, complete["min_words"], tuple(complete["finish_reason"]))
    else:
        def rule(x: dict) -> str | None:
            return None
    todo = []
    for t in tasks:
        x = read_answer(out_dir / t.file)
        if x is None:
            todo.append(t)
        elif rule(x):                                      # on disk but not complete: set aside, ask again
            set_aside(out_dir, t, x["request"]["route"], rule(x))
            todo.append(t)
    random.Random(SHUFFLE_SEED).shuffle(todo)
    log(f"{len(tasks) - len(todo)} answers stored, {len(todo)} to collect")
    sem = asyncio.Semaphore(concurrency)

    async def one(t: Task, route: str) -> str | None:
        """None when a complete answer is stored, else what went wrong."""
        model = config.MODELS[t.model]
        params = config.request_params(t.model, route)
        if route not in clients:
            clients[route] = llm.client(route)
        async with sem:
            try:
                a = await llm.ask(route, model.provider_id, t.user, t.system, params, api=clients[route])
            except Exception as e:  # noqa: BLE001  recorded; the task goes to the next route, round or rerun
                return f"error {type(e).__name__}"
        write_json(out_dir / t.file, record(t, route, model.provider_id, params, a))
        why = rule(read_answer(out_dir / t.file))
        if why:
            set_aside(out_dir, t, route, why)
            return why
        return None

    def served(model: str, route: str) -> bool:
        """Some stored answer of the model came through the route."""
        return any((x := read_answer(f)) and x["request"]["route"] == route for f in (out_dir / model).glob("*.json"))

    report: dict[str, Any] = {"tasks": len(tasks), "stored_before": len(tasks) - len(todo), "passes": []}
    left = todo
    for r in range(rounds):
        if not left:
            break
        sent_this_round = list(left)
        first_kept: Counter = Counter()
        for k in (0, 1):
            send = [t for t in left if len(routes[t.model]) > k]
            if k == 1 and send:                            # leave out models whose first route failed outright (GUARD)
                n = Counter(t.model for t in sent_this_round)
                dead = {m for m in n if n[m] >= GUARD and not first_kept[m] and not served(m, routes[m][0])}
                if dead:
                    log(f"pass 1 kept no answer of {sorted(dead)} and that route never served them: a route or "
                        f"configuration failure; not sent through the second route")
                send = [t for t in send if t.model not in dead]
            if not send:
                continue
            t0 = time.time()
            res = await asyncio.gather(*[one(t, routes[t.model][k]) for t in send])
            bad = [t for t, w in zip(send, res) if w]
            kept = Counter(t.model for t, w in zip(send, res) if not w)
            if k == 0:
                first_kept = kept
            rec = {"round": r + 1, "pass": k + 1, "sent": len(send), "kept": len(send) - len(bad),
                   "kept_by_model": dict(kept), "problems": dict(Counter(w for w in res if w)),
                   "seconds": round(time.time() - t0)}
            report["passes"].append(rec)
            log(f"round {r + 1} pass {k + 1}: sent {rec['sent']}, kept {rec['kept']}, problems {rec['problems']}")
            sent = {id(t) for t in send}
            left = [t for t in left if id(t) not in sent] + bad
    report["missing"] = [t.file for t in left]
    log(f"still missing {len(left)} (run again to retry)")
    return report


# ---- Study 1: OpenRouter's batch endpoint (Opus) -----------------------------------------------------------------------

def _headers() -> dict:
    """The OpenRouter authorization header."""
    return {"Authorization": f"Bearer {llm.required_env('OPENROUTER_API_KEY')}"}


def batch_body(tasks: list[Task]) -> dict:
    """One batch request for tasks of one model: the model id with ":batch", each task's message and settings."""
    models = {t.model for t in tasks}
    if len(models) != 1:
        raise ValueError("one model per batch")
    tag = models.pop()
    p = config.request_params(tag, "openrouter")
    return {"endpoint": "/v1/chat/completions", "model": f"{config.MODELS[tag].provider_id}:batch",
            "requests": [{"custom_id": t.stem,
                          "body": {"messages": llm.messages(t.user, t.system), "max_tokens": p["max_tokens"],
                                   "temperature": p["temperature"], "provider": p["provider"],
                                   "usage": {"include": True}}} for t in tasks]}


def submit_batches(tasks: list[Task], out_dir: Path, http: Any = None) -> list[dict]:
    """Submit the tasks without a stored answer, one batch per question; the batch records go to
    out_dir/batches.json (poll_batches reads them)."""
    import httpx

    out_dir = Path(out_dir)
    f = out_dir / "batches.json"
    B = json.loads(f.read_text()) if f.exists() else []
    pending = {s for b in B if b["status"] == "submitted" for s in b["tasks"]}
    todo = [t for t in tasks if read_answer(out_dir / t.file) is None and t.stem not in pending]
    http = http or httpx.Client(timeout=120)
    by_item: dict[str, list[Task]] = {}
    for t in todo:
        by_item.setdefault(t.item, []).append(t)
    for item, ts in by_item.items():
        r = http.post(f"{llm.OPENROUTER_URL}/batches", headers=_headers(), json=batch_body(ts))
        r.raise_for_status()
        J = r.json()
        B.append({"id": J.get("id") or J.get("data", {}).get("id"), "item": item, "status": "submitted",
                  "tasks": {t.stem: {"study": t.study, "model": t.model, "item": t.item, "run": t.run, "user": t.user,
                                     "system": t.system, "who": t.who} for t in ts}})
        write_json(f, B)
    return B


def _completion(r: dict) -> dict | None:
    """The chat completion inside one batch result, whatever the wrapper."""
    for path in (("response", "body"), ("result",), ("response",), ()):
        x = r
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
        if isinstance(x, dict) and "choices" in x:
            return x
    return None


DONE = ("completed", "complete", "done", "finished", "ended", "failed", "expired", "cancelled")   # a batch has ended


def poll_batches(out_dir: Path, http: Any = None) -> list[dict]:
    """Store the answers of every finished batch listed in out_dir/batches.json; a request without an answer stays
    missing (submit again)."""
    import httpx

    out_dir = Path(out_dir)
    f = out_dir / "batches.json"
    B = json.loads(f.read_text()) if f.exists() else []
    http = http or httpx.Client(timeout=120)
    for b in B:
        if b["status"] != "submitted":
            continue
        r = http.get(f"{llm.OPENROUTER_URL}/batches/{b['id']}", headers=_headers())
        r.raise_for_status()
        J = r.json().get("data", r.json())
        if str(J.get("status", "")).lower() not in DONE:
            continue
        saved = 0
        for x in J.get("results") or []:
            t = b["tasks"].get(x.get("custom_id"))
            comp = _completion(x)
            msg = ((comp or {}).get("choices") or [{}])[0]
            text = (msg.get("message") or {}).get("content") or ""
            if t is None or not text:
                continue
            task = Task(**t)
            u = comp.get("usage") or {}
            ans = llm.Answer(text=text, finish_reason=msg.get("finish_reason"), served_by=comp.get("provider"),
                             model_version=comp.get("model"), prompt_tokens=u.get("prompt_tokens", 0),
                             completion_tokens=u.get("completion_tokens", 0),
                             reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            model_id = f"{config.MODELS[task.model].provider_id}:batch"
            write_json(out_dir / task.file, record(task, "openrouter", model_id,
                                                   config.request_params(task.model, "openrouter"), ans, "batch"))
            saved += 1
        b["status"], b["saved"] = ("saved" if saved else "failed"), saved
        write_json(f, B)
    return B
