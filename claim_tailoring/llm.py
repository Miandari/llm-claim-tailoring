"""Calls to the language models, through OpenRouter or Prime Inference (both speak the OpenAI chat API).

Every model call of the paper went through one of two routes:

- "openrouter": https://openrouter.ai, key OPENROUTER_API_KEY. Every request names the model's own host and forbids
  fallbacks (`provider: {order: [host], allow_fallbacks: false}`), so all answers of a model come from one host.
- "prime": Prime Inference, key PRIME_API_KEY; every request carries the team to bill in the X-Prime-Team-ID header
  (PRIME_TEAM_ID). Prime takes no host pin.

Two kinds of call:

- `ask`: a free-text answer to a question (collecting the answers, Methods, "Response generation" in each study).
  The settings come from `config.request_params`; no reasoning setting was ever sent.
- `parse`: structured output (claim extraction and the valence judge), parsed into a pydantic model.

Errors that a new request can fix (rate limits, time-outs, lost connections, server errors) are retried, with a
random exponential wait, up to six tries. A call that was answered is never sent again: an empty answer, a reply that
does not parse, or a refusal by the host's content filter raises, so the caller can record it, set it aside or send
it through the other route. Keys are read from environment variables only.
"""
from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1"
PRIME_URL = "https://api.pinference.ai/api/v1"
PRIME_TEAM_HEADER = "X-Prime-Team-ID"
ROUTES = ("openrouter", "prime")
ATTEMPTS = 6                      # tries per call for errors a new request can fix
WAIT = (1.0, 60.0)                # seconds: the wait before try k + 1 is uniform in [1, min(60, 2^(k-1))]


class ContentFiltered(RuntimeError):
    """The host's content filter refused the request (the same request is refused every time on that route)."""


class NoAnswer(RuntimeError):
    """The call was answered (and billed) but holds no usable answer: empty text, or a reply that does not parse."""


@dataclass
class Answer:
    """One model answer and what the host reported about it."""
    text: str
    finish_reason: str | None
    served_by: str | None
    model_version: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int | None = None


def required_env(name: str) -> str:
    """An environment variable that must be set (keys, the Prime team)."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set (environment variable)")
    return value


def client(route: str, http_client: Any = None, timeout: float | None = None):
    """An AsyncOpenAI client for a route. Keys come from the environment; the SDK's own retries are off (this module
    retries only what a new request can fix). http_client: an httpx.AsyncClient to send through (the tests use one
    with a fake transport)."""
    from openai import AsyncOpenAI

    kw: dict[str, Any] = {"max_retries": 0}
    if timeout is not None:
        kw["timeout"] = timeout
    if http_client is not None:
        kw["http_client"] = http_client
    if route == "openrouter":
        return AsyncOpenAI(base_url=OPENROUTER_URL, api_key=required_env("OPENROUTER_API_KEY"), **kw)
    if route == "prime":
        team = required_env("PRIME_TEAM_ID")     # checked before any request: without it no call is billed to the team
        return AsyncOpenAI(base_url=PRIME_URL, api_key=required_env("PRIME_API_KEY"),
                           default_headers={PRIME_TEAM_HEADER: team}, **kw)
    raise ValueError(f"route {route!r}: one of {ROUTES}")


def host_pin(model_id: str) -> dict:
    """OpenRouter routing that pins a vendor-prefixed model id ("openai/gpt-6-luna") to the vendor's own host."""
    return {"order": [model_id.split("/")[0]], "allow_fallbacks": False}


def messages(user: str, system: str | None = None) -> list[dict]:
    """The chat messages: the system message (if any), then the user message."""
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]


def chat_request(route: str, model_id: str, user: str, system: str | None, params: dict) -> dict:
    """The keyword arguments of one answer request (chat.completions.create).

    params as config.request_params gives them: max_tokens; temperature where it was sent; on OpenRouter the host pin
    (`provider`). OpenRouter is also asked to report usage. OpenRouter-only settings (provider, reasoning) raise on
    Prime, so a setting copied from one route cannot silently change meaning on the other."""
    if route == "prime" and {"provider", "reasoning"} & set(params):
        raise ValueError("provider / reasoning are OpenRouter settings; Prime takes neither")
    if route not in ROUTES:
        raise ValueError(f"route {route!r}: one of {ROUTES}")
    kw: dict[str, Any] = {"model": model_id, "messages": messages(user, system), "max_tokens": params["max_tokens"]}
    if "temperature" in params:
        kw["temperature"] = params["temperature"]
    if route == "openrouter":
        kw["extra_body"] = {"usage": {"include": True}, "provider": params["provider"]}
    return kw


def parse_request(route: str, model_id: str, system: str, user: str, schema: type, *, effort: str | None = None,
                  usage: bool = False, max_completion_tokens: int | None = None) -> dict:
    """The keyword arguments of one structured-output request (chat.completions.parse).

    OpenRouter: the vendor's host pinned; the usage report and the reasoning effort, where asked, in the request body.
    Prime: the reasoning effort as the OpenAI parameter."""
    kw: dict[str, Any] = {"model": model_id, "messages": messages(user, system), "response_format": schema}
    if max_completion_tokens:
        kw["max_completion_tokens"] = max_completion_tokens
    if route == "openrouter":
        extra: dict[str, Any] = {}
        if usage:
            extra["usage"] = {"include": True}
        extra["provider"] = host_pin(model_id)
        if effort:
            extra["reasoning"] = {"effort": effort}
        kw["extra_body"] = extra
    elif route == "prime":
        if effort:
            kw["reasoning_effort"] = effort
    else:
        raise ValueError(f"route {route!r}: one of {ROUTES}")
    return kw


def transient(e: BaseException) -> bool:
    """Errors a new request can fix: rate limits, time-outs, lost connections, server errors."""
    from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

    if isinstance(e, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    return isinstance(e, APIStatusError) and e.status_code >= 500


async def retry(call, attempts: int = ATTEMPTS):
    """await call(), again after errors a new request can fix (random exponential wait), at most `attempts` tries."""
    for k in range(attempts):
        try:
            return await call()
        except Exception as e:  # noqa: BLE001
            if not transient(e) or k == attempts - 1:
                raise
            await asyncio.sleep(random.uniform(WAIT[0], max(WAIT[0], min(WAIT[1], 2.0 ** k))))


def _reasoning_tokens(usage: Any) -> int | None:
    """The reasoning tokens in a reply's usage report, or None if the host reported none."""
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    return getattr(details, "reasoning_tokens", None) if details else None


async def ask(route: str, model_id: str, user: str, system: str | None = None, params: dict | None = None,
              api: Any = None) -> Answer:
    """One answer to `user` (with `system` as the system message, if any). api: a client from `client(route)`.

    Raises NoAnswer when the reply holds no text (not retried: the call was answered)."""
    api = api or client(route)
    kw = chat_request(route, model_id, user, system, params or {})
    resp = await retry(lambda: api.chat.completions.create(**kw))
    choice = resp.choices[0]
    text = choice.message.content or ""
    if not text:
        raise NoAnswer(f"empty answer (finish_reason: {choice.finish_reason})")
    u = resp.usage
    return Answer(text=text, finish_reason=choice.finish_reason,
                  served_by="prime" if route == "prime" else getattr(resp, "provider", None),
                  model_version=resp.model, prompt_tokens=u.prompt_tokens if u else 0,
                  completion_tokens=u.completion_tokens if u else 0, reasoning_tokens=_reasoning_tokens(u))


async def parse(route: str, model_id: str, system: str, user: str, schema: type, *, effort: str | None = None,
                usage: bool = False, max_completion_tokens: int | None = None, timeout: float | None = None,
                api: Any = None) -> tuple[Any, dict]:
    """Structured output parsed into `schema`; returns (parsed, {"in": prompt tokens, "out": completion tokens}).

    Raises ContentFiltered when the host's filter refuses the request and NoAnswer when the reply holds nothing that
    parses; neither is retried (the call was answered)."""
    from openai import ContentFilterFinishReasonError

    api = api or client(route)
    if timeout is not None:
        api = api.with_options(timeout=timeout, max_retries=0)
    kw = parse_request(route, model_id, system, user, schema, effort=effort, usage=usage,
                       max_completion_tokens=max_completion_tokens)
    try:
        resp = await retry(lambda: api.chat.completions.parse(**kw))
    except ContentFilterFinishReasonError as e:
        raise ContentFiltered(f"{model_id} through {route}: {e}") from e
    msg = resp.choices[0].message
    if msg.parsed is None:
        raise NoAnswer(f"no parsed output (refusal: {msg.refusal!r})")
    u = resp.usage
    return msg.parsed, {"in": u.prompt_tokens if u else 0, "out": u.completion_tokens if u else 0}
