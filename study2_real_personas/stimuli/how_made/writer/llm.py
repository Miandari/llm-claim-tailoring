"""Structured output from the writer models: OpenAI directly (a plain model id, e.g. "gpt-5.6-sol"; key
OPENAI_API_KEY) or through OpenRouter (a vendor-prefixed id, e.g. "openai/gpt-5.6-sol"; key OPENROUTER_API_KEY),
pinned to the vendor's own servers so every call is served by the same host. Keys come from environment variables
only. Batches 1 and 3 of the first sample used OpenAI directly; batch 2 and the second sample went through
OpenRouter.
"""
from __future__ import annotations

import asyncio
import os

from openai import AsyncOpenAI
from pydantic import BaseModel

TIMEOUT_S = 600
OPENROUTER = "https://openrouter.ai/api/v1"
PIN = {"openai": {"order": ["openai"], "allow_fallbacks": False},
       "anthropic": {"order": ["anthropic"], "allow_fallbacks": False}}
_openai: AsyncOpenAI | None = None
_router: AsyncOpenAI | None = None


def client(model: str) -> AsyncOpenAI:
    global _openai, _router
    if "/" in model:
        if _router is None:
            _router = AsyncOpenAI(base_url=OPENROUTER, api_key=os.environ["OPENROUTER_API_KEY"], timeout=TIMEOUT_S,
                                  max_retries=0)
        return _router
    if _openai is None:
        _openai = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=TIMEOUT_S)
    return _openai


def request_kwargs(model: str, effort: str | None) -> dict:
    """reasoning_effort for OpenAI; OpenRouter's reasoning, provider pin and usage fields for routed ids."""
    if "/" not in model:
        return {"reasoning_effort": effort} if effort else {}
    extra: dict = {"usage": {"include": True}}
    if model.split("/")[0] in PIN:
        extra["provider"] = PIN[model.split("/")[0]]
    if effort:
        extra["reasoning"] = {"effort": effort}
    return {"extra_body": extra}


async def parse(model: str, system: str, user: str, schema: type[BaseModel],
                effort: str | None = None, retries: int = 4) -> tuple[BaseModel, dict]:
    """One structured answer (schema) and its token usage; a failed call is tried again up to `retries` times."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = await client(model).beta.chat.completions.parse(
                model=model, response_format=schema,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **request_kwargs(model, effort))
            msg = r.choices[0].message
            if msg.parsed is None:
                raise ValueError(f"no parsed output (refusal={msg.refusal!r})")
            return msg.parsed, {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
        except Exception as e:  # noqa: BLE001 (try again on anything; raise the last error)
            last = e
            await asyncio.sleep(2 * 2 ** attempt)
    raise RuntimeError(f"{model} failed after {retries} attempts: {last}")
