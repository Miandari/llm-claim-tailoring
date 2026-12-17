"""Shared helpers of the tests, which need no keys, no network and no model weights.

Most tests read the small fixtures in tests/fixtures/ (written from the full-data archive by tests/make_fixtures.py).
Tests marked `needs_archive` read the archive itself (claim_tailoring.config.data_dir(): $CLAIM_TAILORING_DATA, else
../llm-claim-tailoring-data) and are skipped when it is not there.

    python -m pytest tests -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from claim_tailoring import config  # noqa: E402

FIX = REPO / "tests" / "fixtures"
HAVE_ARCHIVE = (config.data_dir() / "study1" / "answers.parquet").exists()
needs_archive = pytest.mark.skipif(not HAVE_ARCHIVE, reason="full-data archive not found (set CLAIM_TAILORING_DATA)")


def completion(content: str, model: str = "m", finish_reason: str = "stop", provider: str | None = None) -> dict:
    """A chat completion as an OpenAI-compatible host returns it."""
    out = {"id": "gen-test", "object": "chat.completion", "created": 0, "model": model,
           "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason}],
           "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33}}
    if provider:
        out["provider"] = provider
    return out


class FakeHost:
    """An OpenAI-compatible host that records every request and answers from a function of (route, body)."""

    def __init__(self, reply):
        self.reply = reply
        self.requests: list[dict] = []

    def client(self, route: str):
        """An AsyncOpenAI client for the route whose requests go to this fake host."""
        import httpx

        from claim_tailoring import llm

        def handle(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.requests.append({"route": route, "url": str(request.url), "headers": dict(request.headers),
                                  "body": body})
            return httpx.Response(200, json=self.reply(route, body))

        return llm.client(route, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))


@pytest.fixture
def keys(monkeypatch):
    """Placeholder keys: the fake hosts accept anything, nothing leaves the machine."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.setenv("PRIME_API_KEY", "test-prime")
    monkeypatch.setenv("PRIME_TEAM_ID", "test-team")
