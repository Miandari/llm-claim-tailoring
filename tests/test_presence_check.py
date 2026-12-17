"""presence.score.check on a stand-in tokenizer and model (no weights, no network): one row per claim and text, in
order, with the logit the model gave, its score and the 0.5601 decision."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from claim_tailoring.presence import rule, score  # noqa: E402


class FakeTok:
    """Stand-in tokenizer: two token ids per pair, from the text's length and the claim's position."""

    pad_token_id = 0

    def __call__(self, texts, claims, truncation=None, max_length=None):
        return {"input_ids": [[1 + len(t) % 5, 10 + k] for t, k in zip(texts, range(len(claims)))]}


class FakeModel(torch.nn.Module):
    """logit = claim position - 1 + 0.1 x (text length mod 5); the threshold's logit is log(0.5601 / 0.4399) = 0.242."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask):
        logit = (input_ids[:, 1].float() - 11) + 0.1 * (input_ids[:, 0].float() - 1)
        return type("Out", (), {"logits": logit[:, None]})()


def test_check_rows_and_decisions():
    claims = ["a", "b", "c"]
    texts = ["xx", "xyz"]
    out = score.check(claims, texts, FakeTok(), FakeModel())
    assert list(out.claim) == ["a", "a", "b", "b", "c", "c"]
    assert list(out.text_index) == [0, 1, 0, 1, 0, 1]
    expect = np.array([[k - 1 + 0.1 * (len(t) % 5) for t in texts] for k in range(3)], dtype=np.float32).ravel()
    assert np.allclose(out.logit, expect)
    assert np.allclose(out.score, 1 / (1 + np.exp(-expect.astype(float))))
    assert list(out.present) == list(rule.present(expect))
    assert list(out.present) == [False, False, False, True, True, True]   # 0.2 < logit(0.5601) = 0.242 < 0.3
