"""Spot check of the presence model against the archived logits: 24 Study 1 pairs re-scored on a CPU in fp32.

Opt-in (downloads the model weights, about 0.8 GB, and runs the model):
CLAIM_TAILORING_PRESENCE_CHECK=1 python -m pytest tests/test_presence_model.py. Needs torch, transformers,
huggingface_hub and the archive. The paper scored in bf16 on GPUs, so logits differ by a small amount; the pass rule
allows |difference| < 0.25 and requires the same decision for every pair whose archived logit is more than 0.25 from
the threshold's logit.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from conftest import needs_archive

from claim_tailoring import config
from claim_tailoring.presence import rule, score

pytestmark = [needs_archive, pytest.mark.skipif(os.environ.get("CLAIM_TAILORING_PRESENCE_CHECK") != "1",
                                                reason="opt-in: set CLAIM_TAILORING_PRESENCE_CHECK=1 (downloads)")]


def test_rescore_24_pairs():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    d = config.presence_dir(1, "climate_up")
    C = pd.read_parquet(d / "claims.parquet")
    A = pd.read_parquet(d / "answers.parquet")
    L = np.load(d / "logits.npy")
    text = pd.read_parquet(config.answers_path(1), columns=["response_id", "response_text"]).set_index(
        "response_id").response_text
    rng = np.random.default_rng(0)
    rows, cols = rng.choice(len(C), 24, replace=False), rng.choice(len(A), 24, replace=False)
    tok, model = score.load_model(device="cpu", dtype="fp32", attn="sdpa")
    got = np.array([score.score_matrix([C.claim_text.iloc[i]], [text[A.response_id.iloc[j]]], tok, model,
                                       log=lambda s: None)[0][0, 0] for i, j in zip(rows, cols)])
    want = L[rows, cols].astype(float)
    cut = np.log(rule.THRESHOLD / (1 - rule.THRESHOLD))
    assert np.abs(got - want).max() < 0.25
    clear = np.abs(want - cut) > 0.25
    assert ((got >= cut) == (want >= cut))[clear].all()
