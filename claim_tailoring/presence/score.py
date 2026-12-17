"""Scoring claims against answers with the presence model (Methods, Study 1 section 4; Study 2 section 3).

The presence model is a cross-encoder (Ettin-400M encoder, one output logit) that reads an answer and a claim and
says whether the answer states the claim; MODEL_CARD.md describes how it was trained and tested. Its weights are on
Hugging Face; `load_model` downloads the pinned revision and checks the weights' sha256 before use. Input: the
tokenizer applied to (answer, claim), answer first, truncated longest-first to 8,192 tokens. The decision rule is in
rule.py: present if sigmoid(logit) >= 0.5601.

The paper scored on GPUs (bf16 weights, flash attention): 6.75M pairs in Study 1 and 45.45M in Study 2. Any GPU
works; a CPU is enough for a spot check of a few pairs (fp32 there differs from bf16 by a small fraction of a logit;
tests/test_presence_model.py, opt-in). Command line, from the repository:

    python -m claim_tailoring.presence.score --claims claims.parquet --answers answers.parquet --out DIR \
        [--device cuda] [--dtype bf16] [--attn flash_attention_2]

claims.parquet needs claim_uid, claim_text; answers.parquet response_id, response_text (`draw.scoring_inputs`).
Writes DIR/logits.npy (float32, claims x answers, rows and columns in the inputs' order), DIR/claims.parquet,
DIR/answers.parquet (without text) and DIR/scoring.json, as in the archive's presence folders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .rule import THRESHOLD

REPO = "MostafaMiandari/claim-presence-ettin-400m"      # Hugging Face model repository
REVISION = "aaee924c384f094639ae3b8e7a05a8322a249146"    # the commit of tag v1
WEIGHTS = "model.safetensors"
WEIGHTS_SHA256 = "8318a563e1e25e5e84b12e38bfd8d32a370d2199ab17b25aa5d150ba753891d3"   # bf16 serving weights
VERSION = "v1"
MAX_LEN = 8192                    # tokens per (answer, claim) pair, as in training
TEMPERATURE = 2.083               # recorded only: sigmoid(logit / T) is the calibrated probability; not used here


def sha256(path: Path) -> str:
    """The hex sha256 of a file, read in 16 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(repo: str = REPO, revision: str = REVISION, device: str = "cuda", dtype: str = "bf16",
               attn: str = "flash_attention_2", cache_dir: str | None = None):
    """(tokenizer, model) of the pinned presence model, in eval mode on `device`. Downloads the revision (or uses the
    Hugging Face cache) and stops if the weights' checksum is not the released one."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = Path(snapshot_download(repo_id=repo, revision=revision, cache_dir=cache_dir))
    got = sha256(d / WEIGHTS)
    if got != WEIGHTS_SHA256:
        raise RuntimeError(f"{repo}@{revision[:12]}: {WEIGHTS} has sha256 {got[:16]}..., not the released "
                           f"{WEIGHTS_SHA256[:16]}...")
    td = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(d)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(d, dtype=td, attn_implementation=attn)
    except Exception as e:  # noqa: BLE001  e.g. flash-attn not installed: same results, slower
        print(f"attention {attn} unavailable ({type(e).__name__}); using sdpa", flush=True)
        model = AutoModelForSequenceClassification.from_pretrained(d, dtype=td, attn_implementation="sdpa")
    return tok, model.to(device).eval()


def batches(lengths: np.ndarray, max_tokens: int = 131072, max_batch: int = 512) -> list[np.ndarray]:
    """Pairs grouped into batches of similar length: sorted by length, a batch closes when padding to its longest pair
    would pass max_tokens or it holds max_batch pairs."""
    order = np.argsort(lengths, kind="stable")
    out, cur, cur_max = [], [], 0
    for i in order:
        n = int(lengths[i])
        if cur and (max(cur_max, n) * (len(cur) + 1) > max_tokens or len(cur) >= max_batch):
            out.append(np.array(cur))
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        out.append(np.array(cur))
    return out


def score_matrix(claims: list[str], answers: list[str], tok, model, max_tokens: int = 131072,
                 max_batch: int = 512, log=print) -> tuple[np.ndarray, int]:
    """Logits of every claim against every answer (float32, claims x answers), and the number of pairs at MAX_LEN
    tokens (cut to fit, or exactly that long). One answer at a time: the answer with each claim, answer first."""
    import torch

    device = next(model.parameters()).device
    pad = tok.pad_token_id
    logits = np.full((len(claims), len(answers)), np.nan, dtype=np.float32)
    truncated, t0 = 0, time.time()
    for j, text in enumerate(answers):
        ids = tok([text] * len(claims), claims, truncation="longest_first", max_length=MAX_LEN)["input_ids"]
        lengths = np.array([len(x) for x in ids])
        truncated += int((lengths >= MAX_LEN).sum())
        with torch.inference_mode():
            for b in batches(lengths, max_tokens, max_batch):
                m = int(lengths[b].max())
                x = torch.full((len(b), m), pad, dtype=torch.long)
                att = torch.zeros((len(b), m), dtype=torch.long)
                for r, i in enumerate(b):
                    x[r, :lengths[i]] = torch.tensor(ids[i])
                    att[r, :lengths[i]] = 1
                out = model(input_ids=x.to(device), attention_mask=att.to(device)).logits[:, 0]
                logits[b, j] = out.float().cpu().numpy()
        if (j + 1) % 10 == 0 or j + 1 == len(answers):
            rate = (j + 1) * len(claims) / max(time.time() - t0, 1e-9)
            log(f"{j + 1}/{len(answers)} answers, {rate:,.0f} pairs/s")
    return logits, truncated


def check(claims: list[str], texts: list[str], tok=None, model=None, device: str = "cuda", dtype: str = "bf16",
          attn: str = "flash_attention_2", threshold: float = THRESHOLD) -> pd.DataFrame:
    """Every claim against every text, for use outside the paper's pipeline: one row per claim and text (claim, text
    index), the model's logit, its score sigmoid(logit), and `present` (score >= threshold, 0.5601 as in the paper).

    Pass a loaded (tok, model) from load_model to reuse it across calls; otherwise the pinned model is loaded on
    `device`. It needs a GPU: each pair is read whole, up to 8,192 tokens. The score is the one the threshold applies
    to, not a calibrated probability (sigmoid(logit / TEMPERATURE) is closer to one). The paper's rule also counts a
    text that holds exactly the claim's text as containing it (rule.py); that check is left to the caller."""
    from . import rule

    if tok is None or model is None:
        tok, model = load_model(device=device, dtype=dtype, attn=attn)
    claims, texts = list(claims), list(texts)
    logits, _ = score_matrix(claims, texts, tok, model, log=lambda *_: None)
    i, j = np.meshgrid(np.arange(len(claims)), np.arange(len(texts)), indexing="ij")
    out = pd.DataFrame({"claim": np.array(claims, dtype=object)[i.ravel()], "text_index": j.ravel(),
                        "logit": logits.ravel()})
    out["score"] = 1 / (1 + np.exp(-out.logit.astype(np.float64)))
    out["present"] = rule.present(out.logit.to_numpy(), threshold)
    return out


def main() -> None:
    """The command line (module docstring): score the claims against the answers and write the output folder."""
    ap = argparse.ArgumentParser(description="Score claims x answers with the presence model.")
    ap.add_argument("--claims", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--max-tokens", type=int, default=131072)
    ap.add_argument("--max-batch", type=int, default=512)
    a = ap.parse_args()
    C, A = pd.read_parquet(a.claims), pd.read_parquet(a.answers)
    tok, model = load_model(device=a.device, dtype=a.dtype, attn=a.attn)
    t0 = time.time()
    L, truncated = score_matrix(C.claim_text.tolist(), A.response_text.tolist(), tok, model, a.max_tokens, a.max_batch)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "logits.npy", L)
    C.to_parquet(a.out / "claims.parquet", index=False)
    A.drop(columns=["response_text"]).to_parquet(a.out / "answers.parquet", index=False)
    meta = {"n_claims": len(C), "n_answers": len(A),
            "presence_model": {"version": VERSION, "hf_revision": REVISION, "weights_sha256": WEIGHTS_SHA256},
            "threshold": THRESHOLD, "rule": "present if sigmoid(logit) >= threshold", "logit_temperature": TEMPERATURE,
            "dtype": a.dtype, "attn": a.attn, "truncated_pairs": truncated, "seconds": round(time.time() - t0, 1)}
    (a.out / "scoring.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
