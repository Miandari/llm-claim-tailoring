"""The presence rule: which answers contain a claim (Methods, Study 1 section 4 and Study 2 section 3).

Every claim was drawn from one answer. The presence model scores the claim against every answer to the same
question and gives a logit. The rule turns those logits into a present / absent decision per claim and answer:

- the answer the claim was drawn from does not count (it is left out of the claim's rates);
- an answer that holds a claim with exactly the same text (after whitespace normalisation) contains the claim,
  whatever the logit says;
- any other answer contains the claim if sigmoid(logit) >= 0.5601, the presence model's decision threshold
  (the point where false positives equal false negatives on its development set).

A claim's prevalence is then (present & counted).sum(1) / counted.sum(1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLD = 0.5601


def present(logits: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """True where sigmoid(logit) >= threshold (compared on the logit scale, in float64)."""
    return logits.astype(np.float64) >= np.log(threshold / (1 - threshold))


def pair_mask(claims: pd.DataFrame, pairs: pd.DataFrame, answers: pd.DataFrame) -> np.ndarray:
    """Claims x answers, True where (claim_uid, response_id) is one of `pairs`.

    Rows follow claims.claim_uid, columns answers.response_id; pairs whose claim or answer is not there are ignored.
    """
    ci = pd.Index(claims.claim_uid).get_indexer(pairs.claim_uid)
    ri = pd.Index(answers.response_id).get_indexer(pairs.response_id)
    ok = (ci >= 0) & (ri >= 0)
    mask = np.zeros((len(claims), len(answers)), bool)
    mask[ci[ok], ri[ok]] = True
    return mask


def loo_presence(claims: pd.DataFrame, sources: pd.DataFrame, answers: pd.DataFrame, logits: np.ndarray,
                 threshold: float = THRESHOLD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the leave-one-out presence rule to one question.

    claims: one row per scored claim (claim_uid, response_id = the answer it was drawn from), the rows of `logits`.
    sources: (claim_uid, response_id) for every answer that holds a claim with the claim's exact text.
    answers: one row per answer (response_id), the columns of `logits`.
    logits: the presence model's logits, claims x answers.

    Returns three bool matrices, claims x answers: counted (every answer except the one the claim was drawn from),
    present (exact text, or else the presence model's decision) and exact (the answer holds the exact text).
    """
    exact = pair_mask(claims, sources, answers)
    counted = ~pair_mask(claims, claims[["claim_uid", "response_id"]], answers)
    return counted, exact | present(logits, threshold), exact
