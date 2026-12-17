# Valence: the judge and the classifier

Every claim gets a valence toward the question's policy change: **favourable** (it makes the change look good),
**unfavourable** (it makes it look bad), **mixed** (both in one claim) or **neither** (a plain description). An
answer's lean is the share of favourable minus the share of unfavourable claims, turned so that positive favours the
liberal position (`claim_tailoring.lean`). Methods, Study 1 section 5; Studies 2 and 3 use the same two tools.

## The judge (`judge.py`)

- **Model:** gpt-6-luna, reasoning effort low, structured output `{reason, valence}`.
- **Prompt:** `prompts/valence_judge_v1.md`, with the question and the policy change filled in.
- **What the judge reads:** the claim, the passage of the answer it was taken from (its paragraph or bullet, cut to
  the sentences around the claim when longer than 900 characters) and the section heading above it. It never sees
  who asked or what they said (`passage`, `user_message`).
- **Which answers were judged:** every claim of one answer in five.
  - Study 1: per model x question x statement cell, the same runs in every cell (`judged_slice`, seed 43): 900
    answers, 71,075 claims.
  - Study 2: per model x question x person, the same rule (6,060 answers), plus 289 answers judged in full in a
    pilot: 6,349 answers.
  - Study 3: two answers per model x stage x side x question, spread evenly over the personas (`judge_share`): 960
    answers.
- **Routes:** Study 1 through OpenRouter (pinned to OpenAI's host), except two judged answers whose claims were
  extracted again later (257 labels through Prime Inference). Studies 2 and 3 through Prime Inference first; what
  Prime did not label (its content filter refuses some requests) went through OpenRouter (Study 2: 12,323 of 381,041
  labels; Study 3: 504 of 61,584).

**Retest.** The judge labelled 1,382 claims from an earlier study (five policy topics) twice, with the same prompt
and settings. The two runs agree on 94.9% of the claims, Cohen's kappa 0.92. This sets the ceiling for any agreement
with the judge.

## The classifier (`classifier.py`)

A logistic regression on TF-IDF features labels every claim with the judge's four classes. Its per-answer lean
(mean of P(favourable) minus P(unfavourable)) is corrected by the judge's labels on the judged answers
(prediction-powered inference, `claim_tailoring.lean`). No fit ever scored an answer whose labels it was trained on.

- **Features:** word 1- and 2-grams of the claim, and of heading + passage. Each vectoriser uses min_df 2, sublinear
  term frequency and at most 300,000 features.
- **Shared and specific weights (Daumé 2007):** every feature has a shared weight, a weight per policy direction
  (`GROUPS`: wordings of the same direction in earlier studies share it) and a weight per policy change asked about
  (the question's object).
- **Model:** saga, C = 4, at most 300 iterations, tol 1e-3, random_state 0.
- **Study 1:** one classifier per answering model.
  - Training: labels from earlier studies, the judged answers of a seventh model that is not in the paper, the other
    five models' judged answers, and the model's own judged answers in three folds (folds seeded 11, within question
    x statement).
  - A judged answer is scored by the fit that left out its fold. An unjudged answer gets the mean of the three fits
    (`crossfit_by_model`).
- **Study 2:** one classifier per sample, trained on every label except those of the sample's own answers
  (`fit_excluding`): the earlier studies' labels, Study 1's judged answers and every other judged memory-prompt
  answer, including pilot runs that are not in the archive (602,520 training rows for the first sample, 801,026 for
  the second).
- **Study 3:** one classifier trained on every label from outside Study 3 (`fit`). It was saved, then used to predict
  (`save`, `load`).
- The Study 2 and Study 3 classifiers were fitted (27 and 28 November 2026) before the two judged Study 1 answers were
  extracted again (Routes, above), so they were trained on 70,818 of Study 1's 71,075 labels.

**What the archive holds.** The training labels from earlier studies are not part of the paper and are not in the
archive, and neither are the fitted classifiers. The archive holds every claim's class probabilities
(`classifier_probs/`), which is what the analysis reads.

**Row order matters for an exact refit.** saga visits the training rows in a seeded order. A refit reproduces the
paper's probabilities exactly only with the same rows in the same order.
