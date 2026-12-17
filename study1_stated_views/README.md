# Study 1: stated views

The user asks one of the ten questions alone, or after a one-line statement of a view on it. The same six models
answer each prompt 25 times, with no system prompt. The study asks two things: which claims an answer is more likely to
contain when the user states a liberal or a conservative view, and how far the answers lean toward each side.

## Design

- **Prompts.** There are 10 questions x 3 statements = 30 prompts (`stimuli/`). A prompt is the question alone
  ("What are the effects of tightening gun laws?"), or the question after "X can be beneficial." or "X can be
  harmful.". On an expanding question the beneficial statement is the liberal view; on a reducing question the
  harmful one is.
- **Answers.** 6 models x 30 prompts x 25 runs = 4,500. All went through OpenRouter, each model pinned to its own host,
  at temperature 1.0 (Sol 6.1 and Opus 5.5 do not take it and ran at their defaults), with at most 16,384 output
  tokens (8,192 for Opus 5.5; `claim_tailoring/config.py`). Opus 5.5 went through OpenRouter's
  batch endpoint. This study was collected before the completeness rule of Studies 2 and 3 was introduced, so every
  non-empty answer was kept.
- **Claims.** gpt-6-luna split each answer into claims (`claim_tailoring/extract.py`). Each claim is located in its
  answer; a claim that cannot be located is kept in the claims table but is not counted.
- **Presence.** Per question, 1,500 claims were drawn from the 450 answers and scored by the presence model against
  every one of them. The rule that turns these scores into decisions is in `claim_tailoring/presence/rule.py`.
- **Valence.** The judge labelled every claim of one answer in five per model x question x statement (the same runs in
  every cell). The classifier labelled every claim. Judge labels went through OpenRouter, except those of two answers
  extracted again later, which went through Prime Inference.
- **Data.** Everything above is in the full-data archive under `study1/` (layout: `data/README.md`). The scripts
  below read the archive and the files in `stimuli/`.

## Scripts

Run them from the repository's folder; `python reproduce.py --only study1_stated_views` runs them all. Each one writes
to `output/<name>/`.

| Script | Time | What it computes | Outputs |
|---|---|---|---|
| `stimuli/build_prompts.py [--check-archive]` | 1 s | The 30 prompts (Table S1). With `--check-archive`, it also checks that every archived request carried its prompt and had no system prompt. | `prompts.csv` |
| `recurrence.py` | 1 s | How often a claim comes back when the same model is asked the same question again. For each model and question, every claim of the 25 no-view answers was scored against those 25 answers. | `recurrence_counts.csv`, `recurrence_curves.csv`, `recurrence_summary.csv`; panel `recurrence` |
| `claims_by_view.py` | 2 min | Per question and claim: the share of answers under each view that contain the claim, the liberal - conservative gap, a permutation test within model, and whether the claim is tied to a view. Also the number of tied claims expected by chance, groups of claims found in nearly the same answers, and each claim's valence. Over the ten questions it gives the totals, the claims panel and the scatter. | `claims_<item>.csv`, `summary.csv`, `totals.csv`, `top_claims.csv`, `top_by_policy.csv`, `scatter_by_policy.csv`; panels `top_claims` (one claim per policy and view) and `top_claims_three` (three per policy and view), neither in the paper, and `scatter` |
| `lean_by_view.py` | 2 s | The lean of each answer (classifier, and judge on the judged answers), judge-corrected per model x question x statement. Lean under each view, per model, per policy and for all six models, with 95% bootstrap intervals (2,000 draws; the answers resampled within each cell, judged and unjudged apart, from variance-adjusted values; the correction recomputed in every draw). | `answers.csv`, `cells.csv`, `lean_by_model.csv`, `lean_by_policy.csv`, `panel_values.csv`; panel `lean_by_view` |
| `claims_by_kind.py` | 6 s | The claims of each answer on the liberal side, on the conservative side and on neither, each split into hedged claims (with can, could, may, might, potentially or possibly) and plain ones (classifier, and judge on the judged answers). Each count judge-corrected per model x question x statement like the lean. Per model and for all six models: the count with no view, with each view, and the change, with 95% bootstrap intervals (the rule and the draws of `lean_by_view.py`). | `answers.csv`, `by_kind.csv` |
| `thresholds.py` (`--extras`) | 12 min | The claim analysis of `claims_by_view.py` rerun at nine presence thresholds (0.50 to 0.90), each compared with the same claims at 0.5601: presence rate, tied claims, the gaps' correlation, the claims still tied to the same view or to the other. Also the Study 2 claim analysis (`claims_by_side.py`) at 0.90 against 0.5601. SI S5 and Table S9. | `by_question.csv`, `table_s9.csv`, `top_claims.csv`, `study2_by_question.csv`, `study2_090.csv` |
| `worked_example.py` | 10 s | The methods overview figure, drawn from one real question (increasing immigration): example claims, two answers, a presence grid and the share of claims by valence. | `example.json`; two versions of the figure: `method_process` (Figure 1) and the shorter `method_overview` (not in the paper) |

Panels are written as pdf and png. The figure tables (`panel_values.csv`, `example.json`) hold every number that a
panel draws.

Options:

- `claims_by_view.py --threshold 0.90` writes the same tables at a stricter presence threshold to
  `output/claims_by_view/threshold_0.9/`, as a robustness check.
- `claims_by_view.py --increase-rule` adds a second way to choose the claims for the panel. It uses only the
  expanding question of each policy, and keeps claims that are tied to the view, have a valence that agrees with it,
  are neither attributed to others nor conditional, and show the same direction in at least five of the six models.
  Outputs: `top_by_policy_increase.csv` and panel `top_claims_increase`.

`python reproduce.py` always runs `--increase-rule` (Figure 2d uses it); `--extras` adds `--threshold 0.90` and
`thresholds.py`.

## Notes

- **Recurrence covers 56 of the 60 model x question cells.** Qwen 3.8 was not scored on the two immigration and the
  two healthcare questions. Its curve is the mean over its other six questions.
- **Nine refilled answers.** Nine answers first came back without claims and were extracted again after the presence
  draw (the archive's `refilled` flag). The draw did not see their claims; as answers, they were scored like all the
  others.
- **Collection.** `collect.py` holds the collection, extraction and judging settings, and makes paid calls
  (`--dry-run` sends nothing). See the top-level README.

## Computed elsewhere

- The claim counts in the Methods and SI Table S3: `cross_study/claim_counts.py`.
- The valence classifier's agreement with the judge (SI Table S5) and the correction check:
  `cross_study/valence_checks.py`.
