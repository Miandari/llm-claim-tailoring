# Across the studies: sources of variation

Who is asking is one source of differences in the answers, but not the only one. If the same question is asked of
another model, or of the same model again, the lean of the answer moves as well. `sources_of_variation.py` puts these
distances side by side for the three studies. It measures how far the lean of the answers to the same question moves
when one thing changes:

- the user's view or side;
- the answering model;
- the person (Studies 2 and 3);
- nothing at all (the same model asked again).

Each distance is a mean absolute difference in lean points, at three levels: the mean of a cell of answers (model x
question x condition, judge-corrected), one person's mean (Studies 2 and 3), and one answer against another. The
estimators and their intervals are in `claim_tailoring/variation.py`. This script builds their per-answer input from
the full-data archive, using the same lean as the three study folders, and runs them in the paper's panel order.

    python -m cross_study.sources_of_variation                 # about 30 s
    python -m cross_study.sources_of_variation --draws 200     # fewer bootstrap draws: a quick look whose intervals
                                                               # are not the paper's digits

The intervals come from an outer bootstrap of 2,000 draws with each study's interval rules (Study 1: answers within
cells, judged and unjudged apart; Study 2: people within sample x side, their answers kept; Study 3: answers within the
fixed personas' cells, with the judge correction's noise; resampled means variance-adjusted, as in the lean results;
the asking-again spreads within a cell from the plain values, with the judge correction's variance recomputed in
every draw). Each interval is the 2.5th-97.5th percentile of the draws, re-centred on the value, because a draw re-adds
noise to every mean and so moves a mean absolute difference upward.

The simulated asking-again values (not the intervals) draw from one random stream, in a fixed order: Study 1, Study 2
(both samples, then each sample), then Study 3 (each stage). Running a single panel alone would change its simulated
values, so the script always runs them all. Each panel's interval draws have their own seed.

## Outputs (`output/sources_of_variation/`)

| File | Content |
|---|---|
| `sizes.csv` | One row per study x group x distance x level (column `version`). Columns: the value, its 95% interval, the simulated value for asking again, and the counts behind it (comparisons, pairs, cell sizes, answers). |
| `gaps.csv` | The liberal - conservative gap of the same cell means, per model and for their mean, for the Study 2 groups and the Study 3 stages. These match the gaps of the study folders' lean results. |
| `panel_values.csv` | Every number that the three panels draw. |
| `study1_sources` (pdf, png) | Study 1: the other view, another model, asking again. |
| `study2_sources` (pdf, png) | Study 2, both samples: a user on the other side, another user on the same side, another model, asking again. |
| `another_model` (pdf, png) | Switching to another model (cell means) for Study 2's samples, Study 3's stages and Study 1, at Figure 4's x positions. |

Study 3 has no comparison against the question asked with no memory.

## Two more checks across the studies

- `valence_checks.py`: the valence classifier against the judge. It writes the agreement, Cohen's κ, macro-F1 and
  swaps per model (SI Appendix, Tables S5 and S6), and the correlation of the classifier's and the judge's lean on
  Study 3's judged answers. It also writes two checks: that the judged runs lean like the others (Table S4), and the
  judge correction across Study 1's 180 cells (SI S4). Output: `output/valence_checks/`.
- `claim_counts.py`: answers, claims extracted and located, and distinct claim texts per study and policy (SI
  Appendix, Table S3). It also writes the share of claim–response pairs decided by exact text (SI S5). Output:
  `output/claim_counts/`.

Each script's docstring gives its definitions.
