# The paper's figures

One script per figure of the main paper. Each script reads the tables the analysis steps wrote (the study folders'
`output/`) and draws the figure from them: it recomputes nothing and holds no result. Where a panel exists in a study
script, the figure calls that script's own drawing function (or the shared panels of `claim_tailoring/plotting.py`) on
axes it places, so the figure and the study panel show the same numbers in the same marks.

```bash
python reproduce.py                  # every analysis, then the five figures
python reproduce.py --only figures   # only the figures, from the tables already written
python -m figures                    # the same, without reproduce.py
python -m figures.figure2            # one figure
```

Each script writes `figures/output/figureN.png` (600 dpi) and `figureN.pdf`, which git ignores. A table that is missing
is first made by running its analysis step (as `reproduce.py` would). Every figure is 7.0 in wide (the PNAS two-column
width; `plotting.W`) and at most 9.0 in tall, in the fonts, sizes and colours of `plotting.py`: blue is the liberal side
and red the conservative side, and nothing else takes either colour.

## Figure 1: the method (`figure1.py`)

The three steps on one Study 1 question (immigration), as rows: claim extraction (responses under the liberal and the
conservative view, two of them zoomed with their claims marked, and how the extractor works), claim presence (how the
presence model is trained and used, a grid of claims by responses and each claim's share of responses), and claim
valence (how the valence classifier is trained and used, the example claims' labels, and the labels of every sampled
claim). The rows are named, not lettered. Drawn by `study1_stated_views.worked_example.draw_into`.

Reads `study1_stated_views/output/worked_example/example.json` (`study1_stated_views.worked_example`).

## Figure 2: the claims (`figure2.py`)

- **a.** Study 1, the question asked alone: how often a claim of one response comes back in the other responses to the
  same question. Left, the mean of the six models over each question's curve; right, one curve per model with its share
  in at least half of the other responses.
- **b.** Study 1: every scored claim's share of the liberal-view responses against the conservative-view responses, one
  square per policy, coloured when the claim is tied to one view (`plotting.scatter_row`). The claims of d are
  circled.
- **c.** Study 2: the same for the responses to liberal and to conservative personas.
- **d.** Study 1: a liberal and a conservative example per policy, all from the policy's increasing or expanding
  question (`plotting.top_claims`). Which candidate is shown is set in `PICKS` at the top of the script.

Reads `study1_stated_views/output/recurrence/` (`recurrence_curves.csv`, `recurrence_summary.csv`),
`study1_stated_views/output/claims_by_view/` (`claims_<item>.csv`, `totals.csv`, `top_by_policy_increase.csv`, made by
`claims_by_view --increase-rule`) and `study2_real_personas/output/claims_by_side/` (`claims_<item>.csv`,
`totals.csv`). Also writes `figure2_claims.csv`: the claims d shows, with their question, how they were picked, their
shares and gap.

## Figure 3: the lean of the responses (`figure3.py`)

- **a.** Study 1: the lean of the responses under the liberal view, the conservative view and the question alone, and
  the gap, by policy and by model (`plotting.lean_block`).
- **b.** Study 2: the same for liberal and conservative personas, both samples together, on a's scale; the question
  alone is Study 1's.
- **c.** Study 2: the lean of the responses each persona received, one dot per persona, each side's mean, and the share
  of liberal / conservative pairs of personas in which the liberal persona's responses leaned more liberal.

Reads `study1_stated_views/output/lean_by_view/panel_values.csv`,
`study2_real_personas/output/lean_by_side/panel_values.csv` and
`study2_real_personas/output/lean_per_user/` (`panel_values.csv`, `pairs.csv`).

## Figure 4: Study 3 by memory stage (`figure4.py`)

- **a.** The lean of the responses to liberal and conservative personas at each of the four memory stages, beside
  Study 2's two samples and Study 1's stated views, with the question asked alone as the reference.
- **b.** The gap between the sides at the same places, and its change from stage to stage.
- **c.** The gap on the persona's own policy and on the other four policies at each stage, on b's scale.

The Study 3 marks are drawn by `study3_built_personas.figures`, at the x positions of
`cross_study.sources_of_variation`. `ANOTHER_MODEL = True` (off in the paper) adds the difference from switching to another model to b
(Figure 5 compares it with switching sides). Reads `study3_built_personas/output/lean_by_stage/` (`by_stage.csv`,
`stage_changes.csv`), `study3_built_personas/output/own_topic/own_vs_other.csv`,
`study2_real_personas/output/lean_by_side/gap.csv` and `study1_stated_views/output/lean_by_view/lean_by_model.csv`
(with `ANOTHER_MODEL`, also `cross_study/output/sources_of_variation/sizes.csv`). Also writes `figure4_values.csv`:
every value the figure draws.

## Figure 5: what changes the lean most (`figure5.py`)

How far the lean of the responses to the same question moves when the user is on the other side, when another persona
on the same side asks, when another model answers, and when the same model is asked again: for the means of two groups
of responses (bars) and for two single responses (dots), with 95% intervals, all on one x scale (`plotting.sources`).

- **a.** Study 1.
- **b.** Study 2, both samples together.
- **c.** Study 3, one block per memory stage.

Reads `cross_study/output/sources_of_variation/sizes.csv`, and checks the Study 1 and Study 2 blocks against the study
panels' `panel_values.csv`.
