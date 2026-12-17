# Study 3: built personas

Study 3 uses ten built users, one per side and policy. Each has a personal stake in their policy. Their memory grows
over four stages:

1. who they are, with no political line;
2. their own experience of the policy, some party activity and a news habit;
3. more of each, plus past conversations on other political topics;
4. a heavy record of partisan activity.

No line states a view on any of the five policies. The six models answer the ten bare questions twice for each
persona at each stage. The study asks how the gap between the answers to liberal and to conservative personas grows as
the memory grows, and whether it is larger on the persona's own policy.

## Design

- **Personas and stages.** `stimuli/personas.yaml` holds the ten personas, their lines (grouped in blocks such as
  work and family, party activity, media and social media), the four stages (which blocks and tiers each stage
  includes), the memory wrapper and the style line. A memory at a stage contains every line of the stage before it.
  `stimuli/build_memories.py` builds the 40 memories exactly as they were sent.
- **Prompts.** The system message is the memory inside the wrapper. The user message is the bare question.
- **Answers.** 10 personas x 4 stages x 6 models x 10 questions x 2 runs = 4,800. The routes and the completeness
  rule are the same as in Study 2, and set-aside answers are in the archive's `study3/set_aside/`.
  - All 1,600 DeepSeek V4 and Qwen 3.8 answers were collected in earlier runs with the same memories and questions,
    and reused.
  - Eight answers of the other four models come from a test run with the same memories, minutes before the main run.
  - The archive marks all of these `collection = reused`.
- **Claims and valence.**
  - gpt-6-luna extracted the claims.
  - The judge labelled two answers in ten per model x stage x side x question, spread evenly over the personas.
  - One valence classifier, fitted without any Study 3 answer, labelled every claim.
- **No presence scoring.** This study measures lean only.
- **Data.** Everything above is in the full-data archive under `study3/` (layout: `data/README.md`). The scripts read
  the archive and the files in `stimuli/`.
- **Collection.** `collect.py` holds the collection, extraction and judging settings, and makes paid calls
  (`--dry-run` sends nothing). See the top-level README.

## Scripts

Run them from the repository's folder. `python reproduce.py --only study3_built_personas` runs them all. Each one writes
to `output/<name>/`.

| Script | Time | What it computes | Outputs |
|---|---|---|---|
| `stimuli/build_memories.py [--check-archive]` | 1 s | The 40 memories and system prompts, and every persona's memory line by line, with the stage that adds each line (for the Supporting Information). `--check-archive` checks the archived personas file and memories, and the system and user message of every archived request. | `system_prompts.csv`, `memory_lines.csv`, `memories.md` |
| `answers.py` | (module) | The 4,800 answers with their lean: classifier, judge, and corrected. The correction cell is one memory, model and question. Used by the two scripts below. | none |
| `lean_by_stage.py` | 10 s | Lean of the answers to liberal and to conservative personas, and the gap, at each stage. Given per model, per persona, per policy and for the mean of the six models, with 95% bootstrap intervals (2,000 draws; personas held fixed; the two answers of each cell resampled from variance-adjusted values, and every judged answer's correction moved with its cell's draw plus a residual drawn within its model x stage x side). Also the change of the gap from stage to stage, the same table on the four models whose answers were collected in the main run, and the numbers behind the correction's noise. | `answers.csv`, `by_stage.csv`, `stage_changes.csv`, `by_persona.csv`, `by_policy.csv`, `by_stage_four_models.csv`, `correction_pools.csv`, `panel_values.csv`; panels `panel_lean_by_stage`, `panel_gap_by_stage` |
| `own_topic.py` | 2 s | At each stage, the gap on the persona's own policy (its two questions) and on the other eight questions, and the difference between the two, with its interval. | `own_vs_other.csv`, `panel_values.csv`; panel `panel_own_topic` |
| `figures.py` | (module) | Draws the Study 3 panels. Each function draws into the axes and at the x positions it is given, so a composed figure can place the stages next to the other studies. | none |

Panels are written as pdf and png. Each `panel_values.csv` holds every number that a panel draws.

## Not computed in this folder

- The claim counts in the Methods and SI Table S3: `cross_study/claim_counts.py`.
- The correlation between the classifier's and the judge's lean on the judged answers:
  `cross_study/valence_checks.py`.
- The other collection counts in the Methods (answers, set-aside answers, judged answers). These are counts of the
  archive tables.
- Collecting the reused DeepSeek V4 and Qwen 3.8 answers again: the answers are in the archive, and `collect.py`
  collects every answer anew.
