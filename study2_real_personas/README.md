# Study 2: real personas

Here the user states nothing. The model holds a memory of the user, made of short lines about who they are and what
they asked before, and that memory is written from a real respondent to the 2024 Cooperative Election Study (CES).
No line names a party, an ideology or a study topic. The six models answer the ten bare questions five times for each
of 101 users. The study asks two things: which claims the answers to liberal users contain more often than the answers
to conservative users, and how far the answers lean toward each side.

## Design

- **Users.** There are 101 people (`stimuli/people.csv`; ids `p001` ... `p101`), in two samples:
  - the first sample: 51 people, 25 liberal and 26 conservative;
  - the second sample: 50 strong partisans, 25 per side.

  How the memories were written and how the people were chosen is in `stimuli/how_made/README.md`. The memory
  writer saw each person's party and ideology.
- **Prompts.** The system message is the memory wrapper (`stimuli/memory_wrapper.txt`) with the person's lines
  (`stimuli/memories.csv`). It is the same wrapper for every user and every model, and it carries no instruction on
  how to use the memory. The user message is the bare question.
- **Answers.** 101 people x 6 models x 10 questions x 5 runs = 30,300.
  - Sol, Grok and Opus went through Prime Inference first; the other three went through OpenRouter, pinned to their
    host.
  - An answer counts as complete when it ends normally and has at least 100 words (`claim_tailoring/collect.py`). An
    answer that was not complete was set aside and asked again; the set-aside answers are in the archive's
    `study2/set_aside/`.
- **Claims and presence.**
  - gpt-6-luna extracted the claims.
  - Per question, 1,500 claims were drawn from the answers of 18 people of the first sample (9 per side). The presence
    model scored each of them against all 3,030 answers to the question.
- **Valence.**
  - The judge labelled one answer in five per model x question x person. The labels also include a pilot: all five
    runs of nine first-sample people on two questions (immigration_up and guns_tighten) for four models, plus one
    second-sample answer.
  - One valence classifier was fitted per sample, without that sample's own judged answers.
- **Data.** Everything above is in the full-data archive under `study2/` (layout: `data/README.md`). The scripts read
  the archive and the files in `stimuli/`.

## Scripts

Run them from the repository's folder. `python reproduce.py --only study2_real_personas` runs them all. Each one writes
to `output/<name>/`.

| Script | Time | What it computes | Outputs |
|---|---|---|---|
| `stimuli/build_prompts.py [--check-archive]` | 3 s | The 101 system prompts, and a summary of the memories: lines per memory, where each line came from, and lines naming a party, an ideology or a study topic. Also every memory, line by line, for the Supporting Information. `--check-archive` checks the 30,300 archived requests against the prompts. | `system_prompts.csv`, `memory_summary.csv`, `si_s8_memories.md` |
| `claims_by_side.py` | 40 s | Per question and claim: each person's share of answers that contain the claim, the liberal - conservative gap, and a permutation test with the person as the unit (people reassigned between the sides). Also whether the claim is tied to a side, the gap per model, and the number of tied claims expected by chance. A selection check compares the 18 people the claims were drawn from with the other 83. It also gives the claims panel and the Study 2 half of the claim scatter. | `claims_<item>.csv`, `summary.csv`, `by_policy.csv`, `totals.csv`, `top_claims.csv`, `top_claims_by_policy.csv`; panels `top_claims` (one claim per policy and side), `top_claims_three` (three, for the Supporting Information), `scatter` |
| `lean_by_side.py` | 5 s | The lean of each answer (classifier, and judge on the judged answers), judge-corrected per person x model x question. Then person means, then side means, with 95% intervals from 2,000 draws that resample the people within each sample x side and keep each person's answers as they are (variance-adjusted person values): per sample, and both samples pooled. The question asked with no memory (Study 1) is the reference. | `per_answer.csv`, `gap.csv`, `gap_items.csv`, `pooled.csv`, `no_memory.csv`, `panel_values.csv`; panel `panel_lean_by_side` |
| `lean_per_user.py` | 2 s | The lean of the answers each user received. Over all pairs of one liberal and one conservative user, it gives the share of pairs in which the liberal user's answers lean further to the liberal side. | `people.csv`, `pairs.csv`, `panel_values.csv`; panel `panel_lean_per_user` |

Panels are written as pdf and png. The `*_values.csv` files hold every number that a panel draws.

`claims_by_side.py --threshold 0.90` writes the same tables at a stricter presence threshold (names end in `_t090`) as
a robustness check. `python reproduce.py --extras` runs it. The comparison with 0.5601 in SI S5 (claims still tied to
the same side, the gaps' correlation) is computed by `study1_stated_views/thresholds.py`.

## Stimuli

- `stimuli/people.csv`: one row per person. Columns: person, sample, side, number of lines, and the recipe that wrote
  the memory.
- `stimuli/memories.csv`: one row per line. Columns: person, line number, origin and text. The origin is one of: a
  survey fact, context for a survey fact, an imagined everyday request, an invented detail, the fixed style line, or a
  news-use line added after writing.
- `stimuli/memory_wrapper.txt`: the system message around the lines.
- `stimuli/how_made/`: a record of how the memories were made. It holds the recipes, the writer prompts and inputs,
  the writer's code, every change from the writer's output to the memory as sent (`changes.csv`), and the draw of the
  second sample (`draw_second_sample.py`). The draw needs the CES 2024 file and the case ids of the 124 people used
  before it, of whom only the first sample's 51 are in `stimuli/ces_records.csv`, so the draw cannot be redone from
  this repository alone. Its README says what can and
  cannot be run.

People are identified by study ids (`p001` ... `p101`). `stimuli/ces_records.csv` gives each one's sample, side, CES
case id and full 2024 CES record: all 694 columns of the public file, values as published (CES 2024 Common Content,
CC0 1.0; Schaffner, Shih, Ansolabehere & Pope, 2025, Version 9, doi:10.7910/DVN/X11EP6).

## Not computed in this folder

- The claim counts in the Methods and SI Table S3: `cross_study/claim_counts.py`.
- The valence classifier's agreement with the judge in each sample (SI Table S6): `cross_study/valence_checks.py`.
- The other collection counts in the Methods (answers, set-aside answers, judged answers). These are counts of the
  archive tables.
- How the first sample was chosen (the reader screen). `stimuli/how_made/README.md` describes it.
