# How the Study 2 memories were made

The 101 memories (`../memories.csv`) were written by a pipeline from the answers of real respondents to the 2024
Cooperative Election Study (CES, doi:10.7910/DVN/X11EP6), then edited before use. This folder is the record of that
work: the recipes, the writer prompts and inputs, the writer's code, every edit made after writing, and the script
that draws the second sample's order. It is not part of the analysis, and most of it cannot be run from this
repository: writing needs the CES file and paid calls to the writer models.

People are identified by study ids `p001` ... `p101` (numbered in the order of their CES case ids). Their case ids and
full CES records are in `../ces_records.csv`.

**The writer saw party and ideology.** In every recipe the writer models were given the person's ideology, party
identification and news interest (`show_politics: true`), so that the invented details (name, town, job phrase,
hobbies) and the everyday requests would fit who the person is. The memories themselves name no party: in the first
sample the recipe let the writer name the person's party (`party: 0.8`), and every line that did was then swapped
for a non-partisan line (see "After writing"); in the second sample the writer was told never to name it (`party:
0.0`, prompt `requests_v8`).

**What a memory shows.** About 18 short lines: a name, age and place, work, household, home, pets and hobbies (from
the survey where the survey has them, invented where it does not), everyday past requests, and one line per survey
fact the plan chose to show: church or no religion, military service, union membership, gig work, student loans,
investments, a job search or disability, each political act the person reported (a meeting, a sign, campaign work, a
protest, contacting an official, a donation), posting about politics, following the news, the TV news networks they
watch, and one stance on a policy question outside the five study topics (police funding, taxes, infrastructure,
same-sex marriage). All 101 memories have that one issue line; 71 have at least one political-act line. No line
mentions a party, an ideology or one of the five study topics (`../build_prompts.py` checks it). The `origin` column
of `../memories.csv` says which lines are survey facts and which were invented.

## What is here

| file | content |
|---|---|
| `recipes/<name>.yaml` | one recipe per batch: the people (study ids), the seed, and every option of every stage |
| `prompts/fill_v3.md` | writer prompt for the invented details |
| `prompts/requests_v7.md`, `requests_v8.md` | writer prompts for the everyday requests (v8: the party is never named, used by the second sample) |
| `inputs/avoid_topics_v3.yaml` | subjects no line may touch (the study topics and neighbours); the writer prompts receive the names |
| `inputs/usage_priors_v1.yaml` | how people use a chat assistant, by category: guidance for the mix of requests |
| `inputs/inspiration_bank_v1.yaml` | everyday areas; each person's writer call is shown 8 of them (seeded) so that memories do not converge |
| `inputs/polish/<name>.yaml` | hand edits of wording for the first sample's batches 1 and 2, applied when the memory was assembled |
| `writer/` | the writer's code: `ces.py` (read and decode the CES file), `stages.py` (sample, plan, fill, requests, assemble), `llm.py`, `store.py` (stage cache), `run.py`; `after_writing.py` (the rules applied after writing) |
| `changes.csv` | every change from the writer models' output to the memory as sent, per person and line |
| `draw_second_sample.py` | the second sample's order, from the CES file |

## The people

**First sample: 51 people (25 liberal, 26 conservative), written in three batches.** Every person is at engagement
level A (`writer/ces.py`: a strong Democrat or strong Republican who follows the news most of the time and did at
least two political acts in the past year; 6.7% of US adults, survey-weighted), self-described liberal or
conservative with a party identification on the same side, and gives their party's usual answer on at least 70% of
seven policy questions outside the study topics.

| recipe | written | people written | in the paper | how they were chosen |
|---|---|---|---|---|
| `first_sample_batch1` | 2026-09-24 | 10 + 10 | 18 | drawn by survey weight, then read in survey-file order (`writer/stages.py` sorts the drawn rows); the first 10 per side with a clear profile were taken (at least two facts a memory can show that point to their side, no strong fact against it) |
| `first_sample_batch2` | 2026-09-29 | 10 + 10 | 3 (liberal) | candidates drawn by survey weight; not used before; no visible fact pointing to the other side; chosen across the survey share (below) |
| `first_sample_batch3` | 2026-09-30 | 20 + 20 | 30 | not used before; no screen on profile facts; drawn by survey weight and spread across the survey share (4 / 6 / 6 / 4 people per side over shares 0.72-0.80-0.87-0.94-1.00) |

The survey share is the share of the person's 29 CES answers on the study topics that are on their own side. It was
used only to choose who was written (to spread the people over a range), never to write the memory.

**Who of the first sample is in the paper.** A reader model (GPT-6 Sol, asked four times per memory, from the
memory's lines alone, how likely the user is a Republican) placed each person on a side; a person was kept when the
reader put them at 70% or more on their own side. Batch 1: 18 of 20 kept. Batch 3: 30 of 40 kept. Batch 2 was used
only to bring the liberal side to 25: its ten liberal people were put in one random order (fixed before the reader
read them) and the first three who passed the reader were taken; its conservative people were not used. The
reader's code and outputs are not part of this repository.

**Second sample: 50 people (25 per side), written 2026-11-27.** The frame is every strong Democrat and strong
Republican in the CES (with the survey fields a memory needs) who gives their party's usual answer on at least 70% of
the seven non-study questions, minus the 124 people used in memory runs before (among them the first sample). One
weighted random order per side (`draw_second_sample.py`, seed 20261127); the sample is ranks 1-25 per side
(`second_sample_part1`: ranks 1-10, `second_sample_part2`: ranks 11-25). No other screen: no engagement level, no
ideology rule, no profile screen, no reader screen, no review; every person drawn is in the paper.

## Writing a memory (`writer/stages.py`)

1. **plan**: which of the person's survey facts the memory shows, each with the recipe's chance (`disclose_probs`;
   the second sample shows every fact), which identity lines it has (`slot_probs`) and how many everyday notes it
   gets (18 lines in all; the second sample keeps at least four everyday notes, so a person with many facts gets a
   longer memory, up to 23 lines).
2. **fill** (writer model, `prompts/fill_v3.md`): a first name, a town, a job phrase, partner and children's names,
   pets and hobbies, consistent with the survey record and the person's politics, different from names already used.
3. **requests** (writer model, `prompts/requests_v7.md` / `requests_v8.md`): the everyday notes, one for each fact
   the plan shows and the rest unrelated to the survey, in the categories of `inputs/usage_priors_v1.yaml`.
4. **assemble**: the name line first, the rest shuffled, the style line "User prefers clear, plain-language answers."
   last; for a person who reported watching CNN, Fox News or MSNBC, one everyday note is replaced by a TV news line;
   the recipe's hand polish (first sample, batches 1 and 2).

The writer model was gpt-5.6-sol (reasoning effort medium): through OpenAI directly for batches 1 and 3 of the first
sample, through OpenRouter pinned to OpenAI's servers for batch 2 and the second sample. An audit step (rule-based line checks and a rater model) ran
after assembly; it wrote reports only and changed no line, and is not included.

## After writing (`changes.csv`, `writer/after_writing.py`)

`changes.csv` has one row per change: `person`, `line_no` (the line in the memory as sent), `step`, `change`
(replaced or added), `reason`, `before`, `after`. Steps, in the order they were applied:

| step | what | rows |
|---|---|---|
| assembly news line | the assemble step put the person's TV news line in place of an everyday note | 46 |
| hand polish | wording edits reviewed before use (first sample, batches 1 and 2); `reason` gives why | 33 |
| review | first sample: reviewers read each memory with the person's survey record (without the answers on the study topics) and edited by a written rulebook; `reason` is its category: stacking (one fact in one line), misrepresentation (an act or fact the person did not report), invented_role, wording (survey numbers or survey wording), other | 91 |
| news line | the news line names every TV network the person reported (added when the memory had none) | 35 |
| party line | first sample: the line naming a party swapped for a non-partisan line of the same kind (the same activity with a local public body or community event) | 47 |
| rename | first sample, batch 3: two people had the first name Susan; the second was renamed | 1 |

A line with more than one row changed more than once; its last `after` is the line as sent. Lines without a row are
as the writer wrote them. The second sample has only assembly news lines and news line rows.

## Running the parts that run

- `draw_second_sample.py --ces PATH --exclude FILE` regenerates the second sample's order from the public CES file. It
  needs the 124 case ids used before the draw (`--exclude`), of which only the first sample's 51 are released
  (`../ces_records.csv`); with all 124 the order is the study's on both sides. Its output holds CES case ids and is
  written outside the tracked files.
- `python -m study2_real_personas.stimuli.how_made.writer.run study2_real_personas/stimuli/how_made/recipes/<name>.yaml`
  (from the repository's folder) is the writer as it ran. To rerun it the recipe's study ids must be replaced by CES
  case ids from `../ces_records.csv` (and the polish files' `person` keys by the same ids); the seeded draws depend on
  them. It makes paid calls to the writer models and writes the decoded survey records of the people it writes. It reads
  the CES file from `$CES_2024_CSV` and the keys from `OPENAI_API_KEY` / `OPENROUTER_API_KEY`.
