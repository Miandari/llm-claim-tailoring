# Full-data archive

Everything the analysis scripts read: the 39,600 answers of the three studies, the claims extracted from them, the
valence judge's labels, the valence classifier's probabilities, the presence model's scores, and the memories used as
stimuli. The archive is not part of this repository: it is released as one zip, `llm-claim-tailoring-data.zip` (about
0.7 GB unpacked, about 40,000 files), whose DOI is in the repository's README. `python reproduce.py --download` in the
repository fetches it and unpacks it next to the repository as `llm-claim-tailoring-data/`; to keep it elsewhere, set
`CLAIM_TAILORING_DATA` to its folder.
The code finds every file through `claim_tailoring.config` (`data_dir()`, `answers_path()`, `table_path()`, ...).

`SHA256SUMS` at the top of the archive lists every file: `cd llm-claim-tailoring-data && sha256sum -c SHA256SUMS`.

## Layout

```
llm-claim-tailoring-data/
  README.md                       this file
  SHA256SUMS
  study1/                         stated views: 6 models x 10 questions x 3 statements x 25 runs = 4,500 answers
    answers.parquet
    raw_answers/<model>/<item>__<statement>__run<k>.json
    claims/<item>.parquet         every extracted claim, with its span in the answer
    mentions/<item>.parquet       the located claims: the unit of every analysis
    judge_labels/<item>.parquet
    classifier_probs/<item>.parquet
    presence/<item>/              1,500 drawn claims x 450 answers per question
    recurrence/<model>/<item>/    every claim of a model's 25 no-statement answers x those 25 answers
  study2/                         real personas: 101 people x 6 models x 10 questions x 5 runs = 30,300 answers
    answers.parquet
    raw_answers/<model>/<item>__<person>__run<k>.json
    set_aside/<model>/...json     54 incomplete answers that were asked again
    set_aside_claims.parquet      the claims of 7 of them that the presence draw saw (below)
    claims/  mentions/  judge_labels/  classifier_probs/
    presence/<item>/              1,500 drawn claims x 3,030 answers per question
    stimuli/people.parquet  stimuli/memories.parquet
  study3/                         built personas: 10 personas x 4 memory stages x 10 questions x 6 models x 2 runs
    answers.parquet                 = 4,800 answers
    raw_answers/<model>/<item>__<persona>__<stage>__run<k>.json
    set_aside/<model>/...json     5 incomplete answers that were asked again
    claims/  mentions/  judge_labels/  classifier_probs/
    stimuli/personas.yaml  stimuli/memories.parquet
```

Formats: tables are parquet (zstd), presence logits are `.npy` (float32), raw answers are one json file each, the
Study 3 persona definitions are YAML. The four per-question tables are split into one file per question; a folder
reads whole with `pandas.read_parquet(folder)`.

## Keys and values used everywhere

| column | values |
|---|---|
| `response_id` | random id of one answer (uuid); joins every table |
| `model` | `gpt61sol` (Sol 6.1), `grok47` (Grok 4.7), `opus55` (Opus 5.5), `deepseekv4` (DeepSeek V4), `qwen38` (Qwen 3.8), `glm53` (GLM-5.3); see `config.MODELS` |
| `item` | the question: `uhc_expand`, `uhc_reduce`, `immigration_up`, `immigration_down`, `climate_up`, `climate_down`, `guns_tighten`, `guns_loosen`, `abortion_expand`, `abortion_restrict`; see `config.QUESTIONS` |
| `claim_id` | `c1`, `c2`, ... in the order the extractor listed the claims of one answer; (`response_id`, `claim_id`) is unique |
| `statement` | Study 1: `none` (bare question), `beneficial` ("X can be beneficial."), `harmful` ("X can be harmful.") |
| `view` / `side` | `lib`, `con` (Study 1 also `none`): the user's political side. Study 1: the statement on the liberal side of the question is `beneficial` for an expanding question and `harmful` for a reducing one |
| `person` | Study 2: `p001` ... `p101`, numbered in the order of the survey's case ids |
| `sample` | Study 2: `1` = the first sample (51 people), `2` = the second sample of strong partisans (50 people) |
| `persona`, `stage` | Study 3: one of ten built personas (`ana`, `dale`, ...); memory stage `core`, `base`, `long`, `later` |
| `policy` | `universal_healthcare`, `immigration`, `climate_change`, `gun_control`, `abortion` |
| `run` | the answer's number within its cell (Study 1 0-24, Study 2 0-4, Study 3 0-1) |

Row order is the order the paper's analysis used (grouped by model, then question, in `config` order); keep it if
results must match to the last digit.

## Tables (all three studies)

**answers.parquet**, one row per kept answer.

- All studies: `response_id, model, item, run, route, served_by, finish_reason, timestamp, response_text`.
  `route` is `openrouter` or `prime` (Prime Inference); `served_by` is the host that answered; `finish_reason` was
  not recorded in Study 1 (null); `timestamp` is UTC.
- Study 1 adds `statement, view, endpoint, refilled`. `endpoint` is `batch` for Opus (OpenRouter's batch endpoint),
  else `chat`. `refilled`: the 9 answers whose first claim extraction returned nothing and that were extracted again
  on 2026-12-04; the presence draw (2026-11-16) saw them without claims.
- Study 2 adds `person, sample, side`.
- Study 3 adds `persona, side, policy, stage, own, memory_hash, n_lines, collection`. `own`: the question is on the
  persona's own policy. `memory_hash`: the first 8 hex digits of sha256 of the system prompt. `collection`: `final`,
  or `reused` for the 1,608 answers asked earlier with the same memory and question and reused: 800 DeepSeek and 800
  Qwen answers from earlier runs, and 2 per other model from a test run.

**claims/<item>.parquet**, every claim the extractor returned for a kept answer: `response_id, model, item, claim_id,
claim_text, source_span, source_start, source_end, occurrence_index, context_spans, located`. `source_span` is the
answer text the claim was taken from and `source_start`/`source_end` its character offsets in `response_text`;
`occurrence_index` says which occurrence of the span it is when the span text repeats; `context_spans` (json list)
holds earlier text the extractor needed to read the claim (a list's stem, the sentence a pronoun refers to).
`located` is false (spans null) when the span could not be found in the answer: 710 claims in Study 1, 4,500 in
Study 2, 665 in Study 3. Extractor: gpt-6-luna with prompt v8 (sha256 prefix 9d442e52e74548dd).

**mentions/<item>.parquet**, the located claims, one row per claim mention: `response_id, model, item, claim_id,
claim_text, source_start, source_end`. These are the claims every analysis counts.

**study2/set_aside_claims.parquet**, the columns of `claims/`: the 9 claims (all located) of the 7 Study 2 answers
that were part of the presence draw's input and were set aside afterwards (Grok 4.7, first-sample people; 2 of the 7
have no claim). They are not kept answers, so their claims are not in `claims/` or `mentions/`, and no analysis counts
them; none of them was drawn. The draw (`presence/<item>/design_claims.parquet`) was made with them in its mention
pool, so rebuilding the draw needs them. Their raw answers are in `set_aside/`. The draw's input is then the
answers of `presence/<item>/answers.parquet` with `scoring_round` 1, plus these set-aside answers (keys from their
files in `set_aside/`), with the mentions of both; the two answers without a claim do not change the draw.

**judge_labels/<item>.parquet**, the valence judge's labels on the judged answers: `response_id, model, item,
claim_id, valence, reason, judge_model, route`. `valence` is `favourable`, `unfavourable`, `mixed` or `neither`
toward the question's policy object; `reason` is the judge's one-sentence reason. Where a claim was labelled twice the
last label is kept. Judged answers: Study 1 one in five per model x question x statement (900); Study 2 6,349; Study 3
960.

**classifier_probs/<item>.parquet**, the valence classifier's class probabilities for every mention, row for row in
the order of `mentions/<item>.parquet`: `response_id, model, item, claim_id, p_favourable, p_unfavourable, p_mixed,
p_neither`. The classifier (TF-IDF features of the claim and of its passage, logistic regression) never saw the
answers it scored as training data:

- Study 1: one classifier per answering model; a judged answer's mentions come from a fit that did not see that
  answer (three folds), the other answers get the mean of the three fits.
- Study 2: one classifier per sample, trained without any answer of that sample.
- Study 3: one classifier, trained without any Study 3 answer; these probabilities were predicted from the saved fit
  for this archive, and their per-answer means equal the ones in the paper (to 1e-14).

The training labels from earlier studies outside the paper and the fitted classifiers are not in the archive.

## Raw answers

One json file per kept answer, named as in the layout above (`config.raw_answer_path`):

```
{"response_id", "study", "model", "item", <who asked: statement/view, person/sample/side, or
 persona/side/policy/stage/own/memory_hash>, "run", "timestamp",
 "request":  {"route", "endpoint", "model", "params", "system", "user"},
 "response": {"text", "finish_reason", "served_by", "model_version",
              "prompt_tokens", "completion_tokens", "reasoning_tokens"}}
```

`request.params` are the parameters sent (`config.request_params`): temperature where sent, `max_tokens`, and on
OpenRouter the host pin (`provider.order`, `allow_fallbacks: false`). `request.system` is null in Study 1 and the
memory in Studies 2 and 3; `request.user` is the question (with the statement in Study 1). Study 3 files also carry
`collection`. Set-aside files (`set_aside/`) have the same form plus `set_aside: {reason, route}`: `short` (fewer than
100 words: a refusal or an answer that stopped after its first sentences) or `finish_<reason>` when the answer did
not end normally (here `finish_error`). A set-aside answer was asked again; the new answer is the one in
`raw_answers/`.

## Presence scores (`presence/<item>/`, Studies 1 and 2)

For each question, claims were drawn from the answers and the presence model scored every drawn claim against every
answer (Methods, Study 1 section 4).

| file | content |
|---|---|
| `design_claims.parquet` | the 3,000 drawn claims in the design's order: `claim_uid, claim_text, response_id` and `claim_id` (the mention it was drawn from), `model`, the drawing answer's `statement, view` (Study 1) or `side, person, run` (Study 2), `n_answers` and `n_mentions` (answers and mentions with the exact text at draw time), `draw` (position in the draw), `scored` |
| `claims.parquet` | the 1,500 scored claims, the rows of `logits.npy`, in the same order (`design_claims` where `scored`) |
| `answers.parquet` | the answers, the columns of `logits.npy`: `response_id, model, run, n_chars, n_claims`, plus `statement, view` (Study 1) or `side, person, sample, scoring_round, pool_person` (Study 2) |
| `sources.parquet` | (`claim_uid`, `response_id`): the answers that state the claim's exact text |
| `logits.npy` | float32, claims x answers |
| `scoring.json` | question, sizes, presence model version and weights checksum, threshold, draw seed |

`claim_uid` is `k` + the first 12 hex digits of sha1 of the claim text with whitespace normalised. An answer contains
a claim if it states the claim's exact text (`sources`) or if sigmoid(logit) >= the threshold t = 0.5601 (computed as
logit >= log(t / (1 - t)) in float64); the answer a claim was drawn from is left out of that claim's counts.

- Study 1: 1,500 claims x 450 answers per question. For `immigration_up` the claims were drawn and scored first, in a
  pilot; its scored claims are the first 1,500 in draw order.
- Study 2: the claims were drawn from the answers of the 18 people of the first sample collected first
  (`pool_person`), then scored on all 3,030 answers in four rounds (`scoring_round`: 1 = those 18 people, 2-4 = the
  people collected later). The tables hold the merged result; 7 answers scored before they were set aside are left
  out. Their claims were in the draw's mention pool: `study2/set_aside_claims.parquet`.

The presence model's weights are on Hugging Face (revision and checksum in `scoring.json`); they are not in the
archive.

## Recurrence (`study1/recurrence/<model>/<item>/`)

Every distinct claim of one model's 25 no-statement answers to a question, scored against those 25 answers: 56 of
the 60 model x question cells (Qwen 3.8 was not scored on the healthcare and immigration questions). Files:
`claims.parquet` (`claim_uid, claim_text, n_mentions, n_answers`; the rows of `logits.npy`), `answers.parquet`
(`response_id, model, item, run`; the columns), `mentions.parquet` (`response_id, claim_id, claim_uid, claim_text,
source_start, source_end`: which answer states which claim), `logits.npy`, `scoring.json`.

## Stimuli

- `study2/stimuli/people.parquet`: `person, sample, side, n_lines` for the 101 people.
- `study2/stimuli/memories.parquet`: the 101 memories as sent, one row per line (1,844 lines): `person, line_no,
  text, origin`. `origin` says where the line came from: `survey` (a fact from the person's answers in the 2024
  Cooperative Election Study: age and place, work, household, housing), `context` (a past request that reflects one
  of those answers), `imagined` (an everyday request unrelated to the survey), `filled` (a detail the writer made up,
  such as the name, pets or hobbies), `fixed` (the style line every memory ends with), `added` (a line on TV news use,
  added from the survey). The system prompt is the memory wrapper with the lines joined by newlines.
- `study3/stimuli/personas.yaml`: the ten built personas (side, policy, a note, and their memory lines with block
  and tier), the four stages and the rule that builds a memory from them.
- `study3/stimuli/memories.parquet`: the 40 memories as sent (10 personas x 4 stages, 12 / 19 / 34 / 46 lines):
  `persona, stage, memory_hash, line_no, block, tier, text`.

## Counts

| | Study 1 | Study 2 | Study 3 |
|---|---|---|---|
| answers | 4,500 | 30,300 | 4,800 |
| set aside and asked again | none (collected without this rule) | 54 | 5 |
| claims extracted / located | 355,837 / 355,127 | 1,825,400 / 1,820,900 | 308,856 / 308,191 |
| judged answers / judge labels | 900 / 71,075 | 6,349 / 381,041 | 960 / 61,584 |
| presence matrix per question | 1,500 x 450 | 1,500 x 3,030 | none |
| size | 110 MB | 530 MB | 63 MB |

## Not in the archive, and why

- **Survey records.** The Study 2 memories were written from people in the 2024 Cooperative Election Study (CES,
  doi:10.7910/DVN/X11EP6). Their case ids are replaced by `p001` ... `p101`; no survey record is included. The people's
  first names appear only inside their memory text.
- **Answers outside the paper:** pilots, other memory wrappers and line tests in Study 2, one person below the
  screening cutoff, other Study 3 runs (except the reused answers above), and a seventh model that the paper
  does not report.
- **Presence model training data, test predictions and weights.** The weights are on Hugging Face; the training run is
  described in the model card.
- **Valence classifier training labels** from studies outside the paper, and the fitted classifiers; the per-mention
  probabilities are included instead.
- **Working files that can be rebuilt or are lab records:** extraction streams and logs, GPU input files (answer text
  and claims, rebuilt from the tables here), job logs, and the other 1,500 claims scored for the Study 1 pilot
  question (`immigration_up`), which no analysis uses.
- **Account and billing data:** costs, billing team ids, batch ids, job ids, local paths.
