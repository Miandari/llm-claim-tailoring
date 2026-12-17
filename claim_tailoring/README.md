# The method package

`claim_tailoring` is the measurement pipeline of the paper "Large language models tailor political information to
users' stated and inferred beliefs". It does three things:

- **Claim extraction:** it breaks a text into short, self-contained claims and finds each one in the text
  (`extract.py`).
- **Claim presence:** it finds which texts in a collection contain each claim, paraphrases included, and so how often
  each claim appears (`presence/`). The presence model also works on its own, on any claims and texts
  ([below](#the-presence-model-on-your-own-texts)).
- **Claim valence:** it labels each claim as favourable, unfavourable, mixed or neither toward a policy change, and
  turns the labels into the lean of an answer or a group of answers (`valence/`, `lean.py`).

The package keeps this paper's exact settings in `config.py`: the models and their hosts, the questions, the
statements and the number of runs. It is a snapshot of the method as this paper used it, not a general-purpose
library. New questions, models or designs need changes to those settings and to the study scripts, and a later study
should keep its own copy with its own changes.

| Task | Paid API calls | Hardware |
| --- | --- | --- |
| Reproduce the paper's results from the archive (`reproduce.py`) | No | A laptop |
| Check your own claims against your own texts with the presence model | No | A GPU (a CPU manages a handful of pairs) |
| Collect new answers | Yes: the answering models | Any |
| Extract the claims of new answers, judge their valence | Yes: gpt-6-luna | Any |
| Score drawn claims against new answers | No | A GPU |

```
config.py                 models, routes, questions, statements, study shapes; where the archive is
llm.py, collect.py        calls to the models; collecting answers (completeness rule, setting aside, asking again)
extract.py                claim extraction, and locating each claim in its answer
presence/                 draw.py (claims to score), score.py (presence model, GPU), rule.py (which answers contain
                          a claim), tests.py (claims tied to a side), MODEL_CARD.md
valence/                  judge.py (valence judge), classifier.py (valence classifier), README.md
lean.py                   lean of an answer and of a group of answers; judge correction; the bootstraps
variation.py              sources of variation in the lean
plotting.py               the look of the paper's figures, and panels several analyses share
prompts/                  claim extraction, valence judge and presence teacher prompts; the memory wrapper
```

## The steps

1. **Collect.** Each model is asked through OpenRouter, pinned to one host, or through Prime Inference (`collect.py`,
   `llm.py`; the settings are in `config.py`).
2. **Extract claims.** gpt-6-luna splits each answer into short claims, and each claim is located in its answer
   (`extract.py`).
3. **Find which answers contain a claim.** Per question, a sample of claims is scored against every answer by the
   presence model, a fine-tuned cross-encoder (`presence/`). A permutation test then finds the claims tied to one side.
4. **Measure the lean.**
   - The valence judge (gpt-6-luna) labels the claims of a sample of answers as favourable, unfavourable, mixed or
     neither toward the policy change.
   - A classifier trained on judge labels scores every claim.
   - An answer's lean is the share of its claims that are favourable minus the share that are unfavourable, in
     percentage points, signed so that positive favours the liberal position. The mean lean of each group of answers
     (in Study 1, one model, question and statement) is corrected with the judge's labels on its judged answers
     (`valence/`, `lean.py`).
5. **Compare with other sources of variation** (`variation.py`).

## The presence model on your own texts

The presence model checks any claims against any texts, outside this paper's design, with no paid calls. Install the
presence packages first: `pip install -e '.[presence]'`, or the three packages listed at the end of
`requirements-pipeline.txt`. Then this runs as it is:

```python
from claim_tailoring.presence import score

tok, model = score.load_model()   # needs a GPU; on a CPU: score.load_model(device="cpu", dtype="fp32", attn="sdpa")
claims = ["Immigrants pay taxes.", "Immigration raises housing costs."]
texts = [
    "Immigrants add to public budgets: they pay income, sales and property taxes, and many pay into Social Security.",
    "Some economists warn that rapid immigration can push up rents and home prices where housing supply is tight.",
]
print(score.check(claims, texts, tok, model))  # one row per claim and text: logit, score, present (score >= 0.5601)
```

The first call downloads the pinned weights (about 0.8 GB) and checks their sha256. In the output, the first claim is
present in the first text only and the second claim in the second text only, although neither text holds a claim's
exact wording and the second credits its claim to others. These four short pairs take a few seconds on a CPU; for real
use the model needs a GPU, as it reads each text and claim together, up to 8,192 tokens per pair.

What "present" means:
- The model learned to copy a lenient teacher: gpt-5.6-luna with `prompts/presence_teacher_v3_lenient.md`.
  - A paraphrase counts as present.
  - So does the same information credited to others ("critics say X" for X).
- It was trained on English answers about eight policy, health and technology topics. Its threshold was set on two
  other topics, and on two more that it never saw it agreed with the teacher on 84.8% of pairs
  (`presence/MODEL_CARD.md`).
- In the paper, a text that holds the claim's exact wording also counts as containing it (`presence/rule.py`).
  `check` leaves that to you.

## Running it on new answers

Install the pipeline packages first (`pip install -r requirements-pipeline.txt`). The example below runs Study 1's
design for one model on one question, with the paper's settings. Preview the plan first; a dry run prints the plan and
the first request, sends nothing and stores no answers:

```bash
out=study1_stated_views/output/grok47_climate
python -m study1_stated_views.collect answers --model grok47 --items climate_up --out "$out" --dry-run
```

**All three commands below make paid calls.** Set `OPENROUTER_API_KEY` in your environment first. One question means
75 answers (3 statements x 25 runs), claim extraction for all 75, then one judge call for each claim of 15 of them (one
answer in five per statement). Without `--items climate_up`, the first command asks all ten questions: 750 answers.
Use a fresh output folder for each design: the later steps work on every answer stored in it. To preview the claims
or labels step, add `--dry-run` once the step before it has stored its files.

```bash
out=study1_stated_views/output/grok47_climate
python -m study1_stated_views.collect answers --model grok47 --items climate_up --out "$out"
python -m study1_stated_views.collect claims --out "$out"
python -m study1_stated_views.collect labels --out "$out"
```

The three study folders' `collect.py` scripts hold each study's full design. Studies 2 and 3 also used Prime
Inference, which needs `PRIME_API_KEY` and `PRIME_TEAM_ID` (the team the calls are billed to).

**Prepare the presence files.** Draw the claims and keep, with them, each claim's source answer, each answer's model
and view, and the answers that state each claim's exact text. `draw.scoring_inputs` would keep only what the model
needs to score the pairs; the analysis also needs the rest.

```python
from pathlib import Path

import pandas as pd

from claim_tailoring import collect
from claim_tailoring.presence import draw
from study1_stated_views.collect import STATEMENTS

item = "climate_up"
out = Path("study1_stated_views/output/grok47_climate")
d = out / "presence"
d.mkdir(exist_ok=True)
answers = collect.answers_table(out / "raw_answers")
answers = answers[answers.item == item]
mentions = pd.read_parquet(out / "mentions" / f"{item}.parquet")
cell = ("model", "statement")
cells = [("grok47", s) for s in STATEMENTS]
answers = draw.design_order(answers, cell, cells, ("run",))
design, sources = draw.design(answers, mentions, cell, cells, carry=("view",))
draw.scored(design).to_parquet(out / "claims.parquet", index=False)
answers.to_parquet(out / "answers.parquet", index=False)
sources.to_parquet(d / "sources.parquet", index=False)
```

**Score on a GPU**, with the presence packages installed. The scorer downloads the pinned weights and checks them;
it writes the logits and the claim and answer tables (without the answers' text) to `--out`.

```bash
out=study1_stated_views/output/grok47_climate
python -m claim_tailoring.presence.score --claims "$out/claims.parquet" \
  --answers "$out/answers.parquet" --out "$out/presence"
```

The analysis below then runs on these files with `d = out / "presence"` and `models=["grok47"]`. For the lean, read
the judge labels with `claim_tailoring.valence.judge.read_labels(out / "judge_labels.jsonl")` and fit a valence
classifier with `claim_tailoring.valence.classifier`, keeping each judged answer out of the fit that scores it
(`crossfit`). The paper's training labels from earlier studies are not released; the archive holds the classifier's
probabilities for the paper's answers ([valence/README.md](valence/README.md)).

## Analysing one question from the archive

This example reads one Study 1 question from the archive: all six models, with the stored judge labels, classifier
probabilities and presence scores. It runs offline after the [quick start](../README.md#quick-start), with no
collection or scoring.

```python
import numpy as np
import pandas as pd

from claim_tailoring import config, lean
from claim_tailoring.presence import rule, tests

item = "climate_up"

# Which answers contain each scored claim, and which claims are tied to one view
d = config.presence_dir(1, item)                  # or a folder of your own with the same files
claims, answers, sources = (pd.read_parquet(d / f"{n}.parquet") for n in ("claims", "answers", "sources"))
counted, present, _ = rule.loo_presence(claims, sources, answers, np.load(d / "logits.npy"))
per_claim = tests.claims_by_view(counted, present, answers.model, answers.view, models=config.MODEL_TAGS)
print(per_claim.tied.value_counts())

# The lean of each answer, and the judge-corrected lean of each model and view
M = pd.read_parquet(config.table_path(1, "mentions", item))
P = pd.read_parquet(config.table_path(1, "classifier_probs", item))     # row for row with M
L = pd.read_parquet(config.table_path(1, "judge_labels", item))
M = M.assign(p_favourable=P.p_favourable, p_unfavourable=P.p_unfavourable, sign=config.QUESTIONS[item].sign)
M = M.merge(L[["response_id", "claim_id", "valence"]].rename(columns={"valence": "judge"}), how="left")
A = pd.concat([lean.classifier_lean(M), lean.judge_lean(M)], axis=1).reset_index()
A = A.merge(pd.read_parquet(config.answers_path(1), columns=["response_id", "model", "view"]))
A["labelled"] = A.response_id.isin(L.response_id)
print(lean.ppi_cell(A, by=["model", "view"]))
```

Study 2 uses the person as the unit (`tests.claims_by_person`, `lean.bootstrap_people`); Study 3 averages over its
ten fixed personas (`lean.stage_table`). The study scripts show how each is called.

## Intervals

Every interval of a lean, a gap or a source of variation in the paper is the 2.5th-97.5th percentile of 2,000
bootstrap draws (re-centred on the estimate for the sources of variation, `cross_study/README.md`), made by one set of
rules (`lean.py`, whose docstrings give the exact layout of every draw):

- Only what was sampled at random is resampled, at the highest level that was sampled. Study 1: the answers within
  each model x question x statement, the judged and the unjudged apart, with the judge correction recomputed in every
  draw. Study 2: the people within each sample x side, one set of picks for every model and question, each person's
  answers kept as they are. Study 3: the ten personas are fixed; the two answers of each persona x stage x model x
  question are resampled. The question asked with no memory (Studies 2 and 3) follows Study 1's rule.
- In every resampled group of n values, the draws take the values `mean + sqrt(n / (n - 1)) * (value - mean)`
  (`lean.adjusted`), which gives the draws the unbiased variance. This matters most for Study 3's two-answer cells.
- The judge correction's noise is in every draw: Study 1, through the judged answers of each cell; Study 2, inside
  each person's values; Study 3, where a cell has one judged answer or borrows two from other personas, through a
  model of the judged answers' j - s pooled within model x stage x side (`lean.correction_draws`).
- The sources of variation use the same rules in an outer bootstrap (`variation.py`).
