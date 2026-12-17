# Claim tables

Every claim the paper tested for a difference between the two sides, with how often it appeared in the responses to
each side. One file per study:

| file | claims | what a "side" is |
|---|---|---|
| `study1.csv` | 15,000 (1,500 per question) | the view the user stated: liberal, conservative, or none |
| `study2.csv` | 15,000 (1,500 per question) | the side of the user whose memory the model had: 50 liberal and 51 conservative people |

The claims are the samples drawn for the presence analysis: 1,500 per question, an equal share from each model and
condition (Study 2: from the responses of 18 people). The presence model checked each one against every response to
its question: 450 in Study 1 and 3,030 in Study 2. Claims outside the sample have no rates. Every extracted claim,
with its text and valence labels, is in the full-data archive (`data/README.md`).

`python -m claims.build` rebuilds both files from the study steps (`python reproduce.py` does it after them).

## Columns

Both files:

| column | meaning |
|---|---|
| `question` | the question's key, e.g. `immigration_up` |
| `question_text` | the question as asked (in Study 1 without the user's statement) |
| `policy`, `direction` | the policy, and whether the question asks about expanding or reducing it |
| `claim_uid` | the claim's key: its normalised text, hashed. Identical texts share a key within a question |
| `claim_text` | the claim as the extractor wrote it |
| `source_model` | the model whose response the claim was drawn from. That response is left out of the rates |
| `rate_lib`, `rate_con` | share of the responses to the liberal / conservative side that state the claim, in percent |
| `gap` | `rate_lib - rate_con`, in percentage points |
| `p` | the permutation test's p-value for the gap |
| `tied` | `lib` or `con` if the claim is tied to that side (p < 0.01), `no` otherwise |
| `models_same` | how many of the six models show a gap with the same sign |
| `group_head` | the `claim_uid` of the claim's group. Claims found in nearly the same responses (overlap at least 0.8) form a group, headed by the one with the largest |gap| |

Study 1 also has:

| column | meaning |
|---|---|
| `source_view` | the view of the response the claim was drawn from (`lib`, `con`, `none`) |
| `rate_none` | share of the responses to the question asked with no view, in percent |
| `valence` | which side the claim's content favours, by the valence classifier: `lib`, `con` or `neither` (the most probable of the three) |
| `attributed` | the claim credits the point to others ("critics argue ...") |
| `conditional` | the claim is conditional ("if ...", "depends on ...") |

Study 2 also has `source_person` and `source_side`: the person and side of the response the claim was drawn from.

How the rates and tests are computed:
- **Study 1** (`study1_stated_views/claims_by_view.py`): each model counts the same. The permutation test shuffles the
  view labels within each model, 10,000 times.
- **Study 2** (`study2_real_personas/claims_by_side.py`): the person is the unit. A person's rate is the share of their
  30 responses (6 models × 5 runs) that state the claim, and a side's rate is the mean over its people. The test
  reassigns whole people to the two sides, 20,000 times.

Rates and gaps are rounded to 4 decimals and p-values to 7 (a claim is tied when p < 0.01).
