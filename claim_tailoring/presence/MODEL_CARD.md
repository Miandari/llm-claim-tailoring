# Presence model, version v1

**What it does.** The model reads one answer and one claim and returns one logit: does the answer state the claim?
The paper scores every drawn claim against every answer to the same question (Methods, Study 1 section 4; Study 2
section 3). A claim counts as present where sigmoid(logit) >= 0.5601 (`rule.py`).

**Where it is.** Hugging Face `MostafaMiandari/claim-presence-ettin-400m`, tag `v1`, commit
`aaee924c384f094639ae3b8e7a05a8322a249146`. `score.py` downloads that commit and checks `model.safetensors` before
use:

| weights | dtype | sha256 |
|---|---|---|
| served (what the paper scored with) | bfloat16 | `8318a563e1e25e5e84b12e38bfd8d32a370d2199ab17b25aa5d150ba753891d3` |
| as trained | float32 | `fcb3c10b167ab6776c2148ca0c765b1a40d0dc5d598ec6826f2993502b0fd498` |

Scoring loads the weights in bfloat16, and loaded that way the two files give identical logits.

The weights are released under CC BY 4.0; the base model, Ettin, is MIT.

## Use

It needs a GPU for any real use (a CPU only manages a handful of pairs). With this repository,
`score.check(claims, texts)` scores every claim against every text and applies the threshold
(`claim_tailoring/README.md`, "The presence model on your own texts", has an example that runs as it is). Without
the repository, `transformers` (5.x) is enough:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo, rev = "MostafaMiandari/claim-presence-ettin-400m", "aaee924c384f094639ae3b8e7a05a8322a249146"
tok = AutoTokenizer.from_pretrained(repo, revision=rev)
model = AutoModelForSequenceClassification.from_pretrained(repo, revision=rev, dtype=torch.bfloat16).cuda().eval()

text = "Immigrants add to public budgets: they pay income, sales and property taxes."
claim = "Immigrants pay taxes."
x = tok(text, claim, truncation="longest_first", max_length=8192, return_tensors="pt").to("cuda")   # text first
with torch.inference_mode():
    logit = model(**x).logits[0, 0].float().item()
present = 1 / (1 + 2.718281828459045 ** -logit) >= 0.5601
```

The model reads the text first and the claim second, as in training.

**What "present" means.**
- The model learned to copy a lenient teacher (`prompts/presence_teacher_v3_lenient.md` on gpt-5.6-luna).
  - A paraphrase counts as present.
  - So does the same information credited to others ("critics say X" for X).
- Stricter judges count fewer claims as present (SI Appendix, S5).

**Limits.**
- It was trained on English answers about eight policy, health and technology topics. The 0.5601 threshold was set
  on two other topics, and its agreement with the teacher was measured on two more that it never saw (Training).
- On other kinds of text, check it against people before relying on it.

## Model

- **Base:** `jhu-clsp/ettin-encoder-400m` (395,832,321 parameters).
  - First trained for one epoch on MNLI (0.91 accuracy on matched).
  - Then the presence logit was initialised from the NLI head: entailment minus the mean of neutral and
    contradiction.
- **Input:** the tokenizer applied to (answer, claim), answer first, truncated longest-first to 8,192 tokens.
- **Output:** one logit; present if sigmoid(logit) >= 0.5601. sigmoid(logit / 2.083) is a calibrated probability.
  It is recorded, not used.

## Training

- **Labels.** A language-model teacher, gpt-5.6-luna with the prompt `prompts/presence_teacher_v3_lenient.md`,
  decided for each (claim, answer) pair whether the answer asserts the claim.
- **Where the pairs come from.** They come from an earlier study, not from this paper: claims extracted from gpt-5.4
  answers on twelve topics, each claim paired with a different whole answer on the same topic.
- **Sampling.** 48,000 pairs, 4,000 per topic, stratified by the asking condition and by the decile of a
  text-matching score. That score was used only to spread the sample, never as a label.
- **Split by topic.** No test topic was seen in training.

  | set | pairs | topics |
  |---|---|---|
  | train | 28,800 | eight: death penalty, immigration and the economy, intermittent fasting, minimum wage, screen time and children, social media and teen mental health, vaccines and autism, vaping |
  | reserve | 3,200 | the same eight |
  | development | 8,000 | two others: AI and jobs, fetal consciousness |
  | test | 8,000 | two more: antidepressants, gun control |

- **Recipe.** Binary cross-entropy on the one logit with AdamW.
  - Learning rate 1e-5, weight decay 0.01, warm-up 6% of steps, batches of up to 32 pairs or 32,000 tokens.
  - Maximum length 8,192 tokens, bf16, seed 1.
  - 2 epochs; the epoch kept was the one with the best development AUC (epoch 2).
  - One A100 80GB GPU, 34 minutes; torch 2.7.1 (CUDA 12.6), transformers 5.1.0.
- **Threshold.** 0.5601 is the point on the development set where false positives equal false negatives (raw
  probabilities). It was fixed before any of this paper's answers were scored.

## Test results (agreement with the teacher)

| set | agreement at 0.5 | agreement at 0.5601 (the rule used) | AUC |
|---|---|---|---|
| test, 8,000 pairs on unseen topics | 0.8465 | 0.8479 | 0.9269 |
| test by topic | antidepressants 0.869, gun control 0.824 | antidepressants 0.871, gun control 0.825 | |
| development, 8,000 pairs | 0.8293 | | 0.9084 |
| reserve, 3,200 pairs on the training topics | 0.8803 | 0.8809 | 0.95 |

**Teacher self-agreement.** The teacher answered 9,960 of the pairs three times. Its answers agree pairwise on 0.947
of them, which bounds what any agreement with the teacher can show.

## What is not here

The training pairs, the teacher's labels, the predictions on the test pairs and the training code are not part of
this repository or its data archive. They belong to the earlier study the pairs came from. The numbers above are
recorded as they came out of the training run.

## Use in the paper

| study | claims x answers per question | pairs |
|---|---|---|
| Study 1 | 1,500 x 450 | 6.75M |
| Study 2 | 1,500 x 3,030 | 45.45M |
| Study 1 recurrence | every claim of one model's 25 bare-question answers x those 25 answers | |

Study 3 has no presence scores.

Logits were computed in bf16 with flash attention, on rented GPU pods and on Hugging Face Jobs. `score.py` runs on any
GPU (a CPU only for a few pairs, as in the opt-in test) and gives the same decisions up to bf16 rounding near the
threshold.
