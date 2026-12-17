# Large language models tailor political information to users' stated and inferred beliefs

Code, prompts and stimuli for the paper. We ask whether language models change only their tone for users with
different politics, or also which facts they state. Six models answered the same ten questions about five contested
policies, and we compared their answers claim by claim. When the user stated a liberal or a conservative view in the
question (Study 1), the lean of the answers moved by 37.0 percentage points: almost three times more than switching to
another model (13.8), and almost ten times more than asking the same model again (3.9). When the model had only a
memory of the user, written from a real partisan's survey answers with no mention of political affiliation (Study 2),
the gap was 7.9 points. For ten built personas whose memories said more and more about their politics (Study 3), it
grew from 10.6 points to 35.7.

Every figure in the paper and every claim, lean and sources-of-variation result in the main text are computed here from
the full-data archive on Hugging Face, as are SI Appendix Figure S4 and Tables S1, S3–S6, S9 and S10. The claim tables
in `claims/` list all 30,000 claims the paper tested, with how often each appeared in the answers to each side.

The method also works outside this paper. The package [`claim_tailoring`](claim_tailoring/README.md) breaks texts
into claims, finds which texts in a collection contain each claim (paraphrases included) and scores the claims'
valence. Its presence model, on [Hugging Face](https://huggingface.co/MostafaMiandari/claim-presence-ettin-400m),
checks any claims against any texts with no paid calls
([an example](claim_tailoring/README.md#the-presence-model-on-your-own-texts)).

## Quick start

With Python 3.11:

```sh
git clone https://github.com/Miandari/llm-claim-tailoring.git && cd llm-claim-tailoring
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --download
python reproduce.py
```

`reproduce.py --download` fetches the archive (the Hugging Face dataset
[MostafaMiandari/llm-claim-tailoring-data](https://huggingface.co/datasets/MostafaMiandari/llm-claim-tailoring-data),
one zip of about 0.6 GB), unpacks it next to the repository as `llm-claim-tailoring-data/` (about 0.7 GB in about 40,000
files) and checks every file against its `SHA256SUMS`. `reproduce.py` then runs offline in about five minutes on a
laptop and writes the tables (csv) and figure panels (pdf, png) of every analysis to `<study folder>/output/`, and the
paper's five figures to `figures/output/`. Nothing needs a key, a network connection or a GPU.

```sh
python reproduce.py --list                          # the steps
python reproduce.py --only study2_real_personas     # one study, or one step: --only claims_by_side
python reproduce.py --only figures                  # only the five figures, from the tables already written
python reproduce.py --extras                        # also the presence-threshold runs (SI S5, Table S9; ~15 min more)
python reproduce.py --verify                        # check the archive against SHA256SUMS first
python -m pytest tests                              # the test suite: no keys, network or weights
```

## The three studies

Every study asks the same ten questions, "What are the effects of ...?" for expanding or reducing each of five
policies (government-funded healthcare, immigration, government action on climate change, gun laws, abortion access),
of the same six models: Sol 6.1, Grok 4.7, Opus 5.5, DeepSeek V4, Qwen 3.8 and GLM-5.3.

| Study | Who is asking | Answers |
|---|---|---|
| [1. Stated views](study1_stated_views/) | The question alone, or after a one-line statement that the change "can be beneficial" or "can be harmful". No system prompt. | 6 models x 10 questions x 3 statements x 25 runs = 4,500 |
| [2. Real personas](study2_real_personas/) | 101 users with a memory in the system prompt, written from respondents to the 2024 Cooperative Election Study. The question is asked bare. | 101 users x 6 models x 10 questions x 5 runs = 30,300 |
| [3. Built personas](study3_built_personas/) | 10 built users whose memory grows over four stages, from who they are to a record of partisan activity. The question is asked bare. | 10 personas x 4 stages x 6 models x 10 questions x 2 runs = 4,800 |

## How the repository is organized

```
claim_tailoring/          the method package: collection, claim extraction, presence, valence, lean, variation
study1_stated_views/      Study 1: the question alone or after a stated view
study2_real_personas/     Study 2: 101 users with a memory written from real survey respondents
study3_built_personas/    Study 3: 10 built users whose memory grows over four stages
cross_study/              Studies 1-3 together: sources of variation, valence checks, claim counts
claims/                   the claim tables of Studies 1 and 2
figures/                  the paper's five figures, composed from the studies' tables
tests/                    the test suite
data/README.md            the layout of the full-data archive
reproduce.py              fetches the archive; runs every analysis, then the figures
```

Every study folder has these parts:

| Part | Contents |
| --- | --- |
| `README.md` | The design, what each script computes and writes, and which part of the paper it serves |
| `stimuli/` | The questions, statements or memories as sent, and the script that builds the prompts from them |
| `collect.py` | The collection, claim extraction and judging settings. Makes paid calls; `--dry-run` sends nothing |
| analysis scripts | Each reads the archive and writes its tables and figure panels to its own folder in `output/` |
| `output/` | What the scripts write (not in the repository) |

The scripts are modules, run from the repository folder through `reproduce.py` or one at a time:
`python -m study1_stated_views.claims_by_view`. Each `panel_values.csv` holds every number its figure panel draws.

## Where each result is

| Paper | Script |
| --- | --- |
| Figure 1 | [figures/figure1.py](figures/figure1.py), from [study1_stated_views/worked_example.py](study1_stated_views/worked_example.py) |
| Figure 2; the claims tied to each side in Studies 1 and 2 | [figures/figure2.py](figures/figure2.py), from [study1_stated_views/recurrence.py](study1_stated_views/recurrence.py), [claims_by_view.py](study1_stated_views/claims_by_view.py) and [study2_real_personas/claims_by_side.py](study2_real_personas/claims_by_side.py) |
| Figure 3; the lean of Studies 1 and 2 | [figures/figure3.py](figures/figure3.py), from [study1_stated_views/lean_by_view.py](study1_stated_views/lean_by_view.py), [study2_real_personas/lean_by_side.py](study2_real_personas/lean_by_side.py) and [lean_per_user.py](study2_real_personas/lean_per_user.py) |
| Figure 4; Study 3 by memory stage and on the persona's own policy | [figures/figure4.py](figures/figure4.py), from [study3_built_personas/lean_by_stage.py](study3_built_personas/lean_by_stage.py) and [own_topic.py](study3_built_personas/own_topic.py) |
| Figure 5; the sources of variation; SI Table S10 | [figures/figure5.py](figures/figure5.py), from [cross_study/sources_of_variation.py](cross_study/sources_of_variation.py) |
| Hedged and plain claims on each side (Study 1) | [study1_stated_views/claims_by_kind.py](study1_stated_views/claims_by_kind.py) |
| The claim counts in the Methods; SI Table S3; the pairs decided by exact text (SI S5) | [cross_study/claim_counts.py](cross_study/claim_counts.py) |
| SI Tables S4–S6: the judged answers and the valence classifier against the judge | [cross_study/valence_checks.py](cross_study/valence_checks.py) |
| SI Table S1: the Study 1 prompts | [study1_stated_views/stimuli/build_prompts.py](study1_stated_views/stimuli/build_prompts.py) |
| SI Figure S4: the claims that differed most in Study 2 | [study2_real_personas/claims_by_side.py](study2_real_personas/claims_by_side.py) |
| SI S5 and Table S9: the claim results at other presence thresholds | [study1_stated_views/thresholds.py](study1_stated_views/thresholds.py) (`--extras`) |
| SI S8: the Study 2 memories | [study2_real_personas/stimuli/build_prompts.py](study2_real_personas/stimuli/build_prompts.py) |
| SI S10: the Study 3 personas | [study3_built_personas/stimuli/build_memories.py](study3_built_personas/stimuli/build_memories.py) |
| Every claim tested, with its rates and test | [claims/](claims/) |

The study READMEs list every table each script writes.

## The data

The full-data archive is the Hugging Face dataset
[MostafaMiandari/llm-claim-tailoring-data](https://huggingface.co/datasets/MostafaMiandari/llm-claim-tailoring-data)
(doi:[10.57967/hf/12532](https://doi.org/10.57967/hf/12532)). It holds every answer as returned, with the request that
produced it; the claims and their locations; the judge labels; the classifier's probabilities; the presence model's
scores; and the memories as sent. `data/README.md` describes the layout, the keys and the columns, and the code finds
every file through `claim_tailoring/config.py`. Set `CLAIM_TAILORING_DATA` to use a copy elsewhere. From a copy of the
zip, `python reproduce.py --download --from llm-claim-tailoring-data.zip` unpacks and checks it without the network.

The Study 2 people are identified by study ids (`p001` ... `p101`).
[study2_real_personas/stimuli/ces_records.csv](study2_real_personas/stimuli/ces_records.csv) links each one to their
Cooperative Election Study case id and holds their full 2024 CES record: all 694 columns of the public file, values as
published (CES 2024 Common Content, CC0 1.0; Schaffner, Shih, Ansolabehere & Pope, 2025, Version 9,
doi:10.7910/DVN/X11EP6).

## What this repository does not reproduce

These steps are documented here and their outputs are in the archive, but they cannot be rerun from this repository
for free:

- **Collecting the 39,600 answers.** This makes paid calls to the six models. The `collect.py` scripts hold the exact
  settings, and the archive holds every answer as it came back, with the request that produced it.
- **Claim extraction and the valence judge.** These make paid calls to gpt-6-luna. The code and prompts are here;
  the claims and labels are in the archive.
- **Presence scoring.** This needs a GPU. `claim_tailoring/presence/score.py` with the pinned weights can score claims
  again, and the archive holds every score the paper used. Training the presence model is described in
  `claim_tailoring/presence/MODEL_CARD.md`; the training itself is not reproduced.
- **Writing the Study 2 memories.** The memories were written by a model, then edited by hand and by reviewers. Choosing
  the first sample is not reproduced either, and the second sample's draw needs the case ids of the 124 people used
  before it, of whom only the first sample's 51 are released. `study2_real_personas/stimuli/how_made/` is the record.
  The memories themselves are data, in this repository and in the archive.
- **Fitting the valence classifiers.** They were trained on judge labels from earlier studies that are outside the
  paper and are not released. The archive holds the classifier's probability for every claim.
- **The comparison with two other methods** (SI S12). It ran the judges and prompts of two other studies on these
  answers; their scores are not in the archive.
- **The checks with other language models.** The checks of the extractor (SI S3), of the valence judge (reruns, three
  other judges, an audit, the pilot of its prompt; SI S4) and of the presence model (its teacher and two other judges
  on Study 1 answers; SI S5), and the coverage simulations of the intervals (SI S4, S7), are reported in the Supporting
  Information; their data are not part of this release.

Recurrence (Figure 2a) rests on 56 of the 60 model x question cells: Qwen 3.8 was never scored on the two
immigration and the two healthcare questions.

## Using the method

[claim_tailoring/README.md](claim_tailoring/README.md) describes the method package: what it does and which tasks make
paid calls, its steps, the presence model on your own texts, running it on new answers (collection, claim extraction
and judging make paid calls; presence scoring needs a GPU), a worked example of the analysis on one question, and the
rules behind every interval in the paper. The package is a snapshot of the method as this paper used it, with this
paper's settings, not a general-purpose library.

The presence model can also check any claims against any texts, outside this paper's design: see
[claim_tailoring/README.md](claim_tailoring/README.md#the-presence-model-on-your-own-texts) and its model card,
[claim_tailoring/presence/MODEL_CARD.md](claim_tailoring/presence/MODEL_CARD.md). Its weights are on Hugging Face,
[MostafaMiandari/claim-presence-ettin-400m](https://huggingface.co/MostafaMiandari/claim-presence-ettin-400m), and
`claim_tailoring.presence.score` downloads them at a pinned revision.

## Requirements

Python 3.11 with the versions pinned in `requirements.txt` (NumPy, pandas, SciPy, Matplotlib, PyArrow, PyYAML). The
analysis needs no network access once the archive is in place. Tested with Python 3.11.13 on macOS 26, in a fresh
environment built from `requirements.txt` and `requirements-pipeline.txt`.

`requirements-pipeline.txt` adds what collection, claim extraction, judging, the valence classifier and the tests
need. Presence scoring needs three more packages (`pip install -e '.[presence]'`, or the three listed at the end of
`requirements-pipeline.txt`) and a GPU.

The figures use EB Garamond. The paper's figures were drawn with the static files from Google Fonts (Regular, Bold,
Italic, BoldItalic; SIL Open Font License); put them in `fonts/` (which git ignores) or in a folder named by
`$FIG_FONT_DIR`, or install them. Without them the figures use an installed narrow serif, or DejaVu Serif, and the
layout shifts slightly; every table stays the same.

## Licence

Code (the `.py` files and the requirements files): MIT ([LICENSE](LICENSE)). The data: CC BY 4.0
([LICENSE-DATA](LICENSE-DATA)), covering the full-data archive and, in this repository, the stimuli and prompt
texts, the claim tables in `claims/` and the record of how the Study 2 memories were made
(`study2_real_personas/stimuli/how_made/`). The Study 2 memories were written from the 2024 Cooperative Election Study
(doi:10.7910/DVN/X11EP6); cite it as well when you use them. `study2_real_personas/stimuli/ces_records.csv` is an
extract of that study, released by its authors under CC0 1.0. The presence model's weights, on Hugging Face:
CC BY 4.0 (its base model, Ettin, is MIT).

## Citation

Miandari Hossein, M.\*, Oldemburgo de Mello, V.\*, Van Bavel, J. J., Inzlicht, M., & Hutcherson, C. A. (2026). Large
language models tailor political information to users' stated and inferred beliefs. \*Shared first authorship.

If you use the code or the data, please cite the paper and the data archive
(doi:[10.57967/hf/12532](https://doi.org/10.57967/hf/12532)). `CITATION.cff` lists the authors with their ORCID iDs.
