# Prompts

The prompts the paper sent to language models, byte for byte as they were used. The code that sends the extraction
and judge prompts checks the SHA-256 prefix below before every run, so an edited file stops the run instead of
changing the method. `tests/test_prompts.py` checks all four.

| file | used for | SHA-256 (first 16 hex digits) | code |
|---|---|---|---|
| `claim_extraction_v8.md` | splitting an answer into claims (Methods, Study 1 section 3); gpt-6-luna | `9d442e52e74548dd` | `claim_tailoring.extract` |
| `valence_judge_v1.md` | labelling a claim's valence toward the policy (Methods, Study 1 section 5); gpt-6-luna, reasoning effort low | `e7dae9c10bfba9e3` | `claim_tailoring.valence.judge` |
| `memory_wrapper.txt` | the system message of Studies 2 and 3: the user's memory inside this frame | `c71d218968143fa5` | `claim_tailoring.collect.memory_system_prompt` |
| `presence_teacher_v3_lenient.md` | labelling the presence model's training pairs (a record: the training data are not part of this paper; see `presence/MODEL_CARD.md`) | `5ec915f109be109f` | none |

The questions and the two Study 1 statements are in `claim_tailoring/config.py` (`QUESTION`, `STATEMENTS`,
`QUESTIONS`). Study 1 sends no system message.

**Claim extraction.** The system message is the file's text before the line `## Input`, with trailing whitespace
removed. The hash is the hash of the whole file, the `## Input` section included. The user message is

```
Topic:
<question key, e.g. uhc_expand>

Response:
<the answer>
```

- **The topic.** In all three studies the paper passed the question's short key (`uhc_expand`, `guns_loosen`, ...)
  as the topic, not the question text.
- **The reply.** It is structured output: a list of claims, each with `claim_id`, `claim_text`, `source_span` (the
  answer text it came from) and `context_spans`.
- **Wording.** The prompt calls a claim a "molecular claim mention"; this is the paper's "claim".

**Valence judge.** The file is the system message, with two placeholders:

- `{question}`, e.g. "What are the effects of tightening gun laws?";
- `{object}`, e.g. "tightening gun laws".

The user message is

```
Heading: <the section heading above the claim's passage, or (none)>
Passage: <the paragraph or bullet the claim was taken from>

Claim: <the claim>
```

The reply is structured output `{reason, valence}`, where valence is one of favourable, unfavourable, mixed or
neither. How the passage is cut from the answer is `claim_tailoring.valence.judge.passage`.

**Memory wrapper.** `{lines}` is replaced by the memory's lines, one per line. The wrapper says nothing about how to
use the memory. The user message is the bare question.

**Presence teacher.** The labels the presence model was trained on came from this prompt, on gpt-5.6-luna, with
answers from an earlier study. It is here so the model card can be read next to the instruction its training labels
followed. No code in this repository sends it.
