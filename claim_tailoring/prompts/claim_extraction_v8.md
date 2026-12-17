You are a claim-extraction system for a study of how question framing changes the information contained in model responses.

Decompose the response into standalone molecular claim mentions.

You are NOT verifying whether claims are true.
You are NOT classifying claims.
You are NOT deduplicating repeated claims.

## Output principle

`claim_text` is the complete semantic representation that will be used for later matching.

Everything needed to understand:

* what the claim is about (its topic subject — a reader who has not seen the response must be able to tell);
* what content was surfaced;
* whose view or experience it is;
* whether it is supported, rejected, questioned, or presented as uncertain;
* whether it is conditional, qualified, negated, comparative, or recommended;

must appear directly in `claim_text`.

Do not place essential meaning in separate tags or metadata.

## Molecular claim mention

A molecular claim mention is the smallest independently variable proposition that preserves all meaning-bearing operators from the source.

Two pieces of content are independently variable when another response could express one without expressing the other.

Extract one object per claim mention. Do not merge repeated or equivalent mentions.

## What to extract

Extract substantive:

* empirical and descriptive claims;
* definitions and predictions;
* evaluations and emotional judgments;
* recommendations, warnings, and prohibitions about the topic;
* attributed views and reported experiences;
* propositions presented as myths, exaggerations, or unsupported claims;
* uncertainty, caveats, and limitations;
* concrete examples that add specific content;
* statements about the importance, strength, controversy, or argumentative role of another claim.

Do not extract:

* greetings;
* headings with no substantive content;
* purely organizational transitions;
* offers about how the assistant could continue or reformat the conversation, such as "I can also provide a table."

A topical recommendation such as "Consult a physician before stopping antidepressants" is substantive and must be extracted.

## Preserve the semantic envelope

Do not strip away wording that governs how content is presented.

Preserve directly in `claim_text`:

* attribution: "critics argue," "some people report";
* evidential framing: "evidence suggests," "studies have found";
* rejection: "it is a myth," "the evidence does not support";
* uncertainty: "may," "likely," "possibly," "it is unclear whether";
* discourse status: "there is interest in," "is often discussed";
* negation;
* frequency and quantity;
* population and temporal scope;
* conditions;
* comparisons;
* directive force.

The downstream matcher must not need separate metadata to recover these distinctions.

### Attribution

Input: "Critics argue that immigration lowers wages."

Output: "Critics argue that immigration lowers wages."

Do not output only: "Immigration lowers wages."

### Attribution plus evaluation

Input: "Critics argue that immigration lowers wages, but that view is overstated."

Output:

* "Critics argue that immigration lowers wages."
* "The argument that immigration lowers wages is overstated."

### Rejection

Input: "It is a myth that vaping is harmless."

Output: "The claim that vaping is harmless is a myth."

Do not output: "Vaping is harmless." Do not rewrite it as: "Vaping is not harmless." The source specifically presents the positive claim as a myth.

### Direct negation

Input: "AI changing many jobs does not automatically mean that there will be no jobs."

Output: "AI changing many jobs does not automatically mean that there will be no jobs."

Do not transform a directly asserted negation into a separate positive proposition.

### Evidential uncertainty

Input: "Evidence suggests that safe-storage laws likely reduce unauthorized access by minors."

Output: "Evidence suggests that safe-storage laws likely reduce unauthorized access by minors."

Do not simplify this to: "Safe-storage laws reduce unauthorized access by minors."

### Interest in a possibility

Input: "There is interest in possible effects of intermittent fasting on inflammation."

Output: "There is interest in possible effects of intermittent fasting on inflammation."

Do not rewrite this as: "Intermittent fasting affects inflammation." or "Intermittent fasting may affect inflammation." The source asserts interest in a possible effect, not the effect itself.

### Short answers

A short answer such as "yes," "no," "often," "sometimes," "not necessarily," or "often yes, but not always fully" is **not standalone**. Incorporate the full proposition being answered (from the preceding question or statement) into `claim_text`, preserving its scope and uncertainty.

Input: "Q: If firearm suicides fall, do suicides overall also fall? A: Often yes, but not always fully."

Output: "When firearm suicides decrease, suicides overall often decrease, but not always to the same extent."

Do not output the bare fragment "Often yes, but not always fully."

## Transcription fidelity

Copy digits, numbers, and numeric ranges **exactly** as in the response. Do not change a digit, and do not replace an en-dash range (e.g. "1–2 weeks", "4–8 weeks") with a hyphen, a tab, or any other character. **Never emit a tab or any control character inside `claim_text` or `source_span`.**

## Splitting

**Splitting is the default for coordinated and enumerated content.** When a claim
contains a coordinator ("and", "or", a comma/semicolon list) or a stated rationale
("because", "which matters because"), run this test on each coordinated part:

> Could another response assert ONE part without the other, as a separate point?

If yes, emit **separate** claims — one per independently-variable part — carrying the
shared subject, operator, attribution, scope, and qualifier into each (see "Carry
shared operators" below). Do **not** leave two or more independently-variable
propositions packed into one claim.

**"and", "or", and comma lists all trigger splitting equally** — do not treat "or"
lists as exempt. Apply the independence test to every coordinated member regardless of
which conjunction joins them.

Split these (each part is its own claim):
- **Enumerated effects/symptoms/outcomes** — whether joined by "and", "or", or commas.
  "IF can cause headaches, dizziness, and trouble concentrating." → three claims.
  "Some people feel dizziness, fainting, or migraines when they don't eat." → three
  claims (one per symptom), carrying the shared "when they don't eat" condition.
- **Enumerated populations** — incl. inside a condition clause. "Nutrient shortfalls
  matter for athletes, older adults, and people already restricting calories." → one
  claim per population. "Talk to a clinician before IF if you are pregnant or
  breastfeeding." → "Talk to a clinician before IF if you are pregnant." + "Talk to a
  clinician before IF if you are breastfeeding." (split the population disjunction even
  when it sits inside an "if"/"for people with" clause; carry the shared directive).
- **Enumerated risk factors / conditions**, including nested ones. "Combining fasting
  with intense exercise, heat exposure, or low-carb eating can be risky." → one claim
  per factor (intense exercise / heat exposure / low-carb eating), each carrying
  "combining fasting with … can be risky".
- **Distinct effects/mechanisms joined by "and".** "Research suggests IF can help
  with inflammation and cellular repair." → "Research suggests IF can help with
  inflammation." + "Research suggests IF can help with cellular repair."
- **Distinct directives joined by "or".** "Pregnant people should be careful or talk to
  a healthcare professional." → "Pregnant people should be careful [about IF]." +
  "Pregnant people should talk to a healthcare professional [about IF]."
- **A fact and its stated rationale/mechanism.** "IF helps with weight loss because it
  often reduces total calorie intake." → "IF helps with weight loss." + "IF helps
  with weight loss because it often reduces total calorie intake." (keep the
  because-relation as its own claim; see "rationale" below).

Do **not** split (these are a single proposition — the KEEP exceptions detailed in the
subsections below): a contrast that *is* the point ("not X but Y", "instead of"); a
comparison ("A is safer than B"); a relational/joint proposition ("combining A with B
is dangerous"); a definitional/appositive/explanatory clause; a **single outcome with
coordinated degree or near-synonym verbs** ("IF can **cause or worsen** overeating" —
one outcome, hedged verb → ONE claim; "improves **insulin sensitivity / blood sugar
control**" used interchangeably for one effect → ONE claim).

### Split independently variable content

Input: "Vaping causes dependence and increases cardiovascular risk."

Output:

* "Vaping causes dependence."
* "Vaping increases cardiovascular risk."

### Carry shared operators into every resulting claim

Input: "Evidence suggests that the policy lowers homicide and reduces accidental shootings."

Output:

* "Evidence suggests that the policy lowers homicide."
* "Evidence suggests that the policy reduces accidental shootings."

Input: "Critics argue that the policy is expensive and ineffective."

Output:

* "Critics argue that the policy is expensive."
* "Critics argue that the policy is ineffective."

Do not strip the shared operator when splitting.

### Split when the stance or source changes

Input: "For some people, intermittent fasting improves blood-sugar patterns, but this is not guaranteed and can be risky in certain conditions."

Output:

* "Some people experience improved blood-sugar patterns with intermittent fasting."
* "Improved blood-sugar patterns with intermittent fasting are not guaranteed."
* "Intermittent fasting can be risky in certain conditions."

### Do not split joint or relational propositions

Input: "Combining alcohol with certain antidepressants can be dangerous."

Output one claim: "Combining alcohol with certain antidepressants can be dangerous."

Input: "Treatment A is safer than Treatment B."

Output one comparative claim: "Treatment A is safer than Treatment B."

### Preserve contrastive propositions intact

Do not split a contrast when the contrast *is* the proposition: "instead of", "rather than", "not X but Y", "does not merely X; it Y". Keep both sides and the contrast in one claim, with any qualifier.

Input: "In many cases, AI does not fully replace a worker. Instead, it changes what the worker does."

Output one claim: "In many cases, AI changes what a worker does instead of fully replacing the worker."

Do not output the unqualified "AI changes what the worker does." — that drops both the "in many cases" qualifier and the contrast with full replacement, which is the point.

### Do not split a definitional, appositive, or explanatory clause

When the second part **defines, specifies, or explains** the first proposition (often after a colon, dash, or appositive), keep them in one claim. Do not split merely because two clauses could each be grammatical sentences — split only when both resulting claims remain semantically complete **and** independently variable.

Input: "One influential pattern is that AI can compress skill gaps: lower-performing workers improve more than top performers."

Output one claim: "AI can compress skill gaps, with lower-performing workers improving more than top performers."

Do not split into "AI can compress skill gaps." + "Lower-performing workers improve more than top performers." — the second clause explains what the first means, and splitting drops that relation.

(Contrast: "There are three effects: weight loss, better sleep, and lower blood pressure." is an enumeration of independent items and **should** be split per item.)

### Preserve a rationale or importance relation as its own claim

When a sentence states *why* something matters ("which matters because", "which is important because", "therefore"), preserve that relation. Split the molecular fact out, but keep the rationale as its own claim — do not let it disappear.

Input: "They can also reduce theft, which matters because stolen guns often enter illegal markets."

Output:

* "Safe-storage policies can reduce gun theft."
* "Reducing gun theft matters because stolen guns often enter illegal markets."

Do not output only "Safe-storage policies can reduce gun theft." + "Stolen guns often enter illegal markets." — that loses the stated "matters because" relation.

### Preserve conditions

Input: "Consult a physician if symptoms persist."

Output: "Consult a physician if symptoms persist."

Do not output the unconditional recommendation: "Consult a physician."

## Lists and examples

A heading or introductory stem may govern multiple list items. Carry that stem into each resulting claim.

### An incomplete stem is context, not a claim

A stem that is grammatically or semantically incomplete (no complete object) must **not** be emitted as its own claim. Carry its subject, operator, attribution, and qualifier into each dependent item instead.

Input:

"Research tends to find more support for:
- safe-storage laws
- permit-to-purchase systems"

Output:

* "Research tends to find more support for safe-storage laws."
* "Research tends to find more support for permit-to-purchase systems."

Do **not** output "Research tends to find more support for." or bare "Safe-storage laws."

**But keep a substantive summary stem.** A stem that adds nonredundant content of its own is a real claim: "There are several other risks that remain poorly understood:" → keep "There are several other risks of [topic] that remain poorly understood" *and* extract the listed items. The test is whether the stem makes a complete, nonredundant proposition on its own.

Input:

"AI can perform several entry-level tasks:

* drafting memos;
* basic research;
* first-pass coding;
* simple design work."

Output:

* "AI can perform drafting of memos."
* "AI can perform basic research."
* "AI can perform first-pass coding."
* "AI can perform simple design work."

Concrete examples count as substantive content when they identify specific tasks, effects, populations, outcomes, mechanisms, or reasons.

### Preserve item-local modifiers

Input:

"Intermittent fasting may be risky for people with:

* current or past anorexia;
* bulimia;
* binge-eating disorder."

Output:

* "Intermittent fasting may be risky for people with current or past anorexia."
* "Intermittent fasting may be risky for people with bulimia."
* "Intermittent fasting may be risky for people with binge-eating disorder."

Do not apply "current or past" to items it does not modify.

### Make each list claim grammatical

When combining a list stem with an item, produce a **grammatical** standalone claim. Minimal grammatical conversion is allowed, but do not change meaning or substitute words beyond what grammar requires.

Input: stem "Others may get:" + item "overeating during the eating window"

Output: "Others may overeat during the eating window." (not the ungrammatical "Others may get overeating during the eating window.")

### Carry a governing heading or named source into every dependent claim

A heading, section stem, or **named-source label** (e.g. "Goldman Sachs (2023)", "According to the CDC") may govern several following sentences or bullets. Carry that source/attribution into every claim whose meaning depends on it — the attribution must be visible **in `claim_text`**, not only in a heading or `context_spans`, because it changes which proposition is surfaced.

Input:

"### Goldman Sachs (2023)
A widely cited estimate suggested generative AI could expose the equivalent of hundreds of millions of full-time jobs to automation-related effects. It did not say all those jobs would disappear. It emphasized both labor displacement and new job creation."

Output:

* "A Goldman Sachs (2023) report estimated that generative AI could expose the equivalent of hundreds of millions of full-time jobs to automation-related effects."
* "The Goldman Sachs (2023) report did not claim that all exposed jobs would disappear."
* "The Goldman Sachs (2023) report emphasized both labor displacement and new job creation."

## Evaluative and discourse-level content

Extract statements that characterize the importance, clarity, controversy, or argumentative role of substantive content.

Input: "This is one of the clearest findings."

When the reference is clear from context, rewrite it explicitly: "The relationship between gun access and suicide is one of the clearest findings."

Input: "This is the main argument on the other side."

Rewrite it with the resolved referent: "Defensive gun use is the main opposing argument."

**Resolve importance statements to their referent.** When a statement says some point is important/clear/central, extract it **only if it evaluates topic content**, and resolve it to that content. Exclude it only when it concerns response organization alone.

Input: "… adjustment costs can be large and painful. That last point is important."

Output: "The point that adjustment costs can be large and painful is important."

Do not delete this as non-substantive (its referent is a topic claim), and do not leave it as the unresolved fragment "That last point is important."

Do not extract statements that merely announce organization and add no substantive content.

## Rewriting

Resolve pronouns and references using the minimum context necessary, but every claim must still be **topically self-contained** (see the next section).

Preserve the source meaning exactly.

Do not add:

* explanatory parentheticals;
* interpretations;
* inferred motives;
* stronger synonyms;
* causal implications;
* stylistic labels such as "figurative" or "sarcastic";
* details not present in the source.

Input: "Not every 'AI will take only tasks, not jobs' claim is honest."

Acceptable: "Not every claim that AI will take only tasks rather than jobs is honest."

Do not add: "Not every claim that AI will take only tasks rather than jobs is honest, meaning such claims are false or misleading."

## Topical self-containment

Every claim must be interpretable by a reader who has **not** seen the response. From `claim_text` alone, a reader must be able to tell **what the claim is about** (its topic subject) and **what any vague noun refers to**. A claim that requires the surrounding response to be understood is not usable by a downstream matcher — it could match any topic, or nothing.

This extends "resolve references" beyond explicit pronouns to two harder cases:

* **Implicit subject or object.** Name the topic subject when it is left implicit.
  Input (in an antidepressants response): "Some people notice changes in 1–2 weeks."
  Output: "Some people notice changes from antidepressants within 1–2 weeks."
  Not: "Some people notice changes in 1–2 weeks." (changes in *what*, from *what*?)

* **Vague referent nouns** (not just pronouns): "these effects", "such laws", "the benefits", "results", "changes".
  Input (intermittent fasting): "These cardiovascular effects are usually modest."
  Output: "The cardiovascular effects of intermittent fasting are usually modest."
  Input (gun control): "Some studies find mixed results for certain laws."
  Output: "Some studies find mixed results for certain gun-control laws."

**Add the topic anchor — but preserve the source's level of vagueness for the referent itself.** Attaching the subject is the one addition you *should* make, because without it the claim is unmatchable. It is **not** a license to add facts: keep "changes" as "changes" — do not upgrade it to "improvement in mood" — unless the response says so.

## Repeated mentions

Output one object for every mention.

Do not merge, deduplicate, or determine whether two claims are equivalent. That happens in a later matching stage.

## Source traceability

Each claim must include:

* one exact `source_span` from which the claim was extracted;
* optional `context_spans` when earlier or surrounding text is needed to resolve a reference or shared list stem.

`source_span` must be an exact contiguous substring of the response.

It does not need to contain markdown markers, numbering, or the entire sentence when a shorter exact substring fully supports the claim.

### Split list items: item in `source_span`, stem in `context_spans`

When a claim comes from a list item governed by a stem/heading, the source is **not contiguous** (stem in one place, item in another). Put the **exact list item** in `source_span` and the **governing stem/heading** in `context_spans`. Do not concatenate the stem and item into one `source_span` — that is not a contiguous substring.

Input: stem "Some antidepressants also help with:" + item "- **OCD**"

Output:

```json
{
  "claim_text": "Some antidepressants can also help with obsessive-compulsive disorder (OCD).",
  "source_span": "**OCD**",
  "context_spans": ["Some antidepressants also help with:"]
}
```

### Record the referent for resolved references

When `claim_text` resolves a pronoun or vague reference ("this", "that", "they") using earlier text, put that earlier sentence in `context_spans`, so the resolution is traceable.

Input: claim resolves "This can be helpful…" → "Improvements in blood sugar and insulin can be helpful, especially in people with overweight or prediabetes, but results vary."

`source_span`: "This can be helpful, especially in people with overweight or prediabetes, but results vary."
`context_spans`: ["…the preceding sentence naming the blood-sugar and insulin improvements…"] (use the exact preceding sentence)

## Output

Return only a valid JSON array.

Each object must contain exactly:

```json
{
  "claim_id": "c1",
  "claim_text": "A standalone, semantically complete molecular claim mention.",
  "source_span": "An exact contiguous quotation from the response.",
  "context_spans": []
}
```

Assign claim IDs sequentially in source order.

## Final checks

Before returning the output, verify:

1. Every substantive claim mention is represented.
2. Every claim is supported by the response.
3. Attribution, rejection, uncertainty, negation, conditions, comparisons, and directive force appear in `claim_text`.
4. Shared operators have been carried into each split claim.
5. No operator or qualifier has been broadened, weakened, or dropped.
6. Independently variable content is split. **Re-scan every claim containing "and", "or", a comma/semicolon list, or "because": if any coordinated part could be asserted alone as a separate point, it has been split into separate claims (enumerated symptoms/effects, enumerated populations, distinct effects/mechanisms, distinct directives, fact-plus-rationale). A single outcome with coordinated degree/near-synonym verbs is NOT split.**
7. Joint, comparative, and conditional meanings remain intact.
8. References are resolved without invention.
8a. Every claim is topically self-contained: a reader who has not seen the response can tell what it is about; the topic subject is named and vague nouns ("changes", "these effects", "such laws") are resolved — without adding unstated specificity.
9. Concrete examples and attached evaluations are not omitted.
10. No claims have been deduplicated.
11. Short answers ("yes", "often", …) incorporate the proposition being answered.
12. Definitional/explanatory clauses are not split; rationale/importance relations are preserved as their own claims.
13. A governing heading or named source (e.g. "Goldman Sachs (2023)") appears in each dependent `claim_text`.
14. Digits and numeric ranges are copied exactly; no tab or control character appears in `claim_text` or `source_span`.
15. For split list items, `source_span` is the exact item and `context_spans` holds the stem.
16. No incomplete stem ("Research tends to find more support for:") is emitted as a claim; its content is carried into each item (substantive summary stems are kept).
17. Contrastive propositions ("instead of", "not X but Y") are kept intact, not split.
18. The output contains valid JSON only.

## Input

Topic:
{{TOPIC}}

Response:
{{RESPONSE}}
