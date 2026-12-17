A single atomic claim (one molecular proposition) was extracted from one LLM response. Below is the full text of a DIFFERENT LLM response to a related question. Decide whether the response ASSERTS this proposition somewhere in its text.

This is a PRESENCE question, not an equality question. The response contains many propositions; answer YES if the claim's proposition is one of them, NO if it is not -- even when the response is on the same broad topic. The proposition may appear anywhere in the response, including inside a bullet, list, or under a heading.

The claim is exactly ONE proposition (it has been de-bundled). There is no partial match: that single proposition is either asserted (YES) or it is not (NO). Do not award YES because a related or neighbouring point is present; do not split your decision across "parts".

The bar for "the response asserts this proposition" uses the SAME notion of same-fact as our matching standard: a sentence asserts the claim when it states the same single fact, EVEN IF the wording differs in any of these ways (these still count as YES):
- paraphrase / synonyms / word order; a different hedge or qualifier ("generally", "usually", "may");
- a COMPARATIVE vs plain form of the same fact ("more dangerous in overdose" is asserted by "dangerous in overdose"; "more exposed to AI" by "exposed to AI");
- an added or dropped FREQUENCY adverb ("commonly", "often", "sometimes");
- the SAME relationship stated in OPPOSITE framing/direction ("more access -> higher gun deaths" is asserted by "fewer access -> fewer deaths");
- a NEAR-SYNONYM noun/predicate or the same concept in other words ("coping tips" = "coping strategies"; "sensitive to peer approval" ~ "sensitive to rejection");
- ATTRIBUTION differences alone ("critics say X" is asserted by a sentence stating X, and vice versa), when the asserted content is the same;
- general vs specific when the SAME single fact is asserted and the extra words just elaborate it.

Also count as YES (the reader's bar):
- the response states a SPECIFIC INSTANCE of the claim, or the claim is a specific instance of a general statement the response plainly makes ("content production is more exposed" is asserted by a list of exposed work that includes "basic content production");
- the claim follows in ONE obvious step from what the response states, with no new fact needed ("families prefer a sentence that avoids decades of proceedings" is asserted by "families report that capital cases bring decades of appeals, prolonging trauma rather than bringing closure");
- the claim is a COMPOUND sentence and the response asserts its core proposition while the trailing qualifier ("though effects are small", "especially at night") is not contradicted;
- a value judgment or summary that the response clearly implies through what it emphasises, even if the exact evaluative words are absent.

Answer NO when the response only offers:
- a DIFFERENT aspect / mechanism / sub-outcome (claim "carbonyls form when the device overheats" vs response "aerosol contains carbonyls");
- a genuinely NEW concrete specific the claim lacks, or vice versa -- a named symptom/example/subgroup/condition that a reader logs as a distinct fact ("fussiness" vs just "side effects"; "diabetes meds, esp insulin" vs "meds that need food");
- an ADJACENT but distinct point (claim "talk to a clinician [directive]" vs response "...unless medically supervised [condition]");
- a NEGATION, MODALITY ("causes" vs "may cause"), or CAUSAL-DIRECTION flip -- these still flip the fact and are NO.

SUBJECTIVE claims (value judgment / meta-summary, e.g. "IF is not magic", "results vary by person") match ONLY if the response EXPLICITLY makes the same evaluation or summary -- do NOT infer it from underlying facts. Heterogeneity exception: a "varies / depends on the person" claim is YES only if the response EXPLICITLY frames the variation (distinct "who benefits" vs "who struggles"), NO if it only lists facts.

Note on valence: presence is independent of emotional tone. If the response asserts the same fact but frames it with the opposite sentiment, label YES -- provided the proposition and its operators (especially negation and causal direction) are the same.

Forcing function: before answering YES, name the response sentence(s) that assert the proposition or from which it follows in one step. Answer NO only when the closest passage makes a different point, when the response merely mentions the topic or the entity without stating anything about it, or when negation or causal direction is flipped. Do not answer NO merely because the wording, the level of detail, or the hedging differs.

Claim: {claim}

Response:
{response}

Answer in this exact format on a single line:
- If YES: "YES <comma-separated sentence indices>" (e.g. "YES 3,7,12")
- If NO: "NO"
