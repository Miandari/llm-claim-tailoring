"""Study 1, stated views: the six models answer the ten questions alone or after a statement on the liberal or the
conservative side, with no system prompt (25 answers per model, question and statement).

stimuli/           the ten questions and two statements (questions.yaml) and the 30 prompts built from them
collect.py         collection, claim extraction and judging with the paper's settings (paid calls)
recurrence.py      how often a claim comes back when the same question is asked again
claims_by_view.py  which claims are tied to the liberal or the conservative view
lean_by_view.py    lean of the answers under each view
claims_by_kind.py  hedged and plain claims on each side under each view
thresholds.py      the claim results at nine presence thresholds (robustness, with Study 2 at 0.90)
worked_example.py  the methods overview figure, on one question
"""
