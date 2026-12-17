"""claim_tailoring: the code of the paper "Large language models tailor political information to users' stated and
inferred beliefs".

This package is a snapshot of the method exactly as the paper used it: the prompts and settings of the three studies,
claim extraction, the presence model's scoring rule and the permutation tests of claims, the valence judge and
classifier, the lean estimates and their intervals, and the sources of variation. It is not a general-purpose library;
a later paper that reuses the method keeps its own copy with its own changes.

`claim_tailoring.config` holds the settings every part shares (models, questions, statements) and the paths into the
full-data archive (see data/README.md).
"""

__version__ = "1.0.0"
