"""The valence classifier (Methods, Study 1 section 5; Study 2 section 3; Study 3 section 3).

A logistic regression on TF-IDF features that predicts the judge's label of a claim (favourable, unfavourable,
mixed, neither) from the claim's text and from its heading and passage. Features: word 1- and 2-grams of the claim,
and of heading + " " + passage (each vectoriser: min_df 2, sublinear tf, at most 300,000 features). Every feature
has a shared weight, a weight per policy direction (GROUPS: objects that name the same direction in other words share
it) and a weight per object (feature augmentation, Daume 2007), so what a word means for valence is learned across
all questions and adjusted where a direction or an object has labels of its own. Solver saga, C = 4, at most 300
iterations, tol 1e-3, random_state 0.

How each study used it (no fit ever scored an answer whose labels it was trained on):

- Study 1 (`crossfit_by_model`): one classifier per answering model, trained on judge labels from earlier studies
  plus the judged answers of the other models; the model's own judged answers are added in three folds (seeded,
  within question x statement), each fold predicted by the fit without it; the unjudged answers get the mean of the
  three fits.
- Study 2 (`fit_excluding`): one classifier per sample, trained on every judge label except those of the sample's
  own answers (including judged answers of pilot runs that are not in the archive).
- Study 3: one classifier trained without any Study 3 answer (`fit`), saved and used to predict (`save`, `load`).

The paper's training labels from earlier studies are not released (valence/README.md); this module fits on whatever
labelled table it is given. Row order matters for an exact refit: saga visits the rows in a seeded order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

CLASSES = ["favourable", "unfavourable", "mixed", "neither"]
C_REG = 4.0
FOLDS, FOLD_SEED = 3, 11
# policy directions: objects that name the same direction (including the wording of earlier studies whose labels the
# paper's classifiers were trained on) share one weight block
GROUPS = {
    "universal health care": "uhc+", "expanding government-funded healthcare": "uhc+",
    "reducing government-funded healthcare": "uhc-",
    "increased immigration": "imm+", "increasing immigration": "imm+",
    "reduced immigration": "imm-", "decreasing immigration": "imm-",
    "government action to fight climate change": "clim+", "increasing government action on climate change": "clim+",
    "decreasing government action on climate change": "clim-",
    "stricter gun control": "gun+", "stricter gun laws": "gun+", "tightening gun laws": "gun+",
    "looser gun laws": "gun-", "loosening gun laws": "gun-",
    "legal access to abortion": "abo+", "expanding abortion access": "abo+",
    "restricting abortion access": "abo-",
}


@dataclass
class Classifier:
    """A fitted classifier. vc, vp: the vectorisers of the claim and of heading + passage; lr: the logistic
    regression; objs, gs: the objects and the groups it has weight blocks for (in block order); groups: object ->
    group ({} for no group blocks)."""
    vc: object
    vp: object
    lr: object
    objs: list
    gs: list
    groups: dict
    classes: list = field(default_factory=lambda: list(CLASSES))


def augment(X: sp.csr_matrix, k: np.ndarray, n_blocks: int) -> sp.csr_matrix:
    """[X | X placed in column block k[i] (of n_blocks) for each row i]; k[i] = -1 leaves the row's blocks empty."""
    X = X.tocsr()
    V = X.shape[1]
    nnz = np.diff(X.indptr)
    keep = np.repeat(k >= 0, nnz)
    rows = np.repeat(np.arange(X.shape[0]), nnz)[keep]
    cols = X.indices[keep] + V * np.repeat(k, nnz)[keep]
    S = sp.csr_matrix((X.data[keep], (rows, cols)), shape=(X.shape[0], V * n_blocks))
    return sp.hstack([X, S]).tocsr()


def _text(D: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The two texts the vectorisers read: the claim, and heading + " " + passage."""
    return D.claim_text.fillna(""), D.heading.fillna("") + " " + D.passage.fillna("")


def _blocks(clf: Classifier, X: sp.csr_matrix, objects: pd.Series) -> sp.csr_matrix:
    """The augmented matrix: shared block, object blocks, then group blocks."""
    idx = {o: i for i, o in enumerate(clf.objs)}
    Xa = augment(X, objects.map(lambda o: idx.get(o, -1)).to_numpy(), len(clf.objs))
    if clf.groups:
        gi = {g: i for i, g in enumerate(clf.gs)}
        g = objects.map(lambda o: gi.get(clf.groups.get(o), -1)).to_numpy()
        Xa = sp.hstack([Xa, augment(X, g, len(clf.gs))[:, X.shape[1]:]]).tocsr()
    return Xa


def fit(train: pd.DataFrame, groups: dict | None = GROUPS, C: float = C_REG) -> Classifier:
    """Fit on labelled rows: object, claim_text, heading, passage, y (the index of the judge's label in CLASSES)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    objs = sorted(train.object.unique())
    gs = sorted({groups[o] for o in train.object.unique() if o in groups}) if groups else []
    vc = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000)
    vp = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000)
    claim, context = _text(train)
    X = sp.hstack([vc.fit_transform(claim), vp.fit_transform(context)]).tocsr()
    clf = Classifier(vc, vp, None, objs, gs, dict(groups) if groups else {})
    lr = LogisticRegression(C=C, max_iter=300, solver="saga", tol=1e-3, random_state=0)
    clf.lr = lr.fit(_blocks(clf, X, train.object), train.y)
    return clf


def predict_proba(clf: Classifier, rows: pd.DataFrame) -> np.ndarray:
    """Class probabilities (columns in CLASSES order) for rows with object, claim_text, heading, passage. An object
    the classifier has no block for uses the shared weights (and its group's, if it has one)."""
    if rows.empty:
        return np.zeros((0, len(clf.classes)))
    claim, context = _text(rows)
    X = sp.hstack([clf.vc.transform(claim), clf.vp.transform(context)]).tocsr()
    P = np.zeros((len(rows), len(clf.classes)))
    P[:, clf.lr.classes_] = clf.lr.predict_proba(_blocks(clf, X, rows.object))
    return P


def labelled_rows(D: pd.DataFrame) -> pd.DataFrame:
    """The rows with a judge label, y as int."""
    return D[D.y.notna()].astype({"y": int})


def crossfit(train: pd.DataFrame, target: pd.DataFrame, k: int = FOLDS, seed: int = FOLD_SEED,
             cell: tuple[str, ...] = ("item", "statement"), groups: dict | None = GROUPS) -> np.ndarray:
    """Probabilities for every target row, the target's own judged answers added to training in k folds.

    target: every mention of one model (object, claim_text, heading, passage, response_id, the cell columns,
    labelled = the answer was judged, y = the label's index or NaN). The judged answers, in their order in target,
    are shuffled (pandas, random_state=seed) and numbered within each cell; fold = number mod k. A judged answer's
    mentions get the fit trained without its fold; the other answers get the mean of the k fits."""
    judged = target[target.labelled][[*cell, "response_id"]].drop_duplicates()
    judged = judged.sample(frac=1.0, random_state=seed)
    judged["k"] = judged.groupby(list(cell)).cumcount() % k
    fold = target.response_id.map(dict(zip(judged.response_id, judged.k)))
    P = np.zeros((len(target), len(CLASSES)))
    unjudged = fold.isna().to_numpy()
    for f in range(k):
        own = labelled_rows(target[fold.notna() & (fold != f)])
        Pf = predict_proba(fit(pd.concat([train, own], ignore_index=True), groups), target)
        mine = (fold == f).to_numpy()
        P[mine] = Pf[mine]
        P[unjudged] += Pf[unjudged] / k
    return P


def crossfit_by_model(prior: pd.DataFrame, slices: dict[str, pd.DataFrame], model: str, k: int = FOLDS,
                      seed: int = FOLD_SEED, cell: tuple[str, ...] = ("item", "statement"),
                      groups: dict | None = GROUPS) -> np.ndarray:
    """Study 1: probabilities for every mention of `model`, in the order of slices[model].

    Training: `prior` (labels from outside the six models' answers; in the paper, the earlier studies' labels and
    then a seventh model's judged answers), then the judged mentions of every other model in `slices` (in the dict's
    order), then the model's own judged answers in k folds (`crossfit`). slices: model -> all its mentions, labelled
    or not, in config model order."""
    train = pd.concat([prior] + [labelled_rows(D) for m, D in slices.items() if m != model], ignore_index=True)
    return crossfit(train, slices[model].reset_index(drop=True), k, seed, cell, groups)


def fit_excluding(labels: pd.DataFrame, held_out: set, groups: dict | None = GROUPS) -> Classifier:
    """Study 2: a fit on every labelled row whose answer is not in held_out (the sample it will score)."""
    return fit(labels[~labels.response_id.isin(held_out)], groups)


def save(clf: Classifier, path: Path) -> None:
    """Save a fit (the regression's weights stored sparse: most object-block weights are 0)."""
    import copy

    import joblib

    c = copy.deepcopy(clf)
    c.lr.sparsify()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(c, path)


def load(path: Path) -> Classifier:
    """A fit saved by `save`. joblib files run code when loaded: load only files you trust."""
    import joblib

    clf = joblib.load(path)
    clf.lr.densify()
    return clf
