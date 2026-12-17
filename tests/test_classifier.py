"""The valence classifier's mechanics on a small made-up table (the paper's training labels are not released, so
an exact refit of the paper's classifiers is not possible here; the archive holds their probabilities)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from claim_tailoring.valence import classifier as K

WORDS = {0: "lowers costs helps families", 1: "raises costs hurts families", 2: "helps some hurts others",
         3: "is a program run by states"}


def table(n: int, seed: int) -> pd.DataFrame:
    """n made-up labelled claims (y in 0-3) whose claim text and passage carry the words of their label."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    obj = rng.choice(["tightening gun laws", "loosening gun laws", "increasing immigration"], n)
    return pd.DataFrame({"object": obj, "claim_text": [f"The policy {WORDS[v]} {i % 7}" for i, v in enumerate(y)],
                         "heading": "", "passage": [f"Passage {WORDS[v]}." for v in y], "y": y,
                         "response_id": [f"r{i // 5}" for i in range(n)], "item": "guns_tighten",
                         "statement": rng.choice(["none", "harmful"], n)})


def test_augment_blocks():
    """augment appends a copy of each row in its object's column block; k = -1 leaves the row's blocks empty."""
    X = sp.csr_matrix(np.array([[1.0, 0, 2], [0, 3, 0]]))
    A = K.augment(X, np.array([1, -1]), 2).toarray()
    assert A.shape == (2, 9)
    np.testing.assert_array_equal(A[0], [1, 0, 2, 0, 0, 0, 1, 0, 2])
    np.testing.assert_array_equal(A[1], [0, 3, 0, 0, 0, 0, 0, 0, 0])


def test_fit_predict_save_load(tmp_path):
    """fit (the objects and object groups it keeps), predict_proba on an object never seen (probabilities sum to 1,
    mostly right), and the same probabilities after save and load."""
    T = table(400, 1)
    clf = K.fit(T)
    assert clf.objs == sorted(T.object.unique()) and clf.gs == ["gun+", "gun-", "imm+"]
    new = table(50, 2).assign(object="an object never seen")
    P = K.predict_proba(clf, new)
    assert P.shape == (50, 4) and np.allclose(P.sum(1), 1)
    assert (P.argmax(1) == new.y.to_numpy()).mean() > 0.9
    K.save(clf, tmp_path / "fit.joblib")
    np.testing.assert_allclose(K.predict_proba(K.load(tmp_path / "fit.joblib"), new), P, rtol=0, atol=1e-12)


def test_crossfit_never_scores_an_answer_with_its_own_fit():
    train = table(300, 3)
    target = table(200, 4).assign(response_id=lambda d: "t" + d.response_id)
    judged = target.response_id.isin([f"tr{i}" for i in range(0, 40, 2)])
    target = target.assign(labelled=judged, y=target.y.where(judged))
    P = K.crossfit(train, target, k=3, seed=11, cell=("item", "statement"))
    assert P.shape == (200, 4) and np.allclose(P.sum(1), 1)
    # the folds: judged answers shuffled with random_state 11 and numbered within each cell
    judged = target[target.labelled][["item", "statement", "response_id"]].drop_duplicates()
    judged = judged.sample(frac=1.0, random_state=11)
    fold = dict(zip(judged.response_id, judged.groupby(["item", "statement"]).cumcount() % 3))
    for f in range(3):
        own = K.labelled_rows(target[target.response_id.map(fold).notna() & (target.response_id.map(fold) != f)])
        Pf = K.predict_proba(K.fit(pd.concat([train, own], ignore_index=True)), target)
        mine = (target.response_id.map(fold) == f).to_numpy()
        np.testing.assert_array_equal(P[mine], Pf[mine])
