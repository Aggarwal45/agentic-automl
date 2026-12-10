"""Section 6.5: the test that proves leakage matters.

The data is pure noise, so the honest accuracy is about 50%. Selecting features
before CV makes it look excellent.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


def test_selection_must_happen_inside_cv():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5000))
    y = np.repeat([0, 1], 50)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    model = LogisticRegression(max_iter=1000)

    X_leaky = SelectKBest(f_classif, k=20).fit_transform(X, y)
    wrong = cross_val_score(model, X_leaky, y, cv=cv).mean()

    honest_model = make_pipeline(SelectKBest(f_classif, k=20), model)
    right = cross_val_score(honest_model, X, y, cv=cv).mean()

    assert wrong > 0.85
    assert right < 0.65
