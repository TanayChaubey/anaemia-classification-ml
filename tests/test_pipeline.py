import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.pipeline import choose_features, feature_types, make_pipeline


def test_identifier_and_target_excluded():
    df = pd.DataFrame({"PID": [1, 2], "HGB": [8.0, 15.0], "Class": ["A", "B"]})
    assert choose_features(df, "all") == ["HGB"]
    assert choose_features(df, "cbc") == ["HGB"]


def test_learned_preprocessing_only_uses_fit_rows():
    train = pd.DataFrame({"HGB": [1.0, 2.0, np.nan, 4.0], "Gender": ["A", "A", "B", "B"]})
    pipe = make_pipeline(train, DecisionTreeClassifier(random_state=42))
    pipe.fit(train, ["X", "X", "Y", "Y"])
    numeric = pipe.named_steps["preprocess"].named_transformers_["numeric"]
    assert numeric.named_steps["imputer"].statistics_[0] == 2.0
    assert numeric.named_steps["scaler"].mean_[0] == pytest.approx(2.25)
    # The unseen category and large value must not alter the fitted statistics.
    pipe.predict(pd.DataFrame({"HGB": [100_000.0], "Gender": ["Unseen"]}))
    assert numeric.named_steps["scaler"].mean_[0] == pytest.approx(2.25)


def test_mixed_feature_types():
    df = pd.DataFrame({"Age": [22, 30], "Sex": ["F", "M"]})
    assert feature_types(df) == {"Age": "numeric", "Sex": "categorical"}


def test_extra_trees_tuner_runs_inside_pipeline():
    from sklearn.model_selection import StratifiedKFold
    from src.pipeline import tuned_extra_trees

    X = pd.DataFrame({"HGB": np.arange(30, dtype=float),
                      "Gender": ["F", "M"] * 15})
    y = ["Anemic", "Non-Anemic", "Compensated Microcytosis"] * 10
    search = tuned_extra_trees(X, seed=42, iterations=1,
                              inner_cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=43))
    search.fit(X, y)
    assert search.best_estimator_.named_steps["preprocess"] is not None
    assert len(search.predict(X.iloc[:2])) == 2
