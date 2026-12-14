"""Data preparation and estimator construction (all learned steps inside CV)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

TARGET = "Class"
ID_COLUMNS = frozenset({"PID", "Patient_ID", "ID"})
CBC_NUMERIC = (
    "HGB", "RBC", "HCT", "MCV", "MCH", "MCHC", "RDW_CV",
    "Platelets", "MPV", "PCT", "WBC", "Neutrophils_Percent",
    "Lymphocytes_Percent", "Monocytes_Percent", "Eosinophils_Percent",
    "Basophils_Percent",
)
SEED = 42


def load_data(path: Path) -> pd.DataFrame:
    """Load local CSV without publishing or modifying it."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Supply --data with a local CSV path.")
    df = pd.read_csv(path)
    if df.empty or TARGET not in df:
        raise ValueError("Dataset is empty or required target column 'Class' is missing.")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names are not supported.")
    if df[TARGET].isna().any():
        raise ValueError("Target 'Class' contains missing labels.")
    if "MPV" in df:
        # Deterministic parsing, not a learned statistic. Imputation occurs inside CV.
        df["MPV"] = pd.to_numeric(df["MPV"], errors="coerce")
    return df


def choose_features(df: pd.DataFrame, feature_set: str) -> list[str]:
    if feature_set == "cbc":
        features = [name for name in CBC_NUMERIC if name in df.columns]
    elif feature_set == "all":
        features = [name for name in df if name != TARGET and name not in ID_COLUMNS]
    else:
        raise ValueError("feature_set must be 'all' or 'cbc'.")
    if not features:
        raise ValueError("No usable predictor columns found.")
    if any(df[name].isna().all() for name in features):
        raise ValueError("At least one chosen predictor is entirely missing.")
    if feature_set == "cbc" and not all(pd.api.types.is_numeric_dtype(df[name]) for name in features):
        raise ValueError("CBC-only feature set contains non-numeric data. Fix local CSV values.")
    return features


def feature_types(X: pd.DataFrame) -> dict[str, str]:
    return {name: ("numeric" if pd.api.types.is_numeric_dtype(X[name]) else "categorical")
            for name in X.columns}


def make_pipeline(X: pd.DataFrame, estimator) -> Pipeline:
    """Preprocessor is fit within Pipeline.fit, including CV training folds."""
    types = feature_types(X)
    numeric = [name for name, kind in types.items() if kind == "numeric"]
    categorical = [name for name, kind in types.items() if kind == "categorical"]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers, remainder="drop")),
        ("model", estimator),
    ])


def candidate_models(seed: int = SEED) -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample", random_state=seed, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250, class_weight="balanced", random_state=seed, n_jobs=1),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.08, l2_regularization=1.0, random_state=seed),
        "SVM RBF": SVC(C=3.0, kernel="rbf", class_weight="balanced"),
    }


def tuned_extra_trees(X: pd.DataFrame, *, seed: int, iterations: int, inner_cv):
    """An estimator that tunes Extra Trees only using its input training fold."""
    from sklearn.model_selection import RandomizedSearchCV

    return RandomizedSearchCV(
        make_pipeline(X, ExtraTreesClassifier(class_weight="balanced", random_state=seed, n_jobs=1)),
        param_distributions={
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_split": [2, 4, 8],
            "model__min_samples_leaf": [1, 2, 3],
            "model__max_features": ["sqrt", "log2", 0.8],
        },
        n_iter=iterations, scoring="f1_macro", cv=inner_cv,
        n_jobs=1, random_state=seed, refit=True, error_score="raise",
    )
