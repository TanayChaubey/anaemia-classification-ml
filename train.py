"""Train and evaluate a reproducible, NON-DIAGNOSTIC CBC classifier.

Data is never bundled with this project. See README for provenance cautions.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix,
    f1_score, make_scorer, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.pipeline import (
    ID_COLUMNS, SEED, TARGET, candidate_models, choose_features, feature_types,
    load_data, make_pipeline, tuned_extra_trees,
)

ROOT = Path(__file__).resolve().parent
SCORING = {
    "accuracy": "accuracy",
    "macro_precision": make_scorer(precision_score, average="macro", zero_division=0),
    "macro_recall": make_scorer(recall_score, average="macro", zero_division=0),
    "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
}


def run_training(data_path: Path, output_dir: Path, *, feature_set: str = "all",
                 search_iterations: int = 6, seed: int = SEED) -> dict:
    """Evaluate candidates using training-only CV; touch holdout once for winner."""
    if search_iterations < 0:
        raise ValueError("--search-iterations must be >= 0.")
    df = load_data(data_path)
    features = choose_features(df, feature_set)
    # A repeated patient ID can put the same person in both partitions.
    for identifier in sorted(ID_COLUMNS.intersection(df.columns)):
        if df[identifier].notna().any() and df[identifier].dropna().duplicated().any():
            raise ValueError(f"Repeated {identifier} values: patient-grouped splitting is required; "
                             "do not run ordinary row-stratified validation on this data.")
    if df.duplicated(subset=features).any():
        raise ValueError("Identical predictor rows detected. Resolve repeated records "
                         "before evaluating to prevent train/test overlap.")
    y = df[TARGET].astype(str)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 10:
        raise ValueError("Need at least two classes and 10 rows per class for 80/20 split and 5-fold CV.")
    suspicious_tokens = ("class", "label", "diagnos", "outcome", "anaemia", "anemia", "target")
    potential_proxy_columns = [name for name in features if any(token in name.lower() for token in suspicious_tokens)]
    if potential_proxy_columns:
        print("CAUTION: possible direct label proxies; inspect before interpreting scores:",
              ", ".join(potential_proxy_columns))
    X = df[features].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y,
    )
    # A class must have at least 5 examples in each 80% training partition.
    if y_train.value_counts().min() < 5:
        raise ValueError("Not enough training examples per class for five-fold CV.")
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 1)
    candidates = {name: make_pipeline(X_train, model)
                  for name, model in candidate_models(seed).items()}
    if search_iterations:
        # Nested 5x3-fold CV prevents the tuned candidate's optimistic best-search
        # score being compared with ordinary untuned cross-validation scores.
        candidates["Tuned Extra Trees"] = tuned_extra_trees(
            X_train, seed=seed, iterations=search_iterations, inner_cv=inner_cv)

    comparison = []
    for name, estimator in candidates.items():
        scores = cross_validate(estimator, X_train, y_train, cv=outer_cv,
                                scoring=SCORING, n_jobs=1, error_score="raise")
        result = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            result[f"cv_{metric}_mean"] = float(values.mean())
            result[f"cv_{metric}_std"] = float(values.std())
        comparison.append(result)
        print(f"{name}: CV macro-F1={result['cv_macro_f1_mean']:.4f} "
              f"(±{result['cv_macro_f1_std']:.4f})")
    # Selection uses ONLY nested/ordinary CV on training partition, never holdout metrics.
    comparison.sort(key=lambda row: (row["cv_macro_f1_mean"],
                                     row["cv_accuracy_mean"], row["model"]), reverse=True)
    winner_name = comparison[0]["model"]
    winner = candidates[winner_name].fit(X_train, y_train)
    predictions = winner.predict(X_test)  # FIRST holdout prediction of any candidate.
    labels = sorted(y.unique().tolist())
    holdout = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)
    (output_dir / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps({"labels": labels, "matrix": matrix.tolist()}, indent=2), encoding="utf-8")
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    display.plot(xticks_rotation=20, values_format="d", cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    best_params = winner.best_params_ if hasattr(winner, "best_params_") else None
    inference_model = winner.best_estimator_ if hasattr(winner, "best_estimator_") else winner
    joblib.dump(inference_model, output_dir / "best_model.joblib")
    metadata = {
        "model": winner_name, "feature_set": feature_set, "features": features,
        "feature_types": feature_types(X_train), "classes": labels,
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "cv": {"outer_folds": 5, "inner_tuning_folds": 3 if search_iterations else None,
               "selection_metric": "macro_f1", "random_seed": seed},
        "holdout_metrics": holdout, "best_parameters": best_params,
        "possible_label_proxy_columns": potential_proxy_columns,
        "dataset_filename": Path(data_path).name,
        "dataset_sha256": sha256_file(Path(data_path)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "warning": "Research/education only; labels may derive from CBC thresholds. Not clinically validated.",
    }
    (output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Selected by CV: {winner_name}; final holdout macro-F1: {holdout['macro_f1']:.4f}")
    print(f"Local-only outputs saved to: {output_dir}")
    return metadata


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "TriHemo-MCV.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--feature-set", choices=["all", "cbc"], default="all")
    parser.add_argument("--search-iterations", type=int, default=6,
                        help="0 disables nested Extra Trees tuning; default 6")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    try:
        run_training(args.data, args.output_dir, feature_set=args.feature_set,
                     search_iterations=args.search_iterations, seed=args.seed)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
