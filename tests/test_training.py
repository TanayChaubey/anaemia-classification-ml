import pandas as pd
import pytest

from src.pipeline import load_data
from train import run_training


def test_missing_csv_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_data(tmp_path / "missing.csv")


def test_repeated_patient_ids_fail_closed(tmp_path):
    data = pd.DataFrame({"PID": [1, 1] + list(range(2, 22)),
                         "HGB": list(range(22)),
                         "Class": ["Anemic", "Non-Anemic"] * 11})
    path = tmp_path / "input.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Repeated PID"):
        run_training(path, tmp_path / "outputs", search_iterations=0)


def test_duplicate_predictors_fail_closed(tmp_path):
    data = pd.DataFrame({"PID": list(range(20)),
                         "HGB": [float(i) for i in range(19)] + [0.0],
                         "Class": ["A", "B"] * 10})
    path = tmp_path / "input.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Identical predictor"):
        run_training(path, tmp_path / "outputs", search_iterations=0)


def test_end_to_end_training_writes_artifacts_without_real_data(tmp_path, monkeypatch):
    """Integration smoke test: synthetic rows, cheap model, untouched holdout."""
    import json
    import joblib
    import train
    from sklearn.tree import DecisionTreeClassifier

    monkeypatch.setattr(train, "candidate_models", lambda seed: {
        "Tiny Tree": DecisionTreeClassifier(max_depth=3, random_state=seed)
    })
    dataset = pd.DataFrame({
        "PID": range(60),
        "HGB": [float(i) for i in range(60)],
        "Gender": ["F" if i % 2 else "M" for i in range(60)],
        "Class": ["Anemic", "Non-Anemic", "Compensated Microcytosis"] * 20,
    })
    path = tmp_path / "synthetic.csv"
    dataset.to_csv(path, index=False)
    output = tmp_path / "outputs"
    meta = train.run_training(path, output, search_iterations=0)
    assert meta["model"] == "Tiny Tree"
    assert meta["train_rows"] == 48 and meta["test_rows"] == 12
    assert "macro_f1" in meta["holdout_metrics"]
    assert set(meta["feature_types"]) == {"HGB", "Gender"}
    assert len(pd.read_csv(output / "model_comparison.csv")) == 1
    assert len(json.loads((output / "confusion_matrix.json").read_text())["matrix"]) == 3
    pipeline = joblib.load(output / "best_model.joblib")
    assert pipeline.predict(pd.DataFrame({"HGB": [25.0], "Gender": ["F"]}))[0] in meta["classes"]
