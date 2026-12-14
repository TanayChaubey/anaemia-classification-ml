from pathlib import Path

import pytest
pytest.importorskip("flask", reason="Flask is required for HTTP endpoint tests")

import pandas as pd
from sklearn.dummy import DummyClassifier

from app import create_app


def dummy_client():
    model = DummyClassifier(strategy="most_frequent")
    model.fit(pd.DataFrame({"HGB": [8.0, 12.0, 15.0]}), ["Anemic", "Anemic", "Non-Anemic"])
    meta = {"features": ["HGB"], "feature_types": {"HGB": "numeric"},
            "classes": ["Anemic", "Non-Anemic"], "model": "Test dummy"}
    flask_app = create_app(model=model, metadata=meta)
    flask_app.config.update(TESTING=True)
    return flask_app.test_client()


def test_health_and_get_home():
    client = dummy_client()
    assert client.get("/health").json == {"status": "ok", "model_loaded": True}
    assert client.get("/").status_code == 200


def test_prediction_form_and_disclaimer():
    response = dummy_client().post("/", data={"HGB": "12"})
    assert response.status_code == 200
    assert b"Anemic" in response.data
    assert b"not a diagnosis" in response.data


def test_validation_errors_are_safe():
    response = dummy_client().post("/", data={"HGB": "abc"})
    assert response.status_code == 400
    assert b"valid number" in response.data
    assert b"Traceback" not in response.data


def test_model_missing_gives_service_unavailable(tmp_path: Path):
    client = create_app(output_dir=tmp_path).test_client()
    assert client.get("/health").status_code == 503
    assert client.get("/").status_code == 503
