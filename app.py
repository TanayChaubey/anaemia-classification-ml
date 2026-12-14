"""Small Flask UI for locally trained anaemia classification experiments."""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from src.inference import InputValidationError, parse_features

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
DISCLAIMER = "Educational model output only — not a diagnosis or medical advice."


@lru_cache(maxsize=4)
def load_artifacts(output_dir: str):
    """Cache trusted local model on first access, not on every HTTP request.

    WARNING: joblib/pickle is unsafe for untrusted or downloaded artifacts.
    """
    directory = Path(output_dir)
    model_path = directory / "best_model.joblib"
    metadata_path = directory / "model_metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Run python train.py to create local model artifacts.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata.get("features"), list) or not isinstance(metadata.get("feature_types"), dict):
        raise ValueError("Model metadata is invalid.")
    return joblib.load(model_path), metadata


def create_app(*, output_dir: str | Path | None = None, model=None, metadata=None) -> Flask:
    """Application factory; test injection avoids requiring a private dataset."""
    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    resolved_dir = str(output_dir or os.getenv("MODEL_OUTPUT_DIR", ROOT / "outputs"))

    def artifacts():
        if model is not None and metadata is not None:
            return model, metadata
        return load_artifacts(resolved_dir)

    @flask_app.get("/health")
    def health():
        try:
            artifacts()
        except (OSError, ValueError, ImportError, KeyError, AttributeError) as exc:
            LOGGER.warning("Model not ready: %s", type(exc).__name__)
            return jsonify(status="unavailable", model_loaded=False), 503
        return jsonify(status="ok", model_loaded=True), 200

    @flask_app.route("/", methods=["GET", "POST"])
    def index():
        try:
            fitted_model, info = artifacts()
        except (OSError, ValueError, ImportError, KeyError, AttributeError):
            LOGGER.exception("Could not load local model artifacts")
            return render_template("index.html", features=[], feature_types={},
                                   message="Model unavailable. Train the model locally first.",
                                   prediction=None, disclaimer=DISCLAIMER), 503

        message = None
        prediction = None
        values = {}
        status = 200
        if request.method == "POST":
            values = request.form.to_dict()
            try:
                record = parse_features(values, info)
                result = str(fitted_model.predict(record)[0])
                if info.get("classes") and result not in info["classes"]:
                    raise ValueError("Prediction did not match the saved class metadata.")
                prediction = result
            except InputValidationError as exc:
                message = str(exc)
                status = 400
            except (ValueError, TypeError, KeyError) as exc:
                LOGGER.warning("Invalid prediction request: %s", type(exc).__name__)
                message = "Could not generate a prediction from these inputs."
                status = 400
            except Exception:
                LOGGER.exception("Prediction error")
                message = "Prediction service encountered an error."
                status = 500
        return render_template(
            "index.html", features=info["features"], feature_types=info["feature_types"],
            message=message, prediction=prediction, values=values,
            disclaimer=DISCLAIMER, model_name=info.get("model", "Trained model"),
        ), status

    @flask_app.errorhandler(413)
    def too_large(_):
        return "Input exceeds the maximum permitted size.", 413

    return flask_app


app = create_app()

if __name__ == "__main__":
    # Flask development server for local use ONLY; never enable debug by default.
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
