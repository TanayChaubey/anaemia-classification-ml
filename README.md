# Anaemia Classification with Machine Learning

**Reproducible Python ML pipeline + Flask demo · educational project · not a medical device**

This repository implements three-class classification of complete blood count (CBC) records into dataset-defined categories: **Anemic**, **Non-Anemic**, and **Compensated Microcytosis**. It compares Random Forest, Extra Trees, HistGradientBoosting, and RBF-SVM, optionally tunes Extra Trees, and serves a saved scikit-learn pipeline through a lightweight Flask UI.

> **Medical disclaimer:** Predictions are for education and software demonstration only. They are not diagnoses, screening recommendations, or validated clinical decisions. Consult qualified medical professionals for interpretation of health results. Never paste real identifiable patient information into public services.

## Problem and data

The expected input is a locally obtained `TriHemo-MCV.csv` containing a target column named `Class`. The original project presentation describes a CSV with 5,037 rows, 23 columns (including `PID` and `Class`), and three categories. **These counts are historical claims from the project presentation, not independently verified by this repository** because the original CSV was not supplied with this source-code release.

The source, collection methodology, licence, patient consent status, and label-generation method have **not been independently established**. For that reason the CSV is **not redistributed**. Obtain data only with appropriate permissions, keep records private, and do not upload identifiable patient data to GitHub. Redistribution rights must be confirmed with the actual data owner, not assumed from its filename. The presentation also refers to a separate, five-feature browser prototype; that implementation and its reported scores are **not** used by this repository's Flask inference UI.

Features:
- `--feature-set all` (default) uses all columns except `Class` and identifier columns (`PID`, `Patient_ID`, `ID`). This may include history/demographic fields.
- `--feature-set cbc` uses the available numeric CBC fields listed in `src/pipeline.py`.
- `MPV`, if present, is converted to numeric where possible; median imputation is learned **within** each training fold.
- Repeated patient IDs or duplicate predictor rows cause training to stop rather than silently produce misleading row-level validation.

**Major interpretation risk:** If `Class` was computed from HGB, MCV, or other features, very high accuracy may mean the model simply learns the data generator's threshold rules (target/label leakage). An ordinary random split does not establish clinical generalization. The pipeline cannot determine ground truth quality or source licence from the CSV.

## Run in GitHub Codespaces

Use **Code → Codespaces → Create codespace on main**. The committed dev container config installs Python 3.11 dependencies and forwards port 5000. Follow the [Codespaces training and Flask walkthrough](CODESPACES.md) to supply an authorized private dataset, train, and open the app preview. **No dataset or trained model is included in the repository.**

## Setup

Requires **Python 3.11 or 3.12**. Example for macOS/Linux:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Windows PowerShell: `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`.

## Train, compare and evaluate

Put **an authorized local copy** of the dataset at `data/TriHemo-MCV.csv`, or provide an absolute path:

~~~bash
python train.py --data data/TriHemo-MCV.csv
python train.py --data data/TriHemo-MCV.csv --feature-set cbc
python train.py --data /your/private/path.csv --search-iterations 0
~~~

Method:
1. Reject missing labels, insufficient class counts, repeated IDs, and identical predictor records. Never use `PID` as a feature.
2. Make a reproducible, stratified 80/20 train/test split (`--seed`, default 42).
3. Compare four fixed models with **5-fold stratified CV on training only**. Numeric median imputation + scaling and categorical mode imputation + one-hot encoding are fitted inside the pipeline on each fold.
4. By default, compare a **nested 5-outer/3-inner-fold** tuned Extra Trees candidate using `RandomizedSearchCV` with macro-F1 scoring (`--search-iterations 6`). Nested CV avoids comparing an optimistically selected tuning score with unbiased baseline CV results. Set `--search-iterations 0` to skip tuning for a faster run.
5. Select the final candidate using **CV macro-F1**, breaking ties with CV accuracy. Refit the winner on the training partition. **Only then** evaluate the winner once on the untouched test partition.
6. Save fitted preprocessing + model and metadata, including dataset SHA-256 for local reproducibility.

**Local outputs (ignored by Git):**

| File | Meaning |
| --- | --- |
| `outputs/model_comparison.csv` | Train-only CV metrics for each candidate (mean and standard deviation) |
| `outputs/classification_report.json` | Per-class holdout precision, recall, F1 and support |
| `outputs/confusion_matrix.json` / `.png` | Actual holdout confusion matrix of the selected final model |
| `outputs/model_metadata.json` | Selected model, feature types, seed, holdout metrics, dataset hash, versions |
| `outputs/best_model.joblib` | Serialized inference pipeline, **load only when locally trusted** |

**Verified results:** no performance result is asserted in this public source release. The original dataset was not available for this rebuild; metrics must be generated by running the provided pipeline against an authorized dataset. The course presentation's reported scores have **not** been independently reproduced here and must not be presented as validated outcomes.

## Run the Flask application

After training successfully produces local outputs:

~~~bash
python app.py
~~~

Open `http://127.0.0.1:5000`. Enter feature values, submit, and read the dataset-defined predicted category with a non-diagnostic warning. Missing fields are imputed by the trained pipeline; non-numeric/infinite numbers, unexpected fields and empty submissions are rejected. The app loads locally saved model artifacts once per worker; missing artifacts produce HTTP **503**. `GET /health` returns model readiness JSON (200 when ready; 503 otherwise). Flask debug mode is disabled. **Never load untrusted joblib/pickle files.**

A different feature set requires retraining; input field names/types come from the accompanying saved metadata. The form is intended for synthetic or approved de-identified inputs only, not for public clinical deployment.

## Test

~~~bash
python -m compileall -q app.py train.py src tests
python -m pytest -q
~~~

Tests use synthetic rows and a `DummyClassifier`; they do **not** validate medical performance. GitHub Actions (`.github/workflows/ci.yml`) runs syntax checks and tests on Python 3.11 and 3.12, without accessing private data. CI success verifies engineering tests, not dataset training.

## Container (optional)

A trained model is **not** embedded in the Docker image. Train locally first, then mount the resulting `outputs/` read-only:

~~~bash
docker build -t anaemia-classification-ml .
docker run --rm -p 8000:8000 -v "$(pwd)/outputs:/app/outputs:ro" anaemia-classification-ml
~~~

Open `http://127.0.0.1:8000`. The container uses one Gunicorn worker and an unprivileged user. Windows Docker volume syntax varies. For real deployments, add authentication, access controls, request logging hygiene, deployment-specific monitoring, and medical/privacy governance; the current system is a local demo only.

## Repository layout

~~~text
.
├── app.py                 # Flask app factory and entry point
├── train.py               # Training, nested CV, selection, holdout evaluation
├── src/
│   ├── pipeline.py        # Feature selection, preprocessing and estimators
│   └── inference.py       # Input validation
├── tests/                 # Synthetic-data unit and HTTP endpoint tests
├── templates/index.html   # Responsive prediction UI
├── data/.gitkeep          # No dataset committed
├── outputs/.gitkeep       # No artifacts committed
├── .github/workflows/ci.yml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── requirements.txt
└── LICENSE
~~~

## Limitations and future work

- **No independently verified dataset provenance, consent, or redistribution licence.** Do not publish the CSV before resolving rights and privacy.
- Labels may be directly derived from the very CBC features used for prediction; check label rules and use externally adjudicated labels for scientific evaluation.
- A random row split is not proof of patient-/site-/time-independent validation. Repeated IDs cause a hard stop; future work should implement documented grouped/site-aware validation when appropriate.
- Finite-value validation is not the same as medical plausibility validation. Clinical reference ranges vary and are intentionally not inferred here.
- Nested tuning is computationally expensive, especially on low-powered hardware; skip with `--search-iterations 0` for smoke experiments.
- Perform independent holdout/site validation, add confidence intervals and subgroup analysis, and assess calibration only once sufficient trustworthy data and labels are available.
- The model is not clinically validated, approved, or safe for patient care.

## Licence

Source code: MIT (`LICENSE`). **This code licence does not apply to any third-party dataset or patient records.**
