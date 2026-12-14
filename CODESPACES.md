# Run in GitHub Codespaces

The repository includes `.devcontainer/devcontainer.json`, which provisions Python 3.11, installs `requirements.txt`, and forwards Flask port 5000.

## 1. Create a Codespace

From the repository's **Code** menu, choose **Codespaces → Create codespace on main**. Wait for the terminal and dependency installation to finish. A Codespace is a development environment, not a permanent public deployment.

## 2. Supply your own authorized training data

The repository intentionally does **not** include `TriHemo-MCV.csv`. The source, licence, consent and clinical validity of the historical dataset have not been established. Do not upload identifiable patient records to a cloud environment or commit them to Git. If your data is sensitive, verify your institution's cloud-processing policy before using Codespaces.

If you have a legally usable, appropriately de-identified CSV with the expected `Class` target, place it in `data/TriHemo-MCV.csv` using the Codespaces file explorer (right-click the `data` folder → **Upload...**, or drag the file into the explorer). This is **not** a Git commit. The repository's `.gitignore` excludes CSVs and `data/*`; still check `git status` before pushing. Never share the forwarded port publicly with sensitive data.

Check its schema:

```bash
python - <<'PY'
import pandas as pd
df = pd.read_csv("data/TriHemo-MCV.csv")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("Class counts:", df["Class"].value_counts(dropna=False).to_dict())
PY
```

The trainer requires at least two classes with at least 10 rows each; it rejects duplicate predictors and repeated patient IDs. Training cannot be completed without compatible data.

## 3. Train the model

For a quicker first run, skip nested hyperparameter tuning:

```bash
python train.py --data data/TriHemo-MCV.csv --search-iterations 0
```

For the full experiment (slower):

```bash
python train.py --data data/TriHemo-MCV.csv
```

Successful training creates `outputs/best_model.joblib`, `outputs/model_metadata.json`, and evaluation reports. These outputs are ignored by Git. Scores from unknown or synthetic labels are **not** evidence of clinical diagnostic accuracy.

## 4. Run Flask and open the preview

```bash
python -m pytest -q
python app.py
```

In Codespaces, open the **Ports** tab and select the forwarded **5000** URL (or click the forwarded-port notification). The app binds to `127.0.0.1:5000`, which is suitable for a private Codespaces port forward. Keep port visibility **Private**. If the port does not appear, use **Ports → Forward a Port → 5000**.

The health endpoint should report `{"model_loaded":true,"status":"ok"}` once training succeeds. Without the model, the UI and health endpoint return **503**, which is expected.

Stop Flask with **Ctrl+C** in the terminal. Codespaces can incur usage charges after included quotas and may stop when idle.

## Troubleshooting

- **Missing CSV**: provide an authorized dataset as described above; this repository does not bundle one.
- **Missing `Class` or feature errors**: the supplied CSV does not match the expected schema; inspect `src/pipeline.py` and the dataset.
- **Repeated ID / duplicate predictor error**: do not bypass the check just to obtain a metric. Investigate leakage and appropriate group splitting.
- **Flask returns 503**: training did not produce both the joblib model and metadata in `outputs/`.
- **Dependency installation failed**: run `python -m pip install -r requirements.txt` in the Codespaces terminal and inspect the error.
- **No web preview**: confirm `python app.py` is running and port 5000 is forwarded privately.

**Educational use only. This software is not clinically validated or a medical device.**
