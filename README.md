# Concrete Strength Lab

Predicting the compressive strength (MPa) of blended-cement concrete from mix proportions, curing
conditions and specimen geometry, with study-grouped validation and a Streamlit web app.

> **Research demonstration only.** Not a substitute for laboratory testing or structural-engineering approval.

| | |
|---|---|
| **Live app** | _Not deployed yet._ Replace this line with the real URL **only after** deploying and testing it. |
| **Python** | **3.13.5** (3.14 does not work with the pinned libraries) |
| **Code licence** | MIT (`LICENSE`) |
| **Data licence** | CC BY-NC 4.0 — separate, see [Licences](#licences) |

## Repository structure

```
app.py                     the whole Streamlit app (5 pages, selected from the sidebar)
concrete_integrated.ipynb  all analysis: EDA -> preprocessing -> grouped CV -> locked test evaluation
verify.py                  one-command check of environment, dataset, split and saved-model metrics
requirements.txt           pinned dependencies (app + notebook)
Dockerfile                 containerised run
README.md, REPRODUCIBILITY.md, LICENSE
data/raw/                  original dataset (+ data/README.md with source, checksum, licence)
models/                    trained pipelines (.joblib), CV table, metadata.json (library versions)
outputs/                   test_metrics.csv, app_test_predictions.csv (read by the app)
```

## Dataset

[Blended Cement Concrete Database](https://doi.org/10.5281/zenodo.18080351) (Li, Yang, He & Gong, 2026):
8,979 literature-derived records from 260 publications, 15 predictors (binder components, water,
superplasticiser, aggregates, age, curing temperature/humidity, aspect ratio, specimen volume) and the target
`Compressive Strength (MPa)`. About 38 % of curing temperatures and 35 % of humidities are missing.
Provenance, checksum and citation: [`data/README.md`](data/README.md).

## Method and model choices

* **Leakage control.** The held-out test set is a `GroupShuffleSplit` (20 %, `random_state=42`) on the source
  **DOI**, so no publication is in both development and test data (1,856 test rows). Cross-validation is
  five-fold and group-aware. Exact duplicates are removed from development data only. DOI is never a predictor.
* **Preprocessing (inside each pipeline).** Engineered `Water_to_binder` and `Noncement_binder_fraction`;
  median imputation with missingness indicators; standard scaling for Ridge only.

| Model | Role | Best CV params | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|---|---|
| Ridge | linear baseline | alpha=100 | 18.13 | 26.74 | 12.83 | −0.116 |
| Random Forest | non-linear bagging benchmark | max_depth=None, min_samples_leaf=2 | 12.64 | 14.39 | 10.89 | 0.677 |
| **HistGradientBoosting** | **selected** (lowest CV RMSE, handles NaN natively) | lr=0.1, max_leaf_nodes=15 | **11.88** | **13.40** | **9.87** | **0.720** |

Selection used development CV only; the test set was evaluated once afterwards. Ridge's negative test R²
shows a linear model does not transfer to unseen studies.

## Installation (Windows PowerShell; on macOS/Linux use `python3.13` and `source .venv/bin/activate`)

```powershell
py -0p                                  # confirm a 3.13 interpreter is listed; install it from python.org if not
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1              # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python --version                        # must print Python 3.13.x
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify.py                        # must end with "ALL CHECKS PASSED."
```

## Running the Streamlit app

```powershell
python -m streamlit run app.py
```

Pages: **Home** · **Data Exploration** · **Preprocessing** · **Model Evaluation** · **Strength Prediction**
(3 selectable models, input validation, out-of-range warnings, CSV download). The app only loads the trusted
bundled `.joblib` files and never refits.

## Running the notebook

Run from the repository root (it resolves `data/`, `models/`, `outputs/` from the working directory).

```powershell
python -m jupyter notebook concrete_integrated.ipynb
# or headless:
python -m jupyter nbconvert --to notebook --execute concrete_integrated.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=3600
```

The notebook **retrains all models and overwrites** `models/*` and `outputs/*`, and asserts the dataset MD5 and
`scikit-learn == models/metadata.json`. Commit first, then after a run use `git restore models outputs`
to return to the submitted files (or `git diff --stat` to inspect the changes). It takes about a minute to a few minutes.

## Docker (containerised alternative)

```bash
docker build -t concrete-strength-lab .
docker run --rm -p 8501:8501 concrete-strength-lab        # http://localhost:8501
docker run --rm concrete-strength-lab python verify.py
```

## Deployment

1. Push to GitHub (commands in `REPRODUCIBILITY.md`).
2. <https://share.streamlit.io> → **Create app** → your repo, branch `main`, main file `app.py`,
   Advanced settings → Python **3.13**.
3. Open the public URL in a private window, test all five pages and each model, then put the URL in the table at
   the top of this README in its own commit.

The data licence is non-commercial: keep the app non-commercial and keep the attribution.

## Licences

* **Code, notebook, trained models, docs:** MIT — [`LICENSE`](LICENSE).
* **Dataset (`data/raw/`):** CC BY-NC 4.0, © Li, Yang, He & Gong (2026) — **not** covered by the MIT licence;
  see [`data/README.md`](data/README.md). Please cite both the paper and the dataset listed there.

## Limitations

Held-out publications differ in materials and lab protocols; RMSE is a population-level figure, not a
per-prediction interval; the records are extracted from literature and contain missing values and extreme
observations that were deliberately retained.
