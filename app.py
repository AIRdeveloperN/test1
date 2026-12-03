"""Concrete Strength Lab - single-file Streamlit app (all five pages).

Run from the repository root:   python -m streamlit run app.py
The app only LOADS the trained pipelines in models/; it never refits anything.
"""
import json
import sys
import types
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

# --------------------------------------------------------------------------- #
# Constants (must match concrete_integrated.ipynb and models/metadata.json)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
TARGET = "Compressive Strength (MPa)"
FEATURES = ['Cement (kg/m3)', 'Blast Furnace Slag (kg/m3)', 'Fly Ash (kg/m3)', 'Silica Fume (kg/m3)',
            'Calcined Clay (kg/m3)', 'Limestone (kg/m3)', 'Water (kg/m3)', 'Superplasticizer (kg/m3)',
            'Coarse Aggregate (kg/m3)', 'Fine Aggregate (kg/m3)', 'Age (day)', 'Curing Temperature (°C)',
            'Curing Humidity (%)', 'Aspect Ratio', 'Specimen Volume (mm3)']
BINDER = FEATURES[:6]
ENGINEERED = ['Water_to_binder', 'Noncement_binder_fraction']
MODELS = {'Ridge': 'ridge.joblib', 'Random Forest': 'random_forest.joblib',
          'HistGradientBoosting': 'histgradientboosting.joblib'}


# --------------------------------------------------------------------------- #
# Feature engineering used inside the saved pipelines
# --------------------------------------------------------------------------- #
def engineer_features(X):
    """Add water-to-binder ratio and non-cement binder fraction (NaN if binder is 0/missing)."""
    X = X[FEATURES].copy()
    binder = X[BINDER].sum(axis=1, min_count=len(BINDER))
    denominator = binder.where(binder > 0)
    X[ENGINEERED[0]] = X['Water (kg/m3)'] / denominator
    X[ENGINEERED[1]] = X[BINDER[1:]].sum(axis=1, min_count=len(BINDER) - 1) / denominator
    return X


# The .joblib pipelines were pickled with this function stored under the module name
# "concrete_features". Register an in-memory module of that name so they unpickle without a
# separate concrete_features.py file. (The notebook does the same before saving new models.)
engineer_features.__module__ = "concrete_features"
_shim = types.ModuleType("concrete_features")
_shim.engineer_features = engineer_features
sys.modules["concrete_features"] = _shim


# --------------------------------------------------------------------------- #
# Data / model helpers
# --------------------------------------------------------------------------- #
def load_data():
    return pd.read_csv(ROOT / "data/raw/blended_cement_concrete_database.csv")


def partitions(df):
    """Reproduce the notebook's DOI-grouped 80/20 split (random_state=42)."""
    groups = df.DOI.str.strip().str.lower()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                  .split(df[FEATURES], df[TARGET], groups))
    assert not set(groups.iloc[tr]) & set(groups.iloc[te])
    dev = df.iloc[tr].copy()
    dev["DOI"] = groups.iloc[tr].to_numpy()
    return dev, df.iloc[te].copy()


def load_model(name):
    return joblib.load(ROOT / "models" / MODELS[name])


def predict(model, frame):
    with threadpool_limits(limits=1):
        return model.predict(frame[FEATURES])


def metadata():
    return json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def cached_partitions():
    return partitions(load_data())


@st.cache_data
def cached_development():
    return cached_partitions()[0]


@st.cache_resource
def cached_model(name):
    return load_model(name)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home():
    meta = metadata()
    df = load_data()
    sel = meta["selected_model"]
    test = pd.read_csv(ROOT / "outputs/test_metrics.csv").set_index("model").loc[sel]
    st.title("Concrete Strength Lab")
    st.markdown("### Predicting compressive strength of blended cement concrete")
    st.write("Explore experimental concrete mixtures and estimate compressive strength (MPa) using "
             "supervised regression. The project uses published experimental records and study-grouped validation.")
    a, b, c = st.columns(3)
    a.metric("Raw observations", f"{len(df):,}")
    b.metric("Source DOIs", f"{df.DOI.nunique():,}")
    c.metric("Raw predictors", len(FEATURES))
    st.subheader(f"Selected model: {sel}")
    a, b, c = st.columns(3)
    a.metric("Test RMSE", f"{test['test_RMSE_MPa']:.2f} MPa")
    b.metric("Test MAE", f"{test['test_MAE_MPa']:.2f} MPa")
    c.metric("Test R²", f"{test['test_R2']:.4f}")
    st.write("The model was selected by five-fold grouped cross-validation before evaluating the held-out "
             "studies. Use the sidebar to explore the data, preprocessing, evaluation and prediction.")
    st.warning("Research demonstration only. Predictions are not a substitute for laboratory tests or "
               "structural engineering approval.")
    st.caption("Dataset: Li, Yang, He & Gong (2026), Blended Cement Concrete Database, CC BY-NC 4.0, "
               "https://doi.org/10.5281/zenodo.18080351")


def page_exploration():
    st.title("Data exploration")
    df = cached_development()
    st.caption("Development partition only, before deduplication; held-out studies excluded.")
    a, b, c = st.columns(3)
    a.metric("Rows", len(df))
    b.metric("Studies", df.DOI.nunique())
    c.metric("Missing cells", int(df.isna().sum().sum()))
    study = st.multiselect("Filter source studies (DOI)", sorted(df.DOI.unique()))
    if study:
        df = df[df.DOI.isin(study)]
    min_age, max_age = float(df["Age (day)"].min()), float(df["Age (day)"].max())
    if min_age < max_age:
        age = st.slider("Curing age range (days)", min_value=min_age, max_value=max_age,
                        value=(min_age, max_age))
        df = df[df["Age (day)"].between(*age)]
    st.caption(f"{len(df):,} matching observations")
    if df.empty:
        st.info("No observations match the filters. Adjust your selection.")
        st.stop()
    st.dataframe(df.describe().T.round(3))
    feature = st.selectbox("Explore variable", FEATURES + [TARGET], index=len(FEATURES))
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(df[feature].dropna(), bins=35, edgecolor="white")
    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
    plt.close(fig)
    x = st.selectbox("Compare with strength", FEATURES, index=10)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.scatter(df[x], df[TARGET], alpha=.25, s=9)
    ax.set(xlabel=x, ylabel=TARGET)
    st.pyplot(fig)
    plt.close(fig)
    if st.checkbox("Show correlation matrix"):
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(df[FEATURES + [TARGET]].corr(), cmap="vlag", center=0, ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with st.expander("Development data preview"):
        st.dataframe(df.head(100))


def page_preprocessing():
    st.title("Preprocessing and leakage prevention")
    dev, test = cached_partitions()
    clean = dev.drop_duplicates()
    a, b, c = st.columns(3)
    a.metric("Development before cleaning", len(dev))
    b.metric("Training after cleaning", len(clean))
    c.metric("Held-out test", len(test))
    st.write("Exact duplicate records are removed only from development data. Plausible extreme observations "
             "are retained. DOI is grouping metadata, not a predictor. The holdout uses random_state=42; "
             "five-fold CV also links studies sharing exact predictor patterns.")
    st.dataframe(pd.DataFrame({"Before cleaning": dev[FEATURES].isna().sum(),
                               "After cleaning": clean[FEATURES].isna().sum()}))
    name = st.selectbox("Inspect fitted preprocessing", list(MODELS))
    model = cached_model(name)
    st.write("Median imputation with missingness indicators; scaling is applied for Ridge only. "
             "All fitted preprocessing uses training data.")
    st.code(str(model.named_steps["preprocess"]))
    st.markdown("**Engineered variables:** water-to-binder ratio and noncement binder fraction. "
                "Undefined ratios remain missing until imputation.")
    st.dataframe(engineer_features(clean.head(10))[ENGINEERED])
    st.caption("Inspection only: switching model does not refit or alter the verified experiment.")


def page_evaluation():
    st.title("Model training and evaluation")
    cv = pd.read_csv(ROOT / "models/cv_comparison.csv")
    test = pd.read_csv(ROOT / "outputs/test_metrics.csv")
    pred = pd.read_csv(ROOT / "outputs/app_test_predictions.csv")
    st.write("Three pipelines were tuned with five-fold group-aware cross-validation. Lowest mean CV RMSE "
             "determined model selection before the holdout was opened.")
    st.dataframe(cv[["model", "CV_RMSE", "CV_RMSE_SD", "CV_MAE", "CV_R2", "best_params"]].round(4),
                 hide_index=True)
    st.caption("Saved training results; no retraining is performed by the app.")
    st.dataframe(test[["model", "test_RMSE_MPa", "test_MAE_MPa", "test_R2"]].round(4), hide_index=True)
    metric = st.selectbox("Compare test metric", ["test_RMSE_MPa", "test_MAE_MPa", "test_R2"])
    st.bar_chart(test.set_index("model")[metric])
    name = st.selectbox("Inspect model", list(MODELS), index=2)
    p, y = pred[name], pred["actual"]
    r = y - p
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y, p, alpha=.35, s=12)
    low, high = min(y.min(), p.min()), max(y.max(), p.max())
    ax.plot([low, high], [low, high], "--", color="black")
    ax.set(xlabel="Actual (MPa)", ylabel="Predicted (MPa)")
    st.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(p, r, alpha=.35, s=12)
    ax.axhline(0, color="black", linestyle="--")
    ax.set(xlabel="Predicted (MPa)", ylabel="Actual − predicted (MPa)")
    st.pyplot(fig)
    plt.close(fig)
    st.write("RMSE penalises large errors; MAE gives average absolute error in MPa; R² compares performance "
             "with a mean-only reference. Negative R² indicates worse performance than that reference.")
    st.subheader("Limitations")
    st.write("Held-out studies may differ in materials and laboratory protocols. Unmeasured factors and "
             "incomplete inputs can affect accuracy. RMSE is a population-level error measure, not an "
             "individual prediction interval. Predictions require independent laboratory validation "
             "before engineering use.")


def page_prediction():
    st.title("Concrete strength prediction")
    dev = cached_development().drop_duplicates()
    name = st.selectbox("Prediction model", list(MODELS), index=2)
    st.write("Enter mix proportions and curing conditions. Defaults are from one complete development "
             "observation. The saved pipeline performs feature engineering and preprocessing automatically.")
    example = dev[FEATURES].dropna().iloc[0]
    with st.form("mix"):
        columns = st.columns(3)
        values = {}
        for i, f in enumerate(FEATURES):
            with columns[i % 3]:
                values[f] = st.number_input(
                    f, min_value=None if f == "Curing Temperature (°C)" else 0.0,
                    value=float(example[f]), format="%.4f",
                    help=f"Development range: {dev[f].min():.3g} to {dev[f].max():.3g}")
        submitted = st.form_submit_button("Predict strength")
    if submitted:
        if (sum(values[f] for f in BINDER) <= 0
                or any(values[f] <= 0 for f in ["Age (day)", "Aspect Ratio", "Specimen Volume (mm3)"])
                or values["Curing Humidity (%)"] > 100):
            st.error("Use positive binder, age, aspect ratio and specimen volume; humidity must be 0–100%.")
        else:
            outside = [f for f in FEATURES if not dev[f].min() <= values[f] <= dev[f].max()]
            if outside:
                st.warning("Outside observed development range: " + ", ".join(outside))
            try:
                result = float(predict(cached_model(name), pd.DataFrame([values]))[0])
                if not np.isfinite(result):
                    raise ValueError("Non-finite prediction")
            except (ValueError, OverflowError) as exc:
                st.error(f"Prediction could not be calculated: {exc}")
                st.stop()
            st.metric("Estimated compressive strength", f"{result:.2f} MPa")
            if result < 0:
                st.warning("Negative estimate is physically implausible; do not use it.")
            st.download_button("Download estimate",
                               pd.DataFrame([{**values, "Model": name, "Predicted MPa": result}]).to_csv(index=False),
                               "prediction.csv", "text/csv")
    st.warning("Research estimate only; not a validated mix design or safety certification. "
               "Test RMSE is not an individual prediction interval.")


PAGES = {"Home": page_home, "Data Exploration": page_exploration, "Preprocessing": page_preprocessing,
         "Model Evaluation": page_evaluation, "Strength Prediction": page_prediction}


def main():
    st.set_page_config(page_title="Concrete Strength Lab", page_icon="🧱", layout="wide")
    page = st.sidebar.radio("Navigate", list(PAGES))
    PAGES[page]()


if __name__ == "__main__":
    main()
