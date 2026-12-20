from pathlib import Path
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    ConfusionMatrixDisplay, classification_report
)

st.set_page_config(
    page_title="Student Performance | Data Science",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

sns.set_theme(style="whitegrid")
DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.6rem 1.8rem; border-radius: 18px;
        background: linear-gradient(120deg, #102a43, #236477);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin-bottom: .25rem;}
    .hero p {color: #e3eef4; margin-bottom: 0;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e6ebf2;
        padding: 14px; border-radius: 12px;
    }
    .small-note {color: #607080; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>Student Performance Analysis</h1>
  <p>End-to-end Data Science workflow: Data Quality • Cleaning • Visualization • Preprocessing • Machine Learning</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Project Navigation")
    st.markdown("**Workflow**")
    st.markdown("1. Load Dataset\n2. Explore & Visualize\n3. Clean Data\n4. Compare Before / After\n5. Preprocess\n6. Train Models")
    st.divider()
    st.caption("Dataset: UCI Student Performance — Mathematics")
    st.caption("Models: Linear Regression and KNN")

@st.cache_data(show_spinner=False)
def load_uci_dataset():
    cache_dir = Path(__file__).parent / "dataset"
    cache_dir.mkdir(exist_ok=True)
    zip_path = cache_dir / "student-performance.zip"
    csv_path = cache_dir / "student-mat.csv"
    if not csv_path.exists():
        urllib.request.urlretrieve(DATA_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(cache_dir)
    return pd.read_csv(csv_path, sep=";")

def read_uploaded_csv(uploaded_file):
    try:
        return pd.read_csv(uploaded_file, sep=None, engine="python")
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)

def quality_metrics(df):
    return {
        "Rows": len(df),
        "Columns": df.shape[1],
        "Missing cells": int(df.isna().sum().sum()),
        "Duplicate rows": int(df.duplicated().sum())
    }

def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

def fig_grade_distribution(df, title):
    fig, ax = plt.subplots(figsize=(8, 4))
    if "G3" in df.columns:
        pd.to_numeric(df["G3"], errors="coerce").dropna().hist(
            bins=15, edgecolor="black", ax=ax
        )
        ax.set_xlabel("Final grade (G3)")
        ax.set_ylabel("Number of students")
    else:
        numeric = df.select_dtypes(include=np.number)
        if numeric.empty:
            ax.text(.5, .5, "No numeric columns available", ha="center")
        else:
            numeric.iloc[:, 0].dropna().hist(bins=15, edgecolor="black", ax=ax)
            ax.set_xlabel(numeric.columns[0])
    ax.set_title(title)
    fig.tight_layout()
    return fig

def fig_missing(df, title):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3))
    if missing.empty:
        ax.text(.5, .5, "No missing values found", ha="center", va="center")
        ax.set_axis_off()
    else:
        missing.plot(kind="bar", ax=ax)
        ax.set_ylabel("Missing values")
    ax.set_title(title)
    fig.tight_layout()
    return fig

def run_models(df, target):
    if target not in df.columns:
        raise ValueError("Selected target column does not exist.")
    work = df.dropna(subset=[target]).copy()
    y_raw = work[target]
    X = work.drop(columns=[target])

    if X.empty:
        raise ValueError("No feature columns remain after selecting the target.")

    # Regression target must be numeric.
    y_reg = pd.to_numeric(y_raw, errors="coerce")
    reg_mask = y_reg.notna()
    X_reg, y_reg = X.loc[reg_mask], y_reg.loc[reg_mask]
    if len(X_reg) < 10:
        raise ValueError("Not enough numeric target rows for modeling.")

    X_train, X_test, y_train, y_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    reg = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", LinearRegression())
    ])
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    reg_metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mean_squared_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R²": r2_score(y_test, pred)
    }

    # Classification categories are based on numeric target values.
    cls_mask = y_reg.notna()
    X_cls = X.loc[cls_mask].copy()
    vals = y_reg.loc[cls_mask]
    if vals.nunique() < 2:
        raise ValueError("Target needs at least two distinct values for KNN classification.")
    if vals.min() >= 0 and vals.max() <= 20:
        y_cls = pd.cut(vals, bins=[-0.001, 9, 14, 20.001],
                       labels=["Low", "Medium", "High"], include_lowest=True)
    else:
        y_cls = pd.qcut(vals, q=min(3, vals.nunique()),
                        labels=["Low", "Medium", "High"][:min(3, vals.nunique())],
                        duplicates="drop")
    valid = y_cls.notna()
    X_cls, y_cls = X_cls.loc[valid], y_cls.loc[valid]
    counts = y_cls.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Not enough examples in each target category for stratified KNN.")
    Xtr, Xte, ytr, yte = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )
    knn = Pipeline([
        ("preprocessor", make_preprocessor(Xtr)),
        ("model", KNeighborsClassifier(n_neighbors=min(5, len(Xtr))))
    ])
    knn.fit(Xtr, ytr)
    cls_pred = knn.predict(Xte)
    cls_metrics = {
        "Accuracy": accuracy_score(yte, cls_pred),
        "Precision (weighted)": precision_score(yte, cls_pred, average="weighted", zero_division=0),
        "Recall (weighted)": recall_score(yte, cls_pred, average="weighted", zero_division=0),
        "F1 (weighted)": f1_score(yte, cls_pred, average="weighted", zero_division=0)
    }
    return reg_metrics, (y_test, pred), cls_metrics, (yte, cls_pred), classification_report(yte, cls_pred, zero_division=0)

st.subheader("1. Load Dataset")
source = st.radio(
    "Choose data source",
    ["Use UCI Student Performance dataset", "Upload my own CSV file"],
    horizontal=True
)
uploaded = None
if source == "Upload my own CSV file":
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df_original = read_uploaded_csv(uploaded)
            st.session_state["source_df"] = df_original
        except Exception as exc:
            st.error(f"Could not read the CSV file: {exc}")
            st.stop()
    elif "source_df" in st.session_state:
        df_original = st.session_state["source_df"]
    else:
        st.info("Upload a CSV file to continue.")
        st.stop()
else:
    if st.button("Load UCI Dataset", type="primary"):
        try:
            with st.spinner("Downloading and loading dataset..."):
                st.session_state["source_df"] = load_uci_dataset()
        except Exception as exc:
            st.error(f"Dataset download failed. Check your internet connection. Details: {exc}")
    if "source_df" not in st.session_state:
        st.info("Click **Load UCI Dataset** to download the official dataset.")
        st.stop()
    df_original = st.session_state["source_df"]

st.success("Dataset loaded successfully.")
c1, c2, c3, c4 = st.columns(4)
for col, (label, value) in zip([c1, c2, c3, c4], quality_metrics(df_original).items()):
    col.metric(label, value)

with st.expander("Preview original dataset", expanded=True):
    st.dataframe(df_original.head(20), use_container_width=True)
    st.caption(f"Dataset shape: {df_original.shape[0]} rows × {df_original.shape[1]} columns")

st.divider()
st.subheader("2. Visualization Before Cleaning")
left, right = st.columns(2)
with left:
    st.pyplot(fig_grade_distribution(df_original, "Distribution Before Cleaning"))
with right:
    st.pyplot(fig_missing(df_original, "Missing Values Before Cleaning"))
st.dataframe(
    pd.DataFrame({
        "Data type": df_original.dtypes.astype(str),
        "Missing values": df_original.isna().sum(),
        "Missing %": (df_original.isna().mean() * 100).round(2),
        "Unique values": df_original.nunique()
    }),
    use_container_width=True
)

st.divider()
st.subheader("3. Data Cleaning")
st.write("The app removes exact duplicate rows. Missing values are kept here and imputed later inside the training pipeline, preventing information leakage.")
df_clean = df_original.drop_duplicates().reset_index(drop=True)
clean_a, clean_b, clean_c = st.columns(3)
clean_a.metric("Rows before", len(df_original))
clean_b.metric("Rows after", len(df_clean))
clean_c.metric("Duplicates removed", len(df_original) - len(df_clean))
st.session_state["clean_df"] = df_clean

st.divider()
st.subheader("4. Visualization After Cleaning")
left, right = st.columns(2)
with left:
    st.pyplot(fig_grade_distribution(df_clean, "Distribution After Cleaning"))
with right:
    st.pyplot(fig_missing(df_clean, "Missing Values After Cleaning"))
if "G3" in df_original.columns and "G3" in df_clean.columns:
    fig, ax = plt.subplots(figsize=(9, 4))
    pd.to_numeric(df_original["G3"], errors="coerce").dropna().hist(
        bins=15, alpha=0.55, label="Before", ax=ax
    )
    pd.to_numeric(df_clean["G3"], errors="coerce").dropna().hist(
        bins=15, alpha=0.55, label="After", ax=ax
    )
    ax.set_title("Before vs After Cleaning")
    ax.set_xlabel("Final grade (G3)")
    ax.set_ylabel("Number of students")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
else:
    st.info("A G3 column was not found, so the grade-specific comparison is skipped.")

st.divider()
st.subheader("5. Data Preprocessing")
st.markdown("""
- **Missing values:** median imputation for numeric columns and most-frequent imputation for categorical columns.
- **Encoding:** One-Hot Encoding for categorical columns.
- **Scaling:** StandardScaler for numeric columns.
- **Join:** Not required for the selected UCI dataset because it is supplied as one table.
""")
st.info("Preprocessing is fitted only on the training split as part of each model pipeline.")

st.divider()
st.subheader("6. Machine Learning Models")
target_default = "G3" if "G3" in df_clean.columns else df_clean.columns[-1]
target = st.selectbox("Select target column", options=list(df_clean.columns), index=list(df_clean.columns).index(target_default))
if st.button("Train Linear Regression & KNN", type="primary"):
    try:
        with st.spinner("Training models and evaluating results..."):
            results = run_models(df_clean, target)
            st.session_state["model_results"] = results
            st.session_state["target_col"] = target
    except Exception as exc:
        st.error(f"Model training could not be completed: {exc}")

if "model_results" in st.session_state and st.session_state.get("target_col") == target:
    reg_metrics, (actual, predicted), cls_metrics, (actual_cls, predicted_cls), report = st.session_state["model_results"]
    st.markdown("#### Linear Regression — Regression Metrics")
    cols = st.columns(len(reg_metrics))
    for col, (name, value) in zip(cols, reg_metrics.items()):
        col.metric(name, f"{value:.4f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(actual, predicted, alpha=0.7)
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual values")
    ax.set_ylabel("Predicted values")
    ax.set_title("Linear Regression: Actual vs Predicted")
    fig.tight_layout()
    st.pyplot(fig)

    st.markdown("#### KNN — Classification Metrics")
    cols = st.columns(len(cls_metrics))
    for col, (name, value) in zip(cols, cls_metrics.items()):
        col.metric(name, f"{value:.4f}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay.from_predictions(actual_cls, predicted_cls, ax=ax)
    ax.set_title("KNN Confusion Matrix")
    fig.tight_layout()
    st.pyplot(fig)
    with st.expander("Classification Report"):
        st.text(report)

st.divider()
st.subheader("7. Download Project Results")
csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download cleaned dataset (CSV)",
    data=csv_bytes,
    file_name="student-performance-cleaned.csv",
    mime="text/csv"
)
st.caption("Note: The dataset's actual quality issues are reported as found. The app does not invent missing or duplicated values.")
