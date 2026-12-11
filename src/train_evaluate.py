"""
Trains and compares six ML classifiers on the windowed MQTT traffic-feature
dataset produced by feature_engineering.py, to detect DoS (publish-flood)
behaviour vs. normal NodeMCU telemetry.

Models: Logistic Regression, Random Forest, SVM (RBF), Gradient Boosting,
K-Nearest Neighbors, Decision Tree.

Evaluation strategy
--------------------
The dataset's windows overlap in time (50% hop) *within* a run, so a plain
random train/test split would leak near-duplicate windows across the split
and inflate scores. Instead:
  1. Primary evaluation: Leave-One-Run-Out cross-validation (GroupKFold on
     run_id) -- every model is tested only on runs it never trained on.
     This is the number reported as each model's accuracy/precision/
     recall/F1/ROC-AUC in the comparison table.
  2. A single held-out split (last run reserved as test) is additionally
     used to produce confusion matrices and ROC curves for the report.

Outputs (under results/):
  metrics_table.csv / metrics_table.md     - comparison table
  bar_comparison.png                        - grouped bar chart of metrics
  roc_curves.png                            - ROC curves, held-out test run
  confusion_matrices.png                    - 2x3 grid, held-out test run
  training_time.png                         - fit time per model
"""
from __future__ import annotations

import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "packet_rate",
    "byte_rate",
    "mean_payload_bytes",
    "std_payload_bytes",
    "mean_iat",
    "std_iat",
    "min_iat",
    "n_unique_sources",
    "topic_entropy",
    "burst_fraction",
]
TARGET = "label"
RANDOM_STATE = 42

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")


def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [("scaler", "passthrough"), ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE))]
        ),
        "SVM (RBF)": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))]
        ),
        "Gradient Boosting": Pipeline(
            [("scaler", "passthrough"), ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))]
        ),
        "KNN": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
        "Decision Tree": Pipeline(
            [("scaler", "passthrough"), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]
        ),
    }


def leave_one_run_out_cv(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].values
    y = df[TARGET].values
    groups = df["run_id"].values
    gkf = GroupKFold(n_splits=df["run_id"].nunique())

    rows = []
    for name, template in build_models().items():
        accs, precs, recs, f1s, aucs, fit_times = [], [], [], [], [], []
        for train_idx, test_idx in gkf.split(X, y, groups):
            model = build_models()[name]  # fresh, unfitted clone per fold
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            fit_times.append(time.perf_counter() - t0)

            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            accs.append(accuracy_score(y_test, y_pred))
            precs.append(precision_score(y_test, y_pred, zero_division=0))
            recs.append(recall_score(y_test, y_pred, zero_division=0))
            f1s.append(f1_score(y_test, y_pred, zero_division=0))
            # guard against a fold with only one class present in y_test
            aucs.append(roc_auc_score(y_test, y_proba) if len(set(y_test)) > 1 else float("nan"))

        rows.append(
            {
                "Model": name,
                "Accuracy": np.mean(accs),
                "Precision": np.mean(precs),
                "Recall": np.mean(recs),
                "F1": np.mean(f1s),
                "ROC_AUC": np.nanmean(aucs),
                "Accuracy_std": np.std(accs),
                "F1_std": np.std(f1s),
                "Mean_fit_time_s": np.mean(fit_times),
            }
        )
        print(f"{name:22s} acc={np.mean(accs):.3f}  f1={np.mean(f1s):.3f}  "
              f"auc={np.nanmean(aucs):.3f}  fit={np.mean(fit_times)*1000:.1f}ms")

    return pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)


def held_out_split_artifacts(df: pd.DataFrame, out_dir: str) -> None:
    """Fit on all runs but the last, test on the last run; make ROC + confusion plots."""
    test_run = df["run_id"].max()
    train_df = df[df["run_id"] != test_run]
    test_df = df[df["run_id"] == test_run]

    X_train, y_train = train_df[FEATURES].values, train_df[TARGET].values
    X_test, y_test = test_df[FEATURES].values, test_df[TARGET].values

    models = build_models()
    fig_roc, ax_roc = plt.subplots(figsize=(6, 6))
    fig_cm, axes_cm = plt.subplots(2, 3, figsize=(15, 9))
    axes_cm = axes_cm.ravel()

    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=ax_roc)

        y_pred = model.predict(X_test)
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, ax=axes_cm[i], display_labels=["Normal", "Attack"], colorbar=False
        )
        axes_cm[i].set_title(name)

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax_roc.set_title(f"ROC curves (held-out test run {test_run})")
    ax_roc.legend(loc="lower right", fontsize=8)
    fig_roc.tight_layout()
    fig_roc.savefig(f"{out_dir}/roc_curves.png", dpi=150)

    fig_cm.suptitle(f"Confusion matrices (held-out test run {test_run})")
    fig_cm.tight_layout()
    fig_cm.savefig(f"{out_dir}/confusion_matrices.png", dpi=150)
    plt.close("all")


def make_bar_chart(metrics_df: pd.DataFrame, out_dir: str) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    x = np.arange(len(metrics_df))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, metrics_df[m], width, label=m)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(metrics_df["Model"], rotation=20, ha="right")
    ax.set_ylim(0.85, 1.01)
    ax.set_ylabel("Score (zoomed to 0.85-1.0 to show differences)")
    ax.set_title("Model comparison — Leave-One-Run-Out cross-validation")
    ax.legend(loc="lower right", ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/bar_comparison.png", dpi=150)
    plt.close(fig)


def make_time_chart(metrics_df: pd.DataFrame, out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = metrics_df.sort_values("Mean_fit_time_s")
    ax.barh(ordered["Model"], ordered["Mean_fit_time_s"] * 1000)
    ax.set_xlabel("Mean training time per fold (ms)")
    ax.set_title("Training time comparison")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/training_time.png", dpi=150)
    plt.close(fig)


def main(dataset_path: str = "data/dataset.csv", out_dir: str = "results") -> None:
    df = pd.read_csv(dataset_path)
    print(f"Loaded {len(df)} windows across {df['run_id'].nunique()} runs "
          f"({df['label'].mean()*100:.1f}% attack windows)\n")

    metrics_df = leave_one_run_out_cv(df)
    metrics_df.to_csv(f"{out_dir}/metrics_table.csv", index=False)
    with open(f"{out_dir}/metrics_table.md", "w") as f:
        f.write(metrics_df.round(4).to_markdown(index=False))

    make_bar_chart(metrics_df, out_dir)
    make_time_chart(metrics_df, out_dir)
    held_out_split_artifacts(df, out_dir)

    print(f"\nBest model by F1 (LORO-CV): {metrics_df.iloc[0]['Model']}")
    print(f"\nSaved comparison table and plots to {out_dir}/")


if __name__ == "__main__":
    main()
