"""
Train and evaluate the invoice delay prediction model.
Outputs: trained model, evaluation metrics, SHAP explainability plots.
"""
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    mean_absolute_error, accuracy_score
)
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import get_feature_matrix, LABEL_ORDER

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "invoices.csv")
    df = pd.read_csv(path, parse_dates=["invoice_date", "due_date", "actual_payment_date"])
    return df


def encode_labels(y: pd.Series) -> np.ndarray:
    mapping = {label: i for i, label in enumerate(LABEL_ORDER)}
    return y.map(mapping).values


def plot_confusion_matrix(cm, labels, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_title("Confusion Matrix — Invoice Delay Prediction", fontsize=14)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_feature_importance(model, feature_cols, path):
    importances = model.feature_importances_
    fi = pd.Series(importances, index=feature_cols).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    fi.plot(kind="barh", ax=ax, color="#2196F3")
    ax.set_title("Top 15 Feature Importances (XGBoost)", fontsize=14)
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_delay_distribution(df, path):
    counts = df["delay_bucket"].value_counts().reindex(LABEL_ORDER)
    colors = ["#4CAF50", "#FFC107", "#FF9800", "#F44336", "#9C27B0"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Invoice Delay Distribution in Dataset", fontsize=14)
    ax.set_xlabel("Delay Category")
    ax.set_ylabel("Number of Invoices")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                f"{val:,}", ha="center", va="bottom", fontsize=10)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_shap_summary(model, X_test, feature_cols, path):
    explainer = shap.TreeExplainer(model)
    sample = X_test.sample(min(500, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)

    # For multiclass, shap_values is a list; plot for the "60_plus_days" class (index 4)
    if isinstance(shap_values, list):
        sv = shap_values[4]
    else:
        sv = shap_values

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv, sample, feature_names=feature_cols,
                      plot_type="bar", show=False, max_display=15)
    plt.title("SHAP Feature Importance — Predicting 60+ Day Delays", fontsize=13)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_delay_by_industry(df, path):
    avg = df.groupby("industry")["actual_delay_days"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    avg.plot(kind="barh", ax=ax, color="#FF7043")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Average Payment Delay by Industry", fontsize=14)
    ax.set_xlabel("Average Days Late (negative = early)")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def main():
    print("=" * 55)
    print("  Invoice Payment Delay Predictor — Training")
    print("=" * 55)

    print("\n[1/6] Loading data...")
    df = load_data()
    print(f"  Loaded {len(df):,} invoices")

    print("\n[2/6] Feature engineering...")
    X, encoders, feature_cols = get_feature_matrix(df, fit=True)
    y = encode_labels(df["delay_bucket"])
    print(f"  Feature matrix: {X.shape}")

    # Chronological split — critical for time-series financial data
    split_idx = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,} (chronological split)")

    print("\n[3/6] Training XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softmax",
        num_class=5,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    print("\n[4/6] Evaluating...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)  # ordinal distance error
    print(f"  Accuracy:  {acc:.3f}")
    print(f"  Ordinal MAE (bucket distance): {mae:.3f}")
    print()
    print(classification_report(y_test, y_pred, target_names=LABEL_ORDER))

    print("\n[5/6] Saving model and artifacts...")
    joblib.dump({"model": model, "encoders": encoders, "feature_cols": feature_cols},
                os.path.join(OUTPUT_DIR, "model.pkl"))

    # Metrics CSV
    report = classification_report(y_test, y_pred, target_names=LABEL_ORDER, output_dict=True)
    pd.DataFrame(report).T.to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))

    print("\n[6/6] Generating plots...")
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, LABEL_ORDER, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_feature_importance(model, feature_cols, os.path.join(OUTPUT_DIR, "feature_importance.png"))
    plot_delay_distribution(df, os.path.join(OUTPUT_DIR, "delay_distribution.png"))
    plot_shap_summary(model, X_test, feature_cols, os.path.join(OUTPUT_DIR, "shap_summary.png"))
    plot_delay_by_industry(df, os.path.join(OUTPUT_DIR, "delay_by_industry.png"))

    print("\n✓ Training complete. All outputs saved to outputs/")
    print("=" * 55)


if __name__ == "__main__":
    main()
