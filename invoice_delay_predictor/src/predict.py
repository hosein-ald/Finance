"""
Inference module — score new invoices and explain predictions.
Usage:
    python src/predict.py --invoice_id INV_000042
    python src/predict.py --batch data/new_invoices.csv
"""
import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from features import get_feature_matrix, LABEL_ORDER

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_model():
    artifact = joblib.load(os.path.join(OUTPUT_DIR, "model.pkl"))
    return artifact["model"], artifact["encoders"], artifact["feature_cols"]


def predict_invoices(df: pd.DataFrame) -> pd.DataFrame:
    model, encoders, feature_cols = load_model()
    X, _, _ = get_feature_matrix(df, encoders=encoders, fit=False)

    proba = model.predict_proba(X)
    pred_class = model.predict(X)

    result = df[["invoice_id", "customer_id", "amount_usd", "payment_terms_days", "due_date"]].copy()
    result["predicted_delay_bucket"] = [LABEL_ORDER[c] for c in pred_class]

    for i, label in enumerate(LABEL_ORDER):
        result[f"prob_{label}"] = proba[:, i].round(3)

    # Expected delay in days (midpoint of each bucket)
    bucket_midpoints = {"on_time_or_early": -5, "1_15_days": 8,
                        "16_30_days": 23, "31_60_days": 45, "60_plus_days": 75}
    result["expected_delay_days"] = [
        sum(proba[i, j] * bucket_midpoints[LABEL_ORDER[j]] for j in range(5))
        for i in range(len(proba))
    ]
    result["expected_delay_days"] = result["expected_delay_days"].round(1)

    # Risk flag
    high_risk_prob = proba[:, 3] + proba[:, 4]  # 31-60 + 60+
    result["high_risk_flag"] = high_risk_prob > 0.40

    return result


def explain_single(invoice_id: str, df: pd.DataFrame):
    model, encoders, feature_cols = load_model()
    row = df[df["invoice_id"] == invoice_id]
    if len(row) == 0:
        print(f"Invoice {invoice_id} not found.")
        return

    X, _, _ = get_feature_matrix(row, encoders=encoders, fit=False)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    pred_class = model.predict(X)[0]
    pred_label = LABEL_ORDER[pred_class]
    print(f"\nInvoice: {invoice_id}")
    print(f"Predicted delay bucket: {pred_label}")

    sv = shap_values[pred_class] if isinstance(shap_values, list) else shap_values
    contributions = pd.Series(sv[0], index=feature_cols).sort_values(key=abs, ascending=False).head(8)
    print("\nTop feature contributions (SHAP):")
    for feat, val in contributions.items():
        direction = "▲ increases delay" if val > 0 else "▼ reduces delay"
        print(f"  {feat:35s}: {val:+.4f}  {direction}")


def main():
    parser = argparse.ArgumentParser(description="Invoice delay predictor — inference")
    parser.add_argument("--invoice_id", type=str, help="Score and explain a single invoice")
    parser.add_argument("--batch", type=str, help="Score a CSV of invoices")
    parser.add_argument("--top_n", type=int, default=20, help="Show top N high-risk invoices")
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(DATA_DIR, "invoices.csv"),
                     parse_dates=["invoice_date", "due_date", "actual_payment_date"])

    if args.invoice_id:
        explain_single(args.invoice_id, df)
    else:
        src = pd.read_csv(args.batch, parse_dates=["invoice_date", "due_date"]) if args.batch else df.tail(500)
        results = predict_invoices(src)
        high_risk = results[results["high_risk_flag"]].sort_values("expected_delay_days", ascending=False)
        print(f"\nHigh-risk invoices (top {args.top_n}):")
        print(high_risk.head(args.top_n).to_string(index=False))
        out_path = os.path.join(OUTPUT_DIR, "predictions.csv")
        results.to_csv(out_path, index=False)
        print(f"\nAll predictions saved to {out_path}")


if __name__ == "__main__":
    main()
