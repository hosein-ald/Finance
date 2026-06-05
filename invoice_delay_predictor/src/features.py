"""
Feature engineering for invoice delay prediction.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


CATEGORICAL_COLS = ["industry", "region", "customer_tier"]
NUMERIC_COLS = [
    "payment_terms_days", "amount_usd", "credit_score", "years_as_customer",
    "hist_mean_delay", "hist_std_delay", "hist_late_rate",
    "hist_invoice_count", "hist_avg_amount",
    "invoice_month", "invoice_quarter", "invoice_dow",
    "amount_log", "amount_per_credit_score", "is_large_invoice",
    "is_new_customer", "terms_x_hist_delay",
]

LABEL_ORDER = ["on_time_or_early", "1_15_days", "16_30_days", "31_60_days", "60_plus_days"]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["invoice_month"] = df["invoice_date"].dt.month
    df["invoice_quarter"] = df["invoice_date"].dt.quarter
    df["invoice_dow"] = df["invoice_date"].dt.dayofweek  # 0=Monday
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount_usd"])
    df["amount_per_credit_score"] = df["amount_usd"] / (df["credit_score"] + 1)
    df["is_large_invoice"] = (df["amount_usd"] > 50_000).astype(int)
    df["is_new_customer"] = (df["hist_invoice_count"] == 0).astype(int)
    df["terms_x_hist_delay"] = df["payment_terms_days"] * df["hist_mean_delay"].fillna(0)
    return df


def encode_categoricals(df: pd.DataFrame, encoders: dict = None, fit: bool = True) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    if encoders is None:
        encoders = {}
    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col + "_enc"] = le.transform(df[col].astype(str))
    return df, encoders


def get_feature_matrix(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    df = add_temporal_features(df)
    df = add_engineered_features(df)
    df, encoders = encode_categoricals(df, encoders, fit)

    feature_cols = NUMERIC_COLS + [c + "_enc" for c in CATEGORICAL_COLS]
    X = df[feature_cols].copy()

    # Fill history NaNs with neutral values for new customers
    X["hist_mean_delay"] = X["hist_mean_delay"].fillna(0)
    X["hist_std_delay"] = X["hist_std_delay"].fillna(0)
    X["hist_late_rate"] = X["hist_late_rate"].fillna(0.5)
    X["hist_avg_amount"] = X["hist_avg_amount"].fillna(X["hist_avg_amount"].median())

    return X, encoders, feature_cols
