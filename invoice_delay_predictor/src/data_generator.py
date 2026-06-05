"""
Generate realistic synthetic B2B invoice data.
Real-world patterns: seasonal payment behavior, industry-specific delays,
customer payment history effects, invoice size effects.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)


INDUSTRIES = ["Manufacturing", "Retail", "Construction", "Healthcare", "Technology", "Logistics"]
PAYMENT_TERMS = [15, 30, 45, 60, 90]  # Net days
REGIONS = ["North", "South", "East", "West", "Central"]

# Industry-specific delay tendencies (mean extra days beyond due date)
INDUSTRY_DELAY = {
    "Manufacturing": 8,
    "Retail": 5,
    "Construction": 18,
    "Healthcare": 3,
    "Technology": 2,
    "Logistics": 7,
}

# Customer reliability tiers
CUSTOMER_TIERS = {
    "A": {"delay_mean": -5, "delay_std": 3},   # Often pays early
    "B": {"delay_mean": 3,  "delay_std": 8},   # Slightly late
    "C": {"delay_mean": 15, "delay_std": 12},  # Frequently late
    "D": {"delay_mean": 35, "delay_std": 20},  # Chronic late payer
}


def generate_customers(n_customers: int = 200) -> pd.DataFrame:
    tiers = np.random.choice(["A", "B", "C", "D"], n_customers, p=[0.25, 0.40, 0.25, 0.10])
    industries = np.random.choice(INDUSTRIES, n_customers)
    regions = np.random.choice(REGIONS, n_customers)
    credit_scores = np.clip(
        np.where(
            np.isin(tiers, ["A"]), np.random.normal(780, 20, n_customers),
            np.where(np.isin(tiers, ["B"]), np.random.normal(700, 30, n_customers),
            np.where(np.isin(tiers, ["C"]), np.random.normal(620, 40, n_customers),
                     np.random.normal(540, 50, n_customers)))
        ), 300, 850
    ).astype(int)

    return pd.DataFrame({
        "customer_id": [f"CUST_{i:04d}" for i in range(n_customers)],
        "industry": industries,
        "region": regions,
        "tier": tiers,
        "credit_score": credit_scores,
        "years_as_customer": np.random.randint(1, 20, n_customers),
        "preferred_payment_terms": np.random.choice(PAYMENT_TERMS, n_customers),
    })


def generate_invoices(customers: pd.DataFrame, n_invoices: int = 8000) -> pd.DataFrame:
    start_date = datetime(2021, 1, 1)
    end_date = datetime(2024, 6, 30)
    date_range = (end_date - start_date).days

    invoice_dates = [start_date + timedelta(days=int(d)) for d in np.random.randint(0, date_range, n_invoices)]
    customer_ids = np.random.choice(customers["customer_id"], n_invoices)

    records = []
    for i, (inv_date, cust_id) in enumerate(zip(invoice_dates, customer_ids)):
        cust = customers[customers["customer_id"] == cust_id].iloc[0]
        tier_params = CUSTOMER_TIERS[cust["tier"]]
        industry_delay = INDUSTRY_DELAY[cust["industry"]]

        payment_terms = cust["preferred_payment_terms"]
        due_date = inv_date + timedelta(days=int(payment_terms))

        # Actual delay: customer tier + industry + seasonal + amount effect + noise
        month = inv_date.month
        seasonal_factor = 5 if month in [11, 12, 1] else (-3 if month in [6, 7] else 0)

        amount = np.random.lognormal(mean=9.5, sigma=1.2)  # ~$13k median
        amount_penalty = max(0, (amount - 50000) / 10000)  # Large invoices paid later

        base_delay = (
            tier_params["delay_mean"]
            + np.random.normal(0, tier_params["delay_std"])
            + industry_delay * 0.3
            + seasonal_factor
            + amount_penalty
        )
        actual_delay_days = int(np.round(base_delay))

        actual_payment_date = due_date + timedelta(days=actual_delay_days)

        # Delay bucket (target variable)
        if actual_delay_days <= 0:
            delay_bucket = "on_time_or_early"
        elif actual_delay_days <= 15:
            delay_bucket = "1_15_days"
        elif actual_delay_days <= 30:
            delay_bucket = "16_30_days"
        elif actual_delay_days <= 60:
            delay_bucket = "31_60_days"
        else:
            delay_bucket = "60_plus_days"

        records.append({
            "invoice_id": f"INV_{i:06d}",
            "customer_id": cust_id,
            "invoice_date": inv_date,
            "due_date": due_date,
            "actual_payment_date": actual_payment_date,
            "payment_terms_days": payment_terms,
            "amount_usd": round(amount, 2),
            "actual_delay_days": actual_delay_days,
            "delay_bucket": delay_bucket,
            "industry": cust["industry"],
            "region": cust["region"],
            "customer_tier": cust["tier"],
            "credit_score": cust["credit_score"],
            "years_as_customer": cust["years_as_customer"],
        })

    df = pd.DataFrame(records).sort_values("invoice_date").reset_index(drop=True)
    return df


def build_customer_history_features(invoices: pd.DataFrame) -> pd.DataFrame:
    """For each invoice, compute rolling payment behavior of that customer up to (not including) that invoice."""
    invoices = invoices.sort_values("invoice_date").copy()
    history_features = []

    for idx, row in invoices.iterrows():
        past = invoices[
            (invoices["customer_id"] == row["customer_id"]) &
            (invoices["invoice_date"] < row["invoice_date"])
        ]
        if len(past) == 0:
            history_features.append({
                "invoice_id": row["invoice_id"],
                "hist_mean_delay": np.nan,
                "hist_std_delay": np.nan,
                "hist_late_rate": np.nan,
                "hist_invoice_count": 0,
                "hist_avg_amount": np.nan,
            })
        else:
            last_12 = past.tail(12)
            history_features.append({
                "invoice_id": row["invoice_id"],
                "hist_mean_delay": last_12["actual_delay_days"].mean(),
                "hist_std_delay": last_12["actual_delay_days"].std(),
                "hist_late_rate": (last_12["actual_delay_days"] > 0).mean(),
                "hist_invoice_count": len(past),
                "hist_avg_amount": last_12["amount_usd"].mean(),
            })

    return pd.DataFrame(history_features)


if __name__ == "__main__":
    print("Generating customer profiles...")
    customers = generate_customers(200)

    print("Generating invoices...")
    invoices = generate_invoices(customers, 8000)

    print("Building customer history features (this takes ~1 min)...")
    history = build_customer_history_features(invoices)

    dataset = invoices.merge(history, on="invoice_id")
    dataset.to_csv("data/invoices.csv", index=False)
    customers.to_csv("data/customers.csv", index=False)

    print(f"Done. Dataset: {dataset.shape}")
    print(dataset["delay_bucket"].value_counts(normalize=True).round(3))
