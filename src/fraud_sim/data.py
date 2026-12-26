from __future__ import annotations

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = [
    "grocery",
    "dining",
    "electronics",
    "travel",
    "digital_goods",
    "crypto_exchange",
]
CHANNELS = ["chip", "contactless", "online", "wire"]


def generate_transaction_stream(
    n_transactions: int = 8000,
    n_users: int = 400,
    base_fraud_rate: float = 0.018,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a chronological stream of card/online transactions with realistic fraud bursts."""
    rng = np.random.default_rng(seed)

    start_ts = pd.Timestamp("2026-11-01 00:00:00", tz="UTC")
    # Inter-arrival times in seconds (~1.5 minutes average)
    deltas = rng.exponential(scale=95.0, size=n_transactions).cumsum()
    timestamps = start_ts + pd.to_timedelta(deltas, unit="s")

    user_ids = [f"USR-{1000 + i}" for i in rng.integers(0, n_users, size=n_transactions)]
    user_baseline_spend = {
        f"USR-{1000 + i}": float(rng.uniform(22.0, 140.0)) for i in range(n_users)
    }

    merchants = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_transactions,
        p=[0.30, 0.25, 0.15, 0.12, 0.12, 0.06],
    )
    channels = rng.choice(CHANNELS, size=n_transactions, p=[0.32, 0.28, 0.32, 0.08])
    is_international = rng.binomial(1, 0.08, size=n_transactions)
    distances = np.where(
        is_international == 1,
        rng.uniform(350.0, 4500.0, size=n_transactions),
        rng.exponential(scale=12.0, size=n_transactions),
    )

    amounts = np.array(
        [
            round(max(2.0, rng.lognormal(mean=np.log(user_baseline_spend[u]), sigma=0.45)), 2)
            for u in user_ids
        ]
    )

    df = pd.DataFrame(
        {
            "tx_id": [f"TX-{100000 + i}" for i in range(n_transactions)],
            "timestamp": timestamps,
            "user_id": user_ids,
            "amount": amounts,
            "merchant_category": merchants,
            "channel": channels,
            "is_international": is_international,
            "distance_from_home_km": np.round(distances, 1),
        }
    )

    # Inject realistic fraud scenarios (~base_fraud_rate)
    hours = df["timestamp"].dt.hour
    risk_logit = (
        np.log(base_fraud_rate / (1.0 - base_fraud_rate))
        - 0.6
        + 1.9 * ((df["merchant_category"].isin(["crypto_exchange", "electronics"])).astype(float))
        + 1.5 * df["is_international"].astype(float)
        + 1.2 * (df["channel"].isin(["online", "wire"])).astype(float)
        + 1.4 * ((hours <= 5).astype(float))
        + 0.008 * np.maximum(df["amount"] - 220.0, 0.0)
    )
    fraud_probs = 1.0 / (1.0 + np.exp(-risk_logit))
    df["is_fraud"] = rng.binomial(1, np.clip(fraud_probs, 0.001, 0.92))

    # Amplify amount & rapid burst on a subset of fraud cases
    fraud_idx = df.index[df["is_fraud"] == 1]
    if len(fraud_idx) > 0:
        df.loc[fraud_idx, "amount"] = np.round(
            df.loc[fraud_idx, "amount"] * rng.uniform(1.8, 4.5, size=len(fraud_idx)), 2
        )

    return df.sort_values("timestamp").reset_index(drop=True)


def prepare_custom_transactions(
    raw_df: pd.DataFrame,
    timestamp_col: str,
    user_col: str,
    amount_col: str,
    fraud_col: str,
) -> pd.DataFrame:
    """Normalize an uploaded transaction CSV into the standard FraudGuard schema."""
    required = {timestamp_col, user_col, amount_col, fraud_col}
    if len(required) < 4:
        raise ValueError("Timestamp, User ID, Amount, and Fraud label must be distinct columns.")

    df = raw_df.dropna(subset=[timestamp_col, user_col, amount_col, fraud_col]).copy()
    if len(df) < 50:
        raise ValueError("Uploaded CSV must contain at least 50 valid rows.")

    ts = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError(f"Could not parse all values in '{timestamp_col}' as timestamps.")

    fraud_vals = set(df[fraud_col].unique())
    if not fraud_vals.issubset({0, 1}):
        raise ValueError(f"Fraud column '{fraud_col}' must contain binary 0/1 values.")

    out = pd.DataFrame(
        {
            "tx_id": df["tx_id"].astype(str) if "tx_id" in df.columns else [f"TX-{i + 1}" for i in range(len(df))],
            "timestamp": ts,
            "user_id": df[user_col].astype(str),
            "amount": pd.to_numeric(df[amount_col], errors="coerce"),
            "is_fraud": df[fraud_col].astype(int),
            "merchant_category": (
                df["merchant_category"].fillna("other").astype(str)
                if "merchant_category" in df.columns
                else "other"
            ),
            "channel": (
                df["channel"].fillna("online").astype(str)
                if "channel" in df.columns
                else "online"
            ),
            "is_international": (
                pd.to_numeric(df["is_international"], errors="coerce").fillna(0).astype(int)
                if "is_international" in df.columns
                else 0
            ),
            "distance_from_home_km": (
                pd.to_numeric(df["distance_from_home_km"], errors="coerce").fillna(5.0)
                if "distance_from_home_km" in df.columns
                else 5.0
            ),
        }
    ).dropna(subset=["amount"])

    if out["is_fraud"].nunique() < 2:
        raise ValueError("Fraud column must contain both 0 (legit) and 1 (fraud) examples.")

    return out.sort_values("timestamp").reset_index(drop=True)
