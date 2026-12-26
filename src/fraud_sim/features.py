from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "amount",
    "distance_from_home_km",
    "is_international",
    "hour_of_day",
    "is_night",
    "user_prior_tx_count",
    "user_prior_avg_amount",
    "amount_to_user_avg",
    "tx_last_1h",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal, leak-free rolling & expanding features per user."""
    ordered = df.sort_values("timestamp").copy()
    ordered["hour_of_day"] = ordered["timestamp"].dt.hour
    ordered["is_night"] = ordered["hour_of_day"].isin([0, 1, 2, 3, 4, 5]).astype(int)

    # Expanding prior count & prior average amount (shifted by 1 so current tx never leaks)
    grouped = ordered.groupby("user_id", sort=False)
    prior_count = grouped.cumcount()
    cum_sum = grouped["amount"].cumsum() - ordered["amount"]
    prior_avg = np.where(prior_count > 0, cum_sum / np.maximum(prior_count, 1), ordered["amount"].median())

    ordered["user_prior_tx_count"] = prior_count.astype(int)
    ordered["user_prior_avg_amount"] = np.round(prior_avg, 2)
    ordered["amount_to_user_avg"] = np.round(
        ordered["amount"] / np.maximum(ordered["user_prior_avg_amount"], 1.0), 3
    )

    # Strict causal 1-hour transaction velocity per user (excluding current tx)
    tx_last_1h = np.zeros(len(ordered), dtype=int)
    ts_sec = (
        ordered["timestamp"] - pd.Timestamp("1970-01-01", tz="UTC")
    ).dt.total_seconds().to_numpy()
    one_hour_sec = 3600.0

    for idxs in grouped.groups.values():
        pos_list = list(idxs)
        left = 0
        for right_i, row_idx in enumerate(pos_list):
            t_curr = ts_sec[row_idx]
            while left < right_i and (t_curr - ts_sec[pos_list[left]]) > one_hour_sec:
                left += 1
            tx_last_1h[row_idx] = right_i - left

    ordered["tx_last_1h"] = tx_last_1h
    return ordered.reset_index(drop=True)
