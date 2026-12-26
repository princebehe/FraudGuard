from __future__ import annotations

import pandas as pd

from fraud_sim.data import generate_transaction_stream, prepare_custom_transactions
from fraud_sim.features import engineer_temporal_features
from fraud_sim.model import (
    compute_cost_savings_curve,
    evaluate_at_threshold,
    score_single_transaction,
    train_and_benchmark,
)


def test_temporal_features_are_strictly_causal() -> None:
    df = pd.DataFrame(
        {
            "tx_id": ["T1", "T2", "T3"],
            "timestamp": pd.to_datetime(
                ["2026-11-01 10:00:00Z", "2026-11-01 10:20:00Z", "2026-11-01 12:00:00Z"]
            ),
            "user_id": ["U1", "U1", "U1"],
            "amount": [20.0, 40.0, 5000.0],
            "merchant_category": ["grocery", "dining", "crypto_exchange"],
            "channel": ["chip", "online", "wire"],
            "is_international": [0, 0, 1],
            "distance_from_home_km": [2.0, 5.0, 2000.0],
            "is_fraud": [0, 0, 1],
        }
    )
    feat_a = engineer_temporal_features(df)

    # Mutate future transaction T3 amount dramatically; T1 and T2 prior avg must not change
    df_future_changed = df.copy()
    df_future_changed.loc[2, "amount"] = 99999.0
    feat_b = engineer_temporal_features(df_future_changed)

    assert feat_a.loc[1, "user_prior_avg_amount"] == feat_b.loc[1, "user_prior_avg_amount"]
    assert feat_a.loc[1, "tx_last_1h"] == 1
    assert feat_a.loc[2, "tx_last_1h"] == 0


def test_fraud_benchmark_pr_auc_and_latency() -> None:
    raw = generate_transaction_stream(n_transactions=2500, base_fraud_rate=0.03, seed=42)
    featured = engineer_temporal_features(raw)
    bench = train_and_benchmark(featured, seed=42)

    assert bench.lgbm_pr_auc > bench.iso_pr_auc
    assert bench.lgbm_latency_ms >= 0.0
    metrics = evaluate_at_threshold(bench.test_df, threshold=0.5)
    assert metrics["flagged_alerts"] >= 0

    savings_df, opt_t = compute_cost_savings_curve(bench.test_df, avg_fraud_loss=420.0, review_cost=12.0)
    assert not savings_df.empty
    assert 0.05 <= opt_t <= 0.95

    single = score_single_transaction(
        bench,
        {
            "amount": 1850.0,
            "distance_from_home_km": 1200.0,
            "is_international": 1,
            "hour_of_day": 2,
            "is_night": 1,
            "user_prior_tx_count": 5,
            "user_prior_avg_amount": 55.0,
            "amount_to_user_avg": 33.6,
            "tx_last_1h": 4,
            "merchant_category": "crypto_exchange",
            "channel": "online",
        },
    )
    assert 0.0 <= single["lgbm_score"] <= 1.0
    assert single["latency_ms"] >= 0.0


def test_custom_transaction_csv_preparation() -> None:
    sample = generate_transaction_stream(n_transactions=250, base_fraud_rate=0.05, seed=7)
    minimal = sample[["timestamp", "user_id", "amount", "is_fraud"]].rename(
        columns={"timestamp": "ts", "user_id": "acct", "amount": "amt", "is_fraud": "label"}
    )
    clean = prepare_custom_transactions(
        minimal, timestamp_col="ts", user_col="acct", amount_col="amt", fraud_col="label"
    )
    featured = engineer_temporal_features(clean)
    bench = train_and_benchmark(featured, seed=7)
    assert len(bench.test_df) > 0
