from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_sim.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class FraudBenchmark:
    lgbm_pipeline: Pipeline
    iso_pipeline: Pipeline
    test_df: pd.DataFrame
    lgbm_pr_auc: float
    lgbm_roc_auc: float
    iso_pr_auc: float
    iso_roc_auc: float
    lgbm_latency_ms: float
    iso_latency_ms: float
    pr_curve_df: pd.DataFrame
    feature_importance_df: pd.DataFrame


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def train_and_benchmark(
    featured_df: pd.DataFrame,
    train_frac: float = 0.70,
    seed: int = 42,
) -> FraudBenchmark:
    """Train LightGBM and IsolationForest on a strict chronological split."""
    ordered = featured_df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(ordered) * train_frac)

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    x_train = train_df[ALL_FEATURES]
    y_train = train_df["is_fraud"].to_numpy()
    x_test = test_df[ALL_FEATURES]
    y_test = test_df["is_fraud"].to_numpy()

    fraud_rate = max(float(y_train.mean()), 0.005)

    lgbm_pipeline = Pipeline(
        [
            ("prep", _build_preprocessor()),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=140,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=seed,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgbm_pipeline.fit(x_train, y_train)

    iso_pipeline = Pipeline(
        [
            ("prep", _build_preprocessor()),
            (
                "iso",
                IsolationForest(
                    n_estimators=120,
                    contamination=min(fraud_rate, 0.15),
                    random_state=seed,
                ),
            ),
        ]
    )
    iso_pipeline.fit(x_train)

    t0 = time.perf_counter()
    lgbm_scores = lgbm_pipeline.predict_proba(x_test)[:, 1]
    lgbm_latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(x_test), 1)

    t1 = time.perf_counter()
    # Negate decision_function so higher score = more anomalous
    raw_iso = -iso_pipeline.decision_function(x_test)
    iso_scores = (raw_iso - raw_iso.min()) / max(float(raw_iso.max() - raw_iso.min()), 1e-9)
    iso_latency_ms = ((time.perf_counter() - t1) * 1000.0) / max(len(x_test), 1)

    scored = test_df.copy()
    scored["lgbm_score"] = np.round(lgbm_scores, 4)
    scored["iso_score"] = np.round(iso_scores, 4)

    lgbm_pr = float(average_precision_score(y_test, lgbm_scores))
    lgbm_roc = float(roc_auc_score(y_test, lgbm_scores))
    iso_pr = float(average_precision_score(y_test, iso_scores))
    iso_roc = float(roc_auc_score(y_test, iso_scores))

    p_lgb, r_lgb, _ = precision_recall_curve(y_test, lgbm_scores)
    p_iso, r_iso, _ = precision_recall_curve(y_test, iso_scores)

    pr_curve_df = pd.concat(
        [
            pd.DataFrame({"recall": r_lgb, "precision": p_lgb, "model": "LightGBM (Supervised)"}),
            pd.DataFrame({"recall": r_iso, "precision": p_iso, "model": "IsolationForest (Unsupervised)"}),
        ],
        ignore_index=True,
    )

    prep = lgbm_pipeline.named_steps["prep"]
    clf = lgbm_pipeline.named_steps["clf"]
    clean_names = [n.split("__", maxsplit=1)[-1] for n in prep.get_feature_names_out()]
    feat_imp = pd.DataFrame(
        {"feature": clean_names, "importance": clf.feature_importances_}
    ).sort_values("importance", ascending=False).head(12)

    return FraudBenchmark(
        lgbm_pipeline=lgbm_pipeline,
        iso_pipeline=iso_pipeline,
        test_df=scored,
        lgbm_pr_auc=round(lgbm_pr, 3),
        lgbm_roc_auc=round(lgbm_roc, 3),
        iso_pr_auc=round(iso_pr, 3),
        iso_roc_auc=round(iso_roc, 3),
        lgbm_latency_ms=round(lgbm_latency_ms, 4),
        iso_latency_ms=round(iso_latency_ms, 4),
        pr_curve_df=pr_curve_df,
        feature_importance_df=feat_imp,
    )


def evaluate_at_threshold(test_df: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Compute alert volume, precision, recall, and false-alarm rate at a given score cutoff."""
    y_true = test_df["is_fraud"].to_numpy()
    y_pred = (test_df["lgbm_score"].to_numpy() >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return {
        "flagged_alerts": tp + fp,
        "fraud_caught": tp,
        "missed_fraud": fn,
        "false_alarms": fp,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "false_positive_rate": round(fpr, 4),
    }


def compute_cost_savings_curve(
    test_df: pd.DataFrame,
    avg_fraud_loss: float = 420.0,
    review_cost: float = 12.0,
) -> tuple[pd.DataFrame, float]:
    """Sweep alert thresholds and find the net-savings-maximizing cutoff."""
    rows: list[dict[str, float]] = []
    for raw_t in np.arange(0.05, 0.96, 0.05):
        t = round(float(raw_t), 2)
        m = evaluate_at_threshold(test_df, t)
        prevented = m["fraud_caught"] * avg_fraud_loss
        review_spend = m["flagged_alerts"] * review_cost
        net_savings = prevented - review_spend
        rows.append(
            {
                "threshold": t,
                "net_savings": round(net_savings, 2),
                "prevented_loss": round(prevented, 2),
                "review_spend": round(review_spend, 2),
                "flagged_alerts": float(m["flagged_alerts"]),
                "recall": m["recall"],
                "precision": m["precision"],
            }
        )

    savings_df = pd.DataFrame(rows)
    best_idx = int(savings_df["net_savings"].idxmax())
    optimal_threshold = float(savings_df.loc[best_idx, "threshold"])
    return savings_df, optimal_threshold


def score_single_transaction(
    bench: FraudBenchmark,
    tx_features: dict[str, object],
) -> dict[str, float]:
    """Score a single transaction in real time and measure inference latency (ms)."""
    row_df = pd.DataFrame([tx_features])[ALL_FEATURES]

    t0 = time.perf_counter()
    lgbm_prob = float(bench.lgbm_pipeline.predict_proba(row_df)[0, 1])
    raw_iso = float(-bench.iso_pipeline.decision_function(row_df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Normalize raw IsolationForest score roughly into [0, 1] for display
    iso_norm = float(np.clip((raw_iso + 0.25) / 0.50, 0.0, 1.0))
    return {
        "lgbm_score": round(lgbm_prob, 4),
        "iso_score": round(iso_norm, 4),
        "latency_ms": round(latency_ms, 3),
    }
