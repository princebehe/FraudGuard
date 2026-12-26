from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_sim.data import (
    CHANNELS,
    MERCHANT_CATEGORIES,
    generate_transaction_stream,
    prepare_custom_transactions,
)
from fraud_sim.features import engineer_temporal_features
from fraud_sim.model import (
    FraudBenchmark,
    compute_cost_savings_curve,
    evaluate_at_threshold,
    score_single_transaction,
    train_and_benchmark,
)

st.set_page_config(
    page_title="FraudGuard — Real-Time Anomaly Simulator",
    page_icon=":material/security:",
    layout="wide",
)


@st.cache_resource
def get_benchmark(n_tx: int, fraud_rate: float) -> FraudBenchmark:
    """Generate chronological transaction stream, engineer causal features, and train models."""
    raw = generate_transaction_stream(n_transactions=n_tx, base_fraud_rate=fraud_rate, seed=42)
    featured = engineer_temporal_features(raw)
    return train_and_benchmark(featured, seed=42)


@st.cache_data(ttl=300)
def load_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse an uploaded transaction CSV file."""
    return pd.read_csv(BytesIO(raw_bytes))


with st.sidebar:
    st.markdown("## :material/security: FraudGuard")
    st.caption("Leak-free temporal fraud detection & anomaly simulator.")

    st.subheader(":material/upload_file: Data source")
    uploaded_csv = st.file_uploader(
        "Upload transaction CSV (optional)",
        type=["csv"],
        help="Must include timestamp, user_id, amount, and binary is_fraud (0/1) columns.",
    )
    st.download_button(
        "Download sample CSV template",
        data=generate_transaction_stream(n_transactions=300, seed=42).to_csv(index=False),
        file_name="fraudguard_sample.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

    if uploaded_csv is None:
        n_tx = st.select_slider(
            "Transaction stream size",
            options=[4000, 8000, 12000],
            value=8000,
        )
        fraud_rate = st.slider(
            "Baseline fraud rate",
            min_value=0.005,
            max_value=0.050,
            value=0.018,
            step=0.002,
            format="%.3f",
        )
    else:
        raw_df = load_csv_bytes(uploaded_csv.getvalue())
        cols = list(raw_df.columns)
        ts_col = st.selectbox(
            "Timestamp column",
            options=cols,
            index=cols.index("timestamp") if "timestamp" in cols else 0,
        )
        usr_col = st.selectbox(
            "User ID column",
            options=cols,
            index=cols.index("user_id") if "user_id" in cols else min(1, len(cols) - 1),
        )
        amt_col = st.selectbox(
            "Amount column",
            options=cols,
            index=cols.index("amount") if "amount" in cols else min(2, len(cols) - 1),
        )
        frd_col = st.selectbox(
            "Fraud label column (0/1)",
            options=cols,
            index=cols.index("is_fraud") if "is_fraud" in cols else len(cols) - 1,
        )

    threshold = st.slider(
        "Alert threshold (LightGBM score)",
        min_value=0.05,
        max_value=0.95,
        value=0.60,
        step=0.05,
    )

    st.space("small")
    st.subheader(":material/payments: Cost economics")
    avg_fraud_loss = st.number_input(
        "Avg fraud loss ($)",
        min_value=50.0,
        max_value=5000.0,
        value=420.0,
        step=20.0,
    )
    review_cost = st.number_input(
        "Analyst review cost ($ / alert)",
        min_value=1.0,
        max_value=100.0,
        value=12.0,
        step=1.0,
    )

if uploaded_csv is None:
    bench = get_benchmark(n_tx, fraud_rate)
    source_badge = ":gray-badge[Simulated Stream]"
else:
    try:
        clean_tx = prepare_custom_transactions(
            raw_df,
            timestamp_col=ts_col,
            user_col=usr_col,
            amount_col=amt_col,
            fraud_col=frd_col,
        )
        featured_tx = engineer_temporal_features(clean_tx)
        bench = train_and_benchmark(featured_tx, seed=42)
        source_badge = f":blue-badge[Custom CSV: {uploaded_csv.name}]"
    except ValueError as exc:
        st.error(f"Could not process uploaded CSV: {exc}", title="Invalid transaction CSV")
        st.stop()

test_df = bench.test_df
ops = evaluate_at_threshold(test_df, threshold)
savings_df, optimal_threshold = compute_cost_savings_curve(
    test_df, avg_fraud_loss=avg_fraud_loss, review_cost=review_cost
)
peak_savings = float(savings_df["net_savings"].max())
actual_fraud_rate = float(test_df["is_fraud"].mean())

st.title(":material/security: Real-time fraud & anomaly detection simulator")
st.markdown(
    f"{source_badge} &nbsp; "
    f":red-badge[Test Fraud Rate: {actual_fraud_rate:.2%}] &nbsp; "
    f":blue-badge[Chronological 70/30 Split] &nbsp; "
    f":green-badge[Optimal Cutoff: {optimal_threshold:.2f}] &nbsp; "
    f":violet-badge[Peak Net Savings: ${peak_savings:,.0f}]"
)

with st.grid(4, gap="medium"):
    st.metric(
        "LightGBM PR-AUC",
        f"{bench.lgbm_pr_auc:.3f}",
        delta=f"ROC-AUC {bench.lgbm_roc_auc:.3f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "IsolationForest PR-AUC",
        f"{bench.iso_pr_auc:.3f}",
        delta="Unsupervised",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Recall (fraud caught)",
        f"{ops['recall']:.1%}",
        delta=f"{ops['fraud_caught']} caught / {ops['missed_fraud']} missed",
        border=True,
        height="stretch",
    )
    st.metric(
        "Precision (alert quality)",
        f"{ops['precision']:.1%}",
        delta=f"{ops['false_alarms']} false alarms",
        delta_color="inverse",
        border=True,
        height="stretch",
    )

view = st.segmented_control(
    "View",
    options=[
        "PR curve & cost savings",
        "Live stream monitor",
        "Score a transaction",
        "Feature importance",
    ],
    default="PR curve & cost savings",
    label_visibility="collapsed",
    key="fraud_view",
)

if view == "PR curve & cost savings":
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("Precision-Recall curve (supervised vs. unsupervised)")
        sampled_pr = bench.pr_curve_df.iloc[:: max(1, len(bench.pr_curve_df) // 400)]
        pr_chart = (
            alt.Chart(sampled_pr)
            .mark_line()
            .encode(
                x=alt.X("recall:Q", title="Recall (fraud caught)", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("precision:Q", title="Precision (alert accuracy)", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "model:N",
                    title="Model",
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["model:N", "recall:Q", "precision:Q"],
            )
        )
        st.altair_chart(pr_chart, alt="Precision-Recall curve comparing LightGBM and IsolationForest")

    with c2, st.container(border=True):
        st.subheader(f"Net fraud savings by threshold (optimal: {optimal_threshold:.2f})")
        savings_chart = (
            alt.Chart(savings_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold:Q", title="Alert threshold"),
                y=alt.Y("net_savings:Q", title="Net savings ($)"),
                tooltip=[
                    alt.Tooltip("threshold:Q", title="Threshold"),
                    alt.Tooltip("net_savings:Q", title="Net savings ($)", format="$,.0f"),
                    alt.Tooltip("flagged_alerts:Q", title="Alerts", format=",.0f"),
                    alt.Tooltip("recall:Q", title="Recall", format=".1%"),
                ],
            )
        )
        st.altair_chart(savings_chart, alt="Net fraud savings across alert thresholds")

    with st.container(border=True):
        st.subheader("Threshold impact summary")
        summary_tbl = pd.DataFrame(
            {
                "Metric": [
                    "Flagged alerts",
                    "Fraud caught (TP)",
                    "Missed fraud (FN)",
                    "False alarms (FP)",
                    "False positive rate",
                    "LightGBM latency",
                    "IsolationForest latency",
                ],
                "Value": [
                    f"{ops['flagged_alerts']:,}",
                    f"{ops['fraud_caught']:,}",
                    f"{ops['missed_fraud']:,}",
                    f"{ops['false_alarms']:,}",
                    f"{ops['false_positive_rate']:.2%}",
                    f"{bench.lgbm_latency_ms:.4f} ms/tx",
                    f"{bench.iso_latency_ms:.4f} ms/tx",
                ],
            }
        )
        st.table(summary_tbl, alt="Operational fraud metrics at selected alert threshold")

elif view == "Live stream monitor":
    with st.container(border=True):
        st.subheader(f"Flagged high-risk transactions (score >= {threshold:.2f})")
        flagged = test_df[test_df["lgbm_score"] >= threshold].sort_values(
            "lgbm_score", ascending=False
        )
        st.caption(f"Showing top {min(100, len(flagged))} of {len(flagged):,} flagged transactions.")
        st.dataframe(
            flagged.head(100)[
                [
                    "tx_id",
                    "timestamp",
                    "user_id",
                    "amount",
                    "merchant_category",
                    "channel",
                    "tx_last_1h",
                    "amount_to_user_avg",
                    "lgbm_score",
                    "iso_score",
                    "is_fraud",
                ]
            ],
            hide_index=True,
            alt="Transactions flagged above the alert threshold",
            column_config={
                "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "amount_to_user_avg": st.column_config.NumberColumn("Spend ratio", format="%.2fx"),
                "lgbm_score": st.column_config.ProgressColumn(
                    "LightGBM risk", min_value=0, max_value=1, format="%.2f"
                ),
                "iso_score": st.column_config.ProgressColumn(
                    "IsoForest anomaly", min_value=0, max_value=1, format="%.2f"
                ),
                "is_fraud": st.column_config.CheckboxColumn("Actual fraud"),
            },
        )

elif view == "Score a transaction":
    with st.container(border=True):
        st.subheader("Live single-transaction scorer")
        with st.form("single_tx_form"):
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                tx_amount = st.number_input("Amount ($)", min_value=1.0, max_value=25000.0, value=950.0, step=25.0)
                tx_merchant = st.selectbox("Merchant category", options=MERCHANT_CATEGORIES, index=5)
            with f2:
                tx_channel = st.selectbox("Channel", options=CHANNELS, index=2)
                tx_intl = st.checkbox("International transaction", value=True)
            with f3:
                tx_dist = st.number_input("Distance from home (km)", min_value=0.0, max_value=10000.0, value=1450.0, step=50.0)
                tx_hour = st.slider("Hour of day (UTC)", min_value=0, max_value=23, value=2)
            with f4:
                tx_vel = st.slider("Prior tx in last 1h", min_value=0, max_value=15, value=3)
                tx_avg = st.number_input("User normal spend ($)", min_value=5.0, max_value=2000.0, value=65.0, step=10.0)

            submitted = st.form_submit_button("Score transaction", type="primary", icon=":material/bolt:")

        if submitted:
            res = score_single_transaction(
                bench,
                {
                    "amount": tx_amount,
                    "distance_from_home_km": tx_dist,
                    "is_international": int(tx_intl),
                    "hour_of_day": tx_hour,
                    "is_night": int(tx_hour in {0, 1, 2, 3, 4, 5}),
                    "user_prior_tx_count": 12,
                    "user_prior_avg_amount": tx_avg,
                    "amount_to_user_avg": round(tx_amount / max(tx_avg, 1.0), 3),
                    "tx_last_1h": tx_vel,
                    "merchant_category": tx_merchant,
                    "channel": tx_channel,
                },
            )
            flagged_now = res["lgbm_score"] >= threshold
            if flagged_now:
                st.error(
                    f"Transaction flagged for review (score {res['lgbm_score']:.3f} >= threshold {threshold:.2f}).",
                    title="FLAG FOR REVIEW",
                )
            else:
                st.success(
                    f"Transaction approved (score {res['lgbm_score']:.3f} < threshold {threshold:.2f}).",
                    title="APPROVED",
                )
            with st.grid(3, gap="medium"):
                st.metric("LightGBM fraud score", f"{res['lgbm_score']:.3f}", border=True, height="stretch")
                st.metric("IsoForest anomaly", f"{res['iso_score']:.3f}", border=True, height="stretch")
                st.metric("Inference latency", f"{res['latency_ms']:.2f} ms", border=True, height="stretch")

elif view == "Feature importance":
    with st.container(border=True):
        st.subheader("Top LightGBM fraud drivers")
        imp_chart = (
            alt.Chart(bench.feature_importance_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("importance:Q", title="Split importance"),
                y=alt.Y("feature:N", title="Feature", sort="-x"),
                tooltip=["feature:N", "importance:Q"],
            )
        )
        st.altair_chart(imp_chart, alt="Top features driving LightGBM fraud predictions")
