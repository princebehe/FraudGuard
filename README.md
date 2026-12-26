<div align="center">

# FraudGuard

### Real-time transaction fraud & anomaly detection simulator with leak-free temporal features, LightGBM vs. IsolationForest, cost-weighted optimization, and PR-AUC evaluation.

[![Live App](https://img.shields.io/badge/Live_App-Streamlit_Cloud-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://fraudguardstimulator.streamlit.app/)
[![CI](https://img.shields.io/github/actions/workflow/status/princebehe/FraudGuard/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/princebehe/FraudGuard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Supervised-059669?style=flat-square)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-IsolationForest-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://fraudguardstimulator.streamlit.app/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?style=flat-square)](https://docs.astral.sh/ruff/)

**[Live Web App](https://fraudguardstimulator.streamlit.app/) · [GitHub Actions](https://github.com/princebehe/FraudGuard/actions) · [Report an Issue](https://github.com/princebehe/FraudGuard/issues)**

<a href="https://fraudguardstimulator.streamlit.app/"><img alt="Launch FraudGuard" src="https://img.shields.io/badge/Launch%20FraudGuard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" height="40"></a>

<br /><br />

[Plain-English overview](#plain-english-overview) · [Observed benchmark](#observed-benchmark) · [Key features](#key-features) · [Architecture](#architecture) · [Quick start](#quick-start) · [Project structure](#project-structure) · [FAQ](#faq)

</div>

<div align="center">

<br />

<img src="assets/dashboard.png" alt="FraudGuard Streamlit dashboard showing LightGBM vs IsolationForest PR-AUC, Net Fraud Savings curve, and threshold metrics" width="1100" />

</div>

---

## Plain-English Overview

In fraud detection, **accuracy is a trap**. If only `1.8%` of transactions are fraudulent, a lazy model that predicts *"not fraud"* every single time is **98.2% accurate**—and catches **zero** fraud.

**FraudGuard** solves this the way production risk teams do:
1. **Builds leak-free history per user** — Calculates each cardholder's recent 1-hour transaction velocity and normal spending baseline using only *past* transactions.
2. **Compares two approaches** — Benchmarks a supervised **LightGBM** classifier against an unsupervised **IsolationForest** anomaly detector on a strict chronological split.
3. **Optimizes dollar savings** — Finds the alert threshold that maximizes net fraud savings after subtracting manual review costs, and lets you score single transactions or upload your own CSV.

---

## Observed Benchmark

On the default 8,000-transaction chronological stream (`70/30` time split, `Avg Fraud Loss = $420`, `Review Cost = $12`):

| Model / Metric | Result | Notes |
| :--- | :--- | :--- |
| **LightGBM (Supervised)** | `PR-AUC 0.716` / `ROC-AUC 0.941` | `0.0065 ms/tx` inference latency |
| **IsolationForest (Unsupervised)** | `PR-AUC 0.349` | `0.0189 ms/tx` inference latency |
| **At Default Threshold (`0.60`)** | `72.2%` Recall / `59.7%` Precision | `114` caught, `44` missed, `77` false alarms |
| **Peak Net Fraud Savings** | `$52,632` | Achieved at optimal cutoff `0.10` |

---

## Key Features

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Stream Generator & CSV Loader** | `NumPy` + `Pandas` | Simulates imbalanced chronological streams or ingests custom transaction CSVs |
| **Causal Feature Engine** | Custom time-window logic | Computes 1-hour velocity (`tx_last_1h`) and spend ratios without future leakage |
| **Supervised & Unsupervised Models** | `LightGBM` + `IsolationForest` | Benchmarks balanced gradient boosting against label-free anomaly detection |
| **Cost-Weighted Optimizer** | Custom evaluator | Sweeps thresholds (`0.05–0.95`) to maximize Net Fraud Savings (`$`) |
| **Live Scorer & Latency** | `time.perf_counter()` | Scores single incoming transactions and reports inference latency (`ms/tx`) |
| **Web Studio** | `Streamlit` + `Altair` | Interactive PR curves, savings curves, flagged-tx monitor, and feature importance |

---

## Architecture

```mermaid
flowchart LR
    Stream["Transaction Stream / Custom CSV\n(data.py)"] --> Feat["Causal Temporal Features\n(features.py: 1h velocity, spend ratio)"]
    Feat --> Split["Strict Time Split (70% / 30%)"]
    Split --> LGBM["LightGBM (Balanced)\nSupervised PR-AUC"]
    Split --> ISO["IsolationForest\nUnsupervised Anomaly"]
    LGBM --> Cost["Cost-Weighted Threshold\n& Single-Tx Scorer"]
    ISO --> Cost
    Cost --> UI["Streamlit + Altair\napp.py"]
```

---

## Quick Start

```powershell
git clone https://github.com/princebehe/FraudGuard.git
cd FraudGuard

python -m venv .venv
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

pip install -e ".[dev]"

ruff check src tests app.py
pytest -v
.venv\Scripts\streamlit.exe run app.py
```

---

## Project Structure

```text
FraudGuard/
├── .github/workflows/
│   └── ci.yml                  # Automated ruff lint + pytest checks
├── .streamlit/
│   └── config.toml             # Dual light/dark theme
├── assets/
│   └── dashboard.png           # Live Streamlit dashboard screenshot
├── src/fraud_sim/
│   ├── __init__.py
│   ├── data.py                 # Chronological stream generator & custom CSV loader
│   ├── features.py             # Leak-free rolling/expanding user features
│   └── model.py                # LightGBM vs. IsolationForest, cost curves, single-tx scorer
├── tests/
│   └── test_fraud.py           # Causality/leakage, PR-AUC, cost curve & CSV tests
├── app.py                      # Streamlit + Altair simulator dashboard
├── LICENSE                     # MIT License
├── pyproject.toml              # Package metadata, ruff & pytest config
└── requirements.txt            # Streamlit Community Cloud dependencies
```

---

## FAQ

<details>
<summary><strong>Why use a strict chronological split instead of a random train/test split?</strong></summary>

In real payment systems, you train on past transactions and score future ones. A random split leaks future user spending averages and fraud bursts into training, inflating offline metrics artificially.

</details>

<details>
<summary><strong>Why evaluate with PR-AUC instead of accuracy or ROC-AUC alone?</strong></summary>

Under severe class imbalance (`~1.8%` fraud), accuracy is dominated by true negatives and ROC-AUC can look optimistic despite high false-alarm rates. Precision-Recall AUC focuses directly on fraud caught vs. analyst alert quality.

</details>
