<div align="center">

# FraudGuard

### Real-time transaction fraud & anomaly detection simulator with leak-free temporal features, LightGBM vs. IsolationForest, and PR-AUC evaluation.

[![CI](https://img.shields.io/github/actions/workflow/status/princebehe/FraudGuard/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/princebehe/FraudGuard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Supervised-059669?style=flat-square)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-IsolationForest-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?style=flat-square)](https://docs.astral.sh/ruff/)

[Plain-English overview](#plain-english-overview) · [Architecture](#architecture) · [Quick start](#quick-start) · [Project structure](#project-structure)

</div>

---

## Plain-English Overview

In fraud detection, **accuracy is a trap**. If only `1.8%` of transactions are fraudulent, a lazy model that predicts *"not fraud"* every single time is **98.2% accurate**—and catches **zero** fraud.

**FraudGuard** solves this the way production risk teams do:
1. **Builds leak-free history per user** — Calculates each cardholder's recent 1-hour transaction velocity and normal spending baseline using only *past* transactions.
2. **Compares two approaches** — Benchmarks a supervised **LightGBM** classifier against an unsupervised **IsolationForest** anomaly detector on a strict chronological split.
3. **Measures real operational trade-offs** — Uses **PR-AUC** (Precision-Recall), alert-volume thresholds, and per-transaction inference latency (`ms/tx`).

---

## Architecture

```mermaid
flowchart LR
    Stream["Chronological Transaction Stream\n(data.py)"] --> Feat["Causal Temporal Features\n(features.py: 1h velocity, spend ratio)"]
    Feat --> Split["Strict Time Split (70% / 30%)"]
    Split --> LGBM["LightGBM (Balanced)\nSupervised PR-AUC"]
    Split --> ISO["IsolationForest\nUnsupervised Anomaly"]
    LGBM --> UI["Streamlit + Altair\napp.py"]
    ISO --> UI
```

---

## Quick Start

```powershell
cd "C:\Users\IEO006\.gemini\antigravity\scratch\fraud-detection-simulator"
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
├── src/fraud_sim/
│   ├── __init__.py
│   ├── data.py                 # Chronological transaction stream generator
│   ├── features.py             # Leak-free rolling/expanding user features
│   └── model.py                # LightGBM vs. IsolationForest + latency & PR-AUC
├── tests/
│   └── test_fraud.py           # Causality/leakage and PR-AUC tests
├── app.py                      # Streamlit + Altair simulator dashboard
├── pyproject.toml              # Package metadata, ruff & pytest config
└── requirements.txt            # Streamlit Community Cloud dependencies
```
