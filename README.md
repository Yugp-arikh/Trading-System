# QuantEdge NSE Research Platform

An institutional-grade quantitative research and event-driven backtesting platform designed for the Indian equity markets (NSE). The platform includes walk-forward machine learning meta-labeling, regime-conditional risk adjustments, and realistic transaction cost simulation.

---

## Table of Contents
- [Key Features](#key-features)
- [Project Architecture](#project-architecture)
- [Bug Fixes & Platform Updates](#bug-fixes--platform-updates)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Strategy Backtest Results](#strategy-backtest-results)
- [Automated Testing](#automated-testing)

---

## Key Features
- **Bar-by-Bar Event-Driven Simulation**: Strict anti-lookahead discipline (decisions on T-1 close, executed at T open/close).
- **Realistic Transaction Costs**: Simulates brokerage (3 bps), Securities Transaction Tax (STT - 10 bps on sell side), stamp duty (1.5 bps on buy side), SEBI turnover fees, GST (18%), and slippage via a square-root-of-participation impact model.
- **Walk-Forward ML Meta-Labeling**: Implements Marcos Lopez de Prado's meta-labeling (triple barrier & forward returns) to train secondary ensemble classifiers (XGBoost + LightGBM + Random Forest) filtering primary strategy signals.
- **Adaptive Market Regime Engine**: Combines HMMs and expert rule-based classifiers to dynamically adjust risk budgets based on market states.
- **Comprehensive Risk Controls**: ATR-based position sizing, maximum portfolio/single-position heat limits, drawdown circuit breakers, and sector exposure tracking.
- **Advanced Performance Analytics**: Sharpe, Sortino, Calmar, Information Ratio, rolling performance, and 500-path Monte Carlo block bootstrap simulations.

---

## Project Architecture
```
QuantEdge NSE Research Platform
├── config/
│   └── settings.py          # Master dataclass configurations (Data, Risk, ML, strategy)
├── data_management/
│   └── data_manager.py      # point-in-time universe, synthetic generators, validator
├── features/
│   └── feature_builder.py   # multi-timeframe momentum, volatility, trend, volume features
├── models/
│   ├── ml_pipeline.py       # PurgedKFold, WalkForwardMLModel, MetaLabelGenerator, SignalScorer
│   └── regime/
│       └── regime_classifier.py # Rule-based & HMM market regime classifiers
├── portfolio/
│   └── risk_engine.py       # PositionSizer, StopLossManager, PortfolioRiskManager
├── backtesting/
│   └── backtester.py        # Event-driven simulator loop & strategy definitions
├── analytics/
│   └── performance.py       # Performance report summaries & Monte Carlo bootstrap
├── tests/
│   └── test_platform.py     # Automated unittest and integration test suite
└── main.py                  # CLI entry point orchestrating pipeline modes
```

---

## Bug Fixes & Platform Updates

Before these fixes, the system had several critical bugs preventing it from running or trading. The following changes were implemented:

1. **🔴 All-NaN ML Panel Fix**: When ML was skipped (e.g. `--mode demo`), the empty panel of NaN scores passed the `.empty` check, multiplying all signal scores to NaN and producing **0 trades**. We resolved this by using `None` and checking `not scores.isna().all().all()`.
2. **🟡 Garman-Klass Volatility Fix**: Passed `close` as the first argument (`open_`), zeroing out log-returns and corrupting volatility estimation. We correctly threaded `open_` from the feature builder.
3. **🟡 AttributeError in Diagnostics**: Direct `regime.get(date).value` accesses crashed when regime was missing or a string. We added safe `getattr()` fallback.
4. **🟢 Pandas 3.x Compatibility**: Replaced the deprecated `stack(dropna=...)` parameter with a standard `.stack()`/`.dropna()` combination.
5. **🟢 Float Indexing in Walk-Forward**: Cast float date offsets (e.g. `train_years * 252`) to integers in the walk-forward model to avoid numpy/pandas `IndexError` on float indexing.

---

## Installation

Ensure you have Python 3.9+ installed. Install the package dependencies using:

```bash
pip install -r requirements.txt
```

*(Note: core dependencies are `numpy`, `pandas`, `scipy`, `pyarrow`, `pyyaml`, and `scikit-learn`. Gradient boosting engines `xgboost` and `lightgbm` are optional but automatically loaded if available.)*

---

## How to Run

The platform supports multiple CLI execution modes via `main.py`:

### 1. Default Demo Mode (Smoke Test)
Generates synthetic data, classifies regimes, runs the backtest (without ML scoring), and shows metrics:
```bash
python main.py --mode demo --n-symbols 10 --start 2015-01-01 --end 2020-01-01
```

### 2. Full Machine Learning Pipeline
Computes features, classifies regimes, runs purged walk-forward ML meta-labeling, executes the backtest, and prints the full performance report:
```bash
python main.py --mode full --n-symbols 15 --start 2010-01-01 --end 2024-01-01
```

### 3. Feature Engineering Only
Computes all 36 momentum, volatility, trend, volume, and statistical features and prints summary stats:
```bash
python main.py --mode features
```

### 4. Regime Analysis Only
Classifies market regimes across the historical data and prints distribution statistics:
```bash
python main.py --mode regime
```

---

## Strategy Backtest Results

Running the full ML pipeline on 15 synthetic symbols from **2010 to 2024** (Out-of-sample test: 2019-12-19 to 2024-01-01) yielded the following results:

```text
=======================================================
  STRATEGY PERFORMANCE REPORT
=======================================================
  Period:           2019-12-19 to 2024-01-01
  Trading Days:     1,053

  RETURNS
    Total Return:       123.0%
    CAGR:                21.2%
    Annual Vol:          18.7%

  RISK-ADJUSTED
    Sharpe Ratio:         0.77
    Sortino Ratio:        1.22
    Calmar Ratio:         1.04
    Omega Ratio:          1.22

  DRAWDOWN
    Max Drawdown:       -20.4%
    Max DD Days:           325
    Avg Drawdown:        -8.6%
    Recovery Factor:      6.03

  BENCHMARK
    Alpha (ann):         14.6%
    Beta:                 -0.01
    Info Ratio:          -0.32

  TRADES
    N Trades:              199
    Win Rate:            48.2%
    Avg Win:             6.89%
    Avg Loss:            3.50%
    Payoff Ratio:         1.97
    Profit Factor:        1.67
=======================================================
```
*Outputs including `equity_curve.csv`, `trades.csv`, and daily `diagnostics.csv` are saved to the `output/` directory.*

---

## Automated Testing

Run the automated test suite to verify the data validators, feature builders, regime engine, position sizing rules, stops, and the walk-forward ML models:

```bash
python -m unittest tests/test_platform.py
```
