"""
QuantEdge NSE Research Platform - Main Entry Point
====================================================
Orchestrates the full research pipeline:
  1. Load / generate market data
  2. Build features
  3. Classify market regime
  4. Train ML meta-labeling model (walk-forward)
  5. Run event-driven backtest
  6. Report performance analytics

Run:
    python main.py                         # synthetic data demo
    python main.py --mode backtest         # full backtest
    python main.py --mode features         # feature engineering only
    python main.py --mode regime           # regime analysis only

"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# -------------------------------------------------------------------------
# Setup logging before any package imports
# -------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quantedge.main")


# -------------------------------------------------------------------------
# Platform imports
# -------------------------------------------------------------------------

from config.settings import DEFAULT_CONFIG, PlatformConfig
from data_management.data_manager import MarketDataManager, SyntheticDataGenerator
from features.feature_builder import FeatureBuilder
from models.regime.regime_classifier import MarketRegimeSystem, RegimeType
from models.ml_pipeline import (
    WalkForwardMLModel,
    MetaLabelGenerator,
    FeatureSelector,
    SignalScorer,
    MLDiagnostics,
)
from backtesting.backtester import (
    EventDrivenBacktester,
    CrossSectionalMomentumStrategy,
)
from analytics.performance import PerformanceAnalytics


# =========================================================================
# Pipeline Steps
# =========================================================================

def load_synthetic_data(
    n_symbols: int = 50,
    start: str = "2010-01-01",
    end: str = "2024-01-01",
    seed: int = 42,
) -> dict:
    """
    Generate synthetic market data for demo / testing.
    Returns dict with OHLCV DataFrames and benchmark series.
    """
    logger.info(f"Generating synthetic universe: {n_symbols} symbols ({start} to {end})")
    gen = SyntheticDataGenerator(seed=seed)
    universe = gen.generate_universe(n_symbols=n_symbols, start=start, end=end)
    benchmark = gen.generate_symbol(
        start=start, end=end,
        initial_price=10000.0,
        annual_drift=0.12,
        annual_vol=0.18,
        symbol="NIFTY50",
    )

    symbols = list(universe.keys())

    def _panel(field: str) -> pd.DataFrame:
        return pd.DataFrame(
            {sym: universe[sym][field] for sym in symbols}
        )

    return {
        "close": _panel("close"),
        "high": _panel("high"),
        "low": _panel("low"),
        "open": _panel("open"),
        "volume": _panel("volume"),
        "benchmark": benchmark["close"],
        "symbols": symbols,
    }


def run_regime_classification(
    data: dict,
    config: PlatformConfig,
) -> pd.Series:
    """
    Classify market regimes using the composite rule-based + HMM system.
    Returns a pd.Series(RegimeType) indexed by date.
    """
    logger.info("Running regime classification...")
    regime_system = MarketRegimeSystem(use_hmm=False)  # HMM optional (needs hmmlearn)

    # Fit on first half of data (train), classify full period
    benchmark = data["benchmark"]
    universe_close = data["close"]

    # Fit only on first 60% of data to avoid look-ahead in regime fitting
    n = len(benchmark)
    train_end_idx = int(n * 0.6)
    train_end = benchmark.index[train_end_idx]

    regime_system.fit(
        benchmark.loc[:train_end],
        universe_close.loc[:train_end],
        fit_hmm=False,
    )

    regimes = regime_system.classify(benchmark, universe_close)
    logger.info(f"Regime classification complete. Value counts:\n{regimes.value_counts()}")

    try:
        stats = regime_system.get_regime_statistics()
        logger.info(f"\nRegime Statistics:\n{stats.to_string()}")
    except Exception:
        pass

    return regimes


def run_feature_engineering(
    data: dict,
    config: PlatformConfig,
    include_expensive: bool = False,
) -> pd.DataFrame:
    """
    Build the full feature set from OHLCV data.
    Returns long-format DataFrame: MultiIndex(date, symbol) x features.
    """
    logger.info("Running feature engineering pipeline...")
    builder = FeatureBuilder(config.features)

    features = builder.build_all_features(
        close=data["close"],
        high=data["high"],
        low=data["low"],
        open_=data["open"],
        volume=data["volume"],
        benchmark=data["benchmark"],
        include_expensive=include_expensive,
    )

    logger.info(
        f"Feature engineering complete: {features.shape[1]} features, "
        f"{len(features)} observations"
    )
    return features


def run_ml_pipeline(
    features: pd.DataFrame,
    data: dict,
    config: PlatformConfig,
) -> pd.Series:
    """
    Run walk-forward meta-labeling ML pipeline.
    Returns ml_probability Series (MultiIndex: date, symbol).
    """
    logger.info("Running walk-forward ML meta-labeling pipeline...")

    # Generate labels: 1 = forward 20-day return > 0.5%, 0 = otherwise
    label_df = MetaLabelGenerator.forward_return_label(
        data["close"],
        holding_period=config.strategy.target_holding_days,
        min_return=config.ml.metalabel_min_return,
    )
    # Stack to long format
    labels_long = label_df.stack().dropna()
    labels_long.index.names = ["date", "symbol"]

    # Align features and labels
    common_idx = features.index.intersection(labels_long.index)
    X = features.loc[common_idx].copy()
    y = labels_long.loc[common_idx].copy()

    if len(X) < 1000:
        logger.warning(
            f"Only {len(X)} training samples — ML results may be unreliable."
        )

    # Walk-forward training
    ml_model = WalkForwardMLModel(
        train_years=config.backtest.wf_train_years,
        test_months=config.backtest.wf_step_months,
        embargo_days=config.ml.embargo_days,
    )
    ml_proba = ml_model.fit_predict_walk_forward(
        X=X,
        y=y,
        feature_selector=FeatureSelector(),
    )

    logger.info(
        f"ML pipeline complete. "
        f"Predictions: {len(ml_proba)}, "
        f"Coverage: {ml_proba.notna().mean():.1%}"
    )

    # Diagnostics: feature stability across folds
    if ml_model._models:
        first_model = next(iter(ml_model._models.values()))
        feat_cols = features.columns.tolist()
        stability = MLDiagnostics.feature_stability(ml_model._models, feat_cols, top_n=15)
        if not stability.empty:
            logger.info(f"\nTop Feature Stability:\n{stability.to_string()}")

    return ml_proba


def convert_ml_proba_to_panel(
    ml_proba: pd.Series,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert long-format ML probabilities to wide panel (dates x symbols).
    """
    if ml_proba.empty:
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    try:
        panel = ml_proba.unstack(level="symbol")
        panel = panel.reindex(index=close.index, columns=close.columns)
        return panel.ffill()  # Forward-fill for rebalance days without predictions
    except Exception as e:
        logger.warning(f"Could not convert ML proba to panel: {e}")
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)


def run_backtest(
    data: dict,
    regimes: pd.Series,
    ml_proba_panel: pd.DataFrame,
    config: PlatformConfig,
) -> tuple:
    """
    Run the full event-driven backtest.
    Returns (portfolio_state, diagnostics_df).
    """
    logger.info("Running event-driven backtest...")

    strategy = CrossSectionalMomentumStrategy(
        top_n=config.strategy.cs_momentum_top_n,
        rebalance_freq="W-FRI",
        lookback=config.strategy.cs_momentum_lookback,
        skip_recent=config.strategy.cs_momentum_skip_recent_days,
        min_score=config.strategy.min_signal_score,
        trend_filter_ma=200,
    )

    backtester = EventDrivenBacktester(
        config=config.backtest,
        execution_config=config.execution,
        risk_config=config.risk,
    )

    portfolio, diagnostics = backtester.run(
        strategy=strategy,
        close=data["close"],
        high=data["high"],
        low=data["low"],
        open_=data["open"],
        volume=data["volume"],
        benchmark=data["benchmark"],
        ml_scores=ml_proba_panel if ml_proba_panel is not None and not ml_proba_panel.empty else None,
        regime=regimes,
        start_date=config.backtest.out_of_sample_start,
    )

    return portfolio, diagnostics


def report_results(
    portfolio,
    diagnostics: pd.DataFrame,
    data: dict,
    config: PlatformConfig,
) -> None:
    """
    Compute and display performance analytics.
    """
    logger.info("Computing performance analytics...")

    equity_curve = portfolio.get_equity_curve()
    trades_df = portfolio.get_trades_df()

    if equity_curve.empty:
        logger.warning("No equity curve data — backtest produced no results.")
        return

    analytics = PerformanceAnalytics(
        equity_curve=equity_curve,
        benchmark=data["benchmark"].reindex(equity_curve.index).ffill(),
        risk_free_rate=0.065,
        initial_capital=config.backtest.initial_capital,
    )

    print("\n" + analytics.summary_table(trades_df))

    # Monte Carlo (quick version)
    logger.info("Running Monte Carlo simulation (500 paths)...")
    mc_summary = analytics.monte_carlo_summary(n_simulations=500)
    print("\n  MONTE CARLO (500 paths, block bootstrap)")
    for metric, percs in mc_summary.items():
        print(
            f"    {metric:<20} "
            f"P5={percs['p5']:>8.2%}  "
            f"P50={percs['median']:>8.2%}  "
            f"P95={percs['p95']:>8.2%}"
        )

    # Save results
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    equity_curve.to_csv(output_dir / "equity_curve.csv")
    if not trades_df.empty:
        trades_df.to_csv(output_dir / "trades.csv", index=False)
    diagnostics.to_csv(output_dir / "diagnostics.csv")

    logger.info(f"Results saved to {output_dir.resolve()}")


# =========================================================================
# CLI
# =========================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="QuantEdge NSE Research Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "features", "regime", "backtest", "full"],
        default="demo",
        help="Pipeline mode to run (default: demo)",
    )
    parser.add_argument(
        "--n-symbols", type=int, default=30,
        help="Number of synthetic symbols (demo mode)",
    )
    parser.add_argument(
        "--start", type=str, default="2010-01-01",
        help="Data start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end", type=str, default="2024-01-01",
        help="Data end date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--no-ml", action="store_true",
        help="Skip ML meta-labeling step",
    )
    parser.add_argument(
        "--expensive-features", action="store_true",
        help="Include expensive features (Hurst, autocorr) — slow",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logging.getLogger().setLevel(args.log_level)

    config = DEFAULT_CONFIG

    # Validate config
    warnings = config.validate()
    for w in warnings:
        logger.warning(f"Config warning: {w}")

    logger.info(
        f"Starting {config.platform_name} v{config.version} | mode={args.mode}"
    )

    # -----------------------------------------------------------------------
    # Step 1: Data
    # -----------------------------------------------------------------------
    data = load_synthetic_data(
        n_symbols=args.n_symbols,
        start=args.start,
        end=args.end,
    )

    if args.mode == "demo":
        # Quick smoke test: just run backtest without ML
        regimes = run_regime_classification(data, config)
        ml_panel = None
        # Lower min_score in demo mode to ensure signals with small universe
        config.strategy.min_signal_score = 0.3
        portfolio, diagnostics = run_backtest(data, regimes, ml_panel, config)
        report_results(portfolio, diagnostics, data, config)
        return 0

    if args.mode == "regime":
        regimes = run_regime_classification(data, config)
        print(regimes.value_counts())
        return 0

    if args.mode == "features":
        features = run_feature_engineering(
            data, config, include_expensive=args.expensive_features
        )
        print(features.describe().T)
        return 0

    # -----------------------------------------------------------------------
    # Full pipeline
    # -----------------------------------------------------------------------
    logger.info("Running full pipeline...")

    # Step 2: Features
    features = run_feature_engineering(
        data, config, include_expensive=args.expensive_features
    )

    # Step 3: Regime
    regimes = run_regime_classification(data, config)

    # Step 4: ML (optional)
    ml_panel = None
    if not args.no_ml:
        try:
            ml_proba = run_ml_pipeline(features, data, config)
            ml_panel = convert_ml_proba_to_panel(ml_proba, data["close"])
        except Exception as e:
            logger.error(f"ML pipeline failed: {e}. Continuing without ML.")

    # Step 5: Backtest
    portfolio, diagnostics = run_backtest(data, regimes, ml_panel, config)

    # Step 6: Report
    report_results(portfolio, diagnostics, data, config)

    return 0


if __name__ == "__main__":
    sys.exit(main())
