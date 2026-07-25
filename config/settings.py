"""
Institutional Quant Platform - Master Configuration
====================================================
Central configuration for all platform components.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import yaml
import os

BASE_DIR = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Data Configuration
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    raw_dir: Path = BASE_DIR / "data" / "raw"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    cache_dir: Path = BASE_DIR / "data" / "cache"
    universe_file: str = "nse_universe.csv"

    # NSE-specific
    index_symbols: List[str] = field(default_factory=lambda: [
        "NIFTY50", "NIFTYMIDCAP150", "NIFTYSMALLCAP250"
    ])

    # Minimum data requirements
    min_history_days: int = 252          # 1 year minimum
    min_price: float = 10.0             # Minimum stock price (INR)
    min_avg_volume: float = 1_000_000   # Minimum daily avg volume (INR value)
    min_market_cap: float = 500_000_000 # 50 Cr minimum

    # Timeframes
    primary_timeframe: str = "1D"
    secondary_timeframes: List[str] = field(default_factory=lambda: ["1W", "1M"])


# ---------------------------------------------------------------------------
# Execution / Market Microstructure Configuration
# ---------------------------------------------------------------------------

@dataclass
class ExecutionConfig:
    # Transaction costs - realistic NSE estimates
    commission_rate: float = 0.0003        # 3 bps both sides (discount broker)
    stt_rate: float = 0.001               # STT on sell side (equity delivery)
    stamp_duty_rate: float = 0.00015      # Stamp duty on buy side
    sebi_charges: float = 0.000001        # SEBI turnover charges
    exchange_charges: float = 0.0000325  # NSE transaction charges
    gst_rate: float = 0.18               # GST on brokerage + exchange

    # Slippage model
    base_slippage_bps: float = 5.0       # Base slippage in bps
    impact_coeff: float = 0.1            # Market impact coefficient
    participation_rate: float = 0.05     # Max % of ADV to trade

    # Order management
    default_order_type: str = "LIMIT"
    limit_offset_bps: float = 2.0        # Limit order offset from mid
    fill_probability_at_limit: float = 0.85

    # Gap risk
    overnight_gap_vol_scalar: float = 1.5  # Extra vol for gap estimation

    def total_cost_one_way(self) -> float:
        """Approximate one-way cost in basis points."""
        base = (self.commission_rate + self.exchange_charges + self.sebi_charges) * 10000
        taxes = self.stamp_duty_rate * 10000 * 0.5  # Half as buy-side only
        return base + taxes + self.base_slippage_bps


# ---------------------------------------------------------------------------
# Risk Configuration
# ---------------------------------------------------------------------------

@dataclass
class RiskConfig:
    # Portfolio heat
    max_portfolio_heat: float = 0.20        # Max 20% capital at risk simultaneously
    max_single_position_heat: float = 0.02  # Max 2% risk per position
    max_sector_exposure: float = 0.30       # Max 30% in any single sector

    # Position sizing
    target_annual_volatility: float = 0.15  # 15% target portfolio vol
    atr_periods: int = 14
    atr_risk_multiple: float = 2.0          # Stop at 2x ATR
    kelly_fraction: float = 0.25            # Quarter-Kelly for safety

    # Drawdown controls
    max_drawdown_soft: float = 0.12         # Soft limit: reduce exposure
    max_drawdown_hard: float = 0.20         # Hard limit: halt trading
    drawdown_recovery_threshold: float = 0.50  # Resume at 50% recovery

    # Correlation / concentration
    max_correlation_to_add: float = 0.70   # Don't add highly correlated positions
    max_positions: int = 30
    min_positions: int = 5

    # Liquidity constraints
    max_days_to_liquidate: int = 5         # Must be able to exit in 5 days
    max_adv_participation: float = 0.05    # Max 5% of ADV

    # Regime-dependent multipliers
    regime_risk_multipliers: Dict[str, float] = field(default_factory=lambda: {
        "trending_bull": 1.0,
        "trending_bear": 0.5,
        "ranging_high_vol": 0.6,
        "ranging_low_vol": 0.8,
        "panic": 0.2,
        "expansion": 0.9,
        "compression": 0.7,
    })


# ---------------------------------------------------------------------------
# Backtesting Configuration
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    initial_capital: float = 10_000_000   # 1 Cr starting capital
    rebalance_frequency: str = "weekly"    # daily / weekly / monthly
    lookback_window: int = 252             # Days for feature calculation
    warmup_period: int = 252              # Days before first trade

    # Walk-forward
    wf_train_years: int = 3
    wf_test_years: int = 1
    wf_step_months: int = 6

    # Monte Carlo
    mc_simulations: int = 1000
    mc_block_size: int = 20               # Block bootstrap size (days)

    # Benchmark
    benchmark_symbol: str = "NIFTY50"

    # Flags
    use_adjusted_prices: bool = True
    account_for_corporate_actions: bool = True
    allow_short_selling: bool = False      # NSE equity delivery - no shorts
    allow_futures_shorts: bool = True      # Via futures for hedging

    # Date ranges
    full_history_start: str = "2005-01-01"
    in_sample_end: str = "2018-12-31"
    out_of_sample_start: str = "2019-01-01"


# ---------------------------------------------------------------------------
# Feature Engineering Configuration
# ---------------------------------------------------------------------------

@dataclass
class FeatureConfig:
    # Momentum lookbacks (in trading days)
    momentum_windows: List[int] = field(default_factory=lambda: [
        21, 63, 126, 252
    ])

    # Volatility estimation windows
    volatility_windows: List[int] = field(default_factory=lambda: [
        10, 21, 63
    ])

    # Moving average windows
    ma_windows: List[int] = field(default_factory=lambda: [
        10, 21, 50, 200
    ])

    # Volume windows
    volume_windows: List[int] = field(default_factory=lambda: [
        5, 21, 63
    ])

    # Regime detection
    regime_vol_window: int = 63
    regime_trend_window: int = 126
    regime_breadth_window: int = 21

    # Rolling statistics
    rolling_skew_window: int = 63
    rolling_kurt_window: int = 63
    rolling_beta_window: int = 126
    hurst_window: int = 100

    # Cross-sectional
    cs_ranking_universe: str = "nifty500"
    cs_rebalance_day: str = "friday"


# ---------------------------------------------------------------------------
# ML Configuration
# ---------------------------------------------------------------------------

@dataclass
class MLConfig:
    # Meta-labeling
    metalabel_threshold: float = 0.5      # Minimum primary signal confidence
    metalabel_min_return: float = 0.005   # Minimum expected return for label=1

    # Model parameters (tuned via walk-forward)
    xgb_params: Dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "random_state": 42,
    })

    lgbm_params: Dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "binary",
        "metric": "auc",
        "random_state": 42,
        "verbose": -1,
    })

    # Feature selection
    max_features: int = 50
    feature_importance_method: str = "shap"

    # Cross-validation
    cv_folds: int = 5
    cv_type: str = "purged_kfold"
    embargo_days: int = 10              # Purging embargo period

    # Ensemble
    ensemble_method: str = "soft_vote"
    ensemble_weights: Optional[List[float]] = None

    # Regime classifier
    hmm_n_states: int = 3
    hmm_covariance: str = "diag"


# ---------------------------------------------------------------------------
# Strategy Configuration
# ---------------------------------------------------------------------------

@dataclass
class StrategyConfig:
    # Cross-sectional momentum
    cs_momentum_top_n: int = 20
    cs_momentum_skip_recent_days: int = 21   # Skip last month (short-term reversal)
    cs_momentum_lookback: int = 252

    # Volatility regime
    vol_expansion_threshold: float = 1.5    # Vol vs trailing avg
    vol_compression_threshold: float = 0.7

    # Signal thresholds
    min_signal_score: float = 0.6          # Minimum ML probability to trade
    trend_filter_threshold: float = 0.0    # Price must be above N-day MA

    # Holding periods
    target_holding_days: int = 20
    min_holding_days: int = 5
    max_holding_days: int = 60


# ---------------------------------------------------------------------------
# Master Config Aggregator
# ---------------------------------------------------------------------------

@dataclass
class PlatformConfig:
    data: DataConfig = field(default_factory=DataConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)

    # Platform metadata
    platform_name: str = "QuantEdge NSE Research Platform"
    version: str = "1.0.0"
    log_level: str = "INFO"

    def validate(self) -> List[str]:
        """Validate configuration consistency. Returns list of warnings."""
        warnings = []

        if self.risk.kelly_fraction > 0.5:
            warnings.append("Kelly fraction > 0.5 is aggressive. Consider reducing.")

        if self.execution.participation_rate > 0.10:
            warnings.append("Participation rate > 10% will cause significant market impact.")

        if self.backtest.wf_test_years < 1:
            warnings.append("Walk-forward test period < 1 year may be unreliable.")

        total_cost = self.execution.total_cost_one_way()
        if total_cost > 15:
            warnings.append(f"One-way costs {total_cost:.1f} bps are high. Check config.")

        return warnings

    @classmethod
    def from_yaml(cls, path: str) -> "PlatformConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        # Simplified loader - extend as needed
        return cls()

    def to_yaml(self, path: str) -> None:
        import dataclasses
        with open(path, "w") as f:
            yaml.dump(dataclasses.asdict(self), f, default_flow_style=False)


# Default config instance
DEFAULT_CONFIG = PlatformConfig()
