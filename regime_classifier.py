"""
Market Regime Classification Engine
=====================================
Identifies market regimes to enable adaptive strategy behavior.

Regime detection is NOT about predicting the future.
It's about identifying the current environment so strategies
can operate with appropriate parameters and risk levels.

Methods:
1. Rule-based regime classifier (fast, interpretable)
2. Hidden Markov Model regime detector (statistical)
3. Composite regime scoring
"""

import logging
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import zscore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Regime Definitions
# ---------------------------------------------------------------------------

class RegimeType(Enum):
    TRENDING_BULL = "trending_bull"
    TRENDING_BEAR = "trending_bear"
    RANGING_HIGH_VOL = "ranging_high_vol"
    RANGING_LOW_VOL = "ranging_low_vol"
    PANIC = "panic"
    EXPANSION = "expansion"
    COMPRESSION = "compression"
    UNKNOWN = "unknown"


# Risk multiplier per regime (how much of normal risk budget to use)
REGIME_RISK_MULTIPLIERS = {
    RegimeType.TRENDING_BULL: 1.0,
    RegimeType.TRENDING_BEAR: 0.4,
    RegimeType.RANGING_HIGH_VOL: 0.5,
    RegimeType.RANGING_LOW_VOL: 0.7,
    RegimeType.PANIC: 0.15,
    RegimeType.EXPANSION: 0.85,
    RegimeType.COMPRESSION: 0.65,
    RegimeType.UNKNOWN: 0.5,
}


# ---------------------------------------------------------------------------
# Feature Computation for Regime Detection
# ---------------------------------------------------------------------------

def compute_regime_features(
    benchmark_close: pd.Series,
    universe_close: pd.DataFrame,
    window_short: int = 21,
    window_mid: int = 63,
    window_long: int = 126,
) -> pd.DataFrame:
    """
    Compute all features needed for regime classification.
    These are market-level (not stock-level) features.
    """
    features = pd.DataFrame(index=benchmark_close.index)

    # 1. Trend metrics
    ret_short = benchmark_close.pct_change(window_short)
    ret_mid = benchmark_close.pct_change(window_mid)
    ret_long = benchmark_close.pct_change(window_long)

    features["trend_short"] = ret_short
    features["trend_mid"] = ret_mid
    features["trend_long"] = ret_long

    # MA alignment
    ma20 = benchmark_close.rolling(20).mean()
    ma50 = benchmark_close.rolling(50).mean()
    ma200 = benchmark_close.rolling(200).mean()
    features["price_above_ma200"] = (benchmark_close > ma200).astype(float)
    features["ma20_above_ma50"] = (ma20 > ma50).astype(float)
    features["ma50_above_ma200"] = (ma50 > ma200).astype(float)
    features["ma_alignment"] = (
        features["price_above_ma200"] +
        features["ma20_above_ma50"] +
        features["ma50_above_ma200"]
    ) / 3

    # 2. Volatility metrics
    log_ret = np.log(benchmark_close).diff()
    rv_21 = log_ret.rolling(21).std() * np.sqrt(252)
    rv_63 = log_ret.rolling(63).std() * np.sqrt(252)
    rv_252 = log_ret.rolling(252).std() * np.sqrt(252)

    features["rv_21"] = rv_21
    features["vol_regime"] = rv_21 / rv_252  # Short vol vs long vol
    features["vol_expanding"] = (rv_21 > rv_63).astype(float)

    # Volatility percentile (how extreme is current vol vs history?)
    features["vol_percentile"] = rv_21.rolling(252).rank(pct=True)

    # 3. Breadth (market internals)
    daily_ret = universe_close.pct_change()
    features["advance_decline"] = (daily_ret > 0).mean(axis=1)  # % stocks up on day
    features["breadth_21d"] = features["advance_decline"].rolling(21).mean()

    # % stocks above their 200-day MA
    above_200ma = pd.DataFrame(False, index=universe_close.index, columns=universe_close.columns)
    ma200_universe = universe_close.rolling(200, min_periods=100).mean()
    for col in universe_close.columns:
        above_200ma[col] = universe_close[col] > ma200_universe[col]
    features["pct_above_200ma"] = above_200ma.mean(axis=1)

    # Dispersion (high dispersion = stock-picker's market)
    features["cross_sectional_vol"] = daily_ret.std(axis=1)

    # 4. Momentum of breadth (is breadth improving or deteriorating?)
    features["breadth_momentum"] = features["pct_above_200ma"].diff(21)

    # 5. Drawdown from peak
    rolling_max = benchmark_close.rolling(252, min_periods=1).max()
    features["drawdown_from_peak"] = (benchmark_close / rolling_max) - 1

    return features


# ---------------------------------------------------------------------------
# Rule-Based Regime Classifier
# ---------------------------------------------------------------------------

class RuleBasedRegimeClassifier:
    """
    Interpretable regime classification using expert rules.

    This is the primary classifier - preferred for its interpretability
    and robustness. Statistical models (HMM) should be used to AUGMENT
    this, not replace it.

    Rules are based on:
    - Volatility level and trend
    - Market trend (breadth, price vs MA)
    - Momentum direction

    All rules use lagged data - NO lookahead.
    """

    def __init__(
        self,
        panic_vol_threshold: float = 0.35,       # Annualized vol above which = panic
        high_vol_threshold: float = 0.25,
        low_vol_threshold: float = 0.15,
        strong_trend_threshold: float = 0.05,    # >5% return in medium term
        weak_trend_threshold: float = -0.05,
        breadth_bull_threshold: float = 0.60,    # >60% stocks above 200MA = bull
        breadth_bear_threshold: float = 0.40,
    ):
        self.panic_vol = panic_vol_threshold
        self.high_vol = high_vol_threshold
        self.low_vol = low_vol_threshold
        self.strong_trend = strong_trend_threshold
        self.weak_trend = weak_trend_threshold
        self.breadth_bull = breadth_bull_threshold
        self.breadth_bear = breadth_bear_threshold

    def classify(self, features: pd.DataFrame) -> pd.Series:
        """
        Classify each date into a regime.
        Returns pd.Series of RegimeType values.
        """
        regimes = pd.Series(RegimeType.UNKNOWN, index=features.index)

        for date in features.index:
            row = features.loc[date]
            regimes[date] = self._classify_row(row)

        return regimes

    def _classify_row(self, row: pd.Series) -> RegimeType:
        """Classify a single date using cascade of rules."""

        # Handle NaN - insufficient history
        if row.isna().sum() > len(row) * 0.5:
            return RegimeType.UNKNOWN

        rv = row.get("rv_21", np.nan)
        trend_mid = row.get("trend_mid", np.nan)
        breadth = row.get("pct_above_200ma", np.nan)
        vol_pct = row.get("vol_percentile", np.nan)
        drawdown = row.get("drawdown_from_peak", np.nan)
        ma_alignment = row.get("ma_alignment", np.nan)

        # Rule 1: PANIC - extreme volatility + sharp drawdown
        if (not np.isnan(rv) and rv > self.panic_vol and
                not np.isnan(drawdown) and drawdown < -0.15):
            return RegimeType.PANIC

        # Rule 2: TRENDING BULL - strong uptrend with good breadth
        if (not np.isnan(trend_mid) and trend_mid > self.strong_trend and
                not np.isnan(breadth) and breadth > self.breadth_bull and
                not np.isnan(ma_alignment) and ma_alignment > 0.6):
            return RegimeType.TRENDING_BULL

        # Rule 3: TRENDING BEAR - strong downtrend with poor breadth
        if (not np.isnan(trend_mid) and trend_mid < self.weak_trend and
                not np.isnan(breadth) and breadth < self.breadth_bear):
            return RegimeType.TRENDING_BEAR

        # Rule 4: RANGING HIGH VOL - no trend but high vol
        if not np.isnan(rv) and rv > self.high_vol:
            if (not np.isnan(trend_mid) and
                    abs(trend_mid) < abs(self.strong_trend)):
                return RegimeType.RANGING_HIGH_VOL

        # Rule 5: COMPRESSION - very low vol (potential breakout setup)
        if (not np.isnan(vol_pct) and vol_pct < 0.25 and
                not np.isnan(rv) and rv < self.low_vol):
            return RegimeType.COMPRESSION

        # Rule 6: EXPANSION - vol starting to rise from low levels
        vol_expanding = row.get("vol_expanding", np.nan)
        if (not np.isnan(vol_pct) and 0.25 <= vol_pct <= 0.60 and
                not np.isnan(vol_expanding) and vol_expanding > 0):
            return RegimeType.EXPANSION

        # Rule 7: RANGING LOW VOL - neither trending nor extreme
        if not np.isnan(rv) and rv < self.high_vol:
            return RegimeType.RANGING_LOW_VOL

        return RegimeType.UNKNOWN


# ---------------------------------------------------------------------------
# Hidden Markov Model Regime Detector
# ---------------------------------------------------------------------------

class HMMRegimeDetector:
    """
    Hidden Markov Model for regime detection.
    Uses returns and volatility as emission variables.

    Limitations and caveats:
    - HMM parameters are NOT stable over time
    - Must be re-estimated in walk-forward fashion
    - States are NOT labeled a priori (require interpretation)
    - Use as a COMPLEMENT to rule-based, not a replacement
    """

    def __init__(self, n_states: int = 3, n_iter: int = 100, random_state: int = 42):
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self.model = None
        self._state_labels: Dict[int, RegimeType] = {}

    def fit(
        self,
        features: pd.DataFrame,
        emission_cols: List[str] = None,
    ) -> "HMMRegimeDetector":
        """
        Fit HMM to market features.
        Note: Only call this on training data - never on test data.
        """
        try:
            from hmmlearn import hmm
        except ImportError:
            logger.warning("hmmlearn not installed. pip install hmmlearn")
            return self

        emission_cols = emission_cols or ["trend_mid", "rv_21", "advance_decline"]
        available = [c for c in emission_cols if c in features.columns]

        if not available:
            raise ValueError(f"None of {emission_cols} found in features")

        X = features[available].dropna().values
        if len(X) < 50:
            raise ValueError("Insufficient data for HMM fitting")

        # Normalize features
        self._feature_mean = X.mean(axis=0)
        self._feature_std = X.std(axis=0) + 1e-8
        X_norm = (X - self._feature_mean) / self._feature_std

        self.model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type="diag",
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        self.model.fit(X_norm)
        self._emission_cols = available

        # Auto-label states by their mean return
        means = self.model.means_
        ret_idx = available.index("trend_mid") if "trend_mid" in available else 0
        sorted_states = np.argsort(means[:, ret_idx])

        if self.n_states == 3:
            self._state_labels = {
                sorted_states[0]: RegimeType.TRENDING_BEAR,
                sorted_states[1]: RegimeType.RANGING_LOW_VOL,
                sorted_states[2]: RegimeType.TRENDING_BULL,
            }
        else:
            self._state_labels = {i: RegimeType.UNKNOWN for i in range(self.n_states)}

        logger.info(f"HMM fitted: {self.n_states} states, converged={self.model.monitor_.converged}")
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Predict regime for each date."""
        if self.model is None:
            raise RuntimeError("Call fit() first")

        available = self._emission_cols
        X = features[available].fillna(method="ffill").fillna(0).values
        X_norm = (X - self._feature_mean) / self._feature_std

        raw_states = self.model.predict(X_norm)
        regime_labels = [self._state_labels.get(s, RegimeType.UNKNOWN) for s in raw_states]
        return pd.Series(regime_labels, index=features.index)

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return state probabilities for each date."""
        if self.model is None:
            raise RuntimeError("Call fit() first")

        available = self._emission_cols
        X = features[available].fillna(method="ffill").fillna(0).values
        X_norm = (X - self._feature_mean) / self._feature_std

        probs = self.model.predict_proba(X_norm)
        cols = [f"state_{i}" for i in range(self.n_states)]
        return pd.DataFrame(probs, index=features.index, columns=cols)


# ---------------------------------------------------------------------------
# Composite Regime System
# ---------------------------------------------------------------------------

class MarketRegimeSystem:
    """
    Production regime classification system combining rule-based and HMM.

    Usage pattern:
    1. During backtesting: fit HMM on training data, apply to test
    2. During live trading: use rule-based primarily (no refitting)
    3. Consensus: weight rule-based 70%, HMM 30%
    """

    def __init__(self, use_hmm: bool = True):
        self.rule_classifier = RuleBasedRegimeClassifier()
        self.hmm_detector = HMMRegimeDetector() if use_hmm else None
        self._is_fitted = False
        self._regime_history: Optional[pd.Series] = None

    def fit(
        self,
        benchmark_close: pd.Series,
        universe_close: pd.DataFrame,
        fit_hmm: bool = True,
    ) -> "MarketRegimeSystem":
        """Fit regime models on training data."""
        features = compute_regime_features(benchmark_close, universe_close)

        if fit_hmm and self.hmm_detector is not None:
            try:
                self.hmm_detector.fit(features)
            except Exception as e:
                logger.warning(f"HMM fitting failed: {e}. Using rule-based only.")
                self.hmm_detector = None

        self._fitted_features = features
        self._is_fitted = True
        return self

    def classify(
        self,
        benchmark_close: pd.Series,
        universe_close: pd.DataFrame,
    ) -> pd.Series:
        """
        Classify all dates into regimes.
        Returns pd.Series(RegimeType) indexed by date.
        """
        features = compute_regime_features(benchmark_close, universe_close)

        # Rule-based classification
        rule_regimes = self.rule_classifier.classify(features)

        # HMM classification (if available and fitted)
        if self.hmm_detector is not None and self.hmm_detector.model is not None:
            try:
                hmm_regimes = self.hmm_detector.predict(features)
                # Consensus: prefer rule-based but use HMM to upgrade UNKNOWN
                consensus = rule_regimes.copy()
                unknown_mask = consensus == RegimeType.UNKNOWN
                consensus[unknown_mask] = hmm_regimes[unknown_mask]
                rule_regimes = consensus
            except Exception as e:
                logger.warning(f"HMM prediction failed: {e}. Using rule-based only.")

        self._regime_history = rule_regimes
        return rule_regimes

    def get_current_regime(
        self,
        benchmark_close: pd.Series,
        universe_close: pd.DataFrame,
    ) -> Tuple[RegimeType, float]:
        """
        Get current regime and its risk multiplier.
        Returns (regime, risk_multiplier).
        """
        regimes = self.classify(benchmark_close, universe_close)
        current = regimes.iloc[-1]
        multiplier = REGIME_RISK_MULTIPLIERS.get(current, 0.5)
        return current, multiplier

    def get_regime_statistics(self) -> pd.DataFrame:
        """
        Descriptive statistics by regime.
        Call after classify() to get summary stats.
        """
        if self._regime_history is None:
            raise RuntimeError("Call classify() first")

        regime_names = self._regime_history.apply(lambda x: x.value if isinstance(x, RegimeType) else x)
        stats = []

        for regime in regime_names.unique():
            mask = regime_names == regime
            count = mask.sum()
            duration = _compute_avg_duration(regime_names, regime)
            stats.append({
                "regime": regime,
                "count": count,
                "pct_time": count / len(regime_names),
                "avg_duration_days": duration,
            })

        return pd.DataFrame(stats).sort_values("pct_time", ascending=False)

    def get_risk_multiplier(self, regime: RegimeType) -> float:
        return REGIME_RISK_MULTIPLIERS.get(regime, 0.5)


def _compute_avg_duration(regime_series: pd.Series, target_regime: str) -> float:
    """Compute average consecutive run length for a regime."""
    durations = []
    count = 0
    for v in regime_series:
        if v == target_regime:
            count += 1
        else:
            if count > 0:
                durations.append(count)
            count = 0
    if count > 0:
        durations.append(count)
    return np.mean(durations) if durations else 0.0
