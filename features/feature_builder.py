"""
Feature Engineering Pipeline
==============================
Institutional-grade feature construction for NSE equities research.

Design principles:
- All features computed with strict lookahead-free logic
- Features normalized cross-sectionally where appropriate
- Computationally efficient via vectorized pandas/numpy
- Features grouped by category for factor analysis

Feature categories:
  1. Momentum features
  2. Volatility features
  3. Trend/structure features
  4. Volume/flow features
  5. Cross-sectional rank features
  6. Statistical features (skew, Hurst, autocorr)
  7. Regime-conditional features
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import skew, kurtosis

from config.settings import FeatureConfig, DEFAULT_CONFIG

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Safe element-wise division avoiding divide-by-zero."""
    return a.div(b.replace(0, np.nan))


def _rolling_apply(series: pd.Series, window: int, func) -> pd.Series:
    """Apply function over rolling window."""
    return series.rolling(window, min_periods=window // 2).apply(func, raw=True)


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Rank symbols cross-sectionally on each date. Returns 0-1 percentile ranks."""
    return df.rank(axis=1, pct=True, na_option="keep")


def cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score normalize cross-sectionally on each date."""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def winsorize_panel(df: pd.DataFrame, limits: Tuple[float, float] = (0.01, 0.99)) -> pd.DataFrame:
    """Winsorize at specified quantiles cross-sectionally."""
    lo = df.quantile(limits[0], axis=1)
    hi = df.quantile(limits[1], axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


# ---------------------------------------------------------------------------
# 1. Momentum Features
# ---------------------------------------------------------------------------

class MomentumFeatures:
    """
    Price momentum features across multiple timeframes.

    Note on the skip-month convention:
    - Standard academic momentum (Jegadeesh & Titman, 1993) uses 12-1 momentum:
      12-month return excluding the most recent month.
    - This avoids conflating momentum with short-term mean reversion.
    - We follow this convention across all lookbacks.
    """

    @staticmethod
    def total_return(
        close: pd.DataFrame,
        lookback: int,
        skip_recent: int = 21,
    ) -> pd.DataFrame:
        """
        Total price return over lookback period, skipping most recent `skip_recent` days.
        This is the canonical cross-sectional momentum signal.
        """
        past_price = close.shift(skip_recent + lookback)
        recent_price = close.shift(skip_recent)
        return _safe_div(recent_price, past_price) - 1

    @staticmethod
    def log_momentum(
        close: pd.DataFrame,
        lookback: int,
        skip_recent: int = 21,
    ) -> pd.DataFrame:
        """Log-return version (more normally distributed)."""
        past_price = close.shift(skip_recent + lookback)
        recent_price = close.shift(skip_recent)
        return np.log(_safe_div(recent_price, past_price))

    @staticmethod
    def momentum_12_1(close: pd.DataFrame) -> pd.DataFrame:
        """Classic 12-1 momentum: 252 day return excluding last 21 days."""
        return MomentumFeatures.total_return(close, 252 - 21, skip_recent=21)

    @staticmethod
    def momentum_stability(close: pd.DataFrame, lookback: int = 252) -> pd.DataFrame:
        """
        Fraction of rolling windows in which the stock was positive.
        Measures consistency of momentum, not just magnitude.
        Stable momentum > erratic momentum for out-of-sample persistence.
        """
        returns = close.pct_change()
        # Rolling count of positive returns
        positive = (returns > 0).rolling(lookback, min_periods=lookback // 2).mean()
        return positive

    @staticmethod
    def momentum_acceleration(close: pd.DataFrame, fast: int = 63, slow: int = 126) -> pd.DataFrame:
        """
        Momentum acceleration: is short-term momentum stronger than long-term?
        Positive = accelerating, Negative = decelerating.
        """
        mom_fast = MomentumFeatures.total_return(close, fast, skip_recent=0)
        mom_slow = MomentumFeatures.total_return(close, slow, skip_recent=0)
        return mom_fast - mom_slow

    @staticmethod
    def residual_momentum(
        close: pd.DataFrame,
        benchmark: pd.Series,
        lookback: int = 252,
        skip_recent: int = 21,
    ) -> pd.DataFrame:
        """
        Momentum after removing market factor (alpha momentum).
        Tends to be more robust than raw price momentum.
        Reference: Blitz, Huij & Martens (2011)
        """
        returns = close.pct_change()
        bm_returns = benchmark.pct_change()

        residuals = {}
        for col in returns.columns:
            y = returns[col].dropna()
            x = bm_returns.reindex(y.index).dropna()
            common = y.index.intersection(x.index)
            if len(common) < 60:
                continue

            # Rolling regression residuals
            y_c, x_c = y[common], x[common]
            rolling_beta = y_c.rolling(lookback, min_periods=60).cov(x_c) / \
                           x_c.rolling(lookback, min_periods=60).var()
            rolling_alpha = y_c.rolling(lookback, min_periods=60).mean() - \
                            rolling_beta * x_c.rolling(lookback, min_periods=60).mean()
            resid = y_c - rolling_beta * x_c - rolling_alpha
            residuals[col] = resid.rolling(lookback - skip_recent, min_periods=60).sum().shift(skip_recent)

        return pd.DataFrame(residuals, index=close.index)

    @staticmethod
    def multi_timeframe_momentum(close: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Compute momentum at multiple timeframes. Returns named dict."""
        return {
            "mom_1m": MomentumFeatures.total_return(close, 21, skip_recent=0),
            "mom_3m": MomentumFeatures.total_return(close, 63, skip_recent=0),
            "mom_6m": MomentumFeatures.total_return(close, 126, skip_recent=21),
            "mom_12m": MomentumFeatures.total_return(close, 252, skip_recent=21),
            "mom_12_1": MomentumFeatures.momentum_12_1(close),
            "mom_accel": MomentumFeatures.momentum_acceleration(close),
            "mom_stability": MomentumFeatures.momentum_stability(close),
        }


# ---------------------------------------------------------------------------
# 2. Volatility Features
# ---------------------------------------------------------------------------

class VolatilityFeatures:
    """
    Realized and implied volatility metrics.
    Volatility features are critical for regime detection and sizing.
    """

    @staticmethod
    def realized_vol(
        close: pd.DataFrame,
        window: int = 21,
        annualize: bool = True,
    ) -> pd.DataFrame:
        """Realized volatility from daily log returns."""
        log_ret = np.log(close).diff()
        rv = log_ret.rolling(window, min_periods=window // 2).std()
        if annualize:
            rv = rv * np.sqrt(252)
        return rv

    @staticmethod
    def parkinson_vol(
        high: pd.DataFrame,
        low: pd.DataFrame,
        window: int = 21,
        annualize: bool = True,
    ) -> pd.DataFrame:
        """
        Parkinson volatility estimator using high-low range.
        More efficient than close-to-close (uses intraday information).
        ~5x more efficient than close-to-close estimator.
        """
        log_hl = np.log(high / low)
        pv = (log_hl**2 / (4 * np.log(2))).rolling(window, min_periods=window // 2).mean().apply(np.sqrt)
        if annualize:
            pv = pv * np.sqrt(252)
        return pv

    @staticmethod
    def garman_klass_vol(
        open_: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        close: pd.DataFrame,
        window: int = 21,
        annualize: bool = True,
    ) -> pd.DataFrame:
        """
        Garman-Klass volatility estimator.
        Uses OHLC data. Most efficient among classic estimators.
        """
        log_hl = np.log(high / low)
        log_co = np.log(close / open_)
        gk = (0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2)
        gk_vol = gk.rolling(window, min_periods=window // 2).mean().apply(np.sqrt)
        if annualize:
            gk_vol = gk_vol * np.sqrt(252)
        return gk_vol

    @staticmethod
    def volatility_percentile(
        close: pd.DataFrame,
        short_window: int = 21,
        long_window: int = 252,
    ) -> pd.DataFrame:
        """
        Current volatility percentile vs trailing history.
        Key for regime classification and breakout identification.
        0 = historically calm, 1 = historically extreme.
        """
        rv = VolatilityFeatures.realized_vol(close, short_window)
        pct = rv.rolling(long_window, min_periods=long_window // 2).rank(pct=True)
        return pct

    @staticmethod
    def volatility_ratio(
        close: pd.DataFrame,
        fast: int = 21,
        slow: int = 126,
    ) -> pd.DataFrame:
        """Short-term vol / long-term vol. < 1 = vol compression, > 1 = expansion."""
        rv_fast = VolatilityFeatures.realized_vol(close, fast)
        rv_slow = VolatilityFeatures.realized_vol(close, slow)
        return _safe_div(rv_fast, rv_slow)

    @staticmethod
    def atr(
        high: pd.DataFrame,
        low: pd.DataFrame,
        close: pd.DataFrame,
        window: int = 14,
    ) -> pd.DataFrame:
        """
        Average True Range. Primary input for position sizing.
        ATR captures intraday range including overnight gaps.
        """
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ]).groupby(level=0).max()

        # Use Wilder smoothing (EMA with alpha=1/n)
        return tr.ewm(span=window, adjust=False, min_periods=window // 2).mean()

    @staticmethod
    def atr_pct(
        high: pd.DataFrame,
        low: pd.DataFrame,
        close: pd.DataFrame,
        window: int = 14,
    ) -> pd.DataFrame:
        """ATR as percentage of price. Useful for cross-sectional comparison."""
        return _safe_div(VolatilityFeatures.atr(high, low, close, window), close)

    @staticmethod
    def volatility_compression(
        close: pd.DataFrame,
        short_window: int = 10,
        long_window: int = 63,
    ) -> pd.DataFrame:
        """
        Detect volatility compression (potential breakout setup).
        Returns True where vol is compressed relative to history.
        """
        vol_ratio = VolatilityFeatures.volatility_ratio(close, short_window, long_window)
        return vol_ratio < 0.7  # Vol is 30% below its longer-term average

    @staticmethod
    def multi_timeframe_volatility(
        close: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        open_: pd.DataFrame = None,
    ) -> Dict[str, pd.DataFrame]:
        result = {
            "rv_10d": VolatilityFeatures.realized_vol(close, 10),
            "rv_21d": VolatilityFeatures.realized_vol(close, 21),
            "rv_63d": VolatilityFeatures.realized_vol(close, 63),
            "rv_pct": VolatilityFeatures.volatility_percentile(close),
            "vol_ratio": VolatilityFeatures.volatility_ratio(close),
            "atr_pct": VolatilityFeatures.atr_pct(high, low, close),
        }
        if open_ is not None:
            result["gk_vol"] = VolatilityFeatures.garman_klass_vol(open_, high, low, close)
        else:
            result["gk_vol"] = VolatilityFeatures.garman_klass_vol(close, high, low, close)
        return result


# ---------------------------------------------------------------------------
# 3. Trend & Structure Features
# ---------------------------------------------------------------------------

class TrendFeatures:
    """
    Trend quality and strength metrics.
    Avoids simplistic MA crossovers - focuses on structural trend quality.
    """

    @staticmethod
    def trend_efficiency(close: pd.DataFrame, window: int = 63) -> pd.DataFrame:
        """
        Kaufman Efficiency Ratio (ER): |net change| / sum(|daily changes|)
        0 = random walk, 1 = perfectly smooth trend.
        High ER = strong directional trend.
        """
        net_change = close.diff(window).abs()
        path_length = close.diff().abs().rolling(window, min_periods=window // 2).sum()
        return _safe_div(net_change, path_length)

    @staticmethod
    def price_vs_ma(close: pd.DataFrame, window: int = 200) -> pd.DataFrame:
        """Price relative to moving average. Directional filter."""
        ma = close.rolling(window, min_periods=window // 2).mean()
        return _safe_div(close, ma) - 1

    @staticmethod
    def ma_slope(close: pd.DataFrame, window: int = 50, slope_window: int = 10) -> pd.DataFrame:
        """Normalized slope of moving average. Trend direction and strength."""
        ma = close.rolling(window, min_periods=window // 2).mean()
        return _safe_div(ma.diff(slope_window), ma)

    @staticmethod
    def distance_from_high(close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
        """Distance from N-day high. Drawdown from peak."""
        rolling_high = close.rolling(window, min_periods=window // 2).max()
        return _safe_div(close, rolling_high) - 1  # Negative = below high

    @staticmethod
    def new_high_flag(close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
        """Binary: is price at new N-day high? Strong momentum continuation signal."""
        rolling_high = close.rolling(window, min_periods=window).max()
        return (close >= rolling_high).astype(float)

    @staticmethod
    def price_position(close: pd.DataFrame, window: int = 52) -> pd.DataFrame:
        """
        Price position within N-period range (0-1).
        1 = at top of range, 0 = at bottom of range.
        Related to Williams %R concept but used statistically.
        """
        rolling_max = close.rolling(window, min_periods=window // 2).max()
        rolling_min = close.rolling(window, min_periods=window // 2).min()
        return _safe_div(close - rolling_min, rolling_max - rolling_min)

    @staticmethod
    def consecutive_up_days(close: pd.DataFrame, window: int = 10) -> pd.DataFrame:
        """Rolling fraction of up days. Momentum persistence proxy."""
        up = (close.diff() > 0).astype(float)
        return up.rolling(window, min_periods=window // 2).mean()

    @staticmethod
    def multi_ma_alignment(close: pd.DataFrame, windows: List[int] = None) -> pd.DataFrame:
        """
        MA alignment score: fraction of MAs that are in bullish alignment.
        (price > MA10 > MA50 > MA200 = fully aligned = score 1.0)
        Institutional trend confirmation filter.
        """
        if windows is None:
            windows = [10, 21, 50, 200]

        mas = {w: close.rolling(w, min_periods=w // 2).mean() for w in windows}
        score = pd.DataFrame(0.0, index=close.index, columns=close.columns)

        # Each MA condition adds to score
        score += (close > mas[windows[0]]).astype(float)  # Price > fastest MA
        for i in range(len(windows) - 1):
            score += (mas[windows[i]] > mas[windows[i+1]]).astype(float)

        return score / len(windows)


# ---------------------------------------------------------------------------
# 4. Volume / Flow Features
# ---------------------------------------------------------------------------

class VolumeFeatures:
    """
    Volume-based features as proxies for institutional flow.
    Volume alone is noise; it's the relationship between volume and price that matters.
    """

    @staticmethod
    def volume_zscore(volume: pd.DataFrame, window: int = 21) -> pd.DataFrame:
        """Z-score of volume vs trailing average. Unusual volume detection."""
        log_vol = np.log(volume.replace(0, np.nan))
        mean = log_vol.rolling(window, min_periods=window // 2).mean()
        std = log_vol.rolling(window, min_periods=window // 2).std()
        return _safe_div(log_vol - mean, std)

    @staticmethod
    def volume_trend(volume: pd.DataFrame, window: int = 21) -> pd.DataFrame:
        """Volume relative to moving average. Trend in volume."""
        vol_ma = volume.rolling(window, min_periods=window // 2).mean()
        return _safe_div(volume, vol_ma) - 1

    @staticmethod
    def on_balance_volume(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        """OBV: cumulative volume signed by price direction."""
        direction = np.sign(close.diff())
        return (direction * volume).cumsum()

    @staticmethod
    def obv_trend(close: pd.DataFrame, volume: pd.DataFrame, window: int = 21) -> pd.DataFrame:
        """OBV momentum: is buying volume accumulating or distributing?"""
        obv = VolumeFeatures.on_balance_volume(close, volume)
        obv_ma = obv.rolling(window, min_periods=window // 2).mean()
        return _safe_div(obv - obv_ma, obv.rolling(window).std().replace(0, np.nan))

    @staticmethod
    def price_volume_trend(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        """PVT: volume-weighted price rate of change. Better than raw OBV."""
        return (close.pct_change() * volume).cumsum()

    @staticmethod
    def dollar_volume(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        """Dollar value traded. Primary liquidity measure."""
        return close * volume

    @staticmethod
    def amihud_illiquidity(
        close: pd.DataFrame,
        volume: pd.DataFrame,
        window: int = 21,
    ) -> pd.DataFrame:
        """
        Amihud illiquidity ratio: |return| / dollar volume.
        Higher = less liquid (price moves more per dollar of volume).
        Critical for sizing and filtering in Indian small/mid caps.
        """
        abs_ret = close.pct_change().abs()
        dv = VolumeFeatures.dollar_volume(close, volume)
        illiq = _safe_div(abs_ret, dv) * 1e6  # Scale to reasonable units
        return illiq.rolling(window, min_periods=window // 2).mean()


# ---------------------------------------------------------------------------
# 5. Statistical Features
# ---------------------------------------------------------------------------

class StatisticalFeatures:
    """
    Higher-order statistical features: Hurst, autocorrelation, skewness.
    These capture return distribution properties useful for strategy selection.
    """

    @staticmethod
    def rolling_skewness(close: pd.DataFrame, window: int = 63) -> pd.DataFrame:
        """Rolling skewness of returns. Negative skew = crash risk."""
        returns = close.pct_change()
        return returns.rolling(window, min_periods=window // 2).skew()

    @staticmethod
    def rolling_kurtosis(close: pd.DataFrame, window: int = 63) -> pd.DataFrame:
        """Rolling excess kurtosis (fat tails). High kurtosis = fat tail risk."""
        returns = close.pct_change()
        return returns.rolling(window, min_periods=window // 2).kurt()

    @staticmethod
    def autocorrelation_1d(close: pd.DataFrame, window: int = 63) -> pd.DataFrame:
        """
        Lag-1 autocorrelation of returns.
        Positive = momentum tendency, Negative = mean reversion tendency.
        Key input for regime classification.
        """
        returns = close.pct_change()
        def autocorr(x):
            if len(x) < 10 or np.std(x) == 0:
                return np.nan
            return np.corrcoef(x[:-1], x[1:])[0, 1]
        return returns.rolling(window, min_periods=window // 2).apply(autocorr, raw=True)

    @staticmethod
    def hurst_exponent(close: pd.DataFrame, window: int = 100) -> pd.DataFrame:
        """
        Hurst exponent via R/S analysis.
        H > 0.5 = persistent (trending), H < 0.5 = antipersistent (mean-reverting),
        H = 0.5 = random walk.
        Use to select momentum vs mean-reversion strategy.
        """
        def _hurst(ts: np.ndarray) -> float:
            """R/S analysis for Hurst estimation."""
            ts = ts[~np.isnan(ts)]
            n = len(ts)
            if n < 20:
                return np.nan

            lags = range(2, min(n // 2, 20))
            rs_values = []
            for lag in lags:
                segments = [ts[i:i+lag] for i in range(0, n - lag + 1, lag)]
                rs_seg = []
                for seg in segments:
                    if len(seg) < 2:
                        continue
                    mean = np.mean(seg)
                    deviations = np.cumsum(seg - mean)
                    r = np.max(deviations) - np.min(deviations)
                    s = np.std(seg, ddof=1)
                    if s > 0:
                        rs_seg.append(r / s)
                if rs_seg:
                    rs_values.append((lag, np.mean(rs_seg)))

            if len(rs_values) < 2:
                return np.nan

            lags_arr = np.log([x[0] for x in rs_values])
            rs_arr = np.log([x[1] for x in rs_values])
            H, _, _, _, _ = stats.linregress(lags_arr, rs_arr)
            return H

        log_prices = np.log(close)
        return log_prices.rolling(window, min_periods=window // 2).apply(_hurst, raw=True)

    @staticmethod
    def zscore_price(close: pd.DataFrame, window: int = 126) -> pd.DataFrame:
        """Z-score of price vs rolling mean. Mean reversion signal."""
        mean = close.rolling(window, min_periods=window // 2).mean()
        std = close.rolling(window, min_periods=window // 2).std()
        return _safe_div(close - mean, std)

    @staticmethod
    def rolling_beta(
        close: pd.DataFrame,
        benchmark: pd.Series,
        window: int = 126,
    ) -> pd.DataFrame:
        """
        Rolling beta to benchmark.
        Useful for factor exposure analysis and hedge ratio calculation.
        """
        returns = close.pct_change()
        bm_returns = benchmark.pct_change()

        betas = {}
        for col in returns.columns:
            cov = returns[col].rolling(window, min_periods=window // 2).cov(bm_returns)
            var = bm_returns.rolling(window, min_periods=window // 2).var()
            betas[col] = _safe_div(cov, var)

        return pd.DataFrame(betas, index=close.index)


# ---------------------------------------------------------------------------
# 6. Cross-Sectional / Relative Features
# ---------------------------------------------------------------------------

class CrossSectionalFeatures:
    """
    Relative strength and cross-sectional ranking.
    The core of systematic equity momentum strategies.
    """

    @staticmethod
    def relative_strength(
        close: pd.DataFrame,
        benchmark: pd.Series,
        window: int = 126,
    ) -> pd.DataFrame:
        """
        Stock return relative to benchmark.
        The basis for relative momentum alpha.
        """
        stock_ret = close.pct_change(window)
        bm_ret = benchmark.pct_change(window)
        return stock_ret.sub(bm_ret, axis=0)

    @staticmethod
    def cross_sectional_momentum_rank(
        close: pd.DataFrame,
        lookback: int = 252,
        skip_recent: int = 21,
    ) -> pd.DataFrame:
        """
        Cross-sectional rank of momentum. The core ranking signal.
        Returns 0-1 percentile ranks.
        """
        mom = MomentumFeatures.total_return(close, lookback - skip_recent, skip_recent)
        return cross_sectional_rank(mom)

    @staticmethod
    def composite_rank(
        features: Dict[str, pd.DataFrame],
        weights: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Combine multiple ranked signals into composite score.
        All features are first cross-sectionally ranked then combined.
        """
        if weights is None:
            weights = {k: 1.0 / len(features) for k in features}

        # Normalize weights
        total_w = sum(weights.values())
        weights = {k: v / total_w for k, v in weights.items()}

        composite = None
        for name, feature_df in features.items():
            ranked = cross_sectional_rank(feature_df)
            weighted = ranked * weights.get(name, 0)
            if composite is None:
                composite = weighted
            else:
                composite = composite.add(weighted, fill_value=0)

        return composite


# ---------------------------------------------------------------------------
# Master Feature Builder
# ---------------------------------------------------------------------------

class FeatureBuilder:
    """
    Orchestrates all feature computation.
    Returns a MultiIndex panel: (date, symbol) x features.
    Designed for ML pipeline consumption.
    """

    def __init__(self, config: FeatureConfig = None):
        self.config = config or DEFAULT_CONFIG.features

    def build_all_features(
        self,
        close: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        open_: pd.DataFrame,
        volume: pd.DataFrame,
        benchmark: Optional[pd.Series] = None,
        include_expensive: bool = True,  # Hurst, autocorr are slow
    ) -> pd.DataFrame:
        """
        Build complete feature set.

        Returns long-format DataFrame:
        - Index: (date, symbol)
        - Columns: feature names

        All features are computed without lookahead.
        """
        logger.info("Building feature set...")
        feature_panels = {}

        # 1. Momentum features
        logger.info("  Computing momentum features...")
        mom = MomentumFeatures.multi_timeframe_momentum(close)
        feature_panels.update(mom)

        # 2. Volatility features
        logger.info("  Computing volatility features...")
        vol = VolatilityFeatures.multi_timeframe_volatility(close, high, low, open_)
        feature_panels.update(vol)

        # 3. Trend features
        logger.info("  Computing trend features...")
        feature_panels["trend_efficiency"] = TrendFeatures.trend_efficiency(close)
        feature_panels["price_vs_ma200"] = TrendFeatures.price_vs_ma(close, 200)
        feature_panels["price_vs_ma50"] = TrendFeatures.price_vs_ma(close, 50)
        feature_panels["ma_slope_50"] = TrendFeatures.ma_slope(close, 50)
        feature_panels["dist_from_52w_high"] = TrendFeatures.distance_from_high(close, 252)
        feature_panels["price_position_52w"] = TrendFeatures.price_position(close, 252)
        feature_panels["new_52w_high"] = TrendFeatures.new_high_flag(close, 252)
        feature_panels["ma_alignment"] = TrendFeatures.multi_ma_alignment(close)

        # 4. Volume features
        logger.info("  Computing volume features...")
        feature_panels["vol_zscore"] = VolumeFeatures.volume_zscore(volume)
        feature_panels["vol_trend"] = VolumeFeatures.volume_trend(volume)
        feature_panels["obv_trend"] = VolumeFeatures.obv_trend(close, volume)
        feature_panels["amihud_illiq"] = VolumeFeatures.amihud_illiquidity(close, volume)

        # 5. Statistical features (some expensive - skip if not needed)
        logger.info("  Computing statistical features...")
        feature_panels["rolling_skew"] = StatisticalFeatures.rolling_skewness(close)
        feature_panels["rolling_kurt"] = StatisticalFeatures.rolling_kurtosis(close)
        feature_panels["zscore_126"] = StatisticalFeatures.zscore_price(close)

        if include_expensive:
            logger.info("  Computing Hurst exponents (slow)...")
            feature_panels["autocorr_1d"] = StatisticalFeatures.autocorrelation_1d(close)
            feature_panels["hurst"] = StatisticalFeatures.hurst_exponent(close)

        # 6. Benchmark-relative features
        if benchmark is not None:
            logger.info("  Computing relative features...")
            feature_panels["rel_strength_6m"] = CrossSectionalFeatures.relative_strength(
                close, benchmark, 126
            )
            feature_panels["rolling_beta"] = StatisticalFeatures.rolling_beta(
                close, benchmark
            )

        # 7. Cross-sectional ranks (applied to existing features)
        logger.info("  Computing cross-sectional ranks...")
        for name in ["mom_12_1", "rv_21d", "trend_efficiency", "rel_strength_6m"]:
            if name in feature_panels:
                feature_panels[f"rank_{name}"] = cross_sectional_rank(feature_panels[name])

        # 8. Composite ranking signal
        rank_features = {
            k: v for k, v in feature_panels.items()
            if k.startswith("rank_")
        }
        if rank_features:
            feature_panels["composite_rank"] = CrossSectionalFeatures.composite_rank(rank_features)

        # Stack to long format
        logger.info("  Stacking to long format...")
        long_df = self._stack_panels(feature_panels)

        logger.info(f"Feature build complete: {long_df.shape[1]} features, {len(long_df)} observations")
        return long_df

    def _stack_panels(self, panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Convert dict of wide DataFrames to long DataFrame."""
        stacked = {}
        for name, df in panels.items():
            stacked[name] = df.stack()

        result = pd.DataFrame(stacked)
        result.index.names = ["date", "symbol"]
        return result

    def compute_for_date(
        self,
        date: pd.Timestamp,
        close: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        open_: pd.DataFrame,
        volume: pd.DataFrame,
        benchmark: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Compute features for a single date (for live trading).
        Uses only data up to and including the given date.
        """
        # Filter to data up to date
        close_hist = close.loc[:date]
        high_hist = high.loc[:date]
        low_hist = low.loc[:date]
        volume_hist = volume.loc[:date]
        bm_hist = benchmark.loc[:date] if benchmark is not None else None

        features = self.build_all_features(
            close_hist, high_hist, low_hist, open_.loc[:date],
            volume_hist, bm_hist, include_expensive=False
        )

        # Return the last date's features
        return features.xs(date, level="date")
