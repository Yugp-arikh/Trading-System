"""
Data Ingestion & Management Layer
==================================
Handles data loading, validation, corporate action adjustment,
survivorship-bias-aware universe construction, and caching.

Design principles:
- All price data uses adjusted prices (split + dividend adjusted)
- Universe is point-in-time to avoid survivorship bias
- Strict validation before any downstream use
"""

import logging
import hashlib
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config.settings import DataConfig, DEFAULT_CONFIG  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Validation
# ---------------------------------------------------------------------------

class DataValidator:
    """
    Strict validation of market data before use in research.
    Bad data is the #1 cause of false backtest signals.
    """

    @staticmethod
    def validate_ohlcv(df: pd.DataFrame, symbol: str) -> Tuple[bool, List[str]]:
        issues = []

        required = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            issues.append(f"Missing columns: {missing}")
            return False, issues

        # OHLC consistency
        if (df["high"] < df["low"]).any():
            n = (df["high"] < df["low"]).sum()
            issues.append(f"{n} bars where high < low")

        if (df["close"] > df["high"]).any():
            n = (df["close"] > df["high"]).sum()
            issues.append(f"{n} bars where close > high")

        if (df["close"] < df["low"]).any():
            n = (df["close"] < df["low"]).sum()
            issues.append(f"{n} bars where close < low")

        # Price sanity
        if (df["close"] <= 0).any():
            n = (df["close"] <= 0).sum()
            issues.append(f"{n} non-positive close prices")

        # Volume
        zero_vol = (df["volume"] == 0).mean()
        if zero_vol > 0.05:
            issues.append(f"{zero_vol:.1%} zero-volume days (>5% threshold)")

        # Returns outlier detection (likely bad data, not real moves)
        returns = df["close"].pct_change()
        extreme = (returns.abs() > 0.50).sum()
        if extreme > 0:
            issues.append(f"{extreme} daily moves >50% (verify corporate actions)")

        # Gaps in index
        if not df.index.is_monotonic_increasing:
            issues.append("Index is not monotonically increasing")

        if df.index.duplicated().any():
            issues.append(f"{df.index.duplicated().sum()} duplicate dates")

        valid = len(issues) == 0
        return valid, issues

    @staticmethod
    def validate_universe_coverage(
        panel: pd.DataFrame,
        min_coverage: float = 0.80
    ) -> pd.Series:
        """Return symbols with sufficient data coverage."""
        coverage = panel.notna().mean()
        return coverage[coverage >= min_coverage].index.tolist()


# ---------------------------------------------------------------------------
# Corporate Action Adjuster
# ---------------------------------------------------------------------------

class CorporateActionAdjuster:
    """
    Adjust OHLCV data for splits and dividends.
    Uses backward-adjustment (CRSP-style) so current price is always 'real'.
    Forward adjustment preserved for factor research consistency.
    """

    @staticmethod
    def adjust_splits(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
        """
        splits: DataFrame with columns [date, ratio] where ratio = new/old
        """
        df = df.copy()
        if splits.empty:
            return df

        splits = splits.sort_values("date", ascending=False)
        for _, row in splits.iterrows():
            mask = df.index < row["date"]
            adjustment = 1.0 / row["ratio"]
            df.loc[mask, ["open", "high", "low", "close"]] *= adjustment
            df.loc[mask, "volume"] /= adjustment

        return df

    @staticmethod
    def adjust_dividends(df: pd.DataFrame, dividends: pd.DataFrame) -> pd.DataFrame:
        """
        dividends: DataFrame with columns [ex_date, amount]
        Backward adjusts price for dividend amounts.
        """
        df = df.copy()
        if dividends.empty:
            return df

        dividends = dividends.sort_values("ex_date", ascending=False)
        cumulative_factor = 1.0

        for _, row in dividends.iterrows():
            ex_date = row["ex_date"]
            amount = row["amount"]

            # Get price just before ex-date for factor calculation
            pre_ex_price = df.loc[df.index < ex_date, "close"]
            if pre_ex_price.empty:
                continue

            price_before = pre_ex_price.iloc[-1]
            factor = (price_before - amount) / price_before

            mask = df.index < ex_date
            df.loc[mask, ["open", "high", "low", "close"]] *= factor
            cumulative_factor *= factor

        return df


# ---------------------------------------------------------------------------
# Point-in-Time Universe Builder
# ---------------------------------------------------------------------------

class PointInTimeUniverse:
    """
    Builds point-in-time universe to avoid survivorship bias.

    The fundamental rule: on any historical date, only include stocks
    that were ACTUALLY in the tradeable universe on that date.
    Including delisted/failed companies is REQUIRED for unbiased results.
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self._index_history: Optional[pd.DataFrame] = None

    def load_index_history(self, path: str) -> None:
        """
        Load historical index membership data.
        Format: date, symbol, index_name, market_cap
        """
        self._index_history = pd.read_csv(path, parse_dates=["date"])
        logger.info(f"Loaded index history: {len(self._index_history)} records")

    def get_universe_on_date(
        self,
        as_of_date: date,
        index: str = "NIFTY500",
        min_price: float = None,
        min_volume: float = None,
        price_data: Optional[pd.DataFrame] = None
    ) -> List[str]:
        """
        Return tradeable universe as of a specific date.
        This is the ONLY correct way to build universes for backtesting.
        """
        if self._index_history is None:
            raise RuntimeError("Load index history first via load_index_history()")

        # Filter to date and index
        mask = (
            (self._index_history["date"] == pd.Timestamp(as_of_date)) &
            (self._index_history["index_name"] == index)
        )
        universe = self._index_history[mask]["symbol"].tolist()

        # Apply liquidity filters using data available on that date
        if price_data is not None and (min_price or min_volume):
            universe = self._apply_liquidity_filters(
                universe, as_of_date, price_data, min_price, min_volume
            )

        return universe

    def _apply_liquidity_filters(
        self,
        universe: List[str],
        as_of_date: date,
        price_data: pd.DataFrame,
        min_price: Optional[float],
        min_volume: Optional[float],
    ) -> List[str]:
        lookback = 21  # 1-month lookback for liquidity check
        filtered = []

        for symbol in universe:
            if symbol not in price_data.columns:
                continue

            hist = price_data[symbol].loc[:str(as_of_date)].tail(lookback)
            if len(hist) < lookback // 2:
                continue

            if min_price and hist["close"].iloc[-1] < min_price:
                continue

            if min_volume:
                avg_vol_value = (hist["close"] * hist["volume"]).mean()
                if avg_vol_value < min_volume:
                    continue

            filtered.append(symbol)

        return filtered

    def build_panel_universe(
        self,
        start_date: str,
        end_date: str,
        rebalance_freq: str = "M"
    ) -> pd.DataFrame:
        """
        Build a panel of universe membership over time.
        Returns: DataFrame with dates as index, symbols as columns, bool values.
        """
        if self._index_history is None:
            raise RuntimeError("Load index history first")

        dates = pd.date_range(start_date, end_date, freq=rebalance_freq)
        all_symbols = self._index_history["symbol"].unique()
        panel = pd.DataFrame(False, index=dates, columns=all_symbols)

        for d in dates:
            members = self.get_universe_on_date(d.date())
            panel.loc[d, members] = True

        return panel


# ---------------------------------------------------------------------------
# Market Data Manager
# ---------------------------------------------------------------------------

class MarketDataManager:
    """
    Central data manager with caching and lazy loading.
    Designed for research workflows with large datasets.
    """

    def __init__(self, config: DataConfig = None):
        self.config = config or DEFAULT_CONFIG.data
        self._cache: Dict[str, pd.DataFrame] = {}
        self._validator = DataValidator()
        self.config.raw_dir.mkdir(parents=True, exist_ok=True)
        self.config.processed_dir.mkdir(parents=True, exist_ok=True)
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Loading

    def load_symbol(
        self,
        symbol: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        adjusted: bool = True,
        validate: bool = True,
    ) -> Optional[pd.DataFrame]:
        """Load OHLCV data for a single symbol."""
        cache_key = f"{symbol}_{start}_{end}_{adjusted}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Try parquet first (fast)
        parquet_path = self.config.processed_dir / f"{symbol}.parquet"
        csv_path = self.config.raw_dir / f"{symbol}.csv"

        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
        elif csv_path.exists():
            df = self._load_csv(csv_path)
            self._save_parquet(df, parquet_path)  # Cache as parquet
        else:
            logger.warning(f"No data found for {symbol}")
            return None

        # Parse index
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        df = df.sort_index()

        # Apply date filters
        if start:
            df = df[df.index >= start]
        if end:
            df = df[df.index <= end]

        # Validate
        if validate:
            valid, issues = self._validator.validate_ohlcv(df, symbol)
            if not valid:
                logger.warning(f"Data issues for {symbol}: {issues}")
                df = self._repair_data(df, issues)

        self._cache[cache_key] = df
        return df

    def load_panel(
        self,
        symbols: List[str],
        field: str = "close",
        start: Optional[str] = None,
        end: Optional[str] = None,
        adjusted: bool = True,
        fill_method: str = "ffill",
        min_coverage: float = 0.80,
    ) -> pd.DataFrame:
        """
        Load a panel of prices for multiple symbols.
        Returns wide DataFrame: dates x symbols.
        """
        dfs = {}
        failed = []

        for symbol in symbols:
            df = self.load_symbol(symbol, start, end, adjusted, validate=True)
            if df is not None and field in df.columns:
                dfs[symbol] = df[field]
            else:
                failed.append(symbol)

        if failed:
            logger.warning(f"Failed to load {len(failed)} symbols: {failed[:5]}...")

        if not dfs:
            raise ValueError("No valid data loaded")

        panel = pd.DataFrame(dfs)

        # Fill forward (carry last known price through non-trading days)
        if fill_method == "ffill":
            panel = panel.ffill()

        # Drop symbols with insufficient coverage
        valid_symbols = self._validator.validate_universe_coverage(panel, min_coverage)
        dropped = set(panel.columns) - set(valid_symbols)
        if dropped:
            logger.info(f"Dropped {len(dropped)} symbols for low coverage")
        panel = panel[valid_symbols]

        return panel

    def load_multi_field_panel(
        self,
        symbols: List[str],
        fields: List[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Load multiple fields as separate DataFrames.
        Returns dict: {field: DataFrame(dates x symbols)}
        """
        fields = fields or ["open", "high", "low", "close", "volume"]
        return {
            field: self.load_panel(symbols, field, start, end)
            for field in fields
        }

    # ------------------------------------------------------------------
    # Internal helpers

    def _load_csv(self, path: Path) -> pd.DataFrame:
        df = pd.read_csv(
            path,
            index_col=0,
            parse_dates=True,
            dtype={
                "open": np.float32,
                "high": np.float32,
                "low": np.float32,
                "close": np.float32,
                "volume": np.float64,
            }
        )
        df.columns = [c.lower().strip() for c in df.columns]
        return df

    def _save_parquet(self, df: pd.DataFrame, path: Path) -> None:
        df.to_parquet(path, compression="snappy", index=True)

    def _repair_data(self, df: pd.DataFrame, issues: List[str]) -> pd.DataFrame:
        """Best-effort data repair for common issues."""
        df = df.copy()

        # Remove duplicate dates
        df = df[~df.index.duplicated(keep="last")]

        # Sort index
        df = df.sort_index()

        # Clip zero prices (use previous close)
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = df[col].replace(0, np.nan).ffill()

        # Fix OHLC consistency
        df["high"] = df[["high", "open", "close"]].max(axis=1)
        df["low"] = df[["low", "open", "close"]].min(axis=1)

        return df

    # ------------------------------------------------------------------
    # Benchmark data

    def load_benchmark(
        self,
        symbol: str = "NIFTY50",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.Series:
        """Load benchmark index level."""
        df = self.load_symbol(symbol, start, end, validate=False)
        if df is None:
            raise ValueError(f"Benchmark {symbol} not found")
        return df["close"].rename(symbol)

    # ------------------------------------------------------------------
    # Cache management

    def clear_cache(self) -> None:
        self._cache.clear()
        logger.info("In-memory cache cleared")

    def get_cache_stats(self) -> Dict:
        return {
            "symbols_cached": len(self._cache),
            "estimated_memory_mb": sum(
                df.memory_usage(deep=True).sum()
                for df in self._cache.values()
            ) / 1e6
        }


# ---------------------------------------------------------------------------
# Synthetic Data Generator (for testing without real data)
# ---------------------------------------------------------------------------

class SyntheticDataGenerator:
    """
    Generate realistic synthetic OHLCV data for testing.
    Uses GBM with stochastic volatility (rough vol model approximation).
    NOT for production use - testing and development only.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def generate_symbol(
        self,
        start: str = "2015-01-01",
        end: str = "2024-01-01",
        initial_price: float = 100.0,
        annual_drift: float = 0.10,
        annual_vol: float = 0.30,
        symbol: str = "TEST",
    ) -> pd.DataFrame:
        """Generate synthetic OHLCV using GBM with stochastic vol."""
        dates = pd.date_range(start, end, freq="B")  # Business days
        n = len(dates)

        dt = 1 / 252

        # Stochastic volatility (Ornstein-Uhlenbeck for vol)
        kappa = 2.0
        theta = annual_vol
        xi = 0.3  # Vol of vol

        vol = np.zeros(n)
        vol[0] = annual_vol
        for i in range(1, n):
            dW_v = self.rng.standard_normal()
            vol[i] = max(
                0.05,
                vol[i-1] + kappa * (theta - vol[i-1]) * dt + xi * vol[i-1] * np.sqrt(dt) * dW_v
            )

        # Price process
        dW = self.rng.standard_normal(n)
        log_returns = (annual_drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * dW

        log_prices = np.log(initial_price) + np.cumsum(log_returns)
        closes = np.exp(log_prices)

        # Construct OHLC
        intraday_vol = vol * 0.5 * np.sqrt(dt)
        opens = closes * np.exp(self.rng.normal(0, intraday_vol))
        highs = np.maximum(opens, closes) * np.exp(np.abs(self.rng.normal(0, intraday_vol)))
        lows = np.minimum(opens, closes) * np.exp(-np.abs(self.rng.normal(0, intraday_vol)))

        # Volume (log-normal)
        avg_volume = 1_000_000
        volumes = self.rng.lognormal(np.log(avg_volume), 0.5, n)

        df = pd.DataFrame({
            "open": opens.astype(np.float32),
            "high": highs.astype(np.float32),
            "low": lows.astype(np.float32),
            "close": closes.astype(np.float32),
            "volume": volumes,
        }, index=dates)

        df.index.name = "date"
        return df

    def generate_universe(
        self,
        n_symbols: int = 100,
        start: str = "2015-01-01",
        end: str = "2024-01-01",
    ) -> Dict[str, pd.DataFrame]:
        """Generate a universe of correlated synthetic stocks."""
        # Simulate factor structure (market + sector factors)
        dates = pd.date_range(start, end, freq="B")
        n = len(dates)
        dt = 1 / 252

        # Market factor
        market_vol = 0.18
        market_returns = self.rng.normal(0.08 * dt, market_vol * np.sqrt(dt), n)

        symbols = {}
        sector_vols = [0.25, 0.30, 0.28, 0.22, 0.35]

        for i in range(n_symbols):
            sector = i % 5
            sector_vol = sector_vols[sector]
            beta = self.rng.uniform(0.5, 1.8)
            idio_vol = self.rng.uniform(0.10, 0.25)
            drift = self.rng.uniform(0.05, 0.20)
            initial_price = self.rng.uniform(50, 5000)

            returns = (
                beta * market_returns
                + self.rng.normal(0, sector_vol * 0.3 * np.sqrt(dt), n)  # Sector
                + self.rng.normal(drift * dt, idio_vol * np.sqrt(dt), n)  # Idiosyncratic
            )

            log_prices = np.log(initial_price) + np.cumsum(returns)
            closes = np.exp(log_prices)

            # Random delistings (survivorship bias simulation)
            if self.rng.uniform() < 0.10:  # 10% delisting rate
                delist_idx = self.rng.integers(n // 2, n)
                closes[delist_idx:] = np.nan

            # Add occasional gaps (circuit breakers, suspensions)
            for _ in range(self.rng.integers(0, 5)):
                gap_idx = self.rng.integers(0, n)
                gap_size = int(self.rng.integers(1, 5))
                closes[gap_idx:gap_idx + gap_size] = np.nan

            intraday_scale = 0.005
            opens = closes * np.exp(self.rng.normal(0, intraday_scale, n))
            highs = np.maximum(opens, closes) * (1 + np.abs(self.rng.normal(0, intraday_scale, n)))
            lows = np.minimum(opens, closes) * (1 - np.abs(self.rng.normal(0, intraday_scale, n)))
            volumes = self.rng.lognormal(np.log(500_000), 0.7, n)

            symbol = f"SYN{i:03d}"
            df = pd.DataFrame({
                "open": opens.astype(np.float32),
                "high": highs.astype(np.float32),
                "low": lows.astype(np.float32),
                "close": closes.astype(np.float32),
                "volume": volumes,
            }, index=dates)
            df.index.name = "date"
            symbols[symbol] = df

        logger.info(f"Generated {n_symbols} synthetic symbols from {start} to {end}")
        return symbols
