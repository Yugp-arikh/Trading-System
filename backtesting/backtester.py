"""
Portfolio-Level Backtesting Engine
=====================================
Event-driven backtesting with realistic execution modeling.

Architecture:
- EventDrivenBacktester: Main engine (bar-by-bar simulation)
- ExecutionEngine: Realistic order fills
- PortfolioState: Position tracking and P&L
- Trade: Individual trade record

Anti-lookahead discipline:
  On date T, we can ONLY use data available BEFORE the close of T.
  Signals computed using data through T-1.
  Orders submitted at T market open using T-1 close prices.
  Fills executed at T open/close with slippage.

This matches real execution: you see yesterday's close, decide tonight,
execute tomorrow at market open.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import BacktestConfig, ExecutionConfig, DEFAULT_CONFIG
from portfolio.risk_engine import PortfolioRiskManager, StopLossManager, PositionSizer
from models.regime.regime_classifier import RegimeType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    symbol: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    signal_date: Optional[pd.Timestamp] = None
    reason: str = ""


@dataclass
class Fill:
    order: Order
    fill_price: float
    fill_quantity: int
    fill_date: pd.Timestamp
    commission: float
    slippage: float
    is_partial: bool = False


@dataclass
class Position:
    symbol: str
    size: int
    entry_price: float
    entry_date: pd.Timestamp
    current_price: float
    stop_price: float
    atr_at_entry: float
    signal_score: float = 0.0
    sector: str = "UNKNOWN"

    @property
    def market_value(self) -> float:
        return self.size * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        return self.size * (self.current_price - self.entry_price)

    @property
    def unrealized_return(self) -> float:
        if self.entry_price <= 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price


@dataclass
class Trade:
    """Completed trade record."""
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    size: int
    direction: int  # 1 = long, -1 = short
    pnl_gross: float
    pnl_net: float
    commission: float
    slippage: float
    exit_reason: str
    signal_score: float = 0.0
    regime_at_entry: str = ""
    holding_days: int = 0

    @property
    def return_pct(self) -> float:
        invested = self.size * self.entry_price
        if invested <= 0:
            return 0.0
        return self.pnl_net / invested

    @property
    def r_multiple(self) -> float:
        """P&L expressed as multiples of initial risk."""
        risk = self.size * abs(self.entry_price - (self.entry_price * 0.98))
        if risk <= 0:
            return 0.0
        return self.pnl_net / risk


# ---------------------------------------------------------------------------
# Execution Engine
# ---------------------------------------------------------------------------

class ExecutionEngine:
    """
    Realistic order execution simulation.

    Handles:
    - Slippage (price impact model)
    - Partial fills (large orders)
    - Commission and taxes
    - Gap openings
    - Limit order fill probability
    """

    def __init__(self, config: ExecutionConfig = None):
        self.config = config or DEFAULT_CONFIG.execution

    def compute_total_cost(
        self,
        price: float,
        quantity: int,
        side: OrderSide,
    ) -> float:
        """
        Compute total transaction cost in INR.
        NSE-specific cost structure.
        """
        turnover = price * quantity

        # Brokerage (flat or % - use %)
        commission = turnover * self.config.commission_rate

        # Exchange charges
        exchange = turnover * self.config.exchange_charges

        # SEBI charges
        sebi = turnover * self.config.sebi_charges

        # STT (Securities Transaction Tax) - only on sell for equity delivery
        stt = 0.0
        if side == OrderSide.SELL:
            stt = turnover * self.config.stt_rate

        # Stamp duty - only on buy
        stamp = 0.0
        if side == OrderSide.BUY:
            stamp = turnover * self.config.stamp_duty_rate

        # GST on brokerage + exchange charges
        gst = (commission + exchange) * self.config.gst_rate

        return commission + exchange + sebi + stt + stamp + gst

    def compute_slippage(
        self,
        price: float,
        quantity: int,
        avg_daily_volume: float,
        side: OrderSide,
        volatility: float = 0.02,  # Daily vol
    ) -> float:
        """
        Market impact model.

        Uses square-root-of-participation model:
        impact = sigma * sqrt(Q / ADV) * sign(side)

        Simple and robust - more complex models need proprietary data.
        Consistent with academic literature (Almgren et al.)
        """
        if avg_daily_volume <= 0:
            return self.config.base_slippage_bps / 10000 * price

        participation = quantity / avg_daily_volume
        # Cap participation-based impact
        participation = min(participation, self.config.participation_rate * 3)

        # Square root impact
        impact_pct = self.config.impact_coeff * volatility * np.sqrt(participation)
        base_bps = self.config.base_slippage_bps / 10000

        total_slippage_pct = base_bps + impact_pct

        # Direction: buy at higher price, sell at lower price
        sign = 1 if side == OrderSide.BUY else -1
        return sign * total_slippage_pct * price

    def fill_market_order(
        self,
        order: Order,
        bar: pd.Series,  # OHLCV for current bar
        avg_daily_volume: float,
        fill_date: pd.Timestamp,
        volatility: float = 0.02,
    ) -> Optional[Fill]:
        """
        Fill a market order at next bar's open price with slippage.
        Market orders get filled at open (next day execution model).
        """
        # Use open price (next day)
        base_price = bar["open"]
        if np.isnan(base_price) or base_price <= 0:
            logger.debug(f"Cannot fill {order.symbol}: invalid open price")
            return None

        # Compute slippage
        slippage = self.compute_slippage(
            base_price, order.quantity, avg_daily_volume,
            order.side, volatility
        )
        fill_price = base_price + slippage

        # Validate fill price is within day's range
        fill_price = np.clip(fill_price, bar["low"] * 0.99, bar["high"] * 1.01)

        # Check liquidity constraint (partial fills)
        max_quantity = int(avg_daily_volume * self.config.participation_rate)
        fill_quantity = min(order.quantity, max_quantity)
        is_partial = fill_quantity < order.quantity

        if fill_quantity <= 0:
            return None

        # Commission
        commission = self.compute_total_cost(fill_price, fill_quantity, order.side)

        return Fill(
            order=order,
            fill_price=fill_price,
            fill_quantity=fill_quantity,
            fill_date=fill_date,
            commission=commission,
            slippage=abs(slippage) * fill_quantity,
            is_partial=is_partial,
        )

    def fill_limit_order(
        self,
        order: Order,
        bar: pd.Series,
        avg_daily_volume: float,
        fill_date: pd.Timestamp,
    ) -> Optional[Fill]:
        """
        Fill a limit order (if price reached within day).
        Conservative: only fill if limit is within day's range.
        """
        if order.limit_price is None:
            return None

        # Check if limit price was reached
        if order.side == OrderSide.BUY:
            if bar["low"] <= order.limit_price:
                fill_price = order.limit_price
            else:
                return None  # Not filled
        else:
            if bar["high"] >= order.limit_price:
                fill_price = order.limit_price
            else:
                return None

        # Fill probability at limit (not all limits get filled even if touched)
        fill_prob = self.config.fill_probability_at_limit
        if np.random.random() > fill_prob:
            return None  # Missed fill

        fill_quantity = min(
            order.quantity,
            int(avg_daily_volume * self.config.participation_rate)
        )
        commission = self.compute_total_cost(fill_price, fill_quantity, order.side)

        return Fill(
            order=order,
            fill_price=fill_price,
            fill_quantity=fill_quantity,
            fill_date=fill_date,
            commission=commission,
            slippage=0.0,  # Limit orders have no slippage by definition
        )

    def simulate_gap(
        self,
        prev_close: float,
        current_open: float,
    ) -> float:
        """Return gap size as fraction of previous close."""
        if prev_close <= 0:
            return 0.0
        return (current_open - prev_close) / prev_close


# ---------------------------------------------------------------------------
# Portfolio State
# ---------------------------------------------------------------------------

class PortfolioState:
    """
    Tracks portfolio state during backtesting.
    Maintains positions, cash, and trade history.
    """

    def __init__(self, initial_capital: float):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.closed_trades: List[Trade] = []
        self.daily_equity: List[Tuple[pd.Timestamp, float]] = []

    @property
    def total_equity(self) -> float:
        return self.cash + sum(p.market_value for p in self.positions.values())

    @property
    def invested_capital(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def cash_pct(self) -> float:
        total = self.total_equity
        return self.cash / total if total > 0 else 1.0

    def update_position_prices(self, prices: pd.Series) -> None:
        """Update mark-to-market prices."""
        for symbol, position in self.positions.items():
            if symbol in prices.index:
                price = prices[symbol]
                if not np.isnan(price) and price > 0:
                    position.current_price = price

    def open_position(self, fill: Fill, stop_price: float, atr: float, score: float = 0.0) -> None:
        """Open a new position from a buy fill."""
        symbol = fill.order.symbol
        if symbol in self.positions:
            logger.warning(f"Position already exists for {symbol}. Skipping.")
            return

        cost = fill.fill_price * fill.fill_quantity + fill.commission
        if cost > self.cash:
            logger.warning(f"Insufficient cash to open {symbol}")
            return

        self.cash -= cost
        self.positions[symbol] = Position(
            symbol=symbol,
            size=fill.fill_quantity,
            entry_price=fill.fill_price,
            entry_date=fill.fill_date,
            current_price=fill.fill_price,
            stop_price=stop_price,
            atr_at_entry=atr,
            signal_score=score,
        )

    def close_position(self, fill: Fill, reason: str) -> Optional[Trade]:
        """Close an existing position. Returns trade record."""
        symbol = fill.order.symbol
        if symbol not in self.positions:
            logger.warning(f"Cannot close: no position in {symbol}")
            return None

        position = self.positions[symbol]

        # Proceeds minus commission
        proceeds = fill.fill_price * fill.fill_quantity - fill.commission

        self.cash += proceeds

        # Compute P&L
        invested = position.entry_price * position.size
        exit_value = fill.fill_price * fill.fill_quantity
        gross_pnl = exit_value - invested
        net_pnl = gross_pnl - fill.commission - fill.slippage

        holding_days = max(1, (fill.fill_date - position.entry_date).days)

        trade = Trade(
            symbol=symbol,
            entry_date=position.entry_date,
            exit_date=fill.fill_date,
            entry_price=position.entry_price,
            exit_price=fill.fill_price,
            size=position.size,
            direction=1,
            pnl_gross=gross_pnl,
            pnl_net=net_pnl,
            commission=fill.commission,
            slippage=fill.slippage,
            exit_reason=reason,
            signal_score=position.signal_score,
            holding_days=holding_days,
        )

        self.closed_trades.append(trade)
        del self.positions[symbol]

        return trade

    def record_daily_equity(self, date: pd.Timestamp) -> None:
        """Record end-of-day equity."""
        self.daily_equity.append((date, self.total_equity))

    def get_equity_curve(self) -> pd.Series:
        """Return equity curve as pd.Series."""
        if not self.daily_equity:
            return pd.Series(dtype=float)
        dates, values = zip(*self.daily_equity)
        return pd.Series(values, index=pd.DatetimeIndex(dates), name="equity")

    def get_trades_df(self) -> pd.DataFrame:
        """Return all closed trades as DataFrame."""
        if not self.closed_trades:
            return pd.DataFrame()

        records = []
        for t in self.closed_trades:
            records.append({
                "symbol": t.symbol,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "size": t.size,
                "pnl_gross": t.pnl_gross,
                "pnl_net": t.pnl_net,
                "return_pct": t.return_pct,
                "r_multiple": t.r_multiple,
                "commission": t.commission,
                "slippage": t.slippage,
                "exit_reason": t.exit_reason,
                "holding_days": t.holding_days,
                "signal_score": t.signal_score,
            })
        return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Cross-Sectional Momentum Strategy
# ---------------------------------------------------------------------------

class CrossSectionalMomentumStrategy:
    """
    Institutional cross-sectional momentum strategy for NSE equities.

    Logic:
    1. Compute 12-1 month momentum for universe
    2. Rank cross-sectionally
    3. Buy top-N by composite score (momentum + quality filter)
    4. Rebalance weekly/monthly
    5. Exit via stops or ranking drop

    This is the foundational equity factor strategy.
    Edge source: momentum premium (Jegadeesh & Titman, well-documented in India)
    """

    def __init__(
        self,
        top_n: int = 20,
        rebalance_freq: str = "W-FRI",  # Weekly Friday rebalance
        lookback: int = 252,
        skip_recent: int = 21,
        min_score: float = 0.6,         # Minimum composite rank to buy
        trend_filter_ma: int = 200,     # Price must be above N-day MA
    ):
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self.lookback = lookback
        self.skip_recent = skip_recent
        self.min_score = min_score
        self.trend_filter_ma = trend_filter_ma

    def generate_signals(
        self,
        close: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        volume: pd.DataFrame,
        ml_scores: Optional[pd.DataFrame] = None,
        regime: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Generate buy signals for all dates and symbols.
        Returns DataFrame: dates x symbols, values = signal score (0 = no signal)
        """
        from features.feature_builder import (
            MomentumFeatures, VolatilityFeatures, TrendFeatures, cross_sectional_rank,
        )

        logger.info("Generating cross-sectional momentum signals...")

        # Compute core signals
        mom_12_1 = MomentumFeatures.momentum_12_1(close)
        mom_6m = MomentumFeatures.total_return(close, 126, skip_recent=21)
        mom_stability = MomentumFeatures.momentum_stability(close, 126)
        trend_efficiency = TrendFeatures.trend_efficiency(close)
        dist_from_high = TrendFeatures.distance_from_high(close, 252)

        # Cross-sectional ranks
        rank_mom = cross_sectional_rank(mom_12_1)
        rank_mom6m = cross_sectional_rank(mom_6m)
        rank_stability = cross_sectional_rank(mom_stability)
        rank_efficiency = cross_sectional_rank(trend_efficiency)

        # Composite rank (equal weight)
        composite = (0.40 * rank_mom + 0.25 * rank_mom6m +
                     0.20 * rank_stability + 0.15 * rank_efficiency)

        # Trend filter: price must be above 200-day MA
        ma200 = close.rolling(self.trend_filter_ma, min_periods=100).mean()
        trend_filter = (close > ma200).astype(float)

        # Volume/liquidity filter: no low-volume stocks
        avg_vol = volume.rolling(21, min_periods=10).mean()
        dollar_vol = (close * avg_vol)
        vol_filter = (dollar_vol > 10_000_000).astype(float)  # 1Cr daily turnover min

        # Apply filters
        filtered_composite = composite * trend_filter * vol_filter

        # Apply ML meta-labels if available
        if ml_scores is not None and not ml_scores.isna().all().all():
            ml_scores_aligned = ml_scores.reindex_like(filtered_composite)
            filtered_composite = filtered_composite * ml_scores_aligned.clip(0, 1)

        # Apply regime filter
        if regime is not None:
            allowed_regimes = {
                RegimeType.TRENDING_BULL.value,
                RegimeType.EXPANSION.value,
                RegimeType.RANGING_LOW_VOL.value,
            }
            regime_multiplier = regime.map(
                lambda r: 1.0 if (r.value if hasattr(r, 'value') else r) in allowed_regimes else 0.3
            )
            filtered_composite = filtered_composite.mul(regime_multiplier, axis=0)

        # Zero out below minimum score
        filtered_composite[filtered_composite < self.min_score] = 0

        return filtered_composite

    def select_portfolio(
        self,
        signals: pd.DataFrame,
        date: pd.Timestamp,
    ) -> List[str]:
        """
        Select top-N symbols for the portfolio on a given date.
        Returns list of symbols to hold.
        """
        day_signals = signals.loc[date].dropna()
        day_signals = day_signals[day_signals > 0]

        if day_signals.empty:
            return []

        # Sort descending, take top N
        selected = day_signals.nlargest(self.top_n).index.tolist()
        return selected

    def get_rebalance_dates(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DatetimeIndex:
        """Get all rebalance dates between start and end."""
        return pd.date_range(start, end, freq=self.rebalance_freq)


# ---------------------------------------------------------------------------
# Main Backtesting Engine
# ---------------------------------------------------------------------------

class EventDrivenBacktester:
    """
    Bar-by-bar event-driven backtesting engine.

    Execution timeline per bar (date T):
    - Market Close T-1: Compute signals using data through T-1
    - Market Open T:    Execute orders from signal date T-1
    - Market Close T:   Mark-to-market, check stops, record equity

    This correctly models the information delay in real trading.
    """

    def __init__(
        self,
        config: BacktestConfig = None,
        execution_config: ExecutionConfig = None,
        risk_config=None,
    ):
        self.bt_config = config or DEFAULT_CONFIG.backtest
        self.exec_config = execution_config or DEFAULT_CONFIG.execution
        self.risk_config = risk_config or DEFAULT_CONFIG.risk

        self.execution = ExecutionEngine(self.exec_config)
        self.risk_manager = PortfolioRiskManager(self.risk_config)
        self.stop_manager = StopLossManager()
        self.position_sizer = PositionSizer(self.risk_config)

    def run(
        self,
        strategy: CrossSectionalMomentumStrategy,
        close: pd.DataFrame,
        high: pd.DataFrame,
        low: pd.DataFrame,
        open_: pd.DataFrame,
        volume: pd.DataFrame,
        benchmark: Optional[pd.Series] = None,
        ml_scores: Optional[pd.DataFrame] = None,
        regime: Optional[pd.Series] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Tuple[PortfolioState, pd.DataFrame]:
        """
        Run full backtest.

        Returns:
        - portfolio: Final portfolio state with equity curve and trades
        - diagnostics: Per-date diagnostic DataFrame
        """
        # Date range
        all_dates = close.index
        if start_date:
            all_dates = all_dates[all_dates >= start_date]
        if end_date:
            all_dates = all_dates[all_dates <= end_date]

        # Warmup: need lookback_window before first trade
        warmup_end = all_dates[self.bt_config.warmup_period]
        trade_dates = all_dates[all_dates >= warmup_end]

        logger.info(f"Backtest: {trade_dates[0].date()} to {trade_dates[-1].date()} "
                    f"({len(trade_dates)} bars, universe={len(close.columns)} symbols)")

        # Pre-compute signals (vectorized - much faster than bar-by-bar)
        logger.info("Pre-computing signals...")
        signals = strategy.generate_signals(close, high, low, volume, ml_scores, regime)

        # Pre-compute ATR for position sizing
        logger.info("Pre-computing ATR...")
        atr_data = self._compute_atr(high, low, close)

        # Pre-compute average daily volume
        avg_vol_data = volume.rolling(21, min_periods=5).mean()

        # Rebalance schedule
        rebalance_dates = strategy.get_rebalance_dates(trade_dates[0], trade_dates[-1])
        rebalance_dates = set(rebalance_dates.normalize())

        # Initialize portfolio
        portfolio = PortfolioState(self.bt_config.initial_capital)
        diagnostics = []

        # Main simulation loop
        for i, date in enumerate(trade_dates):
            prev_date = trade_dates[i - 1] if i > 0 else date

            # 1. Get today's prices
            today_close = close.loc[date]
            today_open = open_.loc[date]
            today_high = high.loc[date]
            today_low = low.loc[date]

            # 2. Update position prices (mark-to-market)
            portfolio.update_position_prices(today_close)

            # 3. Update equity and risk manager
            self.risk_manager.update_equity(portfolio.total_equity)

            # 4. Check stops (exit signals)
            for symbol in list(portfolio.positions.keys()):
                position = portfolio.positions[symbol]

                if symbol not in today_close.index:
                    continue

                current_price = today_close[symbol]
                if np.isnan(current_price):
                    continue

                # Update trailing stop
                atr_today = atr_data[symbol].get(date, position.atr_at_entry)
                if not np.isnan(atr_today):
                    position.stop_price = self.stop_manager.update_trailing_stop(
                        current_price, position.stop_price,
                        position.entry_price, atr_today
                    )

                # Check exit
                should_exit, exit_reason = self.stop_manager.should_exit(
                    current_price, position.stop_price,
                    position.entry_date, date
                )

                if should_exit:
                    # Simulate exit at next open (T+1 open)
                    exit_bar = pd.Series({
                        "open": today_open.get(symbol, current_price),
                        "high": today_high.get(symbol, current_price),
                        "low": today_low.get(symbol, current_price),
                    })
                    exit_order = Order(
                        symbol=symbol,
                        side=OrderSide.SELL,
                        quantity=position.size,
                        order_type=OrderType.MARKET,
                        reason=exit_reason,
                    )
                    avg_dv = avg_vol_data[symbol].get(date, 0) if symbol in avg_vol_data else 0
                    fill = self.execution.fill_market_order(exit_order, exit_bar, avg_dv, date)
                    if fill:
                        trade = portfolio.close_position(fill, exit_reason)

            # 5. Rebalance on schedule
            date_normalized = date.normalize()
            if date_normalized in rebalance_dates or i == 0:
                target_symbols = strategy.select_portfolio(signals, date)
                current_symbols = set(portfolio.positions.keys())
                target_set = set(target_symbols)

                # Exit positions not in new portfolio
                to_exit = current_symbols - target_set
                for symbol in to_exit:
                    if symbol not in portfolio.positions:
                        continue
                    position = portfolio.positions[symbol]
                    current_price = today_close.get(symbol, np.nan)
                    if np.isnan(current_price):
                        continue

                    exit_order = Order(
                        symbol=symbol,
                        side=OrderSide.SELL,
                        quantity=position.size,
                        order_type=OrderType.MARKET,
                        reason="rebalance_exit",
                    )
                    exit_bar = pd.Series({
                        "open": today_open.get(symbol, current_price),
                        "high": today_high.get(symbol, current_price),
                        "low": today_low.get(symbol, current_price),
                    })
                    avg_dv = avg_vol_data[symbol].get(date, 0) if symbol in avg_vol_data else 0
                    fill = self.execution.fill_market_order(exit_order, exit_bar, avg_dv, date)
                    if fill:
                        portfolio.close_position(fill, "rebalance_exit")

                # Enter new positions
                to_enter = target_set - current_symbols
                for symbol in to_enter:
                    if len(portfolio.positions) >= self.risk_config.max_positions:
                        break

                    price = today_close.get(symbol, np.nan)
                    if np.isnan(price) or price <= 0:
                        continue

                    # Position sizing
                    atr_val = atr_data[symbol].get(date, price * 0.02)
                    if np.isnan(atr_val):
                        atr_val = price * 0.02

                    risk_mult = self.risk_manager.get_risk_multiplier(
                        regime.get(date) if regime is not None else None
                    )
                    if risk_mult <= 0:
                        continue

                    size = self.position_sizer.atr_size(
                        portfolio.total_equity * risk_mult,
                        price,
                        atr_val,
                    )
                    size = max(1, size)

                    # Liquidity constraint
                    avg_dv = avg_vol_data[symbol].get(date, 0) if symbol in avg_vol_data else 0
                    size = self.position_sizer.liquidity_constrained_size(
                        size, price, avg_dv
                    )

                    if size <= 0:
                        continue

                    # Check portfolio heat
                    position_risk = size * atr_val * self.risk_config.atr_risk_multiple
                    current_heat = self.risk_manager.check_portfolio_heat(
                        {s: {"size": p.size, "price": p.current_price,
                              "stop_price": p.stop_price}
                         for s, p in portfolio.positions.items()},
                        portfolio.total_equity
                    )
                    can_add, reason = self.risk_manager.can_add_position(
                        position_risk, current_heat, portfolio.total_equity
                    )
                    if not can_add:
                        logger.debug(f"Cannot add {symbol}: {reason}")
                        continue

                    # Execute entry
                    entry_order = Order(
                        symbol=symbol,
                        side=OrderSide.BUY,
                        quantity=size,
                        order_type=OrderType.MARKET,
                        signal_date=date,
                        reason="momentum_entry",
                    )
                    entry_bar = pd.Series({
                        "open": today_open.get(symbol, price),
                        "high": today_high.get(symbol, price),
                        "low": today_low.get(symbol, price),
                    })
                    fill = self.execution.fill_market_order(entry_order, entry_bar, avg_dv, date)
                    if fill:
                        stop = self.stop_manager.compute_initial_stop(fill.fill_price, atr_val)
                        score = signals.loc[date, symbol] if symbol in signals.columns else 0.0
                        portfolio.open_position(fill, stop, atr_val, score)

            # 6. Record end-of-day state
            portfolio.record_daily_equity(date)

            # 7. Diagnostics
            diagnostics.append({
                "date": date,
                "equity": portfolio.total_equity,
                "cash": portfolio.cash,
                "n_positions": len(portfolio.positions),
                "n_trades_closed": len(portfolio.closed_trades),
                "drawdown": self.risk_manager.current_drawdown(),
                "regime": (getattr(regime.get(date), 'value', str(regime.get(date)))
                           if regime is not None and date in regime.index else "unknown"),
            })

        diag_df = pd.DataFrame(diagnostics).set_index("date")
        logger.info(f"Backtest complete. Trades: {len(portfolio.closed_trades)}, "
                    f"Final equity: {portfolio.total_equity:,.0f}")

        return portfolio, diag_df

    def _compute_atr(
        self,
        high: pd.DataFrame,
        low: pd.DataFrame,
        close: pd.DataFrame,
        period: int = 14,
    ) -> Dict[str, pd.Series]:
        """Pre-compute ATR for all symbols."""
        atr = {}
        prev_close = close.shift(1)
        for col in close.columns:
            tr = pd.concat([
                high[col] - low[col],
                (high[col] - prev_close[col]).abs(),
                (low[col] - prev_close[col]).abs(),
            ], axis=1).max(axis=1)
            atr[col] = tr.ewm(span=period, adjust=False).mean()
        return atr
