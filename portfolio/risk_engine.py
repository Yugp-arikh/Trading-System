"""
Risk Engine & Position Sizing
================================
Institutional-grade risk management for portfolio-level simulation.

Design philosophy:
- Risk management is NOT about maximizing returns
- It's about SURVIVING long enough for edge to compound
- Every sizing decision must be defensible under worst-case assumptions
- Drawdown control is the primary objective; returns are secondary

Key concepts implemented:
1. ATR-based position sizing (Turtle-style but modernized)
2. Volatility targeting (constant risk per position)
3. Kelly criterion (with heavy fractional scaling)
4. Portfolio heat limits (aggregate risk control)
5. Correlation-aware sizing (concentration limits)
6. Dynamic leverage (regime-adaptive)
7. Drawdown circuit breakers
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import RiskConfig, DEFAULT_CONFIG
from models.regime.regime_classifier import RegimeType, REGIME_RISK_MULTIPLIERS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single Position Sizer
# ---------------------------------------------------------------------------

class PositionSizer:
    """
    Compute position sizes for individual securities.

    All methods return position size in SHARES (or contracts).
    Dollar value = shares * price.
    """

    def __init__(self, config: RiskConfig = None):
        self.config = config or DEFAULT_CONFIG.risk

    def atr_size(
        self,
        capital: float,
        price: float,
        atr: float,
        risk_per_trade: Optional[float] = None,
        atr_stop_multiple: Optional[float] = None,
    ) -> int:
        """
        ATR-based position sizing.

        Risk per trade = capital * risk_per_trade
        Stop distance = atr_stop_multiple * ATR
        Position = Risk per trade / Stop distance

        This ensures each position risks approximately the same INR amount.
        """
        if price <= 0 or atr <= 0:
            return 0

        risk_pct = risk_per_trade or self.config.max_single_position_heat
        stop_mult = atr_stop_multiple or self.config.atr_risk_multiple

        risk_amount = capital * risk_pct
        stop_distance = stop_mult * atr
        dollar_risk_per_share = stop_distance

        if dollar_risk_per_share <= 0:
            return 0

        shares = int(risk_amount / dollar_risk_per_share)
        return max(0, shares)

    def volatility_target_size(
        self,
        capital: float,
        price: float,
        realized_vol: float,           # Annualized
        target_vol: Optional[float] = None,
        position_vol_cap: float = 0.05, # Max vol from single position
    ) -> int:
        """
        Volatility-targeting position size.

        Target: each position contributes equal volatility to portfolio.
        Position$ = (capital * target_position_vol) / stock_vol

        Reference: Hurst et al. (2012) "Demystifying Managed Futures"
        """
        if price <= 0 or realized_vol <= 0:
            return 0

        target = target_vol or (self.config.target_annual_volatility / np.sqrt(self.config.max_positions))
        target = min(target, position_vol_cap)  # Cap contribution

        position_value = (capital * target) / realized_vol
        shares = int(position_value / price)
        return max(0, shares)

    def kelly_size(
        self,
        capital: float,
        price: float,
        win_rate: float,
        avg_win: float,   # Average win return
        avg_loss: float,  # Average loss return (positive value)
        fraction: Optional[float] = None,
    ) -> int:
        """
        Kelly criterion position sizing (fractional).

        Full Kelly: f* = (p * b - q) / b
        where p = win rate, q = 1-p, b = win/loss ratio

        We use fractional Kelly (default 25%) because:
        - Kelly inputs are estimated, not known
        - Full Kelly produces extreme drawdowns
        - Fractional Kelly ≈ risk parity in practice

        WARNING: Kelly requires ACCURATE win rate and payoff estimates.
        Overestimating win rate → oversize → ruin.
        Calibrate on out-of-sample data only.
        """
        if win_rate <= 0 or win_rate >= 1 or avg_win <= 0 or avg_loss <= 0:
            return 0

        b = avg_win / avg_loss  # Win/loss ratio
        q = 1 - win_rate
        f_star = (win_rate * b - q) / b  # Full Kelly fraction

        # Kelly can be negative (do not trade!) or > 1 (unrealistic)
        if f_star <= 0:
            return 0
        f_star = min(f_star, 1.0)

        # Apply safety fraction
        fraction = fraction or self.config.kelly_fraction
        safe_fraction = f_star * fraction

        position_value = capital * safe_fraction
        shares = int(position_value / price)
        return max(0, shares)

    def equal_risk_size(
        self,
        capital: float,
        price: float,
        n_positions: int,
        vol: float,
        vol_target: float = 0.15,
    ) -> int:
        """Risk parity sizing: each position gets equal risk budget."""
        if n_positions <= 0 or price <= 0 or vol <= 0:
            return 0

        position_risk_budget = vol_target / n_positions  # Per-position vol target
        position_value = capital * position_risk_budget / vol
        return max(0, int(position_value / price))

    def liquidity_constrained_size(
        self,
        size: int,
        price: float,
        avg_daily_volume: float,
        max_participation: Optional[float] = None,
    ) -> int:
        """
        Apply liquidity constraint: don't exceed X% of average daily volume.
        This prevents market impact from being too large.
        """
        max_pct = max_participation or self.config.max_adv_participation
        max_shares = int(avg_daily_volume * max_pct)
        return min(size, max_shares)


# ---------------------------------------------------------------------------
# Portfolio-Level Risk Manager
# ---------------------------------------------------------------------------

class PortfolioRiskManager:
    """
    Portfolio-level risk control.

    Manages:
    - Total portfolio heat (aggregate stop-loss exposure)
    - Sector concentration
    - Correlation-based concentration
    - Drawdown circuit breakers
    - Dynamic leverage
    """

    def __init__(self, config: RiskConfig = None):
        self.config = config or DEFAULT_CONFIG.risk
        self._peak_equity: float = 0.0
        self._current_equity: float = 0.0
        self._drawdown_mode: str = "normal"  # normal / soft_reduce / hard_stop
        self._position_sizer = PositionSizer(config)

    def update_equity(self, current_equity: float) -> None:
        """Update equity tracking for drawdown control."""
        self._current_equity = current_equity
        if current_equity > self._peak_equity:
            self._peak_equity = current_equity

        current_dd = self.current_drawdown()
        self._update_drawdown_mode(current_dd)

    def current_drawdown(self) -> float:
        """Current drawdown from peak equity."""
        if self._peak_equity <= 0:
            return 0.0
        return (self._current_equity - self._peak_equity) / self._peak_equity

    def _update_drawdown_mode(self, drawdown: float) -> None:
        """Update drawdown control mode."""
        prev_mode = self._drawdown_mode
        abs_dd = abs(drawdown)

        if abs_dd >= self.config.max_drawdown_hard:
            self._drawdown_mode = "hard_stop"
        elif abs_dd >= self.config.max_drawdown_soft:
            self._drawdown_mode = "soft_reduce"
        else:
            # Recovery: only return to normal if DD has recovered sufficiently
            if self._drawdown_mode == "soft_reduce":
                recovery_pct = abs_dd / self.config.max_drawdown_soft
                if recovery_pct < (1 - self.config.drawdown_recovery_threshold):
                    self._drawdown_mode = "normal"
            else:
                self._drawdown_mode = "normal"

        if prev_mode != self._drawdown_mode:
            logger.warning(f"Drawdown mode changed: {prev_mode} -> {self._drawdown_mode} "
                           f"(DD={drawdown:.1%})")

    def get_risk_multiplier(
        self,
        regime: Optional[RegimeType] = None,
    ) -> float:
        """
        Get combined risk multiplier from all controls.
        Final position sizes are multiplied by this.
        """
        multiplier = 1.0

        # Drawdown control
        if self._drawdown_mode == "hard_stop":
            return 0.0
        elif self._drawdown_mode == "soft_reduce":
            multiplier *= 0.5

        # Regime adjustment
        if regime is not None:
            regime_mult = REGIME_RISK_MULTIPLIERS.get(regime, 0.5)
            multiplier *= regime_mult

        return multiplier

    def check_portfolio_heat(
        self,
        positions: Dict[str, Dict],  # {symbol: {size, price, stop_price}}
        capital: float,
    ) -> float:
        """
        Compute current portfolio heat (aggregate risk).
        Heat = sum of (position * (price - stop)) / capital

        Returns heat as fraction of capital.
        """
        total_risk = 0.0
        for symbol, pos in positions.items():
            size = pos.get("size", 0)
            price = pos.get("price", 0)
            stop = pos.get("stop_price", price * 0.97)  # Default 3% stop
            risk = size * max(0, price - stop)
            total_risk += risk

        return total_risk / capital if capital > 0 else 0.0

    def can_add_position(
        self,
        new_position_risk: float,    # Risk in INR for new position
        current_heat: float,          # Current portfolio heat fraction
        capital: float,
    ) -> Tuple[bool, str]:
        """
        Check if a new position can be added given current portfolio state.
        Returns (allowed, reason).
        """
        if self._drawdown_mode == "hard_stop":
            return False, "Hard stop: trading halted"

        new_heat = current_heat + (new_position_risk / capital)
        if new_heat > self.config.max_portfolio_heat:
            return False, f"Portfolio heat would be {new_heat:.1%} > max {self.config.max_portfolio_heat:.1%}"

        return True, "OK"

    def check_correlation_limit(
        self,
        new_symbol: str,
        existing_symbols: List[str],
        correlation_matrix: pd.DataFrame,
    ) -> Tuple[bool, str]:
        """
        Check if new position would add too much correlated exposure.
        Don't add if highly correlated with existing large positions.
        """
        if new_symbol not in correlation_matrix.columns:
            return True, "OK (symbol not in correlation matrix)"

        for symbol in existing_symbols:
            if symbol not in correlation_matrix.index:
                continue
            corr = correlation_matrix.loc[new_symbol, symbol]
            if abs(corr) > self.config.max_correlation_to_add:
                return False, f"High correlation {corr:.2f} with {symbol}"

        return True, "OK"

    def check_max_positions(self, n_current: int) -> Tuple[bool, str]:
        """Check if at max position count."""
        if n_current >= self.config.max_positions:
            return False, f"At max positions ({self.config.max_positions})"
        return True, "OK"

    def compute_portfolio_risk_metrics(
        self,
        positions: Dict[str, Dict],
        prices: pd.Series,
        returns: pd.DataFrame,  # Historical returns panel
        capital: float,
    ) -> Dict:
        """
        Compute comprehensive portfolio risk metrics.
        """
        if not positions:
            return {"total_exposure": 0, "portfolio_vol": 0}

        # Position weights
        weights = {}
        total_value = 0
        for symbol, pos in positions.items():
            value = pos.get("size", 0) * prices.get(symbol, 0)
            weights[symbol] = value
            total_value += value

        if total_value == 0:
            return {"total_exposure": 0}

        w = pd.Series(weights) / total_value
        w = w[w > 0]

        # Portfolio variance (using recent returns covariance)
        common = [s for s in w.index if s in returns.columns]
        if common:
            w_vec = w[common].values
            cov = returns[common].tail(63).cov() * 252  # Annualized
            portfolio_var = w_vec @ cov.values @ w_vec
            portfolio_vol = np.sqrt(portfolio_var)
        else:
            portfolio_vol = np.nan

        # Concentration
        herfindahl = (w**2).sum()  # 1/n for equal weight

        return {
            "total_exposure": total_value,
            "total_exposure_pct": total_value / capital,
            "n_positions": len(positions),
            "portfolio_vol": portfolio_vol,
            "herfindahl_index": herfindahl,
            "max_single_weight": w.max() if len(w) > 0 else 0,
            "portfolio_heat": self.check_portfolio_heat(positions, capital),
            "drawdown_mode": self._drawdown_mode,
            "current_drawdown": self.current_drawdown(),
        }


# ---------------------------------------------------------------------------
# Stop Loss Architecture
# ---------------------------------------------------------------------------

class StopLossManager:
    """
    Multi-type stop loss system.

    Priority order (most important first):
    1. Hard stop (risk limit) - always honored
    2. Trailing stop - follow price up
    3. Volatility stop - ATR-based
    4. Time stop - max holding period

    All stops must be computed from data available at each point in time.
    No lookahead.
    """

    def __init__(
        self,
        atr_stop_multiple: float = 2.0,
        trailing_stop_pct: float = 0.08,      # 8% trailing
        max_holding_days: int = 60,
        use_volatility_stop: bool = True,
        use_time_stop: bool = True,
        use_trailing_stop: bool = True,
    ):
        self.atr_multiple = atr_stop_multiple
        self.trailing_pct = trailing_stop_pct
        self.max_holding = max_holding_days
        self.use_vol_stop = use_volatility_stop
        self.use_time_stop = use_time_stop
        self.use_trailing = use_trailing_stop

    def compute_initial_stop(
        self,
        entry_price: float,
        atr: float,
        direction: int = 1,  # 1 = long, -1 = short
    ) -> float:
        """Compute initial stop loss at entry."""
        stop_distance = self.atr_multiple * atr
        if direction == 1:
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance

    def update_trailing_stop(
        self,
        current_price: float,
        current_stop: float,
        entry_price: float,
        atr: float,
        direction: int = 1,
    ) -> float:
        """
        Update trailing stop - can only move in profitable direction.
        Never moves stop closer to entry (decreases for longs).
        """
        if direction == 1:
            # New stop based on current price
            new_stop_pct = current_price * (1 - self.trailing_pct)
            new_stop_atr = current_price - self.atr_multiple * atr
            new_stop = max(new_stop_pct, new_stop_atr)
            # Trailing stop can only move UP for longs
            return max(current_stop, new_stop)
        else:
            new_stop_pct = current_price * (1 + self.trailing_pct)
            new_stop_atr = current_price + self.atr_multiple * atr
            new_stop = min(new_stop_pct, new_stop_atr)
            return min(current_stop, new_stop)

    def should_exit(
        self,
        current_price: float,
        stop_price: float,
        entry_date: pd.Timestamp,
        current_date: pd.Timestamp,
        direction: int = 1,
    ) -> Tuple[bool, str]:
        """Check all exit conditions."""

        # Stop hit
        if direction == 1 and current_price <= stop_price:
            return True, f"stop_hit (price={current_price:.2f} <= stop={stop_price:.2f})"
        if direction == -1 and current_price >= stop_price:
            return True, f"stop_hit (price={current_price:.2f} >= stop={stop_price:.2f})"

        # Time stop
        if self.use_time_stop:
            holding_days = (current_date - entry_date).days
            if holding_days >= self.max_holding:
                return True, f"time_stop ({holding_days} days)"

        return False, ""


# ---------------------------------------------------------------------------
# Sector Exposure Tracker
# ---------------------------------------------------------------------------

class SectorExposureTracker:
    """
    Track and limit sector concentration.
    Critical for NSE equities where sector cycles are pronounced.
    """

    def __init__(
        self,
        max_sector_exposure: float = 0.30,
        sector_map: Optional[Dict[str, str]] = None,
    ):
        self.max_sector_exposure = max_sector_exposure
        self.sector_map = sector_map or {}

    def compute_sector_exposures(
        self,
        positions: Dict[str, float],  # {symbol: position_value}
        total_capital: float,
    ) -> Dict[str, float]:
        """Compute sector exposure as fraction of capital."""
        sector_values: Dict[str, float] = {}

        for symbol, value in positions.items():
            sector = self.sector_map.get(symbol, "UNKNOWN")
            sector_values[sector] = sector_values.get(sector, 0) + value

        return {
            sector: value / total_capital
            for sector, value in sector_values.items()
        }

    def can_add_to_sector(
        self,
        symbol: str,
        new_position_value: float,
        current_exposures: Dict[str, float],
    ) -> Tuple[bool, str]:
        """Check if adding position would breach sector limit."""
        sector = self.sector_map.get(symbol, "UNKNOWN")
        current = current_exposures.get(sector, 0)
        new_exposure = current + new_position_value

        if new_exposure > self.max_sector_exposure:
            return False, (f"Sector {sector} would be {new_exposure:.1%} "
                           f"> max {self.max_sector_exposure:.1%}")
        return True, "OK"
