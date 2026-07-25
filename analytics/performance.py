"""
Performance Analytics
======================
Comprehensive performance measurement and reporting for backtested strategies.

Metrics computed:
- Risk-adjusted returns (Sharpe, Sortino, Calmar)
- Drawdown analysis (max DD, duration, recovery)
- Trade statistics (win rate, payoff ratio, profit factor)
- Benchmark comparison (alpha, beta, information ratio)
- Rolling performance windows
- Monte Carlo analysis
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core Performance Metrics
# ---------------------------------------------------------------------------

class PerformanceAnalytics:
    """
    Compute and report comprehensive backtest performance metrics.

    Usage:
        analytics = PerformanceAnalytics(equity_curve, benchmark=nifty50)
        report = analytics.full_report()
        print(analytics.summary_table())
    """

    TRADING_DAYS_PER_YEAR = 252

    def __init__(
        self,
        equity_curve: pd.Series,
        benchmark: Optional[pd.Series] = None,
        risk_free_rate: float = 0.065,   # ~6.5% RBI repo rate
        initial_capital: Optional[float] = None,
    ):
        """
        Parameters
        ----------
        equity_curve : pd.Series
            Daily portfolio equity values (index = DatetimeIndex).
        benchmark : pd.Series, optional
            Benchmark index levels (e.g., NIFTY50 close).
        risk_free_rate : float
            Annual risk-free rate (default: 6.5% - Indian T-bill proxy).
        initial_capital : float, optional
            Starting capital (inferred from equity_curve[0] if not provided).
        """
        self.equity = equity_curve.dropna()
        self.benchmark = benchmark
        self.rfr = risk_free_rate
        self.initial_capital = initial_capital or float(self.equity.iloc[0])

        # Derived series
        self.returns = self.equity.pct_change().dropna()
        self.log_returns = np.log(self.equity / self.equity.shift(1)).dropna()

        if benchmark is not None:
            bm_aligned = benchmark.reindex(self.equity.index).ffill()
            self.bm_returns = bm_aligned.pct_change().dropna()
        else:
            self.bm_returns = None

    # ------------------------------------------------------------------
    # Return Metrics

    def total_return(self) -> float:
        """Total return over the period."""
        if self.initial_capital <= 0:
            return 0.0
        return (self.equity.iloc[-1] - self.initial_capital) / self.initial_capital

    def cagr(self) -> float:
        """Compound Annual Growth Rate."""
        n_years = len(self.equity) / self.TRADING_DAYS_PER_YEAR
        if n_years <= 0:
            return 0.0
        return (self.equity.iloc[-1] / self.initial_capital) ** (1 / n_years) - 1

    def annualized_return(self) -> float:
        """Annualized arithmetic return."""
        return self.returns.mean() * self.TRADING_DAYS_PER_YEAR

    def annualized_volatility(self) -> float:
        """Annualized realized volatility."""
        return self.returns.std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)

    # ------------------------------------------------------------------
    # Risk-Adjusted Metrics

    def sharpe_ratio(self) -> float:
        """
        Sharpe Ratio (annualized).
        Uses excess returns over risk-free rate.
        """
        excess = self.returns - self.rfr / self.TRADING_DAYS_PER_YEAR
        if excess.std() == 0:
            return 0.0
        return (excess.mean() / excess.std()) * np.sqrt(self.TRADING_DAYS_PER_YEAR)

    def sortino_ratio(self) -> float:
        """
        Sortino Ratio: Sharpe using downside deviation only.
        More appropriate for asymmetric return distributions.
        """
        excess = self.returns - self.rfr / self.TRADING_DAYS_PER_YEAR
        downside = excess[excess < 0]
        if len(downside) == 0 or downside.std() == 0:
            return np.inf if self.cagr() > self.rfr else 0.0
        downside_std = downside.std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)
        return (self.annualized_return() - self.rfr) / downside_std

    def calmar_ratio(self) -> float:
        """
        Calmar Ratio: CAGR / Max Drawdown.
        Key metric for managed futures / trend-following evaluation.
        """
        mdd = abs(self.max_drawdown())
        if mdd == 0:
            return np.inf
        return self.cagr() / mdd

    def omega_ratio(self, threshold: float = 0.0) -> float:
        """
        Omega Ratio: probability-weighted ratio of gains to losses.
        Does not assume normality.
        """
        excess = self.returns - threshold / self.TRADING_DAYS_PER_YEAR
        gains = excess[excess > 0].sum()
        losses = abs(excess[excess < 0].sum())
        if losses == 0:
            return np.inf
        return gains / losses

    def information_ratio(self) -> float:
        """
        Information Ratio vs benchmark.
        Active return / tracking error.
        """
        if self.bm_returns is None:
            return np.nan
        common = self.returns.index.intersection(self.bm_returns.index)
        active = self.returns[common] - self.bm_returns[common]
        if active.std() == 0:
            return 0.0
        return active.mean() / active.std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)

    # ------------------------------------------------------------------
    # Drawdown Analysis

    def drawdown_series(self) -> pd.Series:
        """Rolling drawdown from peak equity."""
        rolling_max = self.equity.cummax()
        return (self.equity - rolling_max) / rolling_max

    def max_drawdown(self) -> float:
        """Maximum drawdown (negative value)."""
        return self.drawdown_series().min()

    def max_drawdown_duration(self) -> int:
        """Length of the longest drawdown period in trading days."""
        dd = self.drawdown_series()
        in_drawdown = dd < 0

        max_dur = 0
        current = 0
        for v in in_drawdown:
            if v:
                current += 1
                max_dur = max(max_dur, current)
            else:
                current = 0
        return max_dur

    def average_drawdown(self) -> float:
        """Average drawdown depth across all drawdown periods."""
        dd = self.drawdown_series()
        return dd[dd < 0].mean() if (dd < 0).any() else 0.0

    def recovery_factor(self) -> float:
        """Total return / Max Drawdown (absolute)."""
        mdd = abs(self.max_drawdown())
        if mdd == 0:
            return np.inf
        return self.total_return() / mdd

    # ------------------------------------------------------------------
    # Benchmark Comparison

    def alpha_beta(self) -> Tuple[float, float]:
        """
        Jensen's alpha and market beta vs benchmark.
        Uses OLS regression of excess returns.
        """
        if self.bm_returns is None:
            return np.nan, np.nan

        common = self.returns.index.intersection(self.bm_returns.index)
        y = (self.returns[common] - self.rfr / self.TRADING_DAYS_PER_YEAR).values
        x = (self.bm_returns[common] - self.rfr / self.TRADING_DAYS_PER_YEAR).values

        if len(x) < 20:
            return np.nan, np.nan

        slope, intercept, r, p, se = stats.linregress(x, y)
        beta = slope
        alpha = intercept * self.TRADING_DAYS_PER_YEAR
        return alpha, beta

    def tracking_error(self) -> float:
        """Annualized tracking error vs benchmark."""
        if self.bm_returns is None:
            return np.nan
        common = self.returns.index.intersection(self.bm_returns.index)
        active = self.returns[common] - self.bm_returns[common]
        return active.std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)

    def benchmark_correlation(self) -> float:
        """Pearson correlation of strategy returns with benchmark."""
        if self.bm_returns is None:
            return np.nan
        common = self.returns.index.intersection(self.bm_returns.index)
        return self.returns[common].corr(self.bm_returns[common])

    # ------------------------------------------------------------------
    # Distribution Statistics

    def return_skewness(self) -> float:
        """Skewness of daily returns. Positive = right tail (good)."""
        return float(self.returns.skew())

    def return_kurtosis(self) -> float:
        """Excess kurtosis. High values = fat tails = underestimated risk."""
        return float(self.returns.kurt())

    def value_at_risk(self, confidence: float = 0.95) -> float:
        """
        Historical VaR at given confidence level.
        Returns daily loss threshold (positive = loss).
        """
        return float(-np.percentile(self.returns, (1 - confidence) * 100))

    def conditional_var(self, confidence: float = 0.95) -> float:
        """
        Conditional VaR (Expected Shortfall).
        Average return in the worst (1-confidence)% of days.
        """
        threshold = -self.value_at_risk(confidence)
        tail = self.returns[self.returns <= threshold]
        return float(-tail.mean()) if len(tail) > 0 else 0.0

    def tail_ratio(self) -> float:
        """
        Tail Ratio: 95th percentile / abs(5th percentile).
        > 1 = right tail heavier (positive skew). Target: > 0.8.
        """
        p95 = np.percentile(self.returns, 95)
        p05 = abs(np.percentile(self.returns, 5))
        return p95 / p05 if p05 > 0 else np.nan

    # ------------------------------------------------------------------
    # Rolling Performance

    def rolling_sharpe(self, window: int = 63) -> pd.Series:
        """Rolling Sharpe ratio."""
        excess = self.returns - self.rfr / self.TRADING_DAYS_PER_YEAR
        roll_mean = excess.rolling(window).mean()
        roll_std = excess.rolling(window).std()
        return (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(self.TRADING_DAYS_PER_YEAR)

    def rolling_returns(self, window: int = 63) -> pd.Series:
        """Rolling annualized return."""
        return self.returns.rolling(window).mean() * self.TRADING_DAYS_PER_YEAR

    def rolling_volatility(self, window: int = 63) -> pd.Series:
        """Rolling annualized volatility."""
        return self.returns.rolling(window).std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)

    # ------------------------------------------------------------------
    # Trade-Level Statistics

    @staticmethod
    def compute_trade_statistics(trades_df: pd.DataFrame) -> Dict:
        """
        Compute per-trade statistics from trades DataFrame.

        Parameters
        ----------
        trades_df : DataFrame with columns:
            pnl_net, return_pct, holding_days, exit_reason, signal_score

        Returns
        -------
        dict of computed statistics
        """
        if trades_df.empty:
            return {"n_trades": 0}

        n = len(trades_df)
        winners = trades_df[trades_df["pnl_net"] > 0]
        losers = trades_df[trades_df["pnl_net"] <= 0]

        win_rate = len(winners) / n if n > 0 else 0.0
        avg_win = winners["return_pct"].mean() if len(winners) > 0 else 0.0
        avg_loss = abs(losers["return_pct"].mean()) if len(losers) > 0 else 0.0
        payoff_ratio = avg_win / avg_loss if avg_loss > 0 else np.inf
        profit_factor = (
            winners["pnl_net"].sum() / abs(losers["pnl_net"].sum())
            if abs(losers["pnl_net"].sum()) > 0 else np.inf
        )

        # Expected value
        expected_value = win_rate * avg_win - (1 - win_rate) * avg_loss

        # Consecutive stats
        pnl_signs = (trades_df["pnl_net"] > 0).astype(int).tolist()
        max_consec_wins = _max_consecutive(pnl_signs, 1)
        max_consec_losses = _max_consecutive(pnl_signs, 0)

        return {
            "n_trades": n,
            "win_rate": win_rate,
            "avg_win_pct": avg_win,
            "avg_loss_pct": avg_loss,
            "payoff_ratio": payoff_ratio,
            "profit_factor": profit_factor,
            "expected_value_pct": expected_value,
            "avg_holding_days": trades_df["holding_days"].mean(),
            "median_holding_days": trades_df["holding_days"].median(),
            "max_holding_days": trades_df["holding_days"].max(),
            "gross_pnl": trades_df["pnl_net"].sum(),
            "total_commission": trades_df.get("commission", pd.Series([0])).sum(),
            "max_consec_wins": max_consec_wins,
            "max_consec_losses": max_consec_losses,
            "kelly_f": win_rate - (1 - win_rate) / payoff_ratio if payoff_ratio > 0 else 0.0,
        }

    # ------------------------------------------------------------------
    # Monte Carlo Simulation

    def monte_carlo(
        self,
        n_simulations: int = 1000,
        block_size: int = 20,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Block bootstrap Monte Carlo simulation.

        Resamples blocks of returns (preserves serial correlation) to estimate
        the distribution of terminal wealth and risk metrics.

        Returns DataFrame with one row per simulation.
        """
        rng = np.random.default_rng(seed)
        returns_arr = self.returns.values
        n = len(returns_arr)
        results = []

        for _ in range(n_simulations):
            # Block bootstrap
            blocks_needed = int(np.ceil(n / block_size))
            start_indices = rng.integers(0, max(1, n - block_size), size=blocks_needed)
            resampled = np.concatenate([
                returns_arr[i:i + block_size] for i in start_indices
            ])[:n]

            eq = np.cumprod(1 + resampled) * self.initial_capital
            total_ret = eq[-1] / self.initial_capital - 1
            vol = resampled.std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)
            dd = _max_drawdown_from_equity(eq)

            results.append({
                "total_return": total_ret,
                "annual_vol": vol,
                "max_drawdown": dd,
                "sharpe": (
                    (resampled.mean() - self.rfr / self.TRADING_DAYS_PER_YEAR)
                    / resampled.std() * np.sqrt(self.TRADING_DAYS_PER_YEAR)
                    if resampled.std() > 0 else 0.0
                ),
            })

        return pd.DataFrame(results)

    def monte_carlo_summary(self, n_simulations: int = 1000) -> Dict:
        """Run MC and return percentile summary."""
        mc = self.monte_carlo(n_simulations)
        summary = {}
        for col in mc.columns:
            summary[col] = {
                "p5": mc[col].quantile(0.05),
                "p25": mc[col].quantile(0.25),
                "median": mc[col].quantile(0.50),
                "p75": mc[col].quantile(0.75),
                "p95": mc[col].quantile(0.95),
            }
        return summary

    # ------------------------------------------------------------------
    # Full Report

    def full_report(self, trades_df: Optional[pd.DataFrame] = None) -> Dict:
        """
        Generate complete performance report as dictionary.
        All metrics in one place.
        """
        alpha, beta = self.alpha_beta()

        report = {
            # Returns
            "total_return": self.total_return(),
            "cagr": self.cagr(),
            "annualized_return": self.annualized_return(),
            "annualized_volatility": self.annualized_volatility(),

            # Risk-adjusted
            "sharpe_ratio": self.sharpe_ratio(),
            "sortino_ratio": self.sortino_ratio(),
            "calmar_ratio": self.calmar_ratio(),
            "omega_ratio": self.omega_ratio(),

            # Drawdown
            "max_drawdown": self.max_drawdown(),
            "max_drawdown_duration_days": self.max_drawdown_duration(),
            "average_drawdown": self.average_drawdown(),
            "recovery_factor": self.recovery_factor(),

            # Benchmark
            "alpha": alpha,
            "beta": beta,
            "information_ratio": self.information_ratio(),
            "tracking_error": self.tracking_error(),
            "benchmark_correlation": self.benchmark_correlation(),

            # Distribution
            "return_skewness": self.return_skewness(),
            "return_kurtosis": self.return_kurtosis(),
            "var_95": self.value_at_risk(0.95),
            "cvar_95": self.conditional_var(0.95),
            "tail_ratio": self.tail_ratio(),

            # Period info
            "start_date": str(self.equity.index[0].date()),
            "end_date": str(self.equity.index[-1].date()),
            "n_trading_days": len(self.equity),
            "initial_capital": self.initial_capital,
            "final_capital": float(self.equity.iloc[-1]),
        }

        if trades_df is not None and not trades_df.empty:
            report["trade_stats"] = self.compute_trade_statistics(trades_df)

        return report

    def summary_table(self, trades_df: Optional[pd.DataFrame] = None) -> str:
        """
        Print-friendly performance summary table.
        """
        r = self.full_report(trades_df)
        lines = [
            "=" * 55,
            "  STRATEGY PERFORMANCE REPORT",
            "=" * 55,
            f"  Period:           {r['start_date']} to {r['end_date']}",
            f"  Trading Days:     {r['n_trading_days']:,}",
            "",
            "  RETURNS",
            f"    Total Return:   {r['total_return']:>10.1%}",
            f"    CAGR:           {r['cagr']:>10.1%}",
            f"    Annual Vol:     {r['annualized_volatility']:>10.1%}",
            "",
            "  RISK-ADJUSTED",
            f"    Sharpe Ratio:   {r['sharpe_ratio']:>10.2f}",
            f"    Sortino Ratio:  {r['sortino_ratio']:>10.2f}",
            f"    Calmar Ratio:   {r['calmar_ratio']:>10.2f}",
            f"    Omega Ratio:    {r['omega_ratio']:>10.2f}",
            "",
            "  DRAWDOWN",
            f"    Max Drawdown:   {r['max_drawdown']:>10.1%}",
            f"    Max DD Days:    {r['max_drawdown_duration_days']:>10,}",
            f"    Avg Drawdown:   {r['average_drawdown']:>10.1%}",
            f"    Recovery Factor:{r['recovery_factor']:>10.2f}",
            "",
            "  BENCHMARK",
            f"    Alpha (ann):    {r['alpha']:>10.1%}" if not (isinstance(r['alpha'], float) and np.isnan(r['alpha'])) else "    Alpha (ann):       N/A",
            f"    Beta:           {r['beta']:>10.2f}" if not (isinstance(r['beta'], float) and np.isnan(r['beta'])) else "    Beta:              N/A",
            f"    Info Ratio:     {r['information_ratio']:>10.2f}" if not (isinstance(r['information_ratio'], float) and np.isnan(r['information_ratio'])) else "    Info Ratio:        N/A",
            "",
            "  DISTRIBUTION",
            f"    Skewness:       {r['return_skewness']:>10.2f}",
            f"    Kurtosis:       {r['return_kurtosis']:>10.2f}",
            f"    VaR (95%):      {r['var_95']:>10.2%}",
            f"    CVaR (95%):     {r['cvar_95']:>10.2%}",
        ]

        if "trade_stats" in r:
            ts = r["trade_stats"]
            lines += [
                "",
                "  TRADES",
                f"    N Trades:       {ts['n_trades']:>10,}",
                f"    Win Rate:       {ts['win_rate']:>10.1%}",
                f"    Avg Win:        {ts['avg_win_pct']:>10.2%}",
                f"    Avg Loss:       {ts['avg_loss_pct']:>10.2%}",
                f"    Payoff Ratio:   {ts['payoff_ratio']:>10.2f}",
                f"    Profit Factor:  {ts['profit_factor']:>10.2f}",
                f"    Avg Hold Days:  {ts['avg_holding_days']:>10.1f}",
                f"    Max Consec W:   {ts['max_consec_wins']:>10,}",
                f"    Max Consec L:   {ts['max_consec_losses']:>10,}",
            ]

        lines += ["=" * 55]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _max_consecutive(sequence: List[int], target: int) -> int:
    """Count maximum consecutive occurrences of target in sequence."""
    max_c = 0
    current = 0
    for v in sequence:
        if v == target:
            current += 1
            max_c = max(max_c, current)
        else:
            current = 0
    return max_c


def _max_drawdown_from_equity(equity: np.ndarray) -> float:
    """Compute max drawdown from equity array."""
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(dd.min())
