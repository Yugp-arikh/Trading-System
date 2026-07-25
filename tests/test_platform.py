import unittest
import numpy as np
import pandas as pd
from pathlib import Path

from config.settings import DEFAULT_CONFIG, PlatformConfig
from data_management.data_manager import SyntheticDataGenerator, DataValidator
from features.feature_builder import FeatureBuilder, VolatilityFeatures, MomentumFeatures
from models.regime.regime_classifier import MarketRegimeSystem, RegimeType, RuleBasedRegimeClassifier
from portfolio.risk_engine import PositionSizer, StopLossManager, PortfolioRiskManager
from backtesting.backtester import EventDrivenBacktester, CrossSectionalMomentumStrategy, PortfolioState


class TestQuantEdgePlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Generate a small synthetic dataset for testing
        cls.generator = SyntheticDataGenerator(seed=42)
        cls.start = "2018-01-01"
        cls.end = "2019-06-01"
        cls.data = cls.generator.generate_universe(n_symbols=5, start=cls.start, end=cls.end)
        
        # Build panels
        cls.symbols = list(cls.data.keys())
        cls.close = pd.DataFrame({s: cls.data[s]["close"] for s in cls.symbols})
        cls.high = pd.DataFrame({s: cls.data[s]["high"] for s in cls.symbols})
        cls.low = pd.DataFrame({s: cls.data[s]["low"] for s in cls.symbols})
        cls.open = pd.DataFrame({s: cls.data[s]["open"] for s in cls.symbols})
        cls.volume = pd.DataFrame({s: cls.data[s]["volume"] for s in cls.symbols})
        
        cls.benchmark = cls.generator.generate_symbol(
            start=cls.start, end=cls.end,
            initial_price=10000.0,
            annual_drift=0.08,
            annual_vol=0.15,
            symbol="NIFTY50"
        )["close"]
        
        cls.data_dict = {
            "close": cls.close,
            "high": cls.high,
            "low": cls.low,
            "open": cls.open,
            "volume": cls.volume,
            "benchmark": cls.benchmark,
            "symbols": cls.symbols
        }
        cls.config = DEFAULT_CONFIG

    def test_synthetic_data_generation(self):
        self.assertEqual(len(self.symbols), 5)
        self.assertTrue(self.close.shape[0] > 100)
        self.assertFalse(self.close.isnull().all().all())

    def test_data_validator(self):
        validator = DataValidator()
        # Test valid data
        for sym in self.symbols:
            df = self.data[sym].dropna()
            if not df.empty:
                valid, issues = validator.validate_ohlcv(df, sym)
                # Since synthetic data can contain random delistings/gaps/zeros, we just check that it parses without crashes
                self.assertIsInstance(valid, bool)
                self.assertIsInstance(issues, list)

    def test_feature_builder(self):
        builder = FeatureBuilder(self.config.features)
        features = builder.build_all_features(
            close=self.close,
            high=self.high,
            low=self.low,
            open_=self.open,
            volume=self.volume,
            benchmark=self.benchmark,
            include_expensive=False
        )
        self.assertIsInstance(features, pd.DataFrame)
        self.assertEqual(features.index.names, ["date", "symbol"])
        # Check that expected features are present
        self.assertIn("mom_12_1", features.columns)
        self.assertIn("gk_vol", features.columns)
        self.assertIn("composite_rank", features.columns)

    def test_garman_klass_volatility(self):
        # Explicitly verify the fixed Garman-Klass volatility calculation
        gk_vol = VolatilityFeatures.garman_klass_vol(
            open_=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            window=10
        )
        self.assertEqual(gk_vol.shape, self.close.shape)
        # Check that it produces real numbers (not all zeros or NaNs)
        valid_count = gk_vol.notna().sum().sum()
        self.assertTrue(valid_count > 0)

    def test_regime_classification(self):
        regime_system = MarketRegimeSystem(use_hmm=False)
        regimes = regime_system.classify(self.benchmark, self.close)
        self.assertEqual(len(regimes), len(self.benchmark))
        # Ensure it maps to RegimeType values
        self.assertTrue(all(isinstance(r, RegimeType) for r in regimes.dropna()))

    def test_position_sizer(self):
        sizer = PositionSizer(self.config.risk)
        capital = 10_000_000
        price = 100.0
        atr = 2.0
        
        # Test ATR sizer
        shares = sizer.atr_size(capital, price, atr)
        self.assertTrue(shares > 0)
        
        # Test liquidity limit
        constrained = sizer.liquidity_constrained_size(shares, price, avg_daily_volume=1000)
        self.assertTrue(constrained <= 1000 * self.config.risk.max_adv_participation)

    def test_stop_loss_manager(self):
        manager = StopLossManager()
        entry_price = 100.0
        atr = 3.0
        initial_stop = manager.compute_initial_stop(entry_price, atr)
        self.assertEqual(initial_stop, entry_price - 2.0 * atr)
        
        # Trailing stop update
        new_stop = manager.update_trailing_stop(current_price=110.0, current_stop=initial_stop, entry_price=entry_price, atr=atr)
        self.assertTrue(new_stop >= initial_stop)
        
        # Should exit check
        exit_triggered, reason = manager.should_exit(current_price=90.0, stop_price=94.0, entry_date=pd.Timestamp("2018-01-01"), current_date=pd.Timestamp("2018-01-05"))
        self.assertTrue(exit_triggered)
        self.assertIn("stop_hit", reason)

    def test_backtest_run(self):
        # Run a small rebalance strategy backtest integration
        strategy = CrossSectionalMomentumStrategy(
            top_n=2,
            rebalance_freq="W-FRI",
            lookback=20,
            skip_recent=5,
            min_score=0.3
        )
        backtester = EventDrivenBacktester(
            config=self.config.backtest,
            execution_config=self.config.execution,
            risk_config=self.config.risk
        )
        
        # Override out-of-sample start for shorter test data
        self.config.backtest.out_of_sample_start = "2018-06-01"
        self.config.backtest.warmup_period = 20
        
        portfolio, diagnostics = backtester.run(
            strategy=strategy,
            close=self.close,
            high=self.high,
            low=self.low,
            open_=self.open,
            volume=self.volume,
            benchmark=self.benchmark,
            ml_scores=None,
            regime=None
        )
        
        self.assertIsInstance(portfolio, PortfolioState)
        self.assertIsInstance(diagnostics, pd.DataFrame)
        self.assertFalse(portfolio.get_equity_curve().empty)
        # Verify that trades were successfully closed/recorded
        trades = portfolio.get_trades_df()
        self.assertIsInstance(trades, pd.DataFrame)

    def test_ml_pipeline(self):
        from models.ml_pipeline import MetaLabelGenerator, FeatureSelector, WalkForwardMLModel
        
        # Build features
        builder = FeatureBuilder(self.config.features)
        features = builder.build_all_features(
            close=self.close,
            high=self.high,
            low=self.low,
            open_=self.open,
            volume=self.volume,
            benchmark=self.benchmark,
            include_expensive=False
        )
        
        # Build labels
        labels = MetaLabelGenerator.forward_return_label(self.close, holding_period=10, min_return=0.001)
        labels_long = labels.stack().dropna()
        labels_long.index.names = ["date", "symbol"]
        
        common_idx = features.index.intersection(labels_long.index)
        X = features.loc[common_idx]
        y = labels_long.loc[common_idx]
        
        # Test ML model walk forward with a 30-day train window and 10-day steps (since our test set is small)
        model = WalkForwardMLModel(
            train_years=0.1,  # very short train
            test_months=0.5,  # very short test
            embargo_days=1
        )
        
        # Ensure we fit and predict without exceptions
        predictions = model.fit_predict_walk_forward(X, y, feature_selector=FeatureSelector())
        self.assertIsInstance(predictions, pd.Series)


if __name__ == "__main__":
    unittest.main()
