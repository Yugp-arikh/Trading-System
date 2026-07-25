"""
Machine Learning Pipeline
==========================
Institutional-grade ML for trade selection and probability estimation.

The core concept: Meta-Labeling (Lopez de Prado, 2018)
- Primary model generates trade direction (rule-based or statistical)
- Secondary model (ML) estimates probability that primary is CORRECT
- Combine: trade only when P(correct) > threshold

This approach:
1. Avoids the trap of predicting prices
2. Uses ML where it adds value: filtering
3. Preserves interpretability of primary signal
4. Naturally handles class imbalance

Key anti-patterns we AVOID:
- Predicting exact prices (overfit garbage)
- Training on full history then testing on same (data leakage)
- No walk-forward discipline (curve fitting)
- Using future data in labels (lookahead bias)
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, log_loss
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Purged K-Fold Cross-Validation
# ---------------------------------------------------------------------------

class PurgedKFold:
    """
    Purged K-Fold cross-validation for time series.

    Standard K-Fold leaks information when applied to financial time series
    because observations are serially correlated (observations near the
    split boundary contaminate both train and test sets).

    Purging removes train observations that overlap with test observation
    labels. Embargo removes train observations that are close in time to
    test observations.

    Reference: Lopez de Prado (2018) "Advances in Financial Machine Learning"
    """

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series = None,
        groups=None,
    ):
        """Generate (train_idx, test_idx) splits with purging and embargo."""
        n = len(X)
        fold_size = n // self.n_splits
        embargo_size = max(1, int(n * self.embargo_pct))

        indices = np.arange(n)

        for k in range(self.n_splits):
            test_start = k * fold_size
            test_end = test_start + fold_size if k < self.n_splits - 1 else n

            # Test indices
            test_idx = indices[test_start:test_end]

            # Train: all indices NOT overlapping with test
            # Purge: remove train indices near test start
            purge_start = max(0, test_start - embargo_size)
            # Embargo: remove train indices near test end
            embargo_end = min(n, test_end + embargo_size)

            train_idx = np.concatenate([
                indices[:purge_start],
                indices[embargo_end:]
            ])

            if len(train_idx) < fold_size:
                continue  # Skip if insufficient training data

            yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


# ---------------------------------------------------------------------------
# Label Generation (Meta-Labeling)
# ---------------------------------------------------------------------------

class MetaLabelGenerator:
    """
    Generate meta-labels for secondary ML model training.

    Meta-label = 1 if the primary signal was correct (made money)
    Meta-label = 0 if the primary signal was wrong (lost money)

    The forward return window defines the "label horizon".
    This is NOT the prediction horizon - it's the evaluation window.

    Critical: Labels must use FUTURE data (by design - they're outcomes).
    This is intentional and NOT lookahead bias because:
    - Labels are ONLY used for training, not for live signals
    - Walk-forward ensures labels from test period are never used to train
    """

    @staticmethod
    def triple_barrier_label(
        close: pd.DataFrame,
        signal_dates: pd.Index,
        pt_sl_ratio: float = 1.0,        # Profit target = 1x stop loss
        sl_multiple: float = 0.02,       # Stop loss = 2% (or use ATR)
        max_holding: int = 20,           # Max holding period in days
        min_return: float = 0.005,       # Minimum return for label=1
    ) -> pd.DataFrame:
        """
        Triple barrier labeling (Lopez de Prado).

        For each signal:
        - Upper barrier: profit target (pt)
        - Lower barrier: stop loss (sl)
        - Vertical barrier: max holding period

        Label = +1 if upper barrier hit first
        Label = -1 if lower barrier hit first
        Label = 0 if vertical barrier hit (small return)

        For meta-labeling, convert to binary: 1 if return > min_return, else 0.
        """
        labels = []

        for date in signal_dates:
            if date not in close.index:
                continue

            date_idx = close.index.get_loc(date)
            end_idx = min(date_idx + max_holding, len(close) - 1)

            results = {}
            for symbol in close.columns:
                try:
                    entry_price = close[symbol].iloc[date_idx]
                    if np.isnan(entry_price) or entry_price <= 0:
                        results[symbol] = np.nan
                        continue

                    future_prices = close[symbol].iloc[date_idx + 1: end_idx + 1]
                    if future_prices.empty:
                        results[symbol] = np.nan
                        continue

                    future_returns = future_prices / entry_price - 1

                    # Check barriers
                    pt = sl_multiple * pt_sl_ratio
                    sl = -sl_multiple

                    hit_pt = future_returns[future_returns >= pt]
                    hit_sl = future_returns[future_returns <= sl]

                    if hit_pt.empty and hit_sl.empty:
                        # Vertical barrier: use actual return
                        final_return = future_returns.iloc[-1]
                    elif hit_pt.empty:
                        final_return = sl  # Stop loss hit
                    elif hit_sl.empty:
                        final_return = pt  # Profit target hit
                    else:
                        # Both hit - use whichever came first
                        if hit_pt.index[0] <= hit_sl.index[0]:
                            final_return = pt
                        else:
                            final_return = sl

                    results[symbol] = final_return

                except (IndexError, KeyError):
                    results[symbol] = np.nan

            labels.append(pd.Series(results, name=date))

        if not labels:
            return pd.DataFrame()

        label_df = pd.DataFrame(labels)
        return label_df

    @staticmethod
    def binary_metalabels(
        returns: pd.DataFrame,
        min_return: float = 0.005,
    ) -> pd.DataFrame:
        """Convert continuous returns to binary meta-labels."""
        return (returns > min_return).astype(int)

    @staticmethod
    def forward_return_label(
        close: pd.DataFrame,
        holding_period: int = 20,
        min_return: float = 0.005,
    ) -> pd.DataFrame:
        """
        Simple forward return labeling.
        Faster than triple barrier but less sophisticated.
        Use for initial model development.
        """
        fwd_return = close.shift(-holding_period) / close - 1
        return (fwd_return > min_return).astype(int)


# ---------------------------------------------------------------------------
# Feature Selection and Importance
# ---------------------------------------------------------------------------

class FeatureSelector:
    """
    Feature selection to prevent overfitting.
    The cardinal sin of ML in finance: too many features, not enough data.

    General rule: need ~10x observations per feature.
    With 252 trading days and 100 stocks = 25,200 obs → max ~2,500 features.
    But high correlation between observations reduces effective sample size.
    Conservative target: 50-100 features maximum.
    """

    @staticmethod
    def remove_low_variance(
        X: pd.DataFrame,
        threshold: float = 0.001,
    ) -> pd.DataFrame:
        """Remove features with near-zero variance."""
        variances = X.var()
        return X[variances[variances > threshold].index]

    @staticmethod
    def remove_correlated(
        X: pd.DataFrame,
        threshold: float = 0.95,
    ) -> pd.DataFrame:
        """
        Remove highly correlated features (keep one from each correlated pair).
        High correlation = redundant information + multicollinearity.
        """
        corr_matrix = X.corr().abs()
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > threshold)]
        return X.drop(columns=to_drop)

    @staticmethod
    def mean_decrease_impurity_selection(
        X: pd.DataFrame,
        y: pd.Series,
        top_n: int = 50,
        n_estimators: int = 100,
    ) -> List[str]:
        """
        Feature importance via Random Forest MDI.
        Faster than SHAP but can be biased toward high-cardinality features.
        Use as first pass before SHAP refinement.
        """
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X.fillna(0), y)
        importances = pd.Series(rf.feature_importances_, index=X.columns)
        return importances.nlargest(top_n).index.tolist()

    @staticmethod
    def compute_shap_importance(
        model,
        X: pd.DataFrame,
        n_samples: int = 1000,
    ) -> pd.Series:
        """
        SHAP-based feature importance.
        More reliable than MDI for correlated features.
        Requires shap package.
        """
        try:
            import shap
        except ImportError:
            logger.warning("shap not installed. pip install shap")
            return pd.Series()

        sample = X.sample(min(n_samples, len(X)), random_state=42)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample.fillna(0))

        if isinstance(shap_values, list):
            # Multi-class: average absolute SHAP across classes
            mean_shap = np.mean([np.abs(sv).mean(0) for sv in shap_values], axis=0)
        else:
            mean_shap = np.abs(shap_values).mean(0)

        return pd.Series(mean_shap, index=X.columns).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Base ML Model with Walk-Forward Discipline
# ---------------------------------------------------------------------------

class WalkForwardMLModel:
    """
    ML model that enforces walk-forward training discipline.

    The walk-forward protocol:
    1. Train on window [t - train_years, t]
    2. Predict on window [t, t + test_years]
    3. Advance by step_months
    4. Repeat

    This simulates realistic out-of-sample performance.
    NEVER train on any data that includes the test period.
    """

    def __init__(
        self,
        train_years: int = 3,
        test_months: int = 6,
        embargo_days: int = 21,
    ):
        self.train_years = train_years
        self.test_months = test_months
        self.embargo_days = embargo_days
        self._models: Dict[str, object] = {}
        self._predictions: Optional[pd.DataFrame] = None

    def _build_xgb(self) -> object:
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=10,
                reg_alpha=0.1,
                reg_lambda=1.0,
                eval_metric="auc",
                use_label_encoder=False,
                random_state=42,
                verbosity=0,
            )
        except ImportError:
            logger.warning("XGBoost not installed. Using RandomForest.")
            return None

    def _build_lgbm(self) -> object:
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1,
            )
        except ImportError:
            logger.warning("LightGBM not installed.")
            return None

    def _build_ensemble(self) -> object:
        """Build ensemble of available models."""
        estimators = []

        xgb = self._build_xgb()
        if xgb is not None:
            estimators.append(("xgb", xgb))

        lgbm = self._build_lgbm()
        if lgbm is not None:
            estimators.append(("lgbm", lgbm))

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        )
        estimators.append(("rf", rf))

        if len(estimators) == 1:
            return estimators[0][1]

        return VotingClassifier(estimators=estimators, voting="soft")

    def fit_predict_walk_forward(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,  # Meta-labels (dates x symbols)
        feature_selector: Optional[FeatureSelector] = None,
    ) -> pd.DataFrame:
        """
        Run full walk-forward ML training and prediction.

        X: Long-format features with MultiIndex (date, symbol)
        y: Long-format binary labels with MultiIndex (date, symbol)

        Returns: Long-format predictions (probability of label=1)
        """
        predictions = []
        dates = X.index.get_level_values("date").unique().sort_values()

        train_days = int(self.train_years * 252)
        step_days = int(self.test_months * 21)
        embargo = pd.Timedelta(days=self.embargo_days)

        fold = 0
        i = int(train_days)

        while i < len(dates):
            train_end = dates[i - 1]
            train_start = dates[max(0, i - train_days)]
            test_start = train_end + embargo
            test_end_idx = min(i + step_days, len(dates))
            test_end = dates[test_end_idx - 1]

            logger.info(f"Fold {fold}: train [{train_start.date()} - {train_end.date()}] "
                        f"| test [{test_start.date()} - {test_end.date()}]")

            # Slice data (strict no-leakage)
            train_mask_x = (X.index.get_level_values("date") >= train_start) & \
                           (X.index.get_level_values("date") <= train_end)
            test_mask_x = (X.index.get_level_values("date") >= test_start) & \
                          (X.index.get_level_values("date") <= test_end)

            X_train = X[train_mask_x].copy()
            X_test = X[test_mask_x].copy()

            y_train = y[y.index.get_level_values("date").isin(
                X.index.get_level_values("date")[train_mask_x]
            )]

            if len(X_train) < 500 or len(X_test) < 10:
                i += step_days
                fold += 1
                continue

            # Align y with X_train
            y_aligned = y_train.reindex(X_train.index).dropna()
            X_train_aligned = X_train.reindex(y_aligned.index)

            if len(y_aligned) < 200:
                i += step_days
                fold += 1
                continue

            # Feature selection on training data only
            if feature_selector is not None:
                X_train_aligned = FeatureSelector.remove_low_variance(X_train_aligned)
                X_train_aligned = FeatureSelector.remove_correlated(X_train_aligned)
                X_test = X_test[X_train_aligned.columns]

            # Handle NaN
            X_train_aligned = X_train_aligned.fillna(X_train_aligned.median())
            X_test = X_test.fillna(X_train_aligned.median())

            # Check class balance
            class_counts = y_aligned.value_counts()
            if len(class_counts) < 2 or class_counts.min() < 20:
                logger.warning(f"Fold {fold}: Poor class balance {class_counts.to_dict()}")
                i += step_days
                fold += 1
                continue

            # Train model
            try:
                model = self._build_ensemble()
                model.fit(X_train_aligned.values, y_aligned.values)

                # Predict probabilities
                proba = model.predict_proba(X_test.values)[:, 1]
                fold_predictions = pd.Series(
                    proba,
                    index=X_test.index,
                    name="ml_probability",
                )
                predictions.append(fold_predictions)

                # Evaluate on training data (in-sample AUC for monitoring)
                train_proba = model.predict_proba(X_train_aligned.values)[:, 1]
                train_auc = roc_auc_score(y_aligned.values, train_proba)

                # Store model
                self._models[f"fold_{fold}"] = model
                logger.info(f"Fold {fold}: Train AUC={train_auc:.3f} | "
                            f"Test obs={len(X_test)} | Train obs={len(X_train_aligned)}")

            except Exception as e:
                logger.error(f"Fold {fold} training failed: {e}")

            i += step_days
            fold += 1

        if predictions:
            self._predictions = pd.concat(predictions).sort_index()
        else:
            self._predictions = pd.Series(dtype=float, name="ml_probability")

        return self._predictions

    def get_predictions(self) -> Optional[pd.Series]:
        return self._predictions


# ---------------------------------------------------------------------------
# Signal Scoring (combines primary signal + ML probability)
# ---------------------------------------------------------------------------

class SignalScorer:
    """
    Combines primary trading signal with ML probability estimate.

    Score = f(signal_direction, ml_probability, regime_multiplier)

    The final score represents:
    - Confidence in trade direction
    - Expected profitability (calibrated probability)
    - Regime appropriateness

    Threshold: Only trade when score > min_threshold (default 0.6)
    """

    def __init__(
        self,
        min_ml_probability: float = 0.55,
        signal_weight: float = 0.40,
        ml_weight: float = 0.60,
    ):
        self.min_ml_probability = min_ml_probability
        self.signal_weight = signal_weight
        self.ml_weight = ml_weight

    def compute_score(
        self,
        primary_signal: pd.Series,  # 0/1 (buy signal)
        ml_probability: pd.Series,  # P(success | signal)
        regime_multiplier: float = 1.0,
    ) -> pd.Series:
        """
        Compute composite trade score.

        Formula:
        score = regime_multiplier * (signal_weight * signal + ml_weight * ml_prob)

        Only returns score for signals where primary_signal = 1.
        """
        # Align indices
        common_idx = primary_signal.index.intersection(ml_probability.index)
        signal = primary_signal.reindex(common_idx)
        ml_prob = ml_probability.reindex(common_idx)

        # Compute composite
        composite = self.signal_weight * signal + self.ml_weight * ml_prob
        composite *= regime_multiplier

        # Zero out where primary signal is absent
        composite[signal == 0] = 0

        # Zero out where ML probability is below threshold
        below_threshold = ml_prob < self.min_ml_probability
        composite[below_threshold] = 0

        return composite

    def apply_regime_filter(
        self,
        scores: pd.Series,
        regime: str,
        allowed_regimes: List[str] = None,
    ) -> pd.Series:
        """Zero out all scores in disallowed regimes."""
        if allowed_regimes is None:
            allowed_regimes = ["trending_bull", "expansion", "ranging_low_vol"]

        if regime not in allowed_regimes:
            return pd.Series(0.0, index=scores.index)
        return scores


# ---------------------------------------------------------------------------
# Model Diagnostics
# ---------------------------------------------------------------------------

class MLDiagnostics:
    """
    Diagnostic tools to detect overfit and validate ML models.
    The most common failure mode in quant ML is overfit that
    looks great in backtesting but degrades live.
    """

    @staticmethod
    def learning_curve(
        model,
        X: pd.DataFrame,
        y: pd.Series,
        cv: PurgedKFold,
        train_sizes: List[float] = None,
    ) -> pd.DataFrame:
        """
        Learning curve: train/val AUC vs training set size.
        If train AUC >> val AUC = overfit.
        If both AUC are low = underfit (need more features/data).
        """
        from sklearn.model_selection import learning_curve as sk_lc
        if train_sizes is None:
            train_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]

        sizes, train_scores, val_scores = sk_lc(
            model,
            X.fillna(0),
            y,
            train_sizes=train_sizes,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
        )

        return pd.DataFrame({
            "train_size": sizes,
            "train_auc": train_scores.mean(axis=1),
            "val_auc": val_scores.mean(axis=1),
        })

    @staticmethod
    def feature_stability(
        models: Dict[str, object],
        feature_names: List[str],
        top_n: int = 20,
    ) -> pd.DataFrame:
        """
        Stability of feature importances across walk-forward folds.
        High variance in importance = unstable features = overfit risk.
        """
        importances = []
        for fold_id, model in models.items():
            if hasattr(model, "feature_importances_"):
                imp = pd.Series(model.feature_importances_, index=feature_names)
                importances.append(imp)
            elif hasattr(model, "estimators_"):
                # VotingClassifier - average sub-model importances
                sub_imps = []
                for name, estimator in model.estimators_:
                    if hasattr(estimator, "feature_importances_"):
                        sub_imps.append(estimator.feature_importances_)
                if sub_imps:
                    avg_imp = np.mean(sub_imps, axis=0)
                    importances.append(pd.Series(avg_imp, index=feature_names))

        if not importances:
            return pd.DataFrame()

        imp_df = pd.DataFrame(importances)
        stability = pd.DataFrame({
            "mean_importance": imp_df.mean(),
            "std_importance": imp_df.std(),
            "cv": imp_df.std() / (imp_df.mean() + 1e-8),  # Coefficient of variation
        }).sort_values("mean_importance", ascending=False).head(top_n)

        return stability

    @staticmethod
    def probability_calibration_check(
        y_true: pd.Series,
        y_prob: pd.Series,
        n_bins: int = 10,
    ) -> pd.DataFrame:
        """
        Check if predicted probabilities are calibrated.
        Well-calibrated: predicted P=0.6 → actual win rate ~60%.
        Poorly calibrated: predicted P=0.6 → actual win rate 50% → overconfident.
        """
        bins = np.linspace(0, 1, n_bins + 1)
        records = []

        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            mask = (y_prob >= lo) & (y_prob < hi)
            if mask.sum() < 5:
                continue
            records.append({
                "bin_center": (lo + hi) / 2,
                "predicted_prob": y_prob[mask].mean(),
                "actual_prob": y_true[mask].mean(),
                "count": mask.sum(),
            })

        df = pd.DataFrame(records)
        if not df.empty:
            df["calibration_error"] = (df["predicted_prob"] - df["actual_prob"]).abs()

        return df
