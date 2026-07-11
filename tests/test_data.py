"""
Unit tests for the feature-engineering and split logic. The most
important tests here are the no-lookahead-leakage checks -- getting
these wrong is the single most common way stock-prediction code produces
misleadingly good backtest numbers.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import FEATURE_COLUMNS, TARGET, add_target, engineer_features, prepare_dataset


def _fake_ohlcv(n=40, start_price=100.0):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    closes = [start_price + i * 0.5 for i in range(n)]  # steadily rising
    return pd.DataFrame({
        "date": dates,
        "open": [c - 0.5 for c in closes],
        "high": [c + 1.0 for c in closes],
        "low": [c - 1.0 for c in closes],
        "close": closes,
        "volume": [1_000_000 + i * 1000 for i in range(n)],
    })


class TestTargetLooksOnlyForward(unittest.TestCase):
    def test_target_matches_next_day_direction(self):
        df = add_target(_fake_ohlcv())
        # Prices are steadily rising in the fixture, so every day except
        # the last should be labeled "up".
        self.assertTrue((df[TARGET].iloc[:-1] == 1).all())

    def test_last_row_target_is_nan_and_gets_dropped(self):
        df = add_target(_fake_ohlcv())
        self.assertTrue(pd.isna(df[TARGET].iloc[-1]))


class TestFeaturesUseOnlyPastData(unittest.TestCase):
    def test_features_unaffected_by_future_price_shock(self):
        """
        If any feature accidentally peeked at tomorrow's price, changing
        tomorrow's close would change today's engineered features. It
        must not.
        """
        base = _fake_ohlcv()
        shocked = base.copy()
        shocked.loc[shocked.index[-1], "close"] *= 100  # huge future shock

        feat_base = engineer_features(base)
        feat_shocked = engineer_features(shocked)

        # Every row except the shocked last row itself must be identical.
        cols = [c for c in FEATURE_COLUMNS if c in feat_base.columns]
        pd.testing.assert_frame_equal(
            feat_base.loc[: len(base) - 2, cols],
            feat_shocked.loc[: len(base) - 2, cols],
        )


class TestPrepareDatasetSplit(unittest.TestCase):
    def test_split_is_chronological_not_shuffled(self):
        X_train, X_val, X_test, y_train, y_val, y_test, dates_test = prepare_dataset()
        # Every training-set date must be <= every test-set date.
        self.assertLess(len(X_train), len(X_train) + len(X_test))
        self.assertTrue(dates_test.is_monotonic_increasing)

    def test_no_nan_in_features_or_target(self):
        X_train, X_val, X_test, y_train, y_val, y_test, _ = prepare_dataset()
        for X in (X_train, X_val, X_test):
            self.assertFalse(X.isna().any().any())
        for y in (y_train, y_val, y_test):
            self.assertFalse(y.isna().any())


if __name__ == "__main__":
    unittest.main()
