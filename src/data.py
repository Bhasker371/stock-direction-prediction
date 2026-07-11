"""
Load OHLCV data, engineer technical-indicator features, and produce a
chronological (not random) train/val/test split.

Every feature is computed using only information available through the
end of "today" -- rolling windows, lags, and same-day price spreads.
Only the target looks forward (tomorrow's close vs. today's), which is
exactly what a next-day direction classifier is supposed to predict.
Mixing this up (a feature accidentally seeing tomorrow's data, or a
random shuffle letting the model train on days chronologically after
its test set) is the single most common way stock-prediction tutorials
end up with misleadingly good numbers.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW_PATH = BASE / "data" / "raw" / "spy.csv"
TARGET = "target_up"

FEATURE_COLUMNS = [
    "open_close_diff", "low_high_diff", "day", "month", "is_quarter_end",
    "return_1d", "ma_5", "ma_10", "ma_20", "volatility_10",
    "momentum_5", "rsi_14", "volume_change",
]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    All features below use df['close'][t] or earlier -- nothing here ever
    reads a value from a row later than the one it's computed for.
    """
    df = df.copy()

    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_quarter_end"] = df["month"].isin([3, 6, 9, 12]).astype(int)

    df["open_close_diff"] = df["open"] - df["close"]
    df["low_high_diff"] = df["low"] - df["high"]

    df["return_1d"] = df["close"].pct_change()
    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_20"] = df["close"].rolling(20).mean()
    df["volatility_10"] = df["return_1d"].rolling(10).std()
    df["momentum_5"] = df["close"] / df["close"].shift(5) - 1
    df["rsi_14"] = _rsi(df["close"], 14)
    df["volume_change"] = df["volume"] / df["volume"].rolling(20).mean() - 1

    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    target_up = 1 if TOMORROW's close is higher than today's, else 0.
    This is the one and only place a future value is used -- and it is
    the label, not a feature.

    The last row has no "tomorrow" to compare against. `NaN > x`
    evaluates to False in pandas rather than NaN, so a naive
    `(shift(-1) > close).astype(int)` would silently label the last row
    "down" instead of leaving it undefined -- this keeps it as NaN so
    prepare_dataset()'s dropna() actually removes it.
    """
    df = df.copy()
    next_close = df["close"].shift(-1)
    df[TARGET] = np.where(next_close.isna(), np.nan, (next_close > df["close"]).astype(float))
    return df


def prepare_dataset(
    path: Path = RAW_PATH,
    train_end: str = "2018-12-31",
    val_end: str = "2021-12-31",
):
    """
    Full pipeline: load -> engineer -> target -> drop NaN warm-up/tail
    rows -> split chronologically by date (never shuffled).

    Returns (X_train, X_val, X_test, y_train, y_val, y_test, dates_test).
    """
    df = add_target(engineer_features(load_raw(path)))
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    train_mask = df["date"] <= train_end
    val_mask = (df["date"] > train_end) & (df["date"] <= val_end)
    test_mask = df["date"] > val_end

    X_train, y_train = df.loc[train_mask, FEATURE_COLUMNS], df.loc[train_mask, TARGET]
    X_val, y_val = df.loc[val_mask, FEATURE_COLUMNS], df.loc[val_mask, TARGET]
    X_test, y_test = df.loc[test_mask, FEATURE_COLUMNS], df.loc[test_mask, TARGET]
    dates_test = df.loc[test_mask, "date"]

    return X_train, X_val, X_test, y_train, y_val, y_test, dates_test
