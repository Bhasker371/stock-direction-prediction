"""
Load the saved model bundle and score days by their feature values.

    from predict import load_bundle, predict_latest
    bundle = load_bundle()
    result = predict_latest(bundle)   # most recent trading day
"""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from data import engineer_features, load_raw

BASE = Path(__file__).resolve().parent.parent
BUNDLE_PATH = BASE / "models" / "bundle.joblib"


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"{BUNDLE_PATH} not found. Run `python src/train.py` first."
        )
    return joblib.load(BUNDLE_PATH)


def predict_row(row: pd.Series, bundle: dict | None = None) -> dict:
    """Score one row of feature values (see data.FEATURE_COLUMNS)."""
    bundle = bundle or load_bundle()
    X = pd.DataFrame([row[bundle["feature_columns"]]])
    proba_up = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return {"proba_up": round(proba_up, 4), "predicted_direction": "Up" if proba_up >= 0.5 else "Down"}


def predict_latest(bundle: dict | None = None) -> dict:
    """
    Score the most recent trading day in the committed dataset (the
    prediction is "for the next trading day after the last row").
    """
    bundle = bundle or load_bundle()
    df = engineer_features(load_raw()).dropna(subset=bundle["feature_columns"])
    latest = df.iloc[-1]
    result = predict_row(latest, bundle)
    result["as_of_date"] = str(latest["date"].date())
    return result
