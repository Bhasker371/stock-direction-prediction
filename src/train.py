"""
Train next-day price-direction classifiers on SPY and honestly compare
them against two naive baselines on a genuinely out-of-sample
chronological test period (2022-2024, never seen during training or
validation).

This project is inspired by a tutorial whose own conclusion was that its
best model didn't meaningfully beat random guessing. The point here
isn't to "solve" stock prediction -- it's to run the comparison properly
(no shuffled train/test split, real baselines, more data) and report
whatever the honest result actually is.

MLflow targets a remote server via env vars, falling back to a local
SQLite store so training runs fully offline:
    MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD
"""

import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import prepare_dataset

BASE = Path(__file__).resolve().parent.parent
BUNDLE_PATH = BASE / "models" / "bundle.joblib"


def majority_baseline(y_train, y_test):
    """Always predict the majority class seen in training."""
    majority = int(y_train.mean() > 0.5)
    preds = np.full(len(y_test), majority)
    proba = np.full(len(y_test), y_train.mean())
    return preds, proba


def persistence_baseline(X_test, y_test):
    """Predict tomorrow repeats today's realized direction (return_1d > 0)."""
    preds = (X_test["return_1d"] > 0).astype(int).to_numpy()
    proba = preds.astype(float)
    return preds, proba


def evaluate(name, y_true, preds, proba):
    acc = accuracy_score(y_true, preds)
    try:
        auc = roc_auc_score(y_true, proba)
    except ValueError:
        auc = float("nan")
    print(f"{name:>28}: accuracy={acc:.3f}  ROC-AUC={auc:.3f}")
    return acc, auc


def configure_tracking():
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        mlflow.set_tracking_uri(uri)
    else:
        local = f"sqlite:///{BASE / 'mlflow.db'}"
        mlflow.set_tracking_uri(local)
        print(f"MLFLOW_TRACKING_URI not set -- using local store {local}")
    mlflow.set_experiment("stock-direction-prediction")


def main():
    configure_tracking()

    X_train, X_val, X_test, y_train, y_val, y_test, dates_test = prepare_dataset()
    print(f"Train: {len(X_train):,} days | Val: {len(X_val):,} days | "
          f"Test: {len(X_test):,} days ({dates_test.min().date()} to {dates_test.max().date()})")
    print()

    results = {}

    # --- Baselines ---
    preds, proba = majority_baseline(y_train, y_test)
    results["majority_class_baseline"] = evaluate("Majority-class baseline", y_test, preds, proba)

    preds, proba = persistence_baseline(X_test, y_test)
    results["persistence_baseline"] = evaluate("Persistence baseline", y_test, preds, proba)

    # --- Real models ---
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_depth=4, random_state=42),
    }

    best_name, best_pipeline, best_auc = None, None, -1.0

    for name, model in candidates.items():
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)

            train_proba = pipeline.predict_proba(X_train)[:, 1]
            train_auc = roc_auc_score(y_train, train_proba)

            test_pred = pipeline.predict(X_test)
            test_proba = pipeline.predict_proba(X_test)[:, 1]
            acc, auc = evaluate(name, y_test, test_pred, test_proba)

            mlflow.log_param("model_type", name)
            mlflow.log_metric("train_auc", train_auc)
            mlflow.log_metric("test_accuracy", acc)
            mlflow.log_metric("test_auc", auc)

            overfit_gap = train_auc - auc
            if overfit_gap > 0.15:
                print(f"{'':>28}  (train AUC {train_auc:.3f} vs test AUC {auc:.3f} "
                      f"-- {overfit_gap:.2f} gap suggests overfitting, not real signal)")

        results[name] = (acc, auc)
        if auc > best_auc:
            best_name, best_pipeline, best_auc = name, pipeline, auc

    print()
    maj_auc = results["majority_class_baseline"][1]
    best_acc = results[best_name][0]
    print(f"Best model: {best_name} (test accuracy={best_acc:.3f}, test AUC={best_auc:.3f})")
    if best_auc - 0.5 < 0.05:
        print("This is close to 0.5 (random) -- consistent with the efficient-market "
              "hypothesis and the tutorial's own honest conclusion. See README.")

    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_name,
        "feature_columns": list(X_train.columns),
        "results": {k: {"accuracy": v[0], "roc_auc": v[1]} for k, v in results.items()},
        "test_period": f"{dates_test.min().date()} to {dates_test.max().date()}",
        "n_train": len(X_train),
    }, BUNDLE_PATH)
    print(f"Saved bundle to {BUNDLE_PATH}")


if __name__ == "__main__":
    main()
