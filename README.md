# 📉 Stock Direction Prediction — A Methodology Demo

**Not investment advice.** This project tests whether machine learning can
predict next-day stock direction from technical indicators, using proper
methodology (chronological validation, real baselines, no data leakage).
The honest answer, on real data: **no, not meaningfully better than a
trivial baseline.** That negative result is the actual point of this repo.

## Credits

Inspired by GeeksforGeeks' tutorial
["Stock Price Prediction using Machine Learning in Python"](https://www.geeksforgeeks.org/machine-learning/stock-price-prediction-using-machine-learning-in-python/),
whose own conclusion was that its best model (XGBoost, train AUC 0.964,
validation AUC 0.573) was "no better than simply guessing." This is an
independent implementation by **Bhasker Gunduru** built to test that
conclusion more rigorously rather than to disprove it:

- **~6,300 real trading days** (SPY, 2000-2024) vs. the tutorial's 1,692
  — directly testing its own hypothesis that the weak result might be a
  data-volume problem. It wasn't: more data didn't help.
- **Chronological train/val/test split**, not a random shuffle. The
  tutorial's 90/10 split, if done with a default shuffled
  `train_test_split` on time-series data, lets the model train on days
  chronologically *after* some of its validation days — a real form of
  data leakage that inflates reported performance. Here, the model
  trains only on 2000-2018, validates on 2019-2021, and is tested on a
  genuinely unseen 2022-2024 period.
- **Two naive baselines** (always-predict-up, and predict-same-as-yesterday)
  logged alongside the real models, so "beats guessing" is measured
  against an actual number rather than assumed.
- **A leakage test suite** (`tests/test_data.py`) that shocks a fake
  future price and asserts every earlier day's engineered features are
  byte-for-byte unaffected — proving no feature ever reads tomorrow's
  data. Building this caught a real bug (see below).
- **Real technical indicators** (RSI, moving averages, momentum,
  volatility, volume trend) in addition to the tutorial's day/month/
  quarter-end and price-spread features.
- An **overfitting-gap check**: if train AUC is far above test AUC, the
  model is printed a warning that it likely memorized noise rather than
  learning signal — exactly what happened here (train AUC ~0.83, test
  AUC ~0.50 for the tree-based models).

### A bug this rigor caught

The first version of the target label used
`(close.shift(-1) > close).astype(int)`. For the very last row in the
dataset, `shift(-1)` is `NaN`, and `NaN > x` evaluates to `False` in
pandas — not `NaN`. `.astype(int)` then silently turned that `False`
into a fabricated "down" label instead of leaving the row undefined,
letting one row with no real answer sneak into training/test with a made-up
one. A leakage test caught it; fixed by keeping the last row `NaN` so
it gets dropped, the way it should be.

## Result

| Model | Test Accuracy | Test ROC-AUC |
|---|---:|---:|
| Majority-class baseline ("always predict up") | 0.526 | 0.500 |
| Persistence baseline ("same as yesterday") | 0.514 | 0.513 |
| Logistic Regression | 0.459 | 0.490 |
| Random Forest | 0.477 | 0.506 |
| Histogram Gradient Boosting | 0.483 | 0.498 |

Test period: 2022-01-03 to 2024-12-27, never seen during training or
validation. **None of the ML models beat the trivial majority-class
baseline**, and the tree-based models show a large train/test AUC gap
(~0.83 vs ~0.50) — a textbook overfitting signature, not real predictive
signal. This is consistent with the efficient-market hypothesis: if
next-day direction were reliably predictable from public technical
indicators alone, that edge would already be arbitraged away by
professional traders with far more resources than a technical-indicator
classifier.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt

python src/fetch_data.py        # pulls real SPY data from Yahoo Finance
python src/train.py             # trains, evaluates against baselines, saves models/bundle.joblib
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

### Run the tests

```bash
python -m unittest tests.test_data -v
```

## Experiment tracking

Set these to log to a remote MLflow server (e.g. [DagsHub](https://dagshub.com)):

```
MLFLOW_TRACKING_URI=https://dagshub.com/<your-username>/stock-direction-prediction.mlflow
MLFLOW_TRACKING_USERNAME=<your-username>
MLFLOW_TRACKING_PASSWORD=<your-token>
```

Keep these in a local `.env` (gitignored). If unset, training falls back
to a local SQLite MLflow store.

## Project structure

```
stock-direction-prediction/
├── data/raw/spy.csv           # real SPY OHLCV, 2000-2024 (committed, ~400KB)
├── src/
│   ├── fetch_data.py          # pulls fresh data from Yahoo Finance
│   ├── data.py                # features, target, chronological split
│   ├── train.py               # models + baselines + MLflow
│   └── predict.py             # score the latest trading day
├── app/
│   └── streamlit_app.py       # results dashboard with disclaimers
├── tests/
│   └── test_data.py           # leakage + split correctness tests
├── models/                    # bundle.joblib (created by train.py)
├── requirements.txt
├── LICENSE
└── README.md
```
