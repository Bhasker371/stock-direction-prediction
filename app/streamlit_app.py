"""
Streamlit dashboard for the stock-direction-prediction methodology demo.

This is deliberately NOT framed as "enter some numbers, get a trading
signal" -- the honest result of this project is that the models don't
beat a trivial baseline, so the app leads with that comparison rather
than a confident-looking prediction form.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import load_bundle, predict_latest  # noqa: E402

st.set_page_config(page_title="Stock Direction Prediction", page_icon="📉", layout="centered")

st.title("📉 Stock Direction Prediction: A Methodology Demo")

st.error(
    "**Not investment advice.** This is an educational project testing whether "
    "machine learning can predict next-day stock direction from technical "
    "indicators. The honest result below is that it can't beat a trivial "
    "baseline. Nothing here should inform a real trading or investment decision."
)

try:
    bundle = load_bundle()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.caption(
    f"SPY (S&P 500 ETF), trained on {bundle['n_train']:,} days, evaluated on a genuinely "
    f"out-of-sample chronological test period ({bundle['test_period']}) never seen during "
    f"training or validation."
)

st.subheader("Results: models vs. naive baselines")

results = bundle["results"]
rows = []
labels = {
    "majority_class_baseline": "Majority-class baseline (\"always predict up\")",
    "persistence_baseline": "Persistence baseline (\"same as yesterday\")",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Histogram Gradient Boosting",
}
for key, label in labels.items():
    if key in results:
        rows.append({
            "Model": label,
            "Test Accuracy": round(results[key]["accuracy"], 3),
            "Test ROC-AUC": round(results[key]["roc_auc"], 3),
        })
results_df = pd.DataFrame(rows)
st.dataframe(results_df, use_container_width=True, hide_index=True)

best_ml_auc = max(
    v["roc_auc"] for k, v in results.items()
    if k not in ("majority_class_baseline", "persistence_baseline")
)
baseline_auc = results["majority_class_baseline"]["roc_auc"]
if best_ml_auc <= baseline_auc + 0.02:
    st.warning(
        f"None of the ML models meaningfully beat the majority-class baseline "
        f"(best ML ROC-AUC {best_ml_auc:.3f} vs. baseline {baseline_auc:.3f}). "
        f"This is consistent with the efficient-market hypothesis: if next-day "
        f"direction were reliably predictable from public technical indicators, "
        f"that edge would already be arbitraged away."
    )

fig = go.Figure(go.Bar(
    x=results_df["Model"], y=results_df["Test ROC-AUC"],
    marker_color=["#94a3b8", "#94a3b8", "#2563eb", "#2563eb", "#2563eb"][:len(results_df)],
))
fig.add_hline(y=0.5, line_dash="dash", line_color="red",
               annotation_text="0.5 = random guessing")
fig.update_layout(
    height=350, margin=dict(t=20, b=40),
    yaxis_title="Test ROC-AUC", yaxis_range=[0.4, max(0.6, results_df["Test ROC-AUC"].max() + 0.05)],
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("What the best model predicts right now")
st.caption(
    "Shown for completeness, not as a signal to act on -- see the disclaimer above. "
    f"Model: {bundle['model_name']}."
)

latest = predict_latest(bundle)
col1, col2 = st.columns(2)
col1.metric("As of", latest["as_of_date"])
col2.metric("Predicted next-day direction", latest["predicted_direction"],
            f"{latest['proba_up']:.1%} probability up")

st.markdown("---")
st.caption(
    "Data: Yahoo Finance (SPY daily OHLCV) · "
    "Inspired by GeeksforGeeks' stock-price-prediction tutorial (see README) · "
    "Built with scikit-learn, MLflow, and Streamlit"
)
