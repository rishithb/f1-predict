import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from data_loader import load_and_merge_data
from feature_engineering import create_target_features, get_driver_experience, create_rolling_features

st.set_page_config(page_title="F1 Race Predictor", layout="wide")

CLASS_NAMES = ["Podium", "Points", "Midfield", "Backmarker", "DNF"]
CLASS_COLORS = ["gold", "steelblue", "green", "orange", "red"]
FEATURES = [
    "grid",
    "driver_standing_position",
    "constructor_standing_position",
    "pit_stop_count",
    "rolling_avg_finish_3",
    "grid_historical_avg_finish",
    "season_points_prev",
]
MODEL_NAMES = ["SVM", "Logistic", "RF", "XGBoost", "MLP", "Stacking"]

# Majority-class ("Points Finish") baseline on the 2024 season — see results/model_comparison.csv
BASELINE_ACCURACY = 0.351


@st.cache_resource
def load_models():
    loaded = {}
    for name in MODEL_NAMES:
        path = f"models/{name}.joblib"
        if os.path.exists(path):
            loaded[name] = joblib.load(path)
    return loaded


@st.cache_resource
def get_shap_explainer(_model):
    return shap.TreeExplainer(_model)


@st.cache_data
def load_data():
    dataset = load_and_merge_data(base_path="data/processed/")
    dataset = create_target_features(dataset)
    dataset = get_driver_experience(dataset)
    dataset = create_rolling_features(dataset)
    return dataset


@st.cache_data
def load_results():
    comparison_path = "results/model_comparison.csv"
    round_acc_path = "results/round_accuracy.csv"
    comparison = pd.read_csv(comparison_path, index_col=0) if os.path.exists(comparison_path) else None
    round_acc = pd.read_csv(round_acc_path, index_col=0) if os.path.exists(round_acc_path) else None
    return comparison, round_acc


models = load_models()
if not models:
    st.error("No saved models found. Run the 'Save Models' cell in model_runs.ipynb first, then restart the app.")
    st.stop()

dataset = load_data()
data_2024 = dataset[dataset["year"] == 2024].copy()
model_comparison, round_accuracy = load_results()

st.title("F1 Race Result Predictor")
st.caption("5-class classification: Podium / Points / Midfield / Backmarker / DNF")

with st.expander("About this app"):
    st.markdown("""
This dashboard explores machine learning predictions for Formula 1 race finishing outcomes.
Each driver-race entry is classified into one of five outcome classes:

| Class | Outcome |
|-------|---------|
| Podium | Top 3 finish |
| Points | 4th–10th place |
| Midfield | 11th–15th place |
| Backmarker | 16th place or lower |
| DNF | Did not finish |

**How predictions work**

Models are trained on historical F1 data (up to 2023) and evaluated on the 2024 season using
**rolling prediction** — before each race round, the model is retrained on all data available
up to that point, matching how a real prediction system would operate. The headline accuracy
figures come from this rolling evaluation (see `results/model_comparison.csv`); a majority-class
baseline of **{:.1%}** (always predicting "Points Finish") is shown for reference.

**Models included**

SVM, Logistic Regression, Random Forest, XGBoost, MLP (neural network), and a Stacking Ensemble
(RF + XGBoost + MLP with a Logistic Regression meta-learner).

**Features used**

| Feature | Description |
|---------|-------------|
| `grid` | Qualifying / starting position |
| `driver_standing_position` | Championship position entering the race |
| `constructor_standing_position` | Team championship position |
| `pit_stop_count` | Number of pit stops taken |
| `rolling_avg_finish_3` | Driver's average finish over previous 3 races |
| `grid_historical_avg_finish` | Historical avg finish from this grid slot |
| `season_points_prev` | Driver's cumulative points before this race |

Features were selected after permutation importance analysis across all five models.
    """.format(BASELINE_ACCURACY))

tab1, tab2, tab3, tab4 = st.tabs([
    "2024 Season Results", "Custom Prediction", "Model Comparison", "Driver & Constructor Breakdown"
])


# ── Tab 1: 2024 Season Results ────────────────────────────────────────────────
with tab1:
    st.subheader("2024 Season — Rolling Predictions")

    model_name = st.selectbox("Select model", list(models.keys()), key="tab1_model")
    selected_model = models[model_name]

    races = data_2024.sort_values("date")["race_name"].unique()
    selected_race = st.selectbox("Filter by race (optional)", ["All races"] + list(races))

    X_2024 = data_2024[FEATURES]
    preds = selected_model.predict(X_2024)
    probas = selected_model.predict_proba(X_2024) if hasattr(selected_model, "predict_proba") else None

    results = data_2024[["race_name", "driver_first_name", "driver_last_name", "encoded_targets"]].copy()
    results["driver"] = results["driver_first_name"] + " " + results["driver_last_name"]
    results["predicted"] = preds
    results["actual"] = results["encoded_targets"]
    results["correct"] = (results["predicted"] == results["actual"]).astype(int)
    results["predicted_label"] = [CLASS_NAMES[p] for p in preds]
    results["actual_label"] = [CLASS_NAMES[a] for a in results["actual"]]

    if selected_race != "All races":
        results = results[results["race_name"] == selected_race]

    has_rolling = round_accuracy is not None and model_name in round_accuracy.columns
    if has_rolling:
        if selected_race == "All races":
            acc = round_accuracy[model_name].mean()
        elif selected_race in round_accuracy.index:
            acc = round_accuracy.loc[selected_race, model_name]
        else:
            acc = results["correct"].mean()
        st.metric("Rolling accuracy (2024 season)", f"{acc:.1%}",
                  help="From results/round_accuracy.csv — model retrained before each race using only prior data.")
    else:
        acc = results["correct"].mean()
        st.metric("Accuracy on selection", f"{acc:.1%}")

    st.caption(
        "Table below shows predictions from the final saved model (not retrained per round); "
        "the accuracy metric above reflects the rolling evaluation described in the README."
    )

    display_cols = ["race_name", "driver", "predicted_label", "actual_label", "correct"]
    st.dataframe(
        results[display_cols].rename(columns={
            "race_name": "Race", "driver": "Driver",
            "predicted_label": "Predicted", "actual_label": "Actual", "correct": "Correct"
        }),
        use_container_width=True,
        height=400,
    )

    st.markdown("#### Per-Round Accuracy (Rolling)")
    if has_rolling:
        if selected_race == "All races":
            round_acc = round_accuracy[model_name].reindex(races)
        else:
            round_acc = round_accuracy[model_name].reindex([selected_race])
    else:
        round_acc = (
            results.groupby("race_name")["correct"].mean()
            .reindex(races if selected_race == "All races" else [selected_race])
        )

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(round_acc)), round_acc.values, color="steelblue")
    ax.axhline(round_acc.mean(), color="red", linestyle="--", linewidth=1, label=f"Mean: {round_acc.mean():.2f}")
    ax.axhline(BASELINE_ACCURACY, color="gray", linestyle=":", linewidth=1.5,
               label=f"Majority-class baseline: {BASELINE_ACCURACY:.1%}")
    ax.set_xticks(range(len(round_acc)))
    ax.set_xticklabels([r.replace(" Grand Prix", "") for r in round_acc.index], rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.legend()
    st.pyplot(fig)
    plt.close()


# ── Tab 2: Custom Prediction ──────────────────────────────────────────────────
with tab2:
    st.subheader("Predict Finishing Outcome")
    st.markdown("Set race conditions and see what every model predicts.")

    col1, col2 = st.columns(2)
    with col1:
        grid = st.slider("Grid position (qualifying)", 1, 20, 5)
        driver_standing_position = st.slider("Driver championship position", 1, 20, 8)
        constructor_standing_position = st.slider("Constructor championship position", 1, 10, 4)
        pit_stop_count = st.slider("Number of pit stops", 0, 5, 1)
    with col2:
        rolling_avg_finish_3 = st.slider("Rolling avg finish (last 3 races)", 1.0, 20.0, 8.0, step=0.5)
        grid_historical_avg_finish = st.slider("Historical avg finish from this grid slot", 1.0, 20.0, 8.0, step=0.5)
        season_points_prev = st.slider("Season points so far", 0, 400, 50)

    X_input = pd.DataFrame([{
        "grid": grid,
        "driver_standing_position": driver_standing_position,
        "constructor_standing_position": constructor_standing_position,
        "pit_stop_count": pit_stop_count,
        "rolling_avg_finish_3": rolling_avg_finish_3,
        "grid_historical_avg_finish": grid_historical_avg_finish,
        "season_points_prev": season_points_prev,
    }])

    st.markdown("#### Predictions from all models")
    pred_rows = []
    proba_data = {}

    for name, model in models.items():
        pred_class = model.predict(X_input)[0]
        pred_label = CLASS_NAMES[pred_class]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)[0]
            proba_data[name] = proba
        else:
            proba = [None] * 5
        pred_rows.append({"Model": name, "Prediction": pred_label})

    st.dataframe(pd.DataFrame(pred_rows).set_index("Model"), use_container_width=True)

    if proba_data:
        st.markdown("#### Predicted Probabilities")
        fig, axes = plt.subplots(1, len(proba_data), figsize=(14, 4), sharey=True)
        if len(proba_data) == 1:
            axes = [axes]
        for ax, (name, proba) in zip(axes, proba_data.items()):
            ax.barh(CLASS_NAMES, proba, color=CLASS_COLORS)
            ax.set_xlim(0, 1)
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("Probability")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    if "XGBoost" in models:
        st.markdown("#### Why did the model predict this? (XGBoost, SHAP)")
        xgb_model = models["XGBoost"]
        xgb_pred = xgb_model.predict(X_input)[0]

        explainer = get_shap_explainer(xgb_model)
        shap_values = explainer.shap_values(X_input)  # shape: (1, n_features, n_classes)
        sv = shap_values[0, :, xgb_pred]

        order = np.argsort(sv)
        sorted_features = np.array(FEATURES)[order]
        sorted_values = sv[order]
        bar_colors = ["crimson" if v > 0 else "steelblue" for v in sorted_values]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(sorted_features, sorted_values, color=bar_colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP value (impact on prediction)")
        ax.set_title(f"Feature contributions toward '{CLASS_NAMES[xgb_pred]}'")
        st.pyplot(fig)
        plt.close()

        st.caption(
            "Red bars push the prediction toward the predicted class; blue bars push away from it. "
            "Computed with shap.TreeExplainer on the XGBoost model."
        )


# ── Tab 3: Model Comparison ───────────────────────────────────────────────────
with tab3:
    st.subheader("Model Comparison")

    if model_comparison is not None:
        st.caption(
            "Metrics from rolling retraining (model retrained before each race using only prior data) — "
            "see results/model_comparison.csv"
        )
        metrics_df = model_comparison.T
        metric_cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_ovr"]
        metric_cols = [m for m in metric_cols if m in metrics_df.columns]
        display_df = metrics_df[metric_cols].rename(columns={
            "accuracy": "Accuracy", "precision_macro": "Precision",
            "recall_macro": "Recall", "f1_macro": "F1 Macro", "auc_ovr": "AUC (OvR)"
        })

        st.dataframe(display_df.style.format("{:.3f}").highlight_max(axis=0, color="lightgreen"), use_container_width=True)

        st.markdown("#### Side-by-Side Bar Chart")
        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(display_df))
        width = 0.15
        colors = ["steelblue", "coral", "green", "orange", "purple"]
        for i, (metric, color) in enumerate(zip(display_df.columns, colors)):
            ax.bar(x + i * width, display_df[metric], width, label=metric, color=color)
        ax.axhline(BASELINE_ACCURACY, color="gray", linestyle=":", linewidth=1.5,
                   label=f"Majority-class baseline: {BASELINE_ACCURACY:.1%}")
        ax.set_xticks(x + width * (len(display_df.columns) - 1) / 2)
        ax.set_xticklabels(display_df.index)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.legend()
        ax.set_title("Model Metrics — Rolling 2024 Evaluation")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        st.warning(
            "results/model_comparison.csv not found. Run model_runs.ipynb to generate it. "
            "Showing live metrics on the full 2024 set instead (not rolling)."
        )
        from sklearn.metrics import f1_score, precision_score, recall_score
        metrics_rows = []
        for name, model in models.items():
            X_2024_feat = data_2024[FEATURES]
            y_2024 = data_2024["encoded_targets"]
            preds = model.predict(X_2024_feat)
            acc = (preds == y_2024.values).mean()
            f1 = f1_score(y_2024, preds, average="macro", zero_division=0)
            prec = precision_score(y_2024, preds, average="macro", zero_division=0)
            rec = recall_score(y_2024, preds, average="macro", zero_division=0)
            metrics_rows.append({"Model": name, "Accuracy": acc, "F1 Macro": f1,
                                  "Precision": prec, "Recall": rec})

        metrics_df = pd.DataFrame(metrics_rows).set_index("Model")
        st.dataframe(metrics_df.style.format("{:.3f}").highlight_max(axis=0, color="lightgreen"), use_container_width=True)

    st.markdown("#### Confusion Matrix")
    st.caption("Computed from the final saved model's predictions on the full 2024 season (not rolling-retrained).")
    cm_model = st.selectbox("Select model for confusion matrix", list(models.keys()), key="cm_model")
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    preds_cm = models[cm_model].predict(data_2024[FEATURES])
    cm = confusion_matrix(data_2024["encoded_targets"], preds_cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, xticks_rotation=45)
    ax.set_title(cm_model)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Tab 4: Driver & Constructor Breakdown ──────────────────────────────────────
with tab4:
    st.subheader("Driver & Constructor Breakdown — 2024")
    st.caption("Based on the final saved model's predictions on the full 2024 season.")

    model_keys = list(models.keys())
    default_idx = model_keys.index("XGBoost") if "XGBoost" in model_keys else 0
    breakdown_model_name = st.selectbox("Select model", model_keys, index=default_idx, key="tab4_model")
    breakdown_model = models[breakdown_model_name]

    preds = breakdown_model.predict(data_2024[FEATURES])
    breakdown = data_2024[["driver_first_name", "driver_last_name", "constructor_name", "encoded_targets"]].copy()
    breakdown["driver_name"] = breakdown["driver_first_name"] + " " + breakdown["driver_last_name"]
    breakdown["predicted"] = preds
    breakdown["correct"] = (breakdown["predicted"] == breakdown["encoded_targets"]).astype(int)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Accuracy by Driver")
        st.caption("Drivers with at least 5 races in 2024.")
        driver_acc = breakdown.groupby("driver_name")["correct"].agg(["mean", "count"])
        driver_acc = driver_acc[driver_acc["count"] >= 5].sort_values("mean")

        fig, ax = plt.subplots(figsize=(6, max(4, len(driver_acc) * 0.3)))
        ax.barh(driver_acc.index, driver_acc["mean"], color="steelblue")
        ax.axvline(BASELINE_ACCURACY, color="gray", linestyle=":", linewidth=1.5,
                   label=f"Majority-class baseline: {BASELINE_ACCURACY:.1%}")
        ax.set_xlabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### Accuracy by Constructor")
        constructor_acc = breakdown.groupby("constructor_name")["correct"].agg(["mean", "count"])
        constructor_acc = constructor_acc.sort_values("mean")

        fig, ax = plt.subplots(figsize=(6, max(4, len(constructor_acc) * 0.4)))
        ax.barh(constructor_acc.index, constructor_acc["mean"], color="coral")
        ax.axvline(BASELINE_ACCURACY, color="gray", linestyle=":", linewidth=1.5,
                   label=f"Majority-class baseline: {BASELINE_ACCURACY:.1%}")
        ax.set_xlabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
