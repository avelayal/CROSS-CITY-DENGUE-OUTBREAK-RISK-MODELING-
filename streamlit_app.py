import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Explainable Dengue Risk Dashboard",
    page_icon="🦟",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "streamlit_dashboard_assets"

MODELS_DIR = ASSETS_DIR / "models"
DATA_DIR = ASSETS_DIR / "data"
CONFIG_DIR = ASSETS_DIR / "config"
FIGURES_DIR = ASSETS_DIR / "figures"


# ============================================================
# LOAD HELPERS
# ============================================================

@st.cache_data
def load_csv(file_path):
    return pd.read_csv(file_path)


@st.cache_data
def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


@st.cache_resource
def load_model(file_path):
    return joblib.load(file_path)


def risk_badge(label):
    if label == "High":
        return "🔴 High"
    elif label == "Medium":
        return "🟠 Medium"
    elif label == "Low":
        return "🟢 Low"
    return str(label)


def explain_alert(prob_high, threshold):
    if prob_high >= threshold:
        return "🔴 High-risk alert triggered"
    return "🟢 No high-risk alert"


def format_probability(value):
    return f"{value * 100:.2f}%"


# ============================================================
# LOAD ARTIFACTS
# ============================================================

try:
    metadata = load_json(CONFIG_DIR / "dashboard_metadata.json")
    standard_features = load_json(CONFIG_DIR / "standard_feature_columns.json")
    alert_features = load_json(CONFIG_DIR / "alert_feature_columns.json")
    label_mapping_reverse = load_json(CONFIG_DIR / "label_mapping_reverse.json")

    standard_model = load_model(MODELS_DIR / "final_xgboost_standard_model.pkl")
    alert_model = load_model(MODELS_DIR / "final_lightgbm_alert_model.pkl")

    feature_df = load_csv(DATA_DIR / "feature_model_dataset.csv")
    prediction_ref = load_csv(DATA_DIR / "prediction_reference.csv")

    loco_standard = load_csv(DATA_DIR / "loco_standard_xgboost_results.csv")
    loco_alert = load_csv(DATA_DIR / "loco_alert_lightgbm_results.csv")

    shap_standard_global = load_csv(DATA_DIR / "shap_standard_global_importance.csv")
    shap_alert_global = load_csv(DATA_DIR / "shap_alert_global_importance.csv")
    shap_standard_high = load_csv(DATA_DIR / "shap_standard_high_class_importance.csv")
    shap_alert_high = load_csv(DATA_DIR / "shap_alert_high_class_importance.csv")
    shap_local_examples = load_csv(DATA_DIR / "shap_local_explanations_examples.csv")
    shap_example_selection = load_csv(DATA_DIR / "shap_local_example_selection.csv")

except Exception as e:
    st.error("Dashboard assets could not be loaded.")
    st.exception(e)
    st.stop()


# Convert date columns safely
for df in [feature_df, prediction_ref]:
    for col in ["year_month", "target_month"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")


HIGH_ALERT_THRESHOLD = metadata["alert_model"]["high_alert_threshold"]


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🦟 Dengue Dashboard")

page = st.sidebar.radio(
    "Go to page",
    [
        "Project Overview",
        "Dataset Explorer",
        "Risk Prediction Viewer",
        "Model Performance / LOCO",
        "SHAP Explainability",
        "Local Explanation Examples",
        "Public Health Interpretation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Dataset B: Integrated 2016–2022 city-month panel")


# ============================================================
# PAGE 1: PROJECT OVERVIEW
# ============================================================

if page == "Project Overview":
    st.title("Explainable Cross-City Dengue Outbreak Risk Dashboard")

    st.markdown(
        """
        This dashboard presents a city-month dengue outbreak risk prediction system using
        climate, environmental, socioeconomic, seasonal, and dengue-history predictors.

        The model predicts **next-month dengue risk level** using information from the current
        and previous months.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Modeling Unit", metadata["modeling_unit"])

    with col2:
        st.metric("Dataset", "2016–2022")

    with col3:
        st.metric("Prediction Horizon", "1 month ahead")

    st.subheader("Final Model Setup")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Standard Risk Classifier")
        st.write("**Model:**", metadata["standard_model"]["name"])
        st.write("**Purpose:** Low / Medium / High classification")
        st.write("**Feature set:**", metadata["standard_model"]["feature_set"])
        st.metric("LOCO Macro F1", f"{metadata['standard_model']['mean_loco_macro_f1']:.4f}")
        st.metric("LOCO High Recall", f"{metadata['standard_model']['mean_loco_high_recall']:.4f}")

    with col2:
        st.markdown("### High-Risk Alert Model")
        st.write("**Model:**", metadata["alert_model"]["name"])
        st.write("**Purpose:** Sensitivity-oriented High-risk alert")
        st.write("**Feature set:**", metadata["alert_model"]["feature_set"])
        st.write("**Alert threshold:**", HIGH_ALERT_THRESHOLD)
        st.metric("LOCO Macro F1", f"{metadata['alert_model']['mean_loco_macro_f1']:.4f}")
        st.metric("LOCO High Recall", f"{metadata['alert_model']['mean_loco_high_recall']:.4f}")

    st.info(
        "The High-risk alert is a decision-support signal, not a confirmed outbreak declaration."
    )

    st.warning(
        "SHAP explanations show predictive contribution, not causal effects."
    )


# ============================================================
# PAGE 2: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")

    st.markdown(
        """
        This page summarizes the feature-engineered Dataset B used by the final models.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Rows", feature_df.shape[0])

    with col2:
        st.metric("Columns", feature_df.shape[1])

    with col3:
        st.metric("Cities", feature_df["adm3_en"].nunique())

    with col4:
        st.metric("Target Classes", feature_df["next_month_risk_level"].nunique())

    st.subheader("Date Coverage")

    st.write("Feature month range:")
    st.write(feature_df["year_month"].min(), "to", feature_df["year_month"].max())

    st.write("Target month range:")
    st.write(feature_df["target_month"].min(), "to", feature_df["target_month"].max())

    st.subheader("Target Distribution")

    target_counts = (
        feature_df["next_month_risk_level"]
        .value_counts()
        .reset_index()
    )
    target_counts.columns = ["Risk Level", "Count"]

    fig = px.bar(
        target_counts,
        x="Risk Level",
        y="Count",
        title="Next-Month Risk Level Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rows per City")

    city_counts = (
        feature_df.groupby("adm3_en")
        .size()
        .reset_index(name="Rows")
        .sort_values("adm3_en")
    )

    st.dataframe(city_counts, use_container_width=True)

    with st.expander("View raw feature dataset"):
        st.dataframe(feature_df, use_container_width=True)


# ============================================================
# PAGE 3: RISK PREDICTION VIEWER
# ============================================================

elif page == "Risk Prediction Viewer":
    st.title("Risk Prediction Viewer")

    st.markdown(
        """
        Select a city and feature month. The dashboard will show the predicted next-month
        dengue risk level and high-risk alert status.
        """
    )

    city_options = sorted(feature_df["adm3_en"].unique())

    selected_city = st.selectbox("Select City", city_options)

    city_data = feature_df[feature_df["adm3_en"] == selected_city].copy()
    city_data = city_data.sort_values("year_month")

    month_options = city_data["year_month"].dt.strftime("%Y-%m").tolist()

    selected_month_str = st.selectbox("Select Feature Month", month_options)

    selected_month = pd.to_datetime(selected_month_str + "-01")

    selected_row = city_data[city_data["year_month"] == selected_month].copy()

    if selected_row.empty:
        st.error("No row found for this city-month.")
        st.stop()

    selected_index = selected_row.index[0]

    X_standard_selected = selected_row[standard_features]
    X_alert_selected = selected_row[alert_features]

    standard_proba = standard_model.predict_proba(X_standard_selected)[0]
    standard_pred = int(standard_model.predict(X_standard_selected)[0])

    alert_proba = alert_model.predict_proba(X_alert_selected)[0]
    alert_default_pred = int(alert_model.predict(X_alert_selected)[0])

    alert_adjusted_pred = alert_default_pred
    if alert_proba[2] >= HIGH_ALERT_THRESHOLD:
        alert_adjusted_pred = 2

    label_map = {
        0: "Low",
        1: "Medium",
        2: "High"
    }

    standard_label = label_map[standard_pred]
    alert_adjusted_label = label_map[alert_adjusted_pred]

    actual_label = selected_row["next_month_risk_level"].iloc[0]
    target_month = selected_row["target_month"].iloc[0]

    st.subheader("Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Feature Month", selected_month.strftime("%Y-%m"))

    with col2:
        st.metric("Target Month", target_month.strftime("%Y-%m"))

    with col3:
        st.metric("Actual Label", risk_badge(actual_label))

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Standard Risk Classifier")
        st.metric("Predicted Risk", risk_badge(standard_label))
        st.write("Low probability:", format_probability(standard_proba[0]))
        st.write("Medium probability:", format_probability(standard_proba[1]))
        st.write("High probability:", format_probability(standard_proba[2]))

    with col2:
        st.markdown("### High-Risk Alert Model")
        st.metric("Alert Output", risk_badge(alert_adjusted_label))
        st.write("Low probability:", format_probability(alert_proba[0]))
        st.write("Medium probability:", format_probability(alert_proba[1]))
        st.write("High probability:", format_probability(alert_proba[2]))
        st.write("Alert threshold:", HIGH_ALERT_THRESHOLD)

        if alert_proba[2] >= HIGH_ALERT_THRESHOLD:
            st.error("High-risk alert triggered.")
        else:
            st.success("No high-risk alert triggered.")

    st.subheader("Selected Input Features")

    important_features = [
        "monthly_dengue_cases_lag1",
        "monthly_dengue_cases_lag2",
        "monthly_dengue_cases_lag3",
        "rainfall_mean",
        "rainfall_mean_lag3",
        "spi3_mean",
        "spi6_mean_lag2",
        "rh_mean_roll3_mean",
        "tmin_mean_lag1",
        "pop_count_total_city",
        "rwi_min_city",
        "rainfall_x_flood_hazard"
    ]

    available_important_features = [
        col for col in important_features
        if col in selected_row.columns
    ]

    feature_view = selected_row[available_important_features].T.reset_index()
    feature_view.columns = ["Feature", "Value"]

    st.dataframe(feature_view, use_container_width=True)


# ============================================================
# PAGE 4: MODEL PERFORMANCE / LOCO
# ============================================================

elif page == "Model Performance / LOCO":
    st.title("Model Performance and LOCO Validation")

    st.markdown(
        """
        Leave-One-City-Out validation trains on 11 cities and tests on the held-out city.
        This tests cross-city generalization.
        """
    )

    st.subheader("Average LOCO Metrics")

    standard_mean = loco_standard[
        ["accuracy", "macro_f1", "weighted_f1", "high_recall", "high_precision"]
    ].mean()

    alert_mean = loco_alert[
        ["accuracy", "macro_f1", "weighted_f1", "high_recall", "high_precision"]
    ].mean()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Standard XGBoost")
        st.metric("Accuracy", f"{standard_mean['accuracy']:.4f}")
        st.metric("Macro F1", f"{standard_mean['macro_f1']:.4f}")
        st.metric("High Recall", f"{standard_mean['high_recall']:.4f}")
        st.metric("High Precision", f"{standard_mean['high_precision']:.4f}")

    with col2:
        st.markdown("### Alert LightGBM")
        st.metric("Accuracy", f"{alert_mean['accuracy']:.4f}")
        st.metric("Macro F1", f"{alert_mean['macro_f1']:.4f}")
        st.metric("High Recall", f"{alert_mean['high_recall']:.4f}")
        st.metric("High Precision", f"{alert_mean['high_precision']:.4f}")

    st.subheader("LOCO Macro F1 by Held-Out City")

    standard_plot = loco_standard[["heldout_city", "macro_f1"]].copy()
    standard_plot["Model"] = "Standard XGBoost"

    alert_plot = loco_alert[["heldout_city", "macro_f1"]].copy()
    alert_plot["Model"] = "Alert LightGBM"

    plot_df = pd.concat([standard_plot, alert_plot], ignore_index=True)

    fig = px.bar(
        plot_df,
        x="heldout_city",
        y="macro_f1",
        color="Model",
        barmode="group",
        title="LOCO Macro F1 by City"
    )
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("LOCO High-Risk Recall by Held-Out City")

    standard_high = loco_standard[["heldout_city", "high_recall"]].copy()
    standard_high["Model"] = "Standard XGBoost"

    alert_high = loco_alert[["heldout_city", "high_recall"]].copy()
    alert_high["Model"] = "Alert LightGBM"

    high_plot_df = pd.concat([standard_high, alert_high], ignore_index=True)

    fig2 = px.bar(
        high_plot_df,
        x="heldout_city",
        y="high_recall",
        color="Model",
        barmode="group",
        title="High-Risk Recall by City"
    )
    fig2.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("View standard LOCO table"):
        st.dataframe(loco_standard, use_container_width=True)

    with st.expander("View alert LOCO table"):
        st.dataframe(loco_alert, use_container_width=True)


# ============================================================
# PAGE 5: SHAP EXPLAINABILITY
# ============================================================

elif page == "SHAP Explainability":
    st.title("SHAP Explainability")

    st.markdown(
        """
        SHAP shows which features contributed most to model predictions.
        These are predictive explanations, not causal claims.
        """
    )

    st.subheader("High-Risk SHAP Summary Figures")

    col1, col2 = st.columns(2)

    standard_fig = FIGURES_DIR / "standard_xgboost_shap_high_summary.png"
    alert_fig = FIGURES_DIR / "alert_lightgbm_shap_high_summary.png"

    with col1:
        st.markdown("### Standard XGBoost")
        if standard_fig.exists():
            st.image(str(standard_fig), use_container_width=True)
        else:
            st.warning("Standard SHAP figure not found.")

    with col2:
        st.markdown("### Alert LightGBM")
        if alert_fig.exists():
            st.image(str(alert_fig), use_container_width=True)
        else:
            st.warning("Alert SHAP figure not found.")

    st.subheader("Top High-Risk Drivers")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Standard Model")
        display_cols = ["feature_readable", "mean_abs_shap"]
        available_cols = [c for c in display_cols if c in shap_standard_high.columns]
        st.dataframe(
            shap_standard_high[available_cols].head(20),
            use_container_width=True
        )

    with col2:
        st.markdown("### Alert Model")
        display_cols = ["feature_readable", "mean_abs_shap"]
        available_cols = [c for c in display_cols if c in shap_alert_high.columns]
        st.dataframe(
            shap_alert_high[available_cols].head(20),
            use_container_width=True
        )

    st.info(
        "Features with higher mean absolute SHAP values had stronger influence on High-risk predictions."
    )


# ============================================================
# PAGE 6: LOCAL EXPLANATION EXAMPLES
# ============================================================

elif page == "Local Explanation Examples":
    st.title("Local SHAP Explanation Examples")

    st.markdown(
        """
        This page shows example city-month explanations, including true High alerts and false positive alerts.
        """
    )

    case_types = sorted(shap_example_selection["case_type"].unique())

    selected_case_type = st.selectbox("Select case type", case_types)

    examples_filtered = shap_example_selection[
        shap_example_selection["case_type"] == selected_case_type
    ].copy()

    if examples_filtered.empty:
        st.warning("No examples found for this case type.")
        st.stop()

    example_labels = examples_filtered.apply(
        lambda row: f"{row['adm3_en']} | {row['year_month']} → {row['target_month']} | actual: {row['actual_label']}",
        axis=1
    ).tolist()

    selected_example_label = st.selectbox("Select example", example_labels)

    selected_example = examples_filtered.iloc[example_labels.index(selected_example_label)]

    row_index = selected_example["row_index"]

    st.subheader("Selected Example")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("City", selected_example["adm3_en"])

    with col2:
        st.metric("Actual Risk", selected_example["actual_label"])

    with col3:
        st.metric("Alert Triggered", str(selected_example["alert_triggered"]))

    st.write("Feature month:", selected_example["year_month"])
    st.write("Target month:", selected_example["target_month"])
    st.write("Standard predicted label:", selected_example["standard_pred_label"])
    st.write("Standard High probability:", format_probability(selected_example["standard_prob_high"]))
    st.write("Alert adjusted label:", selected_example["alert_adjusted_pred_label"])
    st.write("Alert High probability:", format_probability(selected_example["alert_prob_high"]))

    local_filtered = shap_local_examples[
        shap_local_examples["row_index"] == row_index
    ].copy()

    st.subheader("Top Local SHAP Drivers")

    if "feature_readable" in local_filtered.columns:
        feature_col = "feature_readable"
    else:
        feature_col = "feature"

    st.dataframe(
        local_filtered[
            [
                "model",
                feature_col,
                "feature_value",
                "shap_value_for_high",
                "abs_shap_value"
            ]
        ].sort_values(["model", "abs_shap_value"], ascending=[True, False]),
        use_container_width=True
    )

    st.info(
        "Positive SHAP values push the model toward High risk. Negative SHAP values push it away from High risk."
    )


# ============================================================
# PAGE 7: PUBLIC HEALTH INTERPRETATION
# ============================================================

elif page == "Public Health Interpretation":
    st.title("Public Health Interpretation")

    st.markdown(
        """
        This dashboard is designed as a decision-support tool for dengue risk monitoring.
        It should support planning, monitoring, and prioritization, not replace official outbreak confirmation.
        """
    )

    st.subheader("How to Read the Outputs")

    st.markdown(
        """
        **Predicted Risk Level**  
        The standard XGBoost model gives the most likely next-month risk class:
        Low, Medium, or High.

        **High-Risk Alert**  
        The LightGBM alert model triggers a High-risk alert when the predicted probability
        of High risk reaches the selected threshold.

        **SHAP Explanation**  
        SHAP identifies which features influenced the model prediction.
        These are predictive contributors, not proven causes.
        """
    )

    st.subheader("Main Risk Drivers Found")

    st.markdown(
        """
        The SHAP results suggest that High-risk predictions were mainly influenced by:

        - Recent dengue activity
        - Seasonal timing
        - Rainfall history and rainfall anomaly indicators
        - Temperature and humidity patterns
        - Population and urban exposure proxies
        - Flood-related environmental risk
        - Relative wealth and vegetation indicators
        """
    )

    st.subheader("Recommended Use")

    st.markdown(
        """
        A High-risk alert should be interpreted as a signal for closer monitoring.
        Possible public health actions may include:

        - Reviewing recent dengue case reports
        - Checking barangays or areas with repeated case increases
        - Strengthening vector surveillance
        - Preparing targeted health advisories
        - Coordinating with local health offices
        - Prioritizing cleanup or mosquito-control activities in vulnerable areas
        """
    )

    st.warning(
        "The dashboard does not confirm outbreaks. It only provides model-based risk signals."
    )