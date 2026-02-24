import json
import joblib
import numpy as np
import pandas as pd

# =========================================================
# FEATURE ENGINEERING
# =========================================================

def engineer_features(df):

    # Normalize bool → int for productivity_risk_flag (handles True/False CSV exports)
    if "productivity_risk_flag" in df.columns:
        df["productivity_risk_flag"] = df["productivity_risk_flag"].astype(int)

    df["tasks_assigned"] = df["tasks_assigned"].replace(0, 1)

    df["task_completion_ratio"] = df["tasks_completed"] / df["tasks_assigned"]

    # quality_score is 0–100 scale → divide by 100
    df["quality_norm"] = df["quality_score"] / 100

    # on_time_completion_rate: auto-detect 0–1 or 0–100 format
    if df["on_time_completion_rate"].max() > 1:
        df["on_time_norm"] = df["on_time_completion_rate"] / 100
    else:
        df["on_time_norm"] = df["on_time_completion_rate"]

    df["fair_productivity_score"] = (
        0.4 * df["task_completion_ratio"] +
        0.3 * df["quality_norm"] +
        0.3 * df["on_time_norm"]
    )

    # engagement_score and workload_satisfaction_score are 0–100 → divide by 100
    df["engagement_norm"] = df["engagement_score"] / 100
    df["workload_norm"]   = df["workload_satisfaction_score"] / 100

    # sentiment_score is -1 to +1 → rescale to 0–1 for comparability
    df["sentiment_norm"] = (df["sentiment_score"] + 1) / 2

    df["morale_index"] = (
        df["engagement_norm"] +
        df["workload_norm"] +
        df["sentiment_norm"]
    ) / 3

    max_overtime = df["overtime_hours"].max()
    if max_overtime == 0:
        max_overtime = 1

    df["burnout_index"] = (
        (df["overtime_hours"] / max_overtime) +
        abs(df["overtime_change_rate"]) +
        abs(df["engagement_change_rate"])
    ) / 3

    df["performance_instability"] = abs(df["productivity_change_rate"])

    return df


# =========================================================
# LOAD PRE-TRAINED MODEL FROM DISK
# =========================================================

FEATURE_COLS = [
    'task_completion_ratio',
    'quality_norm',
    'on_time_norm',
    'hours_logged',
    'overtime_hours',
    'engagement_norm',
    'workload_norm',
    'morale_index',
    'experience_years',
    'project_complexity_score',
    'burnout_index',
    'performance_instability'
]


def load_model(
    model_path   = "model.pkl",
    scaler_path  = "scaler.pkl",
    metrics_path = "metrics.json"
):
    """
    Load the pre-trained model, scaler, and saved metrics from disk.
    Run train_model_offline.py first to generate these files.
    Returns: model, scaler, metrics dict, feature_cols list
    """
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    with open(metrics_path, "r") as f:
        metrics_raw = json.load(f)

    metrics = {
        "accuracy":         metrics_raw["accuracy"],
        "roc_auc":          metrics_raw["roc_auc"],
        "confusion_matrix": np.array(metrics_raw["confusion_matrix"])
    }

    return model, scaler, metrics, FEATURE_COLS


# =========================================================
# PREDICTION + RECOMMENDATION
# =========================================================

def recommend_action(risk, burnout):
    if risk == 1 and burnout > 0.6:
        return "Immediate workload reduction + wellbeing review"
    elif risk == 1:
        return "Manager coaching + performance support"
    else:
        return "No intervention required"


def generate_predictions(model, scaler, df, feature_cols):

    X        = df[feature_cols]
    X_scaled = scaler.transform(X)

    df["Predicted_Risk"]   = model.predict(X_scaled)
    df["Risk_Probability"] = model.predict_proba(X_scaled)[:, 1]

    df["Recommended_Action"] = df.apply(
        lambda row: recommend_action(
            row["Predicted_Risk"],
            row["burnout_index"]
        ),
        axis=1
    )

    return df