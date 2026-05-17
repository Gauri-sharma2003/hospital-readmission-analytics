"""
RISK SCORING MODEL
-------------------
Logistic Regression for readmission risk prediction.

Why Logistic Regression (not XGBoost)?
→ In healthcare, EXPLAINABILITY > marginal accuracy.
→ A doctor needs to know WHY a patient is flagged high-risk.
→ Logistic regression gives interpretable coefficients.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import warnings

from .sql_queries import get_patient_features

warnings.filterwarnings("ignore")


def build_risk_model(db_path: str = None) -> dict:
    """
    Build a logistic regression risk model from patient features.
    Returns model, scaler, metrics, and feature importances.
    """
    # Get features from SQL (the window function query)
    df = get_patient_features(db_path)

    # Select features for the model
    feature_cols = [
        "los_days",
        "prior_admissions",
        "abnormal_lab_pct",
        "unique_diagnoses",
    ]

    # Clean data
    model_df = df[feature_cols + ["readmitted_30d"]].dropna()
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()

    X = model_df[feature_cols]
    y = model_df["readmitted_30d"]

    # Train/test split (time-based would be better, using random for demo)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit logistic regression
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_proba)

    # Feature importances (coefficients)
    importances = dict(zip(feature_cols, model.coef_[0].round(3)))

    return {
        "model": model,
        "scaler": scaler,
        "auc_score": round(auc_score, 3),
        "feature_importances": importances,
        "feature_cols": feature_cols,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def score_patients(db_path: str = None) -> pd.DataFrame:
    """
    Score all patients with risk probabilities.
    Returns DataFrame with patient_id, ward, and risk_score.
    """
    df = get_patient_features(db_path)

    feature_cols = ["los_days", "prior_admissions", "abnormal_lab_pct", "unique_diagnoses"]

    # Build model
    result = build_risk_model(db_path)
    model = result["model"]
    scaler = result["scaler"]

    # Score all patients
    score_df = df[["admission_id", "patient_id", "ward", "readmitted_30d"] + feature_cols].copy()
    score_df = score_df.replace([np.inf, -np.inf], np.nan).fillna(0)

    X_all = scaler.transform(score_df[feature_cols])
    score_df["risk_score"] = model.predict_proba(X_all)[:, 1].round(3)

    # Risk category
    score_df["risk_category"] = pd.cut(
        score_df["risk_score"],
        bins=[0, 0.4, 0.7, 1.0],
        labels=["Low", "Medium", "High"]
    )

    return score_df.sort_values("risk_score", ascending=False)
