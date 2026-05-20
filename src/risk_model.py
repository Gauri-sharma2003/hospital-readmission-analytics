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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, roc_curve
)
import warnings

from .sql_queries import get_patient_features

warnings.filterwarnings("ignore")


def prepare_features(db_path: str = None):
    """Prepare feature matrix from SQL-engineered features."""
    df = get_patient_features(db_path)

    feature_cols = [
        "los_days",
        "prior_admissions",
        "abnormal_lab_pct",
        "unique_diagnoses",
    ]

    # Clean data
    model_df = df[feature_cols + ["readmitted_30d", "ward", "admission_type", "days_since_last_discharge"]].copy()
    
    # Encode categorical features
    model_df["is_icu"] = (model_df["ward"].isin(["ICU", "Cardiology"])).astype(int)
    model_df["is_emergency"] = (model_df["admission_type"] == "EMERGENCY").astype(int)
    
    # NEW FEATURE: Days since last discharge (recency of prior visit)
    # Justification: Patients returning shortly after discharge are higher risk
    model_df["days_since_last"] = model_df["days_since_last_discharge"].fillna(999).clip(upper=365)
    
    # NEW FEATURE: High comorbidity flag (>=4 unique diagnoses)
    # Justification: Multi-morbid patients have compounding risk factors
    model_df["high_comorbidity"] = (model_df["unique_diagnoses"] >= 4).astype(int)
    
    feature_cols_full = feature_cols + ["is_icu", "is_emergency", "days_since_last", "high_comorbidity"]
    
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols_full + ["readmitted_30d"])

    X = model_df[feature_cols_full]
    y = model_df["readmitted_30d"]

    return X, y, feature_cols_full


def build_risk_model(db_path: str = None) -> dict:
    """
    Build a logistic regression risk model from patient features.
    Returns model, scaler, metrics, and feature importances.
    """
    X, y, feature_cols = prepare_features(db_path)

    # Train/test split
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
    y_pred = model.predict(X_test_scaled)
    auc_score = roc_auc_score(y_test, y_pred_proba)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="roc_auc")

    # Feature importances (coefficients)
    importances = dict(zip(feature_cols, model.coef_[0].round(3)))

    # ROC curve data
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

    return {
        "model": model,
        "scaler": scaler,
        "auc_score": round(auc_score, 3),
        "cv_auc_mean": round(cv_scores.mean(), 3),
        "cv_auc_std": round(cv_scores.std(), 3),
        "feature_importances": importances,
        "feature_cols": feature_cols,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "confusion_matrix": cm,
        "roc_curve": {"fpr": fpr, "tpr": tpr},
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }


def compare_models(db_path: str = None) -> pd.DataFrame:
    """Compare LogReg vs Random Forest vs Gradient Boosting."""
    X, y, feature_cols = prepare_features(db_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=3),
    }

    results = []
    for name, mdl in models.items():
        mdl.fit(X_train_s, y_train)
        y_prob = mdl.predict_proba(X_test_s)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        cv = cross_val_score(mdl, X_train_s, y_train, cv=5, scoring="roc_auc")
        results.append({
            "Model": name,
            "Test AUC": round(auc, 3),
            "CV AUC (mean)": round(cv.mean(), 3),
            "CV AUC (std)": round(cv.std(), 3),
            "Explainable": "✅" if name == "Logistic Regression" else "⚠️",
        })

    return pd.DataFrame(results)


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
    full_feature_cols = result["feature_cols"]

    # Score all patients — build same features as training
    score_df = df[["admission_id", "patient_id", "ward", "readmitted_30d"] + feature_cols + ["admission_type", "days_since_last_discharge", "unique_diagnoses"]].copy()
    score_df = score_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    score_df["is_icu"] = (score_df["ward"].isin(["ICU", "Cardiology"])).astype(int)
    score_df["is_emergency"] = (score_df["admission_type"] == "EMERGENCY").astype(int)
    score_df["days_since_last"] = score_df["days_since_last_discharge"].fillna(999).clip(upper=365)
    score_df["high_comorbidity"] = (score_df["unique_diagnoses"] >= 4).astype(int)

    X_all = scaler.transform(score_df[full_feature_cols])
    score_df["risk_score"] = model.predict_proba(X_all)[:, 1].round(3)

    # Risk category
    score_df["risk_category"] = pd.cut(
        score_df["risk_score"],
        bins=[0, 0.4, 0.7, 1.0],
        labels=["Low", "Medium", "High"]
    )

    return score_df.sort_values("risk_score", ascending=False)
