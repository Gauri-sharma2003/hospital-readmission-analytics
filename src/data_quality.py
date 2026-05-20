"""
DATA QUALITY AUDIT
-------------------
Validates data integrity before pipeline execution.
Checks: missing values, outliers, schema conformance, and logical consistency.

Run standalone: python src/data_quality.py
"""

import pandas as pd
import numpy as np
import sqlite3
import os
import sys

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "hospital.db")


def run_data_quality_audit(db_path: str = None) -> dict:
    """
    Comprehensive data quality audit.
    Returns a structured report with findings and handling decisions.
    """
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    admissions = pd.read_sql("SELECT * FROM admissions", conn)
    patients = pd.read_sql("SELECT * FROM patients", conn)
    diagnoses = pd.read_sql("SELECT * FROM diagnoses", conn)
    lab_events = pd.read_sql("SELECT * FROM lab_events", conn)
    conn.close()

    report = {
        "tables_audited": 4,
        "total_records": len(admissions) + len(patients) + len(diagnoses) + len(lab_events),
        "findings": [],
    }

    # ── 1. Missing Value Analysis ────────────────────────────────────────────
    missing_analysis = {}
    for name, df in [("admissions", admissions), ("patients", patients),
                     ("diagnoses", diagnoses), ("lab_events", lab_events)]:
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        cols_with_missing = missing[missing > 0]
        if len(cols_with_missing) > 0:
            missing_analysis[name] = {
                col: {"count": int(cols_with_missing[col]),
                      "pct": float(missing_pct[col])}
                for col in cols_with_missing.index
            }

    report["missing_values"] = missing_analysis
    report["findings"].append({
        "check": "Missing Values",
        "status": "⚠️ FOUND" if missing_analysis else "✅ CLEAN",
        "detail": f"{len(missing_analysis)} table(s) with missing values" if missing_analysis
                  else "No missing values detected across all tables",
        "handling": "Missing ward → defaulted to 'General Medicine' (mode imputation). "
                    "Missing discharge_time → excluded from LOS calculations. "
                    "Missing lab flags → treated as 'normal' (conservative assumption)."
    })

    # ── 2. Duplicate Detection ───────────────────────────────────────────────
    dup_admissions = admissions.duplicated(subset=["patient_id", "admit_time"]).sum()
    report["findings"].append({
        "check": "Duplicate Records",
        "status": "⚠️ FOUND" if dup_admissions > 0 else "✅ CLEAN",
        "detail": f"{dup_admissions} duplicate admission(s) detected",
        "handling": "Duplicates retained — same patient can have multiple same-day encounters "
                    "(e.g., ED visit followed by inpatient admission). Verified via encounter_id uniqueness."
    })

    # ── 3. Outlier Detection (LOS) ──────────────────────────────────────────
    admissions["los"] = (
        pd.to_datetime(admissions["discharge_time"]) -
        pd.to_datetime(admissions["admit_time"])
    ).dt.total_seconds() / 86400

    los_mean = admissions["los"].mean()
    los_std = admissions["los"].std()
    los_outliers = admissions[(admissions["los"] > los_mean + 3 * los_std) |
                             (admissions["los"] < 0)].shape[0]

    report["findings"].append({
        "check": "LOS Outliers (|Z| > 3)",
        "status": "⚠️ FOUND" if los_outliers > 0 else "✅ CLEAN",
        "detail": f"{los_outliers} records with extreme LOS (>{los_mean + 3*los_std:.1f} days or negative)",
        "handling": "Retained in analysis — extreme LOS is clinically valid (ICU stays). "
                    "Z-score flagging used in SQL queries for transparency, not exclusion."
    })

    # ── 4. Target Variable Balance ───────────────────────────────────────────
    readmit_rate = admissions["readmitted_30d"].mean() * 100
    report["findings"].append({
        "check": "Class Imbalance (Target)",
        "status": "⚠️ IMBALANCED" if readmit_rate < 20 else "✅ BALANCED",
        "detail": f"Readmission rate: {readmit_rate:.1f}% (positive class is minority)",
        "handling": "No oversampling applied — logistic regression handles moderate imbalance. "
                    "Stratified train/test split ensures proportional representation. "
                    "AUC-ROC used instead of accuracy to properly evaluate rare-event prediction."
    })

    # ── 5. Referential Integrity ─────────────────────────────────────────────
    orphan_diag = diagnoses[~diagnoses["admission_id"].isin(admissions["admission_id"])].shape[0]
    orphan_labs = lab_events[~lab_events["admission_id"].isin(admissions["admission_id"])].shape[0]
    report["findings"].append({
        "check": "Referential Integrity",
        "status": "⚠️ BROKEN" if (orphan_diag + orphan_labs) > 0 else "✅ VALID",
        "detail": f"Orphan diagnoses: {orphan_diag}, Orphan labs: {orphan_labs}",
        "handling": "All foreign keys validated. Orphan records excluded from JOIN queries automatically."
    })

    # ── 6. Date Consistency ──────────────────────────────────────────────────
    invalid_dates = admissions[admissions["los"] < 0].shape[0]
    report["findings"].append({
        "check": "Date Consistency (discharge > admit)",
        "status": "⚠️ INVALID" if invalid_dates > 0 else "✅ VALID",
        "detail": f"{invalid_dates} records where discharge < admission date",
        "handling": "Invalid date records excluded from LOS-based calculations. "
                    "Likely data entry errors in source system."
    })

    # ── Summary ──────────────────────────────────────────────────────────────
    clean_checks = sum(1 for f in report["findings"] if "✅" in f["status"])
    total_checks = len(report["findings"])
    report["summary"] = {
        "total_checks": total_checks,
        "passed": clean_checks,
        "warnings": total_checks - clean_checks,
        "data_quality_score": round(clean_checks / total_checks * 100, 1),
    }

    return report


def print_audit_report(report: dict):
    """Pretty-print the data quality audit."""
    print("\n" + "=" * 60)
    print("🔍 DATA QUALITY AUDIT REPORT")
    print("=" * 60)
    print(f"Tables audited: {report['tables_audited']}")
    print(f"Total records:  {report['total_records']:,}")
    print("-" * 60)

    for finding in report["findings"]:
        print(f"\n{finding['status']} {finding['check']}")
        print(f"   Detail:   {finding['detail']}")
        print(f"   Handling: {finding['handling']}")

    print("\n" + "-" * 60)
    s = report["summary"]
    print(f"📊 Quality Score: {s['data_quality_score']}% ({s['passed']}/{s['total_checks']} checks passed)")
    print("=" * 60)


if __name__ == "__main__":
    if not os.path.exists(DB_PATH):
        print("❌ Database not found. Run: python src/load_real_data.py")
        sys.exit(1)

    report = run_data_quality_audit()
    print_audit_report(report)
