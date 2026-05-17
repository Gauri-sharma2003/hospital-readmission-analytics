"""
SYNTHETIC HOSPITAL DATA GENERATOR
===================================
Generates realistic hospital data with:
- 1,000 patients
- 3,000 admissions
- Diagnoses (ICD-9 codes)
- Lab events (with abnormal flags)
- Realistic readmission patterns (ICU & Cardiology have higher rates)

Run this FIRST before starting the dashboard:
    python src/generate_data.py
"""

import pandas as pd
import numpy as np
import sqlite3
import random
import os
from datetime import datetime, timedelta

# Reproducible results
np.random.seed(42)
random.seed(42)

# ─── Configuration ───────────────────────────────────────────────────────────────
N_PATIENTS = 1000
N_ADMISSIONS = 3000

WARDS = ["Cardiology", "Orthopedics", "General Medicine",
         "Neurology", "Oncology", "Pediatrics", "ICU"]

DIAGNOSES = [
    ("I21", "Acute myocardial infarction"),
    ("J18", "Pneumonia, unspecified"),
    ("E11", "Type 2 diabetes mellitus"),
    ("N18", "Chronic kidney disease"),
    ("I50", "Heart failure"),
    ("J44", "COPD"),
    ("K92", "GI hemorrhage"),
    ("A41", "Sepsis"),
    ("I63", "Cerebral infarction"),
    ("M54", "Back pain"),
]

INSURANCE_TYPES = ["Medicare", "Medicaid", "Private", "Self-pay"]
DISCHARGE_LOCATIONS = ["Home", "Rehab", "SNF", "AMA", "Expired"]
LABS = ["HbA1c", "Creatinine", "WBC", "Hemoglobin", "Sodium"]


def generate_patients() -> pd.DataFrame:
    """Generate patient demographics."""
    print("  → Generating patients...")
    return pd.DataFrame({
        "patient_id": range(1, N_PATIENTS + 1),
        "dob": [
            (datetime(1940, 1, 1) + timedelta(days=random.randint(0, 25000))).strftime("%Y-%m-%d")
            for _ in range(N_PATIENTS)
        ],
        "gender": np.random.choice(["M", "F"], N_PATIENTS),
        "ethnicity": np.random.choice(
            ["WHITE", "BLACK", "HISPANIC", "ASIAN", "OTHER"],
            N_PATIENTS, p=[0.5, 0.2, 0.15, 0.1, 0.05]
        ),
    })


def generate_admissions() -> pd.DataFrame:
    """Generate admission records with realistic readmission patterns."""
    print("  → Generating admissions...")
    rows = []
    for i in range(N_ADMISSIONS):
        pid = random.randint(1, N_PATIENTS)
        admit = datetime(2021, 1, 1) + timedelta(days=random.randint(0, 730))
        los = max(1, int(np.random.exponential(5)))
        disch = admit + timedelta(days=los)
        ward = random.choice(WARDS)

        # ICU and Cardiology have higher readmission rates (realistic)
        base_rate = 0.25 if ward in ["ICU", "Cardiology"] else 0.12
        readmitted = np.random.random() < base_rate

        rows.append({
            "admission_id": i + 1,
            "patient_id": pid,
            "admit_time": admit.strftime("%Y-%m-%d %H:%M:%S"),
            "discharge_time": disch.strftime("%Y-%m-%d %H:%M:%S"),
            "admission_type": random.choice(["EMERGENCY", "ELECTIVE", "URGENT"]),
            "discharge_loc": random.choice(DISCHARGE_LOCATIONS),
            "insurance": random.choice(INSURANCE_TYPES),
            "ward": ward,
            "readmitted_30d": int(readmitted),
        })

    return pd.DataFrame(rows)


def generate_diagnoses(admissions: pd.DataFrame) -> pd.DataFrame:
    """Generate diagnosis records linked to admissions."""
    print("  → Generating diagnoses...")
    rows = []
    for _, admission in admissions.iterrows():
        n_diag = random.randint(1, 4)
        chosen = random.sample(DIAGNOSES, n_diag)
        for seq, (code, desc) in enumerate(chosen, 1):
            rows.append({
                "admission_id": admission["admission_id"],
                "icd9_code": code,
                "diagnosis_desc": desc,
                "seq_num": seq,
            })
    return pd.DataFrame(rows)


def generate_lab_events(admissions: pd.DataFrame) -> pd.DataFrame:
    """Generate lab results with abnormal flags."""
    print("  → Generating lab events...")
    rows = []
    for _, admission in admissions.iterrows():
        for lab in LABS:
            flag = "abnormal" if np.random.random() < 0.25 else None
            rows.append({
                "admission_id": admission["admission_id"],
                "lab_name": lab,
                "value": round(np.random.uniform(1, 200), 2),
                "flag": flag,
            })
    return pd.DataFrame(rows)


def main():
    """Generate all data and save to SQLite database."""
    # Ensure data directory exists
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)
    db_path = os.path.join(data_dir, "hospital.db")

    print("🏥 Hospital Data Generator")
    print("=" * 40)

    patients = generate_patients()
    admissions = generate_admissions()
    diagnoses = generate_diagnoses(admissions)
    lab_events = generate_lab_events(admissions)

    # Save to SQLite
    print(f"\n  → Saving to {db_path}...")
    conn = sqlite3.connect(db_path)

    patients.to_sql("patients", conn, if_exists="replace", index=False)
    admissions.to_sql("admissions", conn, if_exists="replace", index=False)
    diagnoses.to_sql("diagnoses", conn, if_exists="replace", index=False)
    lab_events.to_sql("lab_events", conn, if_exists="replace", index=False)

    conn.close()

    print(f"\n✅ hospital.db created successfully!")
    print(f"   • {N_PATIENTS} patients")
    print(f"   • {N_ADMISSIONS} admissions")
    print(f"   • {len(diagnoses)} diagnosis records")
    print(f"   • {len(lab_events)} lab events")
    print(f"\n📁 Location: {os.path.abspath(db_path)}")


if __name__ == "__main__":
    main()
