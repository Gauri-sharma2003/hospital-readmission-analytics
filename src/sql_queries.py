"""
SQL QUERY ENGINE
-----------------
All SQL queries for the project — centralized.
Demonstrates: CTEs, Window Functions, Date Math, Z-Scores.

This file is the interview showpiece — walk through these queries
when asked "show me your most complex SQL."
"""

import sqlite3
import pandas as pd
import os


def get_connection(db_path: str = None) -> sqlite3.Connection:
    """Get SQLite connection."""
    if db_path is None:
        db_path = os.path.join(os.path.dirname(__file__), "..", "data", "hospital.db")
    return sqlite3.connect(db_path)


# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 1: Readmission Rate by Ward (Core KPI)
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_WARD_RATES = """
SELECT
    ward,
    COUNT(*)                                                AS total_admissions,
    SUM(readmitted_30d)                                     AS readmissions,
    ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 1)        AS readmission_rate_pct,
    ROUND(AVG(julianday(discharge_time) - julianday(admit_time)), 1) AS avg_los_days
FROM admissions
GROUP BY ward
ORDER BY readmission_rate_pct DESC
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 2: Patient Risk Features using Window Functions
# This is the MAIN interview query — explains window frames
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_PATIENT_FEATURES = """
WITH patient_history AS (
    SELECT
        a.admission_id,
        a.patient_id,
        a.admit_time,
        a.discharge_time,
        a.ward,
        a.admission_type,
        a.readmitted_30d,

        -- Length of stay in days
        ROUND(julianday(a.discharge_time) - julianday(a.admit_time), 1) AS los_days,

        -- How many times admitted BEFORE this visit (window function)
        COUNT(*) OVER (
            PARTITION BY a.patient_id
            ORDER BY a.admit_time
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_admissions,

        -- Days since previous discharge (LAG window function)
        ROUND(julianday(a.admit_time) - julianday(
            LAG(a.discharge_time) OVER (
                PARTITION BY a.patient_id ORDER BY a.admit_time
            )
        ), 1) AS days_since_last_discharge

    FROM admissions a
),
lab_summary AS (
    SELECT
        admission_id,
        COUNT(*) AS total_labs,
        SUM(CASE WHEN flag = 'abnormal' THEN 1 ELSE 0 END) AS abnormal_labs,
        ROUND(100.0 * SUM(CASE WHEN flag = 'abnormal' THEN 1 ELSE 0 END)
              / COUNT(*), 1) AS abnormal_lab_pct
    FROM lab_events
    GROUP BY admission_id
),
diag_count AS (
    SELECT
        admission_id,
        COUNT(DISTINCT icd9_code) AS unique_diagnoses
    FROM diagnoses
    GROUP BY admission_id
)
SELECT
    ph.*,
    COALESCE(ls.abnormal_lab_pct, 0) AS abnormal_lab_pct,
    COALESCE(ls.abnormal_labs, 0) AS abnormal_labs,
    COALESCE(dc.unique_diagnoses, 0) AS unique_diagnoses
FROM patient_history ph
LEFT JOIN lab_summary ls USING (admission_id)
LEFT JOIN diag_count dc USING (admission_id)
ORDER BY ph.admit_time
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 3: Top Diagnoses by Readmission Rate
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_TOP_DIAGNOSES = """
SELECT
    d.diagnosis_desc,
    d.icd9_code,
    COUNT(DISTINCT a.admission_id) AS total_admissions,
    SUM(a.readmitted_30d) AS readmissions,
    ROUND(100.0 * SUM(a.readmitted_30d) / COUNT(*), 1) AS readmission_rate_pct
FROM admissions a
JOIN diagnoses d USING (admission_id)
WHERE d.seq_num = 1    -- primary diagnosis only
GROUP BY d.diagnosis_desc, d.icd9_code
HAVING COUNT(*) >= 20  -- only statistically significant groups
ORDER BY readmission_rate_pct DESC
LIMIT 10
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 4: RCA — Flag Outlier Wards using Z-Score
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_OUTLIER_WARDS = """
WITH ward_rates AS (
    SELECT
        ward,
        ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 2) AS rate
    FROM admissions
    GROUP BY ward
),
stats AS (
    SELECT AVG(rate) AS mean_rate, 
           -- SQLite doesn't have STDDEV, calculate manually
           SQRT(AVG(rate * rate) - AVG(rate) * AVG(rate)) AS std_rate
    FROM ward_rates
)
SELECT
    w.ward,
    w.rate AS readmission_rate,
    ROUND((w.rate - s.mean_rate) / MAX(s.std_rate, 0.01), 2) AS z_score,
    CASE 
        WHEN ABS((w.rate - s.mean_rate) / MAX(s.std_rate, 0.01)) > 1.5 
        THEN 'OUTLIER' 
        ELSE 'Normal' 
    END AS status
FROM ward_rates w, stats s
ORDER BY z_score DESC
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 5: Monthly Trend
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_MONTHLY_TREND = """
SELECT
    substr(admit_time, 1, 7) AS month,
    COUNT(*) AS total_admissions,
    SUM(readmitted_30d) AS readmissions,
    ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 1) AS readmission_rate_pct
FROM admissions
GROUP BY month
ORDER BY month
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 6: High-risk patients (for the dashboard table)
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_HIGH_RISK_PATIENTS = """
SELECT
    a.patient_id,
    a.ward,
    a.admission_type,
    ROUND(julianday(a.discharge_time) - julianday(a.admit_time), 0) AS los_days,
    COUNT(CASE WHEN l.flag = 'abnormal' THEN 1 END) AS abnormal_labs,
    d.diagnosis_desc AS primary_diagnosis
FROM admissions a
LEFT JOIN lab_events l USING (admission_id)
LEFT JOIN diagnoses d ON d.admission_id = a.admission_id AND d.seq_num = 1
WHERE a.readmitted_30d = 1
GROUP BY a.admission_id
ORDER BY abnormal_labs DESC
LIMIT 15
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUERY 7: Overall hospital stats
# ═══════════════════════════════════════════════════════════════════════════════
QUERY_OVERALL_STATS = """
SELECT
    COUNT(*) AS total_admissions,
    SUM(readmitted_30d) AS total_readmissions,
    ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 1) AS readmission_rate_pct,
    ROUND(AVG(julianday(discharge_time) - julianday(admit_time)), 1) AS avg_los_days
FROM admissions
"""


# ─── Helper functions ─────────────────────────────────────────────────────────

def run_query(query: str, db_path: str = None) -> pd.DataFrame:
    """Execute a SQL query and return results as DataFrame."""
    conn = get_connection(db_path)
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def get_ward_rates(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_WARD_RATES, db_path)


def get_patient_features(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_PATIENT_FEATURES, db_path)


def get_top_diagnoses(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_TOP_DIAGNOSES, db_path)


def get_outlier_wards(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_OUTLIER_WARDS, db_path)


def get_monthly_trend(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_MONTHLY_TREND, db_path)


def get_high_risk_patients(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_HIGH_RISK_PATIENTS, db_path)


def get_overall_stats(db_path: str = None) -> pd.DataFrame:
    return run_query(QUERY_OVERALL_STATS, db_path)


def get_filtered_stats(db_path: str = None, ward: str = None) -> dict:
    """Get overall stats filtered by ward. Returns dict with same keys as QUERY_OVERALL_STATS."""
    import sqlite3
    conn = get_connection(db_path)
    if ward and ward != "All Wards":
        df = pd.read_sql(f"""
            SELECT COUNT(*) AS total_admissions,
                   SUM(readmitted_30d) AS total_readmissions,
                   ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 1) AS readmission_rate_pct,
                   ROUND(AVG(julianday(discharge_time) - julianday(admit_time)), 1) AS avg_los_days
            FROM admissions WHERE ward = '{ward}'
        """, conn)
    else:
        df = pd.read_sql(QUERY_OVERALL_STATS, conn)
    conn.close()
    return df


def get_filtered_trend(db_path: str = None, ward: str = None) -> pd.DataFrame:
    """Monthly trend filtered by ward."""
    conn = get_connection(db_path)
    ward_clause = f"WHERE ward = '{ward}'" if ward and ward != "All Wards" else ""
    df = pd.read_sql(f"""
        SELECT substr(admit_time, 1, 7) AS month,
               COUNT(*) AS total_admissions,
               SUM(readmitted_30d) AS readmissions,
               ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 1) AS readmission_rate_pct
        FROM admissions {ward_clause}
        GROUP BY month ORDER BY month
    """, conn)
    conn.close()
    return df


def get_filtered_diagnoses(db_path: str = None, ward: str = None) -> pd.DataFrame:
    """Top diagnoses filtered by ward."""
    conn = get_connection(db_path)
    ward_clause = f"AND a.ward = '{ward}'" if ward and ward != "All Wards" else ""
    df = pd.read_sql(f"""
        SELECT d.diagnosis_desc, d.icd9_code,
               COUNT(DISTINCT a.admission_id) AS total_admissions,
               SUM(a.readmitted_30d) AS readmissions,
               ROUND(100.0 * SUM(a.readmitted_30d) / COUNT(*), 1) AS readmission_rate_pct
        FROM admissions a
        JOIN diagnoses d USING (admission_id)
        WHERE d.seq_num = 1 {ward_clause}
        GROUP BY d.diagnosis_desc, d.icd9_code
        HAVING COUNT(*) >= 5
        ORDER BY readmission_rate_pct DESC LIMIT 10
    """, conn)
    conn.close()
    return df


def get_filtered_high_risk(db_path: str = None, ward: str = None) -> pd.DataFrame:
    """High-risk patients filtered by ward."""
    conn = get_connection(db_path)
    ward_clause = f"AND a.ward = '{ward}'" if ward and ward != "All Wards" else ""
    df = pd.read_sql(f"""
        SELECT a.patient_id, a.ward, a.admission_type,
               ROUND(julianday(a.discharge_time) - julianday(a.admit_time), 0) AS los_days,
               COUNT(CASE WHEN l.flag = 'abnormal' THEN 1 END) AS abnormal_labs,
               d.diagnosis_desc AS primary_diagnosis
        FROM admissions a
        LEFT JOIN lab_events l USING (admission_id)
        LEFT JOIN diagnoses d ON d.admission_id = a.admission_id AND d.seq_num = 1
        WHERE a.readmitted_30d = 1 {ward_clause}
        GROUP BY a.admission_id
        ORDER BY abnormal_labs DESC LIMIT 15
    """, conn)
    conn.close()
    return df
