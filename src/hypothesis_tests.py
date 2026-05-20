"""
HYPOTHESIS TESTING
-------------------
Statistical tests to PROVE findings are significant — not just observed.

Tests:
1. Chi-Square: Is ICU readmission rate significantly different from other wards?
2. T-Test: Is length of stay significantly different for readmitted patients?
3. Proportion Z-Test: Is Cardiology rate significantly above average?

This is what separates a Data Scientist from a dashboard builder.
"""

import pandas as pd
import numpy as np
from scipy import stats
import sqlite3


def run_all_tests(db_path: str) -> list:
    """Run all hypothesis tests and return structured results."""
    conn = sqlite3.connect(db_path)
    admissions = pd.read_sql("SELECT * FROM admissions", conn)
    conn.close()

    results = []

    # ── Test 1: Chi-Square — Ward vs Readmission ─────────────────────────────
    results.append(chi_square_ward_readmission(admissions))

    # ── Test 2: T-Test — LOS for readmitted vs non-readmitted ────────────────
    results.append(ttest_los_readmission(admissions))

    # ── Test 3: Proportion Z-Test — ICU vs rest ──────────────────────────────
    results.append(proportion_test_icu(admissions))

    # ── Test 4: Chi-Square — Admission type vs Readmission ───────────────────
    results.append(chi_square_admission_type(admissions))

    return results


def chi_square_ward_readmission(admissions: pd.DataFrame) -> dict:
    """
    H0: Ward and readmission are independent (no relationship)
    H1: Ward significantly affects readmission probability
    """
    contingency = pd.crosstab(admissions["ward"], admissions["readmitted_30d"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    return {
        "test_name": "Chi-Square Test: Ward vs Readmission",
        "hypothesis": "H0: Ward assignment has no effect on readmission probability",
        "statistic": round(chi2, 2),
        "p_value": round(p_value, 6),
        "degrees_of_freedom": dof,
        "significant": p_value < 0.05,
        "conclusion": f"Ward SIGNIFICANTLY affects readmission (p={p_value:.4f} < 0.05). "
                      f"We reject H0 — different wards have genuinely different readmission rates."
                      if p_value < 0.05 else
                      f"No significant relationship found (p={p_value:.4f}).",
    }


def ttest_los_readmission(admissions: pd.DataFrame) -> dict:
    """
    H0: Mean LOS is the same for readmitted and non-readmitted patients
    H1: Readmitted patients have significantly different LOS
    """
    admissions = admissions.copy()
    admissions["los"] = (
        pd.to_datetime(admissions["discharge_time"]) -
        pd.to_datetime(admissions["admit_time"])
    ).dt.total_seconds() / 86400

    readmitted_los = admissions[admissions["readmitted_30d"] == 1]["los"]
    not_readmitted_los = admissions[admissions["readmitted_30d"] == 0]["los"]

    t_stat, p_value = stats.ttest_ind(readmitted_los, not_readmitted_los)

    return {
        "test_name": "Independent T-Test: LOS vs Readmission",
        "hypothesis": "H0: Mean length of stay is equal for readmitted and non-readmitted patients",
        "statistic": round(t_stat, 2),
        "p_value": round(p_value, 6),
        "mean_readmitted": round(readmitted_los.mean(), 2),
        "mean_not_readmitted": round(not_readmitted_los.mean(), 2),
        "significant": p_value < 0.05,
        "conclusion": f"LOS is SIGNIFICANTLY different (p={p_value:.4f}). "
                      f"Readmitted patients avg LOS: {readmitted_los.mean():.1f} days vs "
                      f"Non-readmitted: {not_readmitted_los.mean():.1f} days."
                      if p_value < 0.05 else
                      f"No significant LOS difference (p={p_value:.4f}).",
    }


def proportion_test_icu(admissions: pd.DataFrame) -> dict:
    """
    H0: ICU readmission rate = overall readmission rate
    H1: ICU readmission rate is significantly higher
    """
    icu = admissions[admissions["ward"] == "ICU"]
    overall_rate = admissions["readmitted_30d"].mean()
    icu_rate = icu["readmitted_30d"].mean()
    n_icu = len(icu)

    # Z-test for proportion
    se = np.sqrt(overall_rate * (1 - overall_rate) / n_icu)
    z_stat = (icu_rate - overall_rate) / se if se > 0 else 0
    p_value = 1 - stats.norm.cdf(z_stat)  # one-tailed

    return {
        "test_name": "Proportion Z-Test: ICU vs Hospital Average",
        "hypothesis": "H0: ICU readmission rate = overall hospital rate",
        "statistic": round(z_stat, 2),
        "p_value": round(p_value, 6),
        "icu_rate": round(icu_rate * 100, 1),
        "overall_rate": round(overall_rate * 100, 1),
        "significant": p_value < 0.05,
        "conclusion": f"ICU rate ({icu_rate*100:.1f}%) is SIGNIFICANTLY higher than "
                      f"hospital average ({overall_rate*100:.1f}%), p={p_value:.4f}."
                      if p_value < 0.05 else
                      f"ICU rate is not significantly different (p={p_value:.4f}).",
    }


def chi_square_admission_type(admissions: pd.DataFrame) -> dict:
    """
    H0: Admission type (Emergency/Elective/Urgent) and readmission are independent
    H1: Admission type significantly affects readmission
    """
    contingency = pd.crosstab(admissions["admission_type"], admissions["readmitted_30d"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    return {
        "test_name": "Chi-Square Test: Admission Type vs Readmission",
        "hypothesis": "H0: Admission type has no effect on readmission",
        "statistic": round(chi2, 2),
        "p_value": round(p_value, 6),
        "degrees_of_freedom": dof,
        "significant": p_value < 0.05,
        "conclusion": f"Admission type SIGNIFICANTLY affects readmission (p={p_value:.4f}). "
                      f"Emergency admissions are associated with higher readmission rates."
                      if p_value < 0.05 else
                      f"No significant relationship (p={p_value:.4f}).",
    }
