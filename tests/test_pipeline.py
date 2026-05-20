"""
Unit tests for the hospital readmission analytics pipeline.
Run: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import pytest

from src.sql_queries import get_ward_rates, get_overall_stats, get_patient_features
from src.risk_model import build_risk_model, prepare_features, compare_models
from src.hypothesis_tests import run_all_tests

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "hospital.db")


class TestSQLQueries:
    """Test that SQL queries return expected structure."""

    def test_ward_rates_has_all_wards(self):
        df = get_ward_rates(DB_PATH)
        assert len(df) == 7, "Should have 7 wards"
        assert "readmission_rate_pct" in df.columns

    def test_overall_stats_structure(self):
        df = get_overall_stats(DB_PATH)
        assert "total_admissions" in df.columns
        assert "total_readmissions" in df.columns
        assert df.iloc[0]["total_admissions"] == 3000

    def test_patient_features_has_window_columns(self):
        df = get_patient_features(DB_PATH)
        assert "prior_admissions" in df.columns
        assert "los_days" in df.columns
        assert "abnormal_lab_pct" in df.columns
        assert len(df) > 0


class TestRiskModel:
    """Test the risk scoring model."""

    def test_model_builds_without_error(self):
        result = build_risk_model(DB_PATH)
        assert "auc_score" in result
        assert "feature_importances" in result

    def test_auc_above_random(self):
        result = build_risk_model(DB_PATH)
        assert result["auc_score"] > 0.55, f"AUC {result['auc_score']} should be above random (0.5)"

    def test_model_comparison_returns_3_models(self):
        df = compare_models(DB_PATH)
        assert len(df) == 3
        assert "Logistic Regression" in df["Model"].values

    def test_features_have_no_nulls(self):
        X, y, cols = prepare_features(DB_PATH)
        assert X.isnull().sum().sum() == 0


class TestHypothesisTests:
    """Test statistical tests run correctly."""

    def test_all_tests_return_results(self):
        results = run_all_tests(DB_PATH)
        assert len(results) == 4

    def test_results_have_required_fields(self):
        results = run_all_tests(DB_PATH)
        for r in results:
            assert "test_name" in r
            assert "p_value" in r
            assert "significant" in r
            assert "conclusion" in r

    def test_p_values_are_valid(self):
        results = run_all_tests(DB_PATH)
        for r in results:
            assert 0 <= r["p_value"] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
