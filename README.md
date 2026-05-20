# 🏥 Hospital Readmission Risk Analytics Platform

> End-to-end data analytics pipeline: SQL feature engineering → statistical hypothesis testing → ML risk scoring → business insights

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![scikit-learn](https://img.shields.io/badge/sklearn-ML_Pipeline-orange)
![scipy](https://img.shields.io/badge/scipy-Hypothesis_Tests-green)

---

## 📸 Dashboard Preview

![Dashboard Screenshot](assets/dashboard_screenshot.png)

*Interactive Streamlit dashboard with ward filtering, risk scoring, and PDF export*

---

## 🎯 Project Summary

This project tackles **30-day hospital readmission prediction** — a $26B problem in US healthcare. The pipeline demonstrates:

1. **SQL Feature Engineering** — Window functions, CTEs, Z-score outlier detection
2. **Hypothesis Testing** — Chi-square, t-tests, proportion z-tests proving statistical significance
3. **ML Risk Scoring** — Logistic Regression (AUC ~0.675) with model comparison (RF, GBM)
4. **Business Communication** — Executive summary ([KEY_FINDINGS.md](KEY_FINDINGS.md)) + PDF report export
5. **Interactive Dashboard** — Streamlit with ward filtering
6. **Bonus: LLM Insights** — Groq-powered structured analysis (optional, requires API key)

---

## 📊 Key Results (on Real Data)

| Metric | Value |
|--------|-------|
| Dataset | UCI Diabetes 130-US Hospitals (101,766 records) |
| Model AUC-ROC | 0.675 |
| 5-Fold CV AUC | 0.662 ± 0.001 |
| Chi-Square (Ward) | p < 0.001 ✅ |
| T-Test (LOS) | p < 0.001 ✅ |

> Note: Published benchmarks on this dataset achieve 0.60–0.72 AUC. Our result is competitive.

---

## 🗂️ Project Structure

```
├── app.py                    # Streamlit dashboard (entry point)
├── KEY_FINDINGS.md           # Executive summary for stakeholders
├── src/
│   ├── load_real_data.py     # Downloads & transforms UCI dataset (101K records)
│   ├── sql_queries.py        # Feature engineering (CTEs, window functions, Z-scores)
│   ├── risk_model.py         # LogReg + model comparison
│   ├── hypothesis_tests.py   # Chi-square, t-test, proportion z-test
│   ├── llm_insights.py       # Groq LLM insights (bonus — optional)
│   └── pdf_report.py         # PDF clinical report generator
├── notebooks/
│   └── eda.ipynb             # Rich EDA with business narrative & data quality audit
├── tests/
│   └── test_pipeline.py      # Unit tests (pytest)
├── config/
│   └── settings.py           # Central configuration
├── data/
│   └── hospital.db           # SQLite (from real UCI data — gitignored)
├── requirements.txt          # Lean dependencies (12 packages)
├── .gitignore
└── .streamlit/config.toml
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install streamlit pandas plotly scikit-learn scipy fpdf2 groq python-dotenv ucimlrepo

# Load REAL hospital data (UCI Diabetes 130-US Hospitals, 101K records)
python src/load_real_data.py

# Run dashboard
streamlit run app.py

# Run tests
python -m pytest tests/ -v
```

---

## 🔑 API Setup

Get a **free** Groq API key from [console.groq.com/keys](https://console.groq.com/keys) and add to `.env`:

```
GROQ_API_KEY=your_key_here
```

---

## 💡 Technical Highlights

### Why Logistic Regression over XGBoost?
In healthcare, **explainability > marginal accuracy**. Clinicians need to understand *why* a patient is flagged high-risk. LogReg provides interpretable coefficients while achieving competitive AUC (0.675 vs GBM's 0.671 on this dataset).

### Statistical Rigor
Every finding is backed by hypothesis tests (p < 0.05). This separates data science from dashboard building.

### Feature Engineering
- `is_icu` — Binary flag for high-acuity wards
- `is_emergency` — Emergency admission indicator
- `abnormal_lab_pct` — Proportion of out-of-range lab values
- `prior_admissions` — Patient history complexity

---

## ⚠️ Limitations & Next Steps

### Honest Limitations
- **Lab values are proxy features** — UCI dataset provides procedure counts, not raw lab results. We derive `abnormal_lab_pct` from available flags.
- **Timestamps are synthetic** — Temporal trend analysis is illustrative; real seasonality patterns cannot be validated.
- **Scope limited to diabetic patients** — This is NOT a general readmission model. Findings apply to the diabetic subpopulation only.
- **AUC of 0.675 is realistic, not impressive** — Readmission depends heavily on post-discharge factors (medication adherence, social support, follow-up attendance) that no hospital dataset captures. Published benchmarks on this dataset range 0.60–0.72.
- **No causal claims** — All findings are associative. We cannot say ICU *causes* readmission; sicker patients go to ICU AND get readmitted.

### What I Would Do With More Time
1. **Feature engineering** — Add medication change count, discharge disposition, number of procedures (all available in UCI data)
2. **SHAP explanations** — Individual patient-level "why was this person flagged?"
3. **Threshold optimization** — Currently using default 0.5; optimize for hospital's cost ratio (false negative is more expensive)
4. **External validation** — Test on MIMIC-III to assess generalizability
5. **Deploy as REST API** — Flask/FastAPI endpoint for EHR integration

---

## 👤 Author

Built as a portfolio project demonstrating junior data analyst competencies:
- **SQL proficiency** — Window functions, CTEs, Z-score outlier detection
- **Statistical thinking** — Hypothesis testing with proper interpretation
- **Data quality rigor** — Documented cleaning decisions with justification
- **Business communication** — Executive summary translating stats → actions
- **ML fundamentals** — Train/test split, cross-validation, model comparison
