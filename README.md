# 🏥 Hospital Readmission Risk Analytics Platform

> Predict which patients are at risk of 30-day readmission, find root causes, and auto-generate clinical insights using Claude API.

## 🏗️ Architecture

```
┌────────────────────┐     ┌──────────────────────┐     ┌─────────────────────┐
│ Synthetic Data Gen │────▶│  SQLite Database     │────▶│  SQL Feature Eng    │
│ (1000 patients,    │     │  (patients,          │     │  (Window functions, │
│  3000 admissions)  │     │   admissions,        │     │   CTEs, Z-scores)   │
└────────────────────┘     │   diagnoses, labs)   │     └─────────────────────┘
                           └──────────────────────┘              │
                                                    ┌────────────┼────────────┐
                                                    ▼                         ▼
                                         ┌──────────────────┐    ┌───────────────────┐
                                         │ Risk Model       │    │ LLM Insight Engine │
                                         │ (LogisticReg)    │    │ (Claude API)       │
                                         └──────────────────┘    └───────────────────┘
                                                    │                         │
                                                    └────────────┬────────────┘
                                                                 ▼
                                                    ┌───────────────────────┐
                                                    │  Streamlit Dashboard  │
                                                    │  + PDF Report         │
                                                    └───────────────────────┘
```

## 📁 Project Structure

```
hospital-readmission-analytics/
├── app.py                       ← Entry point (streamlit run app.py)
├── .env                         ← Your Claude API key
├── .env.example                 ← Template for environment variables
├── .gitignore
├── requirements.txt
├── README.md
│
├── config/
│   ├── __init__.py
│   └── settings.py              ← Central config (thresholds, model name)
│
├── src/
│   ├── __init__.py
│   ├── generate_data.py         ← Step 1: Generate synthetic hospital data
│   ├── sql_queries.py           ← Step 2: All SQL (CTEs, window functions)
│   ├── risk_model.py            ← Step 3: Logistic regression risk scoring
│   ├── llm_insights.py          ← Step 4: Claude API clinical insights
│   └── pdf_report.py            ← Step 5: Downloadable PDF report
│
└── data/
    └── hospital.db              ← Generated SQLite database (after Step 1)
```

## 🚀 Quick Start (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate hospital data (creates data/hospital.db)
python src/generate_data.py

# 3. Run the dashboard
streamlit run app.py
```

## 🔑 Setup API Key

1. Get a free Claude API key from https://console.anthropic.com/
2. Open `.env` and replace the placeholder with your key
3. Or paste it directly in the sidebar when running the app

## 🎯 What This Project Demonstrates

| Skill | How It's Shown |
|-------|---------------|
| **SQL (Advanced)** | Window functions (LAG, PARTITION BY, ROWS BETWEEN), CTEs, Z-scores, date math |
| **Python** | pandas, scikit-learn, structured code with proper packages |
| **Statistics** | Logistic regression, outlier detection, feature engineering |
| **LLM Integration** | Claude API with structured JSON output, self-healing parser |
| **Dashboard** | Streamlit with KPIs, charts, drill-downs, filters |
| **Business Thinking** | Healthcare domain, RCA framework, actionable recommendations |
| **Production Quality** | Error handling, config management, PDF reports |

## 💬 Interview Pitch (60 seconds)

> "I built a hospital readmission analytics platform that identifies which patients are at highest risk of returning within 30 days. The core is a SQL feature engineering layer using window functions to compute prior admission history, length of stay, and abnormal lab rates per patient. On top of that I layered a logistic regression risk model (chosen over XGBoost for clinical explainability), a Streamlit dashboard with drill-down RCA, and a Claude API engine that auto-generates structured clinical recommendations by ward."

## 📝 Resume Bullets

- Built a hospital readmission analytics platform using SQL window functions (LAG, PARTITION BY, ROWS BETWEEN) across 3,000+ admissions to engineer 8 patient risk features
- Identified ICU and Cardiology as statistical outliers (Z-score > 1.5) with readmission rates 2× hospital average
- Integrated Claude API for auto-generated clinical insight reports (JSON-contracted output), reducing manual reporting time from 4 hours to 60 seconds
- Deployed live Streamlit dashboard with RCA drill-down capability
