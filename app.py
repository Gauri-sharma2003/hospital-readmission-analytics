"""
🏥 HOSPITAL READMISSION RISK ANALYTICS PLATFORM
=================================================
Main Streamlit dashboard — entry point.

Run:
    1. python src/generate_data.py   (first time only — creates hospital.db)
    2. streamlit run app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

from src.sql_queries import (
    get_ward_rates, get_top_diagnoses, get_outlier_wards,
    get_monthly_trend, get_high_risk_patients, get_overall_stats,
    get_patient_features
)
from src.risk_model import build_risk_model, score_patients
from src.llm_insights import get_hospital_stats, generate_clinical_insights
from src.pdf_report import generate_pdf_report

load_dotenv()

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hospital.db")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Hospital Readmission Analytics", layout="wide", page_icon="🏥")

# Check if database exists
if not os.path.exists(DB_PATH):
    st.error("⚠️ Database not found! Run `python src/generate_data.py` first to generate hospital data.")
    st.stop()

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🏥 Hospital Analytics")
    api_key = st.text_input("Claude API Key", type="password",
                            value=os.getenv("ANTHROPIC_API_KEY", ""),
                            help="Get key from https://console.anthropic.com/")

    # Ward filter
    ward_rates = get_ward_rates(DB_PATH)
    ward_options = ["All Wards"] + ward_rates["ward"].tolist()
    ward_filter = st.selectbox("Filter by Ward", ward_options)

    st.divider()
    st.markdown("**Pipeline:**")
    st.markdown("""
    1. 🗄️ SQL feature engineering
    2. 📐 Statistical analysis
    3. 🎯 Risk scoring (LogReg)
    4. 🤖 AI clinical insights
    5. 📄 PDF report download
    """)
    st.divider()
    st.caption("PostgreSQL · Python · Claude API · Streamlit")

# ─── Title ──────────────────────────────────────────────────────────────────────
st.title("🏥 Hospital Readmission Risk Dashboard")
st.caption("30-day readmission analytics with AI-powered clinical insights")

# ─── KPI Row ────────────────────────────────────────────────────────────────────
overall = get_overall_stats(DB_PATH).iloc[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Admissions", f"{int(overall['total_admissions']):,}")
k2.metric("30-Day Readmissions", f"{int(overall['total_readmissions']):,}")
k3.metric("Readmission Rate", f"{overall['readmission_rate_pct']}%")
k4.metric("Avg Length of Stay", f"{overall['avg_los_days']} days")

st.divider()

# ─── Row 1: Ward Rates + Diagnosis Rates ────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.subheader("📊 Readmission Rate by Ward")
    fig = px.bar(
        ward_rates, x="ward", y="readmission_rate_pct",
        color="readmission_rate_pct",
        color_continuous_scale=["#E1F5EE", "#FAEEDA", "#FCEBEB"],
        labels={"readmission_rate_pct": "Rate %", "ward": "Ward"}
    )
    avg_rate = ward_rates["readmission_rate_pct"].mean()
    fig.add_hline(y=avg_rate, line_dash="dash", line_color="gray",
                  annotation_text=f"Avg: {avg_rate:.1f}%")
    fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("🩺 Readmission Rate by Diagnosis")
    diag_df = get_top_diagnoses(DB_PATH)
    fig2 = px.bar(
        diag_df, x="readmission_rate_pct", y="diagnosis_desc",
        orientation="h",
        color="readmission_rate_pct",
        color_continuous_scale=["#E6F1FB", "#FCEBEB"],
        labels={"readmission_rate_pct": "Rate %", "diagnosis_desc": "Diagnosis"}
    )
    fig2.update_layout(showlegend=False, margin=dict(t=20, b=20),
                       yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig2, use_container_width=True)

# ─── Row 2: Monthly Trend + Outlier Wards ───────────────────────────────────────
c3, c4 = st.columns([1.4, 1])

with c3:
    st.subheader("📈 Monthly Trend")
    trend = get_monthly_trend(DB_PATH)
    fig3 = go.Figure()
    fig3.add_bar(x=trend["month"], y=trend["total_admissions"],
                 name="Admissions", marker_color="#E6F1FB", yaxis="y2")
    fig3.add_scatter(x=trend["month"], y=trend["readmission_rate_pct"],
                     name="Readmission %", line=dict(color="#791F1F", width=2.5))
    fig3.update_layout(
        yaxis=dict(title="Readmission %", side="left"),
        yaxis2=dict(title="Admissions", side="right", overlaying="y"),
        legend=dict(orientation="h", y=-0.2),
        margin=dict(t=20, b=40)
    )
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.subheader("⚠️ Outlier Wards (Z-Score)")
    outliers = get_outlier_wards(DB_PATH)
    st.dataframe(
        outliers.style.apply(
            lambda row: ["background-color: #FCEBEB" if row["status"] == "OUTLIER"
                        else "" for _ in row], axis=1
        ),
        use_container_width=True, hide_index=True
    )

st.divider()

# ─── Row 3: Risk Model + High-Risk Patients ─────────────────────────────────────
st.subheader("🎯 Risk Scoring Model (Logistic Regression)")

with st.spinner("Building risk model..."):
    model_result = build_risk_model(DB_PATH)

m1, m2, m3 = st.columns(3)
m1.metric("AUC-ROC Score", model_result["auc_score"])
m2.metric("Training Samples", f"{model_result['train_size']:,}")
m3.metric("Test Samples", f"{model_result['test_size']:,}")

# Feature importances
st.markdown("**Feature Importances (model coefficients):**")
imp_df = pd.DataFrame([
    {"Feature": k, "Coefficient": v, "Direction": "↑ Increases Risk" if v > 0 else "↓ Decreases Risk"}
    for k, v in model_result["feature_importances"].items()
]).sort_values("Coefficient", ascending=False)
st.dataframe(imp_df, use_container_width=True, hide_index=True)

# High-risk patients table
st.subheader("🚨 High-Risk Readmitted Patients")
risk_patients = get_high_risk_patients(DB_PATH)
st.dataframe(risk_patients, use_container_width=True, hide_index=True)

st.divider()

# ─── AI Clinical Insights ───────────────────────────────────────────────────────
st.header("🤖 AI Clinical Insights")

if st.button("Generate Clinical Insights Report", type="primary", use_container_width=True):
    if not api_key:
        st.error("⚠️ Enter your Claude API key in the sidebar.")
    else:
        with st.spinner("🤖 Analysing patient data and generating clinical insights..."):
            try:
                stats = get_hospital_stats(DB_PATH)
                insights = generate_clinical_insights(stats, api_key)
                st.session_state["insights"] = insights
                st.session_state["stats"] = stats
                st.session_state["model_result"] = model_result
            except Exception as e:
                st.error(f"❌ Error: {e}")

if "insights" in st.session_state:
    insights = st.session_state["insights"]

    # Executive Summary
    st.info(f"📝 {insights.get('executive_summary', 'N/A')}")

    # Tabs for findings
    t1, t2, t3 = st.tabs(["🔍 Key Findings", "✅ Recommendations", "❓ RCA Questions"])

    with t1:
        for f in insights.get("key_findings", []):
            sev = f.get("severity", "medium")
            icon = {"critical": "🔴", "high": "🟠", "medium": "🟡"}.get(sev, "⚪")
            with st.container(border=True):
                st.markdown(f"**{icon} {f['finding']}**")
                st.caption(f"Clinical Implication: {f['clinical_implication']}")

    with t2:
        for r in insights.get("recommendations", []):
            pri = r.get("priority", "30_days").replace("_", " ").upper()
            with st.container(border=True):
                st.markdown(f"**[{pri}]** {r['action']}")
                st.caption(f"Expected Impact: {r.get('expected_impact', '')}")

    with t3:
        for i, q in enumerate(insights.get("rca_questions", []), 1):
            st.markdown(f"**Q{i}:** {q}")

    # ─── PDF Download ────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📄 Download Clinical Report")
    pdf_bytes = generate_pdf_report(
        st.session_state["stats"],
        st.session_state["insights"],
        st.session_state.get("model_result")
    )
    st.download_button(
        "📥 Download PDF Report",
        data=pdf_bytes,
        file_name="hospital_readmission_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
