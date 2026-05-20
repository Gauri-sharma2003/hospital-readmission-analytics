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
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from src.sql_queries import (
    get_ward_rates, get_top_diagnoses, get_outlier_wards,
    get_monthly_trend, get_high_risk_patients, get_overall_stats,
    get_patient_features, get_filtered_stats, get_filtered_trend,
    get_filtered_high_risk, get_filtered_diagnoses
)
from src.risk_model import build_risk_model, score_patients, compare_models
from src.hypothesis_tests import run_all_tests
from src.llm_insights import get_hospital_stats, generate_clinical_insights
from src.pdf_report import generate_pdf_report
from src.data_quality import run_data_quality_audit

load_dotenv()

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hospital.db")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Hospital Readmission Analytics", layout="wide", page_icon="🏥")

# Check if database exists
if not os.path.exists(DB_PATH):
    st.error("⚠️ Database not found! Run `python src/load_real_data.py` to download UCI hospital data.")
    st.stop()

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🏥 Hospital Analytics")
    api_key = st.text_input("Groq API Key", type="password",
                            value=os.getenv("GROQ_API_KEY", ""),
                            help="Get FREE key from https://console.groq.com/keys")

    # Ward filter
    ward_rates = get_ward_rates(DB_PATH)
    ward_options = ["All Wards"] + ward_rates["ward"].tolist()
    ward_filter = st.selectbox("Filter by Ward", ward_options)

    st.divider()
    st.markdown("**Core Pipeline:**")
    st.markdown("""
    1. 🗄️ SQL feature engineering
    2. 📐 Hypothesis testing
    3. 🎯 Risk scoring (LogReg)
    4. 📄 PDF report export
    """)
    st.markdown("**Bonus:**")
    st.markdown("5. 🤖 LLM clinical insights (Groq)")
    st.divider()
    st.caption("SQLite · Python · Groq AI · Streamlit")

# ─── Title ──────────────────────────────────────────────────────────────────────
st.title("🏥 Hospital Readmission Risk Dashboard")
if ward_filter != "All Wards":
    st.caption(f"Filtering: **{ward_filter}** ward")
else:
    st.caption("30-day readmission analytics with AI-powered clinical insights")

# ─── KPI Row ────────────────────────────────────────────────────────────────────
overall = get_filtered_stats(DB_PATH, ward_filter).iloc[0]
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
    # Highlight selected ward
    chart_ward_df = ward_rates.copy()
    if ward_filter != "All Wards":
        chart_ward_df["selected"] = chart_ward_df["ward"].apply(
            lambda w: "Selected" if w == ward_filter else "Other")
        fig = px.bar(chart_ward_df, x="ward", y="readmission_rate_pct",
                     color="selected", color_discrete_map={"Selected": "#791F1F", "Other": "#E1F5EE"},
                     labels={"readmission_rate_pct": "Rate %", "ward": "Ward"})
    else:
        fig = px.bar(chart_ward_df, x="ward", y="readmission_rate_pct",
                     color="readmission_rate_pct",
                     color_continuous_scale=["#E1F5EE", "#FAEEDA", "#FCEBEB"],
                     labels={"readmission_rate_pct": "Rate %", "ward": "Ward"})
    avg_rate = ward_rates["readmission_rate_pct"].mean()
    fig.add_hline(y=avg_rate, line_dash="dash", line_color="gray",
                  annotation_text=f"Avg: {avg_rate:.1f}%")
    fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("🩺 Readmission Rate by Diagnosis")
    diag_df = get_filtered_diagnoses(DB_PATH, ward_filter)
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
    trend = get_filtered_trend(DB_PATH, ward_filter)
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

# SHAP Explainability
st.markdown("**SHAP Feature Importance (global explanation):**")
try:
    import shap
    from src.risk_model import prepare_features
    X, y, feature_cols = prepare_features(DB_PATH)
    X_sample = X.sample(n=min(500, len(X)), random_state=42)
    scaler = model_result["scaler"]
    X_sample_scaled = pd.DataFrame(scaler.transform(X_sample), columns=feature_cols)
    explainer = shap.LinearExplainer(model_result["model"], X_sample_scaled)
    shap_values = explainer.shap_values(X_sample_scaled)
    fig_shap, ax_shap = plt.subplots(figsize=(8, 4))
    shap.summary_plot(shap_values, X_sample_scaled, plot_type="bar", show=False)
    st.pyplot(fig_shap)
    plt.close()
    st.markdown("""
    **📌 Business Interpretation:**
    - **Prior admissions** is the strongest predictor — patients with repeat visits have established risk patterns. *Action: Auto-flag patients with ≥2 prior admissions.*
    - **LOS** acts as a severity proxy — longer stays correlate with complex conditions. *Action: Enhanced discharge planning for stays >7 days.*
    - **Days since last discharge** captures recency — recent discharges returning quickly signal failed transitions. *Action: 48-hour follow-up calls.*
    - **High comorbidity** (≥4 diagnoses) compounds risk multiplicatively. *Action: Assign care coordinator for multi-morbid patients.*
    """)
except Exception as e:
    st.caption(f"SHAP unavailable: {e}")

# CV score
st.caption(f"5-Fold Cross-Validation AUC: {model_result['cv_auc_mean']} ± {model_result['cv_auc_std']}")

# ROC Curve + Confusion Matrix side by side
rc1, rc2 = st.columns(2)
with rc1:
    st.markdown("**ROC Curve**")
    roc_data = model_result["roc_curve"]
    fig_roc = go.Figure()
    fig_roc.add_scatter(x=roc_data["fpr"], y=roc_data["tpr"], mode="lines",
                        name=f"AUC = {model_result['auc_score']}")
    fig_roc.add_scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash", color="gray"), name="Random")
    fig_roc.update_layout(xaxis_title="FPR", yaxis_title="TPR", margin=dict(t=20,b=20), height=300)
    st.plotly_chart(fig_roc, use_container_width=True)

with rc2:
    st.markdown("**Confusion Matrix**")
    cm = model_result["confusion_matrix"]
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual"),
                       x=["Not Readmitted", "Readmitted"], y=["Not Readmitted", "Readmitted"])
    fig_cm.update_layout(margin=dict(t=20,b=20), height=300)
    st.plotly_chart(fig_cm, use_container_width=True)

st.divider()

# ─── Model Comparison ────────────────────────────────────────────────────────
st.subheader("🏆 Model Comparison")
with st.spinner("Comparing models..."):
    comparison_df = compare_models(DB_PATH)
st.dataframe(comparison_df.style.highlight_max(subset=["Test AUC"], color="#d4edda"),
             use_container_width=True, hide_index=True)
st.caption("Logistic Regression chosen for interpretability despite potentially lower AUC.")

st.divider()

# ─── Hypothesis Tests ────────────────────────────────────────────────────────
st.subheader("📐 Hypothesis Tests")
st.caption("Statistical significance tests — proving findings aren't due to chance.")

with st.spinner("Running statistical tests..."):
    test_results = run_all_tests(DB_PATH)

for test in test_results:
    with st.container(border=True):
        sig_icon = "✅" if test["significant"] else "❌"
        st.markdown(f"**{sig_icon} {test['test_name']}**")
        st.caption(f"_{test['hypothesis']}_")
        tc1, tc2, tc3 = st.columns(3)
        tc1.metric("Test Statistic", test["statistic"])
        tc2.metric("p-value", test["p_value"])
        tc3.metric("Significant?", "Yes" if test["significant"] else "No")
        st.markdown(f"> {test['conclusion']}")

st.divider()

# High-risk patients table
st.subheader("🚨 High-Risk Readmitted Patients")
risk_patients = get_filtered_high_risk(DB_PATH, ward_filter)
st.dataframe(risk_patients, use_container_width=True, hide_index=True)

st.divider()

# ─── Data Quality Audit ──────────────────────────────────────────────────────
st.subheader("🔍 Data Quality Audit")
st.caption("Automated validation of data integrity, completeness, and consistency.")

with st.spinner("Running data quality checks..."):
    dq_report = run_data_quality_audit(DB_PATH)

dq_summary = dq_report["summary"]
dq1, dq2, dq3 = st.columns(3)
dq1.metric("Quality Score", f"{dq_summary['data_quality_score']}%")
dq2.metric("Checks Passed", f"{dq_summary['passed']}/{dq_summary['total_checks']}")
dq3.metric("Warnings", dq_summary["warnings"])

for finding in dq_report["findings"]:
    with st.container(border=True):
        st.markdown(f"**{finding['status']} {finding['check']}**")
        st.caption(finding["detail"])
        st.markdown(f"_Handling:_ {finding['handling']}")

st.divider()

# ─── AI Clinical Insights ───────────────────────────────────────────────────────
st.header("🤖 AI Clinical Insights")

if st.button("Generate Clinical Insights Report", type="primary", use_container_width=True):
    if not api_key:
        st.error("⚠️ Enter your Groq API key in the sidebar.")
    else:
        with st.spinner("🤖 Analysing patient data and generating clinical insights..."):
            try:
                stats = get_hospital_stats(DB_PATH, ward_filter)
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
