"""
PDF REPORT GENERATOR
---------------------
Generates a professional clinical PDF report.
This is what a hospital quality officer would email to department heads.
"""

from fpdf import FPDF
from datetime import datetime


def sanitize(text: str) -> str:
    """Replace Unicode characters that Helvetica can't render."""
    replacements = {"—": "-", "–": "-", "'": "'", "'": "'", """: '"', """: '"', "•": "-", "…": "..."}
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text


class ClinicalReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "Hospital Readmission Risk Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()} | Confidential - Internal Use Only", align="C")


def generate_pdf_report(stats: dict, insights: dict, risk_model_info: dict = None) -> bytes:
    """
    Generate a clinical PDF report from analysis results.
    Returns PDF as bytes for download.
    """
    pdf = ClinicalReport()
    pdf.add_page()

    # ── Executive Summary ──────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Executive Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, sanitize(insights.get("executive_summary", "No summary available.")))
    pdf.ln(5)

    # ── Hospital Overview ──────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Hospital Overview", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    ov = stats["overall"]
    pdf.cell(0, 5, f"Total Admissions: {int(ov['total_admissions']):,}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"30-Day Readmissions: {int(ov['total_readmissions']):,}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"Readmission Rate: {ov['readmission_rate_pct']}%", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"Average Length of Stay: {ov['avg_los_days']} days", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # ── Key Findings ───────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Key Findings", new_x="LMARGIN", new_y="NEXT")

    for i, finding in enumerate(insights.get("key_findings", []), 1):
        severity = finding.get("severity", "medium").upper()
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, sanitize(f"  {i}. [{severity}] {finding['finding']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 9)
        pdf.multi_cell(0, 4.5, sanitize(f"     Clinical Implication: {finding.get('clinical_implication', '')}"))
        pdf.ln(2)

    # ── Department Alerts ──────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "4. Department Alerts", new_x="LMARGIN", new_y="NEXT")

    for alert in insights.get("department_alerts", []):
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, sanitize(f"  {alert['ward']} - Rate: {alert.get('readmission_rate', 'N/A')}%"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 5, sanitize(f"     {alert.get('alert', '')}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    # ── Recommendations ────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "5. Recommendations", new_x="LMARGIN", new_y="NEXT")

    for i, rec in enumerate(insights.get("recommendations", []), 1):
        priority = rec.get("priority", "30_days").replace("_", " ").upper()
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, sanitize(f"  {i}. [{priority}] {rec['action']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(0, 4.5, sanitize(f"     Expected Impact: {rec.get('expected_impact', '')}"))
        pdf.ln(2)

    # ── Risk Model Info ────────────────────────────────────────────────────────
    if risk_model_info:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "6. Risk Model Performance", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 5, f"Model: Logistic Regression", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 5, f"AUC-ROC Score: {risk_model_info['auc_score']}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 5, f"Training samples: {risk_model_info['train_size']}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 5, "Feature Importances:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for feat, coef in risk_model_info["feature_importances"].items():
            direction = "increases" if coef > 0 else "decreases"
            pdf.cell(0, 5, sanitize(f"  {feat}: {coef} ({direction} risk)"), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
