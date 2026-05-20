"""
LLM CLINICAL INSIGHT ENGINE
-----------------------------
Feeds SQL analysis results into Groq API (FREE & FAST).
Returns structured JSON clinical recommendations.

Key design:
1. LLM receives ANALYZED data (ward stats, diagnosis rates) — not raw patient records
2. Output is strict JSON with defined fields
3. Includes self-healing: retries if JSON parsing fails

Get your FREE API key: https://console.groq.com/keys
"""

import json
from groq import Groq
import pandas as pd

from .sql_queries import get_ward_rates, get_top_diagnoses, get_overall_stats, get_filtered_stats, get_filtered_diagnoses


def get_hospital_stats(db_path: str = None, ward: str = None) -> dict:
    """Gather all stats needed for the LLM prompt, optionally filtered by ward."""
    ward_stats = get_ward_rates(db_path)
    top_diags = get_filtered_diagnoses(db_path, ward)
    overall = get_filtered_stats(db_path, ward).iloc[0]

    return {
        "ward_stats": ward_stats,
        "top_diags": top_diags,
        "overall": overall,
        "filtered_ward": ward if ward and ward != "All Wards" else None,
    }


def generate_clinical_insights(stats: dict, api_key: str) -> dict:
    """
    Send hospital stats to Gemini and get structured clinical insights.
    Uses structured JSON output — dashboard never breaks.
    """
    # Configure Groq
    client = Groq(api_key=api_key)

    ws = stats["ward_stats"].to_string(index=False)
    td = stats["top_diags"].to_string(index=False)
    ov = stats["overall"]
    filtered_ward = stats.get("filtered_ward")

    ward_context = f"\n** FOCUS: Analysing specifically the {filtered_ward} ward. **\n" if filtered_ward else ""

    prompt = f"""You are a senior clinical data analyst at a hospital.
Analyse the readmission data below and return ONLY a valid JSON object.
{ward_context}
=== HOSPITAL READMISSION SUMMARY ===
Overall: {int(ov['total_admissions'])} admissions, {int(ov['total_readmissions'])} readmissions,
         {ov['readmission_rate_pct']}% 30-day readmission rate

Ward-level readmission rates:
{ws}

Top diagnoses by readmission rate:
{td}

=== RETURN THIS JSON STRUCTURE EXACTLY ===
{{
  "executive_summary": "2-sentence plain-English summary for a hospital CEO.",
  "key_findings": [
    {{
      "finding": "Specific finding with a number from the data",
      "clinical_implication": "What does this mean for patient care?",
      "severity": "critical|high|medium"
    }}
  ],
  "department_alerts": [
    {{
      "ward": "ward name",
      "readmission_rate": number,
      "alert": "one-sentence clinical alert for this ward"
    }}
  ],
  "recommendations": [
    {{
      "action": "Specific clinical or operational action",
      "expected_impact": "What improvement is expected?",
      "priority": "immediate|30_days|90_days"
    }}
  ],
  "rca_questions": [
    "RCA question 1 for the clinical team",
    "RCA question 2",
    "RCA question 3"
  ]
}}
Return ONLY valid JSON. No markdown, no preamble."""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=1200,
    )
    raw = response.choices[0].message.content.strip()

    # Self-healing: strip code fences if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
    if raw.endswith("```"):
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Retry with a simpler prompt
        retry_resp = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": f"Fix this into valid JSON only:\n{raw[:1000]}"}],
            temperature=0, max_tokens=1200,
        )
        retry_raw = retry_resp.choices[0].message.content.strip()
        if retry_raw.startswith("```"):
            retry_raw = retry_raw.split("\n", 1)[1]
        if retry_raw.endswith("```"):
            retry_raw = retry_raw.rsplit("```", 1)[0]

        try:
            return json.loads(retry_raw.strip())
        except json.JSONDecodeError:
            return {
                "executive_summary": "Analysis completed but response parsing failed. Review raw statistics.",
                "key_findings": [{"finding": "See dashboard stats", "clinical_implication": "Manual review needed", "severity": "medium"}],
                "department_alerts": [],
                "recommendations": [{"action": "Review ward-level data manually", "expected_impact": "Identify outliers", "priority": "immediate"}],
                "rca_questions": ["Which wards have highest readmission rates?", "What diagnoses drive readmissions?", "Are short-stay patients readmitting more?"]
            }
