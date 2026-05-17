"""
LLM CLINICAL INSIGHT ENGINE
-----------------------------
Feeds SQL analysis results into Claude API.
Returns structured JSON clinical recommendations.

Key design:
1. Claude receives ANALYZED data (ward stats, diagnosis rates) — not raw patient records
2. Output is strict JSON with defined fields
3. Includes self-healing: retries if JSON parsing fails
"""

import json
import anthropic
import pandas as pd

from .sql_queries import get_ward_rates, get_top_diagnoses, get_overall_stats


def get_hospital_stats(db_path: str = None) -> dict:
    """Gather all stats needed for the LLM prompt."""
    ward_stats = get_ward_rates(db_path)
    top_diags = get_top_diagnoses(db_path)
    overall = get_overall_stats(db_path).iloc[0]

    return {
        "ward_stats": ward_stats,
        "top_diags": top_diags,
        "overall": overall,
    }


def generate_clinical_insights(stats: dict, api_key: str) -> dict:
    """
    Send hospital stats to Claude API and get structured clinical insights.
    Uses structured JSON output — dashboard never breaks.
    """
    ws = stats["ward_stats"].to_string(index=False)
    td = stats["top_diags"].to_string(index=False)
    ov = stats["overall"]

    prompt = f"""You are a senior clinical data analyst at a hospital.
Analyse the readmission data below and return ONLY a valid JSON object.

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

    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1200,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = resp.content[0].text.strip()

    # Self-healing: strip code fences if present
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Retry with explicit correction prompt
        fix = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1200,
            messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Your response was not valid JSON. Return ONLY the JSON object."}
            ]
        )
        try:
            return json.loads(fix.content[0].text.strip())
        except json.JSONDecodeError:
            # Final fallback
            return {
                "executive_summary": "Analysis completed but response parsing failed. Please review raw statistics.",
                "key_findings": [{"finding": "See dashboard statistics", "clinical_implication": "Manual review needed", "severity": "medium"}],
                "department_alerts": [],
                "recommendations": [{"action": "Review ward-level data manually", "expected_impact": "Identify outlier wards", "priority": "immediate"}],
                "rca_questions": ["Which wards have the highest readmission rates?", "What diagnoses drive readmissions?", "Are short-stay patients readmitting more?"]
            }
