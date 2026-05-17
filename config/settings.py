"""
CONFIGURATION SETTINGS
-----------------------
All project settings in one place.
"""

import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# ─── API Keys ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ─── Database ─────────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "hospital.db")

# ─── LLM Settings ────────────────────────────────────────────────────────────────
LLM_MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1200

# ─── Risk Score Thresholds ────────────────────────────────────────────────────────
HIGH_RISK_THRESHOLD = 0.7
MEDIUM_RISK_THRESHOLD = 0.4

# ─── Data Generation ─────────────────────────────────────────────────────────────
N_PATIENTS = 1000
N_ADMISSIONS = 3000
