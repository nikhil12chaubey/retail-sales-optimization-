"""Project-wide configuration and paths.

Keeping paths and business constants in one place makes the pipeline easy to
re-run and the notebook/dashboard easy to keep in sync.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
NOTEBOOK_DIR = ROOT / "notebooks"
REPORT_DIR = ROOT / "reports"

for _folder in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, FIGURE_DIR, MODEL_DIR, NOTEBOOK_DIR, REPORT_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset window
# ---------------------------------------------------------------------------
START_DATE = "2024-11-04"  # Monday
END_DATE = "2026-11-01"    # Sunday (104 complete weeks)
FORECAST_HORIZON = 8        # weeks
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Business assumptions
# ---------------------------------------------------------------------------
REVIEW_PERIOD_DAYS = 7
DEFAULT_SERVICE_LEVEL = 0.95
SERVICE_LEVEL_BY_ABC = {"A": 0.975, "B": 0.95, "C": 0.90}
STOCKOUT_PENALTY_RATE = 0.0  # extra penalty per lost unit, in addition to lost margin

# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------
PALETTE = {
    "ink": "#17233C",
    "navy": "#1F3A5F",
    "blue": "#2E6F95",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "orange": "#F4A261",
    "coral": "#E76F51",
    "rose": "#D1495B",
    "sand": "#F4F1EA",
    "muted": "#6B7280",
    "green": "#3A8D5D",
    "red": "#C44536",
}

CATEGORY_COLORS = {
    "Coffee & Tea": "#6F4E37",
    "Breakfast": "#E9C46A",
    "Snacks": "#E76F51",
    "Beverages": "#2A9D8F",
    "Pantry": "#8A5A44",
    "Personal Care": "#7B6D8D",
    "Household": "#2E6F95",
}
