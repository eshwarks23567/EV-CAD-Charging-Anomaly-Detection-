"""Central configuration: column names, physical limits, and default paths.

Keeping every "magic number" and column name in one place makes the pipeline
easy to audit and re-point at real NOC data without touching the logic modules.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "charging_logs.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "model.joblib"
FIGURES_DIR = ROOT / "reports" / "figures"

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
ID_COLS = ["station_id", "session_id"]
TIME_COL = "timestamp"
ERROR_COL = "error_code"
MESSAGE_COL = "message"

# Raw numeric sensor channels expected in the feed.
NUMERIC_COLS = [
    "voltage",
    "current",
    "power_kw",
    "temperature_c",
    "duration_sec",
    "energy_kwh",
]

# Every column the pipeline expects to be present in an input file.
EXPECTED_COLS = ID_COLS + [TIME_COL] + NUMERIC_COLS + [ERROR_COL, MESSAGE_COL]

# --------------------------------------------------------------------------- #
# Physical / domain limits (used by the interpretable rule layer)
#
# These are grounded in EV AC-charging physics rather than tuned on the data:
#   * Nominal single-phase mains is ~230 V; a healthy charger stays within
#     roughly +/-20 %. Readings far outside that band indicate a sensor or
#     supply fault.
#   * Power and current cannot be negative or zero while a session is delivering
#     energy -- such rows are physically impossible and flag metering faults.
#   * Reported power should equal V * I / 1000; a large mismatch means the meter
#     disagrees with the raw channels ("inconsistent metering").
# --------------------------------------------------------------------------- #
VOLTAGE_NOMINAL = 230.0
VOLTAGE_MIN = 180.0          # ~ -22 %  hard lower limit
VOLTAGE_MAX = 280.0          # ~ +22 %  hard upper limit
TEMP_MIN = 0.0               # below freezing at the connector is anomalous mid-charge
TEMP_MAX = 75.0              # charger/cabinet thermal limit
POWER_RESIDUAL_TOL = 0.5     # kW tolerance between reported and computed power
ENERGY_RESIDUAL_TOL = 0.05   # kWh tolerance between reported and integrated energy

# --------------------------------------------------------------------------- #
# Model defaults
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
CONTAMINATION = 0.02         # prior on the share of statistical outliers
N_ESTIMATORS = 300
TEST_SIZE = 0.30             # held-out fraction (split by session to avoid leakage)

# Name of the output column produced by the inference pipeline.
OUTPUT_LABEL_COL = "is_anomaly"
OUTPUT_SCORE_COL = "anomaly_score"
OUTPUT_REASON_COL = "anomaly_reason"
