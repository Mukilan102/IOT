"""Centralized configuration for the Industrial IoT Anomaly Detection & Energy Intelligence System.

Defines reproducibility seeds, time-split boundaries, asset schemas, physical bounds,
ground-truth column names, and feature-engineering window parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Paths & Reproducibility
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Simulation Time Grid & Splits (21 days @ 1-minute cadence = 30,240 rows)
# ---------------------------------------------------------------------------
START_TIMESTAMP_STR: str = "2026-01-01 00:00:00"
START_TIMESTAMP: pd.Timestamp = pd.Timestamp(START_TIMESTAMP_STR, tz="UTC")
FREQ_STR: str = "1min"
FREQ_MINUTES: int = 1
MINUTES_PER_DAY: int = 24 * 60  # 1,440
TOTAL_DAYS: int = 21
TOTAL_TIMESTAMPS: int = TOTAL_DAYS * MINUTES_PER_DAY  # 30,240

# Inclusive 1-based day ranges for splits
TRAIN_DAYS: Tuple[int, int] = (1, 10)  # Days 1-10 (14,400 timestamps)
VAL_DAYS: Tuple[int, int] = (11, 15)   # Days 11-15 (7,200 timestamps)
TEST_DAYS: Tuple[int, int] = (16, 21)  # Days 16-21 (8,640 timestamps)

TRAIN_END_TIMESTAMP: pd.Timestamp = START_TIMESTAMP + pd.Timedelta(days=TRAIN_DAYS[1])
VAL_END_TIMESTAMP: pd.Timestamp = START_TIMESTAMP + pd.Timedelta(days=VAL_DAYS[1])
END_TIMESTAMP: pd.Timestamp = START_TIMESTAMP + pd.Timedelta(days=TOTAL_DAYS)

SPLIT_BOUNDARIES: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (START_TIMESTAMP, TRAIN_END_TIMESTAMP),
    "val": (TRAIN_END_TIMESTAMP, VAL_END_TIMESTAMP),
    "test": (VAL_END_TIMESTAMP, END_TIMESTAMP),
}

# ---------------------------------------------------------------------------
# Column Schemas & Taxonomies
# ---------------------------------------------------------------------------
TIMESTAMP_COL: str = "timestamp"
ASSET_ID_COL: str = "asset_id"
STATE_COL: str = "state"
SPLIT_COL: str = "split"

VALID_STATES: Tuple[str, ...] = ("RUNNING", "STANDBY", "OFF")

# Ground-truth evaluation columns (must remain strictly separate from model features)
GROUND_TRUTH_COLS: Tuple[str, ...] = (
    "is_fault",
    "fault_type",
    "incident_id",
    "true_expected_power_kw",
)

TRUE_FAULT_TYPES: Tuple[str, ...] = (
    "frozen_sensor",
    "power_surge",
    "gradual_degradation",
)

GLITCH_TYPES: Tuple[str, ...] = (
    "dropout",
    "outlier",
    "harmless_flicker",
)

# ---------------------------------------------------------------------------
# Feature Pipeline Constants (Causal & Train-Serve Parity)
# ---------------------------------------------------------------------------
MAX_INTERPOLATION_GAP_MINUTES: int = 2
FROZEN_ROLLING_WINDOW: int = 10
FROZEN_MIN_PERIODS: int = 3
FROZEN_MIN_RUN_MINUTES: int = 5
FROZEN_STD_EPSILON: float = 1e-9

SHORT_BASELINE_WINDOW_MIN: int = 6 * 60   # 6 hours (360 min)
LONG_BASELINE_WINDOW_MIN: int = 24 * 60   # 24 hours (1,440 min)
WORKLOAD_EPSILON: float = 1e-3

# ---------------------------------------------------------------------------
# Hybrid Detection, Alarm Persistence & Threshold Calibration Constants
# ---------------------------------------------------------------------------
DROPOUT_MIN_MINUTES: int = 5
PERSISTENCE_WINDOW_MIN: int = 5
PERSISTENCE_MIN_COUNT: int = 3
INCIDENT_MERGE_GAP_MIN: int = 2
THRESHOLD_SWEEP_MIN: float = 2.0
THRESHOLD_SWEEP_MAX: float = 6.0
THRESHOLD_SWEEP_STEP: float = 0.25
DEFAULT_HIGH_POWER_THRESHOLD: float = 3.5
DEFAULT_LOW_POWER_THRESHOLD: float = 3.5
GRADUAL_DEGRADATION_DETECTABLE_PCT: float = 0.05

# ---------------------------------------------------------------------------
# Energy Waste Quantification & Root-Cause Diagnostics Constants
# ---------------------------------------------------------------------------
ELECTRICITY_COST_PER_KWH: float = 0.12
SURGE_MAX_DURATION_MINUTES: int = 180

# ---------------------------------------------------------------------------
# Asset Configurations & Physical Bounds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AssetConfig:
    """Immutable specification for an industrial asset."""

    asset_id: str
    asset_type: str
    display_name: str
    sensor_cols: Tuple[str, ...]
    primary_frozen_sensors: Tuple[str, ...]
    model_feature_cols: Tuple[str, ...]
    physical_bounds: Dict[str, Tuple[float, float]]
    standby_power_kw: float
    standby_power_min_kw: float
    standby_power_max_kw: float
    off_power_kw: float
    off_power_max_kw: float
    workload_col: str


ASSET_CONFIGS: Dict[str, AssetConfig] = {
    "chiller_01": AssetConfig(
        asset_id="chiller_01",
        asset_type="chiller",
        display_name="Central Chiller 01",
        sensor_cols=(
            "chilled_water_flow_lps",
            "inlet_temp_c",
            "outlet_temp_c",
            "power_kw",
        ),
        primary_frozen_sensors=(
            "chilled_water_flow_lps",
            "inlet_temp_c",
            "outlet_temp_c",
        ),
        model_feature_cols=(
            "chilled_water_flow_lps",
            "inlet_temp_c",
            "outlet_temp_c",
            "delta_t_c",
        ),
        physical_bounds={
            "chilled_water_flow_lps": (0.0, 120.0),
            "inlet_temp_c": (0.0, 45.0),
            "outlet_temp_c": (-5.0, 40.0),
            "power_kw": (0.0, 450.0),
        },
        standby_power_kw=8.5,
        standby_power_min_kw=5.0,
        standby_power_max_kw=12.0,
        off_power_kw=0.0,
        off_power_max_kw=1.0,
        workload_col="chilled_water_flow_lps",
    ),
    "compressor_01": AssetConfig(
        asset_id="compressor_01",
        asset_type="compressor",
        display_name="Air Compressor 01",
        sensor_cols=(
            "airflow_cfm",
            "discharge_pressure_bar",
            "motor_temp_c",
            "power_kw",
        ),
        primary_frozen_sensors=(
            "airflow_cfm",
            "discharge_pressure_bar",
            "motor_temp_c",
        ),
        model_feature_cols=(
            "airflow_cfm",
            "discharge_pressure_bar",
            "motor_temp_c",
        ),
        physical_bounds={
            "airflow_cfm": (0.0, 2500.0),
            "discharge_pressure_bar": (0.0, 18.0),
            "motor_temp_c": (0.0, 160.0),
            "power_kw": (0.0, 400.0),
        },
        standby_power_kw=6.0,
        standby_power_min_kw=3.5,
        standby_power_max_kw=8.5,
        off_power_kw=0.0,
        off_power_max_kw=1.0,
        workload_col="airflow_cfm",
    ),
    "pump_01": AssetConfig(
        asset_id="pump_01",
        asset_type="pump",
        display_name="Circulation Pump 01",
        sensor_cols=(
            "flow_rate_lpm",
            "diff_pressure_bar",
            "vibration_mms",
            "power_kw",
        ),
        primary_frozen_sensors=(
            "flow_rate_lpm",
            "diff_pressure_bar",
            "vibration_mms",
        ),
        model_feature_cols=(
            "flow_rate_lpm",
            "diff_pressure_bar",
            "vibration_mms",
        ),
        physical_bounds={
            "flow_rate_lpm": (0.0, 3000.0),
            "diff_pressure_bar": (0.0, 15.0),
            "vibration_mms": (0.0, 35.0),
            "power_kw": (0.0, 150.0),
        },
        standby_power_kw=1.8,
        standby_power_min_kw=0.8,
        standby_power_max_kw=3.0,
        off_power_kw=0.0,
        off_power_max_kw=0.5,
        workload_col="flow_rate_lpm",
    ),
}

ASSET_IDS: Tuple[str, ...] = tuple(ASSET_CONFIGS.keys())
