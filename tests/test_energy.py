"""Tests for preventable energy waste quantification and root-cause diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.alarms import INCIDENT_COLUMNS
from src.energy import RECOMMENDATIONS, summarize_audit


def _build_base_scored(n: int = 400) -> pd.DataFrame:
    ts = pd.date_range("2026-01-16 00:00:00", periods=n, freq="1min", tz="UTC")
    expected = np.full(n, 150.0, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "asset_id": ["chiller_01"] * n,
            "state": ["RUNNING"] * n,
            "power_kw": expected.copy(),
            "expected_power_kw": expected,
            "power_residual_kw": np.zeros(n, dtype=float),
            "residual_z": np.zeros(n, dtype=float),
            "is_frozen_sensor": np.zeros(n, dtype=int),
            "is_missing": np.zeros(n, dtype=int),
            "pwr_workload_ratio_pct_delta_6h_24h": np.zeros(n, dtype=float),
        }
    )


def test_known_surge_energy_and_cost_calculation() -> None:
    df = _build_base_scored(60)
    # Known +10.0 kW surge for 30 minutes (indices 15..44 inclusive)
    df.loc[15:44, "power_kw"] = 160.0
    df.loc[15:44, "power_residual_kw"] = 10.0
    df.loc[15:44, "residual_z"] = 5.0

    incidents = pd.DataFrame(
        [
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[15, "timestamp"],
                "end_time": df.loc[44, "timestamp"],
                "duration_minutes": 30,
                "max_residual_kw": 10.0,
                "mean_residual_kw": 10.0,
                "trigger_type": "ml_power_residual",
                "detection_source": "ml",
            }
        ]
    )

    audit = summarize_audit(df, incidents, asset_id="chiller_01")
    assert audit["total_incidents"] == 1
    assert audit["physical_fault_count"] == 1
    assert audit["sensor_glitch_count"] == 0
    assert audit["total_excess_kwh"] == 5.0
    assert audit["total_waste_cost_usd"] == 0.60

    inc = audit["incidents"][0]
    assert inc["root_cause_code"] == "sudden_power_surge"
    assert inc["is_physical_fault"] is True
    assert inc["recommendation"] == RECOMMENDATIONS["sudden_power_surge"]


def test_frozen_sensor_and_dropout_produce_zero_waste() -> None:
    df = _build_base_scored(120)
    # Frozen sensor interval (10..39) even if residual appears non-zero due to frozen flow
    df.loc[10:39, "is_frozen_sensor"] = 1
    df.loc[10:39, "power_kw"] = 175.0
    df.loc[10:39, "power_residual_kw"] = 25.0
    df.loc[10:39, "residual_z"] = 12.0

    # Dropout interval (60..79)
    df.loc[60:79, "is_missing"] = 1
    df.loc[60:79, ["power_kw", "expected_power_kw", "power_residual_kw", "residual_z"]] = np.nan

    incidents = pd.DataFrame(
        [
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[10, "timestamp"],
                "end_time": df.loc[39, "timestamp"],
                "duration_minutes": 30,
                "max_residual_kw": 25.0,
                "mean_residual_kw": 25.0,
                "trigger_type": "frozen_sensor",
                "detection_source": "rule",
            },
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[60, "timestamp"],
                "end_time": df.loc[79, "timestamp"],
                "duration_minutes": 20,
                "max_residual_kw": 0.0,
                "mean_residual_kw": 0.0,
                "trigger_type": "comm_dropout",
                "detection_source": "rule",
            },
        ]
    )

    audit = summarize_audit(df, incidents, asset_id="chiller_01")
    assert audit["total_incidents"] == 2
    assert audit["physical_fault_count"] == 0
    assert audit["sensor_glitch_count"] == 2
    assert audit["total_excess_kwh"] == 0.0
    assert audit["total_waste_cost_usd"] == 0.0
    assert audit["incidents"][0]["root_cause_code"] == "frozen_sensor"
    assert audit["incidents"][1]["root_cause_code"] == "comm_dropout"


def test_healthy_noise_outside_incidents_has_zero_phantom_loss() -> None:
    rng = np.random.default_rng(42)
    df = _build_base_scored(240)
    noise = rng.normal(0.0, 2.0, size=len(df))
    df["power_kw"] = df["expected_power_kw"] + noise
    df["power_residual_kw"] = noise
    df["residual_z"] = noise / 2.0

    empty_incidents = pd.DataFrame(columns=INCIDENT_COLUMNS)
    audit = summarize_audit(df, empty_incidents, asset_id="chiller_01")

    assert audit["total_incidents"] == 0
    assert audit["total_excess_kwh"] == 0.0
    assert audit["total_waste_cost_usd"] == 0.0


def test_root_cause_classifier_separates_all_categories() -> None:
    df = _build_base_scored(420)

    # 1. Frozen sensor (10..29)
    df.loc[10:29, "is_frozen_sensor"] = 1

    # 2. State power violation during OFF (50..69)
    df.loc[50:69, "state"] = "OFF"
    df.loc[50:69, "expected_power_kw"] = 0.0
    df.loc[50:69, "power_kw"] = 6.0
    df.loc[50:69, "power_residual_kw"] = 6.0

    # 3. Sudden power surge (100..129, 30 min abrupt jump)
    df.loc[100:129, "power_kw"] = 195.0
    df.loc[100:129, "power_residual_kw"] = 45.0
    df.loc[100:129, "residual_z"] = 22.5

    # 4. Gradual degradation (160..399, >180 min sustained drift)
    ramp = np.linspace(12.0, 36.0, 240)
    df.loc[160:399, "power_kw"] = 150.0 + ramp
    df.loc[160:399, "power_residual_kw"] = ramp
    df.loc[160:399, "residual_z"] = ramp / 2.0
    df.loc[160:399, "pwr_workload_ratio_pct_delta_6h_24h"] = np.linspace(0.02, 0.15, 240)

    incidents = pd.DataFrame(
        [
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[10, "timestamp"],
                "end_time": df.loc[29, "timestamp"],
                "duration_minutes": 20,
                "max_residual_kw": 0.0,
                "mean_residual_kw": 0.0,
                "trigger_type": "frozen_sensor",
                "detection_source": "rule",
            },
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[50, "timestamp"],
                "end_time": df.loc[69, "timestamp"],
                "duration_minutes": 20,
                "max_residual_kw": 6.0,
                "mean_residual_kw": 6.0,
                "trigger_type": "state_power_violation",
                "detection_source": "rule",
            },
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[100, "timestamp"],
                "end_time": df.loc[129, "timestamp"],
                "duration_minutes": 30,
                "max_residual_kw": 45.0,
                "mean_residual_kw": 45.0,
                "trigger_type": "ml_power_residual",
                "detection_source": "ml",
            },
            {
                "asset_id": "chiller_01",
                "start_time": df.loc[160, "timestamp"],
                "end_time": df.loc[399, "timestamp"],
                "duration_minutes": 240,
                "max_residual_kw": 36.0,
                "mean_residual_kw": 24.0,
                "trigger_type": "ml_power_residual",
                "detection_source": "ml",
            },
        ]
    )

    audit = summarize_audit(df, incidents, asset_id="chiller_01")
    codes = [inc["root_cause_code"] for inc in audit["incidents"]]
    assert codes == [
        "frozen_sensor",
        "state_power_violation",
        "sudden_power_surge",
        "gradual_degradation",
    ]
    assert audit["physical_fault_count"] == 3
    assert audit["sensor_glitch_count"] == 1
    assert audit["incidents"][0]["waste_cost_usd"] == 0.0
    assert audit["incidents"][1]["excess_kwh"] == 2.0  # 6 kW * 20 min / 60
    assert audit["incidents"][2]["excess_kwh"] == 22.5  # 45 kW * 30 min / 60
    assert audit["incidents"][3]["excess_kwh"] == 96.0  # mean 24 kW * 240 min / 60
