"""Preventable energy waste quantification and actionable root-cause diagnostics.

Enriches confirmed incident intervals with physical kWh waste, USD cost at
configured electricity tariff ($0.12/kWh), and deterministic root-cause
classifications with operator maintenance recommendations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ASSET_ID_COL,
    ELECTRICITY_COST_PER_KWH,
    STATE_COL,
    SURGE_MAX_DURATION_MINUTES,
    TIMESTAMP_COL,
)

RECOMMENDATIONS: Dict[str, str] = {
    "frozen_sensor": (
        "Sensor Fault: Frozen/stuck probe detected while RUNNING — inspect sensor "
        "wiring, transmitter, or replace probe. ($0.00 physical energy waste)"
    ),
    "comm_dropout": (
        "Telemetry Dropout: Prolonged communication gap detected — inspect PLC/gateway "
        "network link and edge buffer. ($0.00 physical energy waste)"
    ),
    "state_power_violation": (
        "State/Control Fault: Unexpected power draw during OFF/STANDBY regime — inspect "
        "contactor relay, VFD enable signal, or control logic."
    ),
    "sudden_power_surge": (
        "Sudden Power Surge: Abrupt excess power draw without corresponding workload "
        "increase — inspect motor load, mechanical binding, or voltage spike."
    ),
    "gradual_degradation": (
        "Gradual Efficiency Degradation: Progressive multi-day power-to-output drift — "
        "probable heat exchanger fouling, filter clogging, or seal wear; schedule "
        "preventive maintenance."
    ),
}

SENSOR_GLITCH_CAUSES = ("frozen_sensor", "comm_dropout")
PHYSICAL_FAULT_CAUSES = (
    "state_power_violation",
    "sudden_power_surge",
    "gradual_degradation",
)


def _classify_ml_power_incident(
    scored_df: pd.DataFrame,
    seg: pd.DataFrame,
    start_time: pd.Timestamp,
    duration_minutes: int,
) -> str:
    """Distinguish sudden power surges from gradual efficiency degradation."""
    if duration_minutes > SURGE_MAX_DURATION_MINUTES:
        return "gradual_degradation"

    # Inspect causal pre-onset behavior in the preceding 30 minutes
    ts = pd.to_datetime(scored_df[TIMESTAMP_COL], utc=True)
    pre_window = scored_df[
        (ts >= start_time - pd.Timedelta(minutes=30))
        & (ts < start_time)
    ]

    onset_z_jump: Optional[float] = None
    if not pre_window.empty and "residual_z" in scored_df.columns and "residual_z" in seg.columns:
        pre_running = (
            pre_window[pre_window[STATE_COL] == "RUNNING"]
            if STATE_COL in pre_window.columns
            else pre_window
        )
        pre_z = pd.to_numeric(pre_running["residual_z"], errors="coerce").dropna()
        seg_z = pd.to_numeric(seg["residual_z"], errors="coerce").dropna()
        if len(pre_z) >= 3 and not seg_z.empty:
            onset_z_jump = float(seg_z.iloc[: min(5, len(seg_z))].mean() - pre_z.iloc[-10:].mean())

    mean_pct_delta = 0.0
    if "pwr_workload_ratio_pct_delta_6h_24h" in seg.columns:
        pct_vals = pd.to_numeric(
            seg["pwr_workload_ratio_pct_delta_6h_24h"], errors="coerce"
        ).dropna()
        if not pct_vals.empty:
            mean_pct_delta = float(pct_vals.mean())

    mean_z = 0.0
    if "residual_z" in seg.columns:
        z_vals = pd.to_numeric(seg["residual_z"], errors="coerce").dropna()
        if not z_vals.empty:
            mean_z = float(z_vals.mean())

    # Gradual degradation either creeps gently across threshold or resumes after standby
    if onset_z_jump is not None and onset_z_jump < 4.0 and (
        mean_pct_delta > 0.015 or mean_z < 8.0
    ):
        return "gradual_degradation"
    if onset_z_jump is None and mean_pct_delta > 0.025:
        return "gradual_degradation"

    return "sudden_power_surge"


def classify_incident_root_cause(
    scored_df: pd.DataFrame,
    seg: pd.DataFrame,
    trigger_type: str,
    start_time: pd.Timestamp,
    duration_minutes: int,
) -> Tuple[str, bool, str]:
    """Classify an incident deterministically by priority into root cause & advice."""
    frozen_majority = (
        "is_frozen_sensor" in seg.columns
        and not seg.empty
        and float(pd.to_numeric(seg["is_frozen_sensor"], errors="coerce").fillna(0).mean()) > 0.5
    )
    missing_majority = (
        "is_missing" in seg.columns
        and not seg.empty
        and float(pd.to_numeric(seg["is_missing"], errors="coerce").fillna(0).mean()) > 0.5
    )

    # Priority 1: Frozen/Stuck Sensor
    if trigger_type == "frozen_sensor" or frozen_majority:
        code = "frozen_sensor"
        return code, False, RECOMMENDATIONS[code]

    # Priority 2: Communication Dropout
    if trigger_type == "comm_dropout" or missing_majority:
        code = "comm_dropout"
        return code, False, RECOMMENDATIONS[code]

    # Priority 3: Operating State Power Violation
    if trigger_type == "state_power_violation":
        code = "state_power_violation"
        return code, True, RECOMMENDATIONS[code]

    # Priority 4: ML Power Residual (Surge vs Gradual Degradation)
    code = _classify_ml_power_incident(scored_df, seg, start_time, duration_minutes)
    return code, True, RECOMMENDATIONS[code]


def compute_interval_excess_energy(
    seg: pd.DataFrame,
    tariff_usd_per_kwh: float = ELECTRICITY_COST_PER_KWH,
    expected_col: str = "expected_power_kw",
) -> Tuple[float, float]:
    """Integrate positive excess power over 1-minute steps inside an incident."""
    if seg.empty or "power_kw" not in seg.columns or expected_col not in seg.columns:
        return 0.0, 0.0

    actual = pd.to_numeric(seg["power_kw"], errors="coerce").to_numpy(dtype=float)
    expected = pd.to_numeric(seg[expected_col], errors="coerce").to_numpy(dtype=float)

    valid = (~np.isnan(actual)) & (~np.isnan(expected))
    if not valid.any():
        return 0.0, 0.0

    excess_kw = np.maximum(0.0, actual[valid] - expected[valid])
    excess_kwh = float(np.sum(excess_kw) * (1.0 / 60.0))
    waste_cost_usd = round(excess_kwh * float(tariff_usd_per_kwh), 4)
    return round(excess_kwh, 4), waste_cost_usd


def enrich_incidents_with_diagnostics(
    scored_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
    tariff_usd_per_kwh: float = ELECTRICITY_COST_PER_KWH,
) -> List[Dict[str, Any]]:
    """Enrich confirmed incidents with preventable energy waste and root-cause advice."""
    if incidents_df.empty:
        return []

    work_df = scored_df.copy()
    work_df[TIMESTAMP_COL] = pd.to_datetime(work_df[TIMESTAMP_COL], utc=True)

    enriched: List[Dict[str, Any]] = []
    for _, row in incidents_df.iterrows():
        s_ts = pd.Timestamp(row["start_time"])
        if s_ts.tzinfo is None:
            s_ts = s_ts.tz_localize("UTC")
        e_ts = pd.Timestamp(row["end_time"])
        if e_ts.tzinfo is None:
            e_ts = e_ts.tz_localize("UTC")

        trigger_type = str(row["trigger_type"])
        duration_minutes = int(row["duration_minutes"])

        seg = work_df[(work_df[TIMESTAMP_COL] >= s_ts) & (work_df[TIMESTAMP_COL] <= e_ts)]
        root_cause_code, is_physical, recommendation = classify_incident_root_cause(
            scored_df=work_df,
            seg=seg,
            trigger_type=trigger_type,
            start_time=s_ts,
            duration_minutes=duration_minutes,
        )

        if is_physical:
            excess_kwh, waste_cost_usd = compute_interval_excess_energy(
                seg=seg,
                tariff_usd_per_kwh=tariff_usd_per_kwh,
                expected_col="expected_power_kw",
            )
        else:
            # Sensor/telemetry glitches do not represent physical power waste
            excess_kwh = 0.0
            waste_cost_usd = 0.0

        enriched.append(
            {
                "asset_id": str(row["asset_id"]),
                "start_time": s_ts.isoformat(),
                "end_time": e_ts.isoformat(),
                "duration_minutes": duration_minutes,
                "trigger_type": trigger_type,
                "detection_source": str(row.get("detection_source", "unknown")),
                "root_cause_code": root_cause_code,
                "is_physical_fault": bool(is_physical),
                "excess_kwh": float(excess_kwh),
                "waste_cost_usd": float(waste_cost_usd),
                "max_residual_kw": float(row.get("max_residual_kw", 0.0)),
                "mean_residual_kw": float(row.get("mean_residual_kw", 0.0)),
                "recommendation": recommendation,
            }
        )

    return enriched


def summarize_audit(
    scored_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
    asset_id: Optional[str] = None,
    tariff_usd_per_kwh: float = ELECTRICITY_COST_PER_KWH,
) -> Dict[str, Any]:
    """Aggregate enriched incidents into an asset-level energy & root-cause audit."""
    resolved_asset = asset_id
    if resolved_asset is None:
        if ASSET_ID_COL in scored_df.columns and scored_df[ASSET_ID_COL].notna().any():
            resolved_asset = str(scored_df[ASSET_ID_COL].dropna().iloc[0])
        elif not incidents_df.empty and ASSET_ID_COL in incidents_df.columns:
            resolved_asset = str(incidents_df[ASSET_ID_COL].iloc[0])
        else:
            resolved_asset = "unknown_asset"

    enriched = enrich_incidents_with_diagnostics(
        scored_df=scored_df,
        incidents_df=incidents_df,
        tariff_usd_per_kwh=tariff_usd_per_kwh,
    )

    physical_count = sum(1 for item in enriched if item["is_physical_fault"])
    glitch_count = len(enriched) - physical_count
    total_kwh = round(sum(item["excess_kwh"] for item in enriched), 4)
    total_usd = round(sum(item["waste_cost_usd"] for item in enriched), 4)

    breakdown: Dict[str, Dict[str, Any]] = {}
    for item in enriched:
        code = item["root_cause_code"]
        if code not in breakdown:
            breakdown[code] = {
                "count": 0,
                "is_physical_fault": item["is_physical_fault"],
                "excess_kwh": 0.0,
                "waste_cost_usd": 0.0,
            }
        breakdown[code]["count"] += 1
        breakdown[code]["excess_kwh"] = round(
            breakdown[code]["excess_kwh"] + item["excess_kwh"], 4
        )
        breakdown[code]["waste_cost_usd"] = round(
            breakdown[code]["waste_cost_usd"] + item["waste_cost_usd"], 4
        )

    return {
        "asset_id": resolved_asset,
        "tariff_usd_per_kwh": float(tariff_usd_per_kwh),
        "total_incidents": len(enriched),
        "physical_fault_count": physical_count,
        "sensor_glitch_count": glitch_count,
        "total_excess_kwh": total_kwh,
        "total_waste_cost_usd": total_usd,
        "breakdown_by_root_cause": breakdown,
        "incidents": enriched,
    }
