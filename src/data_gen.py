"""Reproducible synthetic telemetry generator for heterogeneous industrial IoT assets.

Generates 21 days of 1-minute interval telemetry (30,240 timestamps per asset)
across chiller_01, compressor_01, and pump_01 with realistic operating regimes,
non-linear asset physics, time splits (train/val/test), and labeled faults/glitches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ASSET_CONFIGS,
    ASSET_ID_COL,
    ASSET_IDS,
    AssetConfig,
    FREQ_STR,
    MINUTES_PER_DAY,
    RANDOM_SEED,
    SPLIT_BOUNDARIES,
    SPLIT_COL,
    START_TIMESTAMP,
    STATE_COL,
    TIMESTAMP_COL,
    TOTAL_TIMESTAMPS,
)


@dataclass
class IncidentRecord:
    """Metadata record for an injected fault or data glitch episode."""

    asset_id: str
    split: str
    incident_id: str
    fault_type: str
    is_fault: bool
    start_timestamp: pd.Timestamp
    end_timestamp: pd.Timestamp
    duration_minutes: int
    details: str


def _assign_split(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Assign 'train', 'val', or 'test' split labels from configured boundaries."""
    splits = np.empty(len(timestamps), dtype=object)
    for split_name, (start_ts, end_ts) in SPLIT_BOUNDARIES.items():
        mask = (timestamps >= start_ts) & (timestamps < end_ts)
        splits[mask] = split_name
    return splits


def _generate_regime_schedule(
    timestamps: pd.DatetimeIndex,
    asset_id: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate realistic RUNNING, STANDBY, and OFF operating regime sequences.

    Simulates active production shifts, standby idling between shifts, and
    scheduled maintenance / overnight shutdowns while ensuring every split has
    all three regimes and long continuous RUNNING windows for fault injection.
    """
    n = len(timestamps)
    states = np.full(n, "RUNNING", dtype=object)

    # Asset-specific daily shift archetypes (minute-of-day windows)
    for day_idx in range(n // MINUTES_PER_DAY):
        day_start = day_idx * MINUTES_PER_DAY
        day_of_week = day_idx % 7  # 0..4 weekday, 5..6 weekend

        # Small jitter so transitions aren't identical every single day
        jitter_a = int(rng.integers(-20, 21))
        jitter_b = int(rng.integers(-20, 21))

        if asset_id == "chiller_01":
            # Central chiller runs long cooling shifts; brief early-morning standby;
            # scheduled OFF maintenance on day 3, day 6, day 12, day 18.
            if day_of_week == 6 or day_idx in (3, 12, 18):
                off_start = max(0, 60 + jitter_a)
                off_end = off_start + int(rng.integers(180, 300))
                states[day_start + off_start : day_start + off_end] = "OFF"
                # Standby warm-up after shutdown
                sb_end = off_end + int(rng.integers(45, 90))
                states[day_start + off_end : day_start + sb_end] = "STANDBY"
            else:
                sb_start = max(0, 120 + jitter_a)
                sb_end = sb_start + int(rng.integers(60, 120))
                states[day_start + sb_start : day_start + sb_end] = "STANDBY"
                if day_idx % 4 == 1:
                    off_s = max(0, 1300 + jitter_b)
                    off_e = min(MINUTES_PER_DAY, off_s + int(rng.integers(75, 110)))
                    states[day_start + off_s : day_start + off_e] = "OFF"

        elif asset_id == "compressor_01":
            # Air compressor follows production shifts with overnight OFF/STANDBY
            night_off_start = max(0, 30 + jitter_a)
            night_off_end = night_off_start + int(rng.integers(150, 240))
            states[day_start + night_off_start : day_start + night_off_end] = "OFF"

            # Pre-shift standby pressurization
            sb1_end = night_off_end + int(rng.integers(45, 75))
            states[day_start + night_off_end : day_start + sb1_end] = "STANDBY"

            # Mid-day shift changeover standby
            sb2_start = 780 + jitter_b
            sb2_end = sb2_start + int(rng.integers(35, 65))
            states[day_start + sb2_start : day_start + sb2_end] = "STANDBY"

            if day_of_week == 5:
                # Weekend afternoon scheduled shutdown
                wk_s = 960
                wk_e = 1260
                states[day_start + wk_s : day_start + wk_e] = "OFF"

        else:  # pump_01
            # Circulation pump runs high duty cycle with periodic standby and planned OFF
            if day_idx % 2 == 0:
                sb_start = max(0, 180 + jitter_a)
                sb_end = sb_start + int(rng.integers(60, 110))
                states[day_start + sb_start : day_start + sb_end] = "STANDBY"
            if day_idx % 3 == 0:
                off_start = max(0, 60 + jitter_b)
                off_end = off_start + int(rng.integers(120, 200))
                states[day_start + off_start : day_start + off_end] = "OFF"
            # Evening low-demand standby
            ev_s = 1260 + jitter_a
            ev_e = min(MINUTES_PER_DAY, ev_s + int(rng.integers(45, 90)))
            if ev_e > ev_s:
                states[day_start + ev_s : day_start + ev_e] = "STANDBY"

    return states


def _smooth_ar1_signal(
    n: int,
    mean: float,
    amplitude: float,
    ar_coef: float,
    noise_std: float,
    timestamps: pd.DatetimeIndex,
    phase_hours: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a smooth diurnal + AR(1) industrial load trajectory."""
    hours = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    diurnal = amplitude * np.sin(2.0 * np.pi * (hours - phase_hours) / 24.0)

    ar = np.zeros(n, dtype=float)
    innovations = rng.normal(0.0, noise_std, size=n)
    for i in range(1, n):
        ar[i] = ar_coef * ar[i - 1] + innovations[i]

    return mean + diurnal + ar


def _simulate_asset_physics(
    cfg: AssetConfig,
    timestamps: pd.DatetimeIndex,
    states: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Simulate healthy sensor measurements and true expected power from asset physics."""
    n = len(timestamps)
    running_mask = states == "RUNNING"
    standby_mask = states == "STANDBY"
    off_mask = states == "OFF"

    data: Dict[str, np.ndarray] = {}
    expected_power = np.zeros(n, dtype=float)

    if cfg.asset_id == "chiller_01":
        # Smooth load factors
        flow_raw = _smooth_ar1_signal(
            n, mean=42.0, amplitude=9.0, ar_coef=0.985, noise_std=0.35,
            timestamps=timestamps, phase_hours=9.0, rng=rng,
        )
        flow_raw = np.clip(flow_raw, 24.0, 62.0)

        outlet_setpoint = _smooth_ar1_signal(
            n, mean=7.2, amplitude=0.6, ar_coef=0.97, noise_std=0.05,
            timestamps=timestamps, phase_hours=10.0, rng=rng,
        )
        delta_t_raw = _smooth_ar1_signal(
            n, mean=6.0, amplitude=1.4, ar_coef=0.98, noise_std=0.08,
            timestamps=timestamps, phase_hours=10.0, rng=rng,
        )
        delta_t_raw = np.clip(delta_t_raw, 3.5, 9.5)

        flow = np.zeros(n, dtype=float)
        outlet_temp = np.zeros(n, dtype=float)
        inlet_temp = np.zeros(n, dtype=float)

        # RUNNING
        flow[running_mask] = flow_raw[running_mask] + rng.normal(0.0, 0.25, running_mask.sum())
        outlet_temp[running_mask] = outlet_setpoint[running_mask] + rng.normal(
            0.0, 0.12, running_mask.sum()
        )
        inlet_temp[running_mask] = (
            outlet_temp[running_mask]
            + delta_t_raw[running_mask]
            + rng.normal(0.0, 0.14, running_mask.sum())
        )

        # Non-linear chiller physics: quadratic flow + flow*delta_t + delta_t^2
        q = flow[running_mask]
        dt = np.maximum(0.5, inlet_temp[running_mask] - outlet_temp[running_mask])
        expected_power[running_mask] = (
            14.0 + 0.85 * q + 0.028 * (q ** 2) + 0.32 * (q * dt) + 0.45 * (dt ** 2)
        )

        # STANDBY: minimal circulation loop
        flow[standby_mask] = np.clip(
            3.5 + rng.normal(0.0, 0.15, standby_mask.sum()), 0.5, 8.0
        )
        outlet_temp[standby_mask] = 14.5 + rng.normal(0.0, 0.20, standby_mask.sum())
        inlet_temp[standby_mask] = outlet_temp[standby_mask] + np.abs(
            rng.normal(0.6, 0.10, standby_mask.sum())
        )
        expected_power[standby_mask] = cfg.standby_power_kw

        # OFF: zero flow, ambient equilibration
        flow[off_mask] = 0.0
        outlet_temp[off_mask] = 22.5 + rng.normal(0.0, 0.15, off_mask.sum())
        inlet_temp[off_mask] = outlet_temp[off_mask] + rng.normal(0.0, 0.15, off_mask.sum())
        expected_power[off_mask] = cfg.off_power_kw

        power = expected_power.copy()
        power[running_mask] += rng.normal(0.0, 1.8, running_mask.sum())
        power[standby_mask] += rng.normal(0.0, 0.25, standby_mask.sum())
        power[off_mask] += np.abs(rng.normal(0.0, 0.02, off_mask.sum()))

        data["chilled_water_flow_lps"] = np.clip(flow, 0.0, 110.0)
        data["inlet_temp_c"] = np.clip(inlet_temp, 1.0, 42.0)
        data["outlet_temp_c"] = np.clip(outlet_temp, 0.0, 38.0)
        data["power_kw"] = np.clip(power, 0.0, 420.0)

    elif cfg.asset_id == "compressor_01":
        airflow_raw = _smooth_ar1_signal(
            n, mean=800.0, amplitude=220.0, ar_coef=0.985, noise_std=10.0,
            timestamps=timestamps, phase_hours=8.0, rng=rng,
        )
        airflow_raw = np.clip(airflow_raw, 420.0, 1220.0)

        pressure_raw = 7.0 + 0.0018 * (airflow_raw - 420.0) + rng.normal(0.0, 0.06, n)
        pressure_raw = np.clip(pressure_raw, 6.4, 9.6)

        airflow = np.zeros(n, dtype=float)
        pressure = np.zeros(n, dtype=float)
        motor_temp = np.zeros(n, dtype=float)

        airflow[running_mask] = airflow_raw[running_mask] + rng.normal(
            0.0, 6.0, running_mask.sum()
        )
        pressure[running_mask] = pressure_raw[running_mask] + rng.normal(
            0.0, 0.07, running_mask.sum()
        )
        motor_temp[running_mask] = (
            58.0
            + 0.022 * airflow[running_mask]
            + 1.1 * pressure[running_mask]
            + rng.normal(0.0, 0.45, running_mask.sum())
        )

        # Non-linear compressor physics: quadratic airflow + airflow*pressure + pressure^2
        f = airflow[running_mask]
        p = pressure[running_mask]
        expected_power[running_mask] = (
            12.0 + 0.045 * f + 0.000035 * (f ** 2) + 0.011 * (f * p) + 0.55 * (p ** 2)
        )

        # STANDBY: unloaded idle
        airflow[standby_mask] = np.clip(
            45.0 + rng.normal(0.0, 2.5, standby_mask.sum()), 5.0, 90.0
        )
        pressure[standby_mask] = np.clip(
            2.2 + rng.normal(0.0, 0.08, standby_mask.sum()), 0.5, 4.0
        )
        motor_temp[standby_mask] = 44.0 + rng.normal(0.0, 0.40, standby_mask.sum())
        expected_power[standby_mask] = cfg.standby_power_kw

        # OFF
        airflow[off_mask] = 0.0
        pressure[off_mask] = 0.0
        motor_temp[off_mask] = 24.0 + rng.normal(0.0, 0.25, off_mask.sum())
        expected_power[off_mask] = cfg.off_power_kw

        power = expected_power.copy()
        power[running_mask] += rng.normal(0.0, 1.6, running_mask.sum())
        power[standby_mask] += rng.normal(0.0, 0.20, standby_mask.sum())
        power[off_mask] += np.abs(rng.normal(0.0, 0.02, off_mask.sum()))

        data["airflow_cfm"] = np.clip(airflow, 0.0, 2200.0)
        data["discharge_pressure_bar"] = np.clip(pressure, 0.0, 16.0)
        data["motor_temp_c"] = np.clip(motor_temp, 10.0, 145.0)
        data["power_kw"] = np.clip(power, 0.0, 380.0)

    elif cfg.asset_id == "pump_01":
        flow_raw = _smooth_ar1_signal(
            n, mean=1100.0, amplitude=280.0, ar_coef=0.985, noise_std=12.0,
            timestamps=timestamps, phase_hours=8.5, rng=rng,
        )
        flow_raw = np.clip(flow_raw, 600.0, 1620.0)
        dp_raw = 2.2 + 0.0024 * flow_raw + rng.normal(0.0, 0.05, n)
        dp_raw = np.clip(dp_raw, 2.5, 6.8)

        flow_lpm = np.zeros(n, dtype=float)
        dp = np.zeros(n, dtype=float)
        vibration = np.zeros(n, dtype=float)

        flow_lpm[running_mask] = flow_raw[running_mask] + rng.normal(
            0.0, 7.5, running_mask.sum()
        )
        dp[running_mask] = dp_raw[running_mask] + rng.normal(0.0, 0.05, running_mask.sum())
        vibration[running_mask] = np.clip(
            1.1 + 0.0012 * flow_lpm[running_mask] + 0.14 * dp[running_mask]
            + rng.normal(0.0, 0.09, running_mask.sum()),
            0.5,
            8.0,
        )

        # Non-linear pump physics: quadratic flow + flow*diff_pressure + diff_pressure^2
        v = flow_lpm[running_mask]
        d = dp[running_mask]
        expected_power[running_mask] = (
            2.5 + 0.008 * v + 0.000006 * (v ** 2) + 0.0045 * (v * d) + 0.28 * (d ** 2)
        )

        # STANDBY
        flow_lpm[standby_mask] = np.clip(
            65.0 + rng.normal(0.0, 3.0, standby_mask.sum()), 10.0, 120.0
        )
        dp[standby_mask] = np.clip(
            0.55 + rng.normal(0.0, 0.04, standby_mask.sum()), 0.1, 1.5
        )
        vibration[standby_mask] = np.clip(
            0.35 + rng.normal(0.0, 0.04, standby_mask.sum()), 0.05, 1.0
        )
        expected_power[standby_mask] = cfg.standby_power_kw

        # OFF
        flow_lpm[off_mask] = 0.0
        dp[off_mask] = 0.0
        vibration[off_mask] = np.clip(np.abs(rng.normal(0.02, 0.01, off_mask.sum())), 0.0, 0.1)
        expected_power[off_mask] = cfg.off_power_kw

        power = expected_power.copy()
        power[running_mask] += rng.normal(0.0, 0.55, running_mask.sum())
        power[standby_mask] += rng.normal(0.0, 0.10, standby_mask.sum())
        power[off_mask] += np.abs(rng.normal(0.0, 0.01, off_mask.sum()))

        data["flow_rate_lpm"] = np.clip(flow_lpm, 0.0, 2800.0)
        data["diff_pressure_bar"] = np.clip(dp, 0.0, 14.0)
        data["vibration_mms"] = np.clip(vibration, 0.0, 30.0)
        data["power_kw"] = np.clip(power, 0.0, 140.0)

    else:
        raise ValueError(f"Unknown asset_id: {cfg.asset_id}")

    df = pd.DataFrame(data)
    for col in cfg.sensor_cols:
        df[col] = df[col].round(4)
    expected_power = np.round(expected_power, 4)
    return df, expected_power


def _find_contiguous_window(
    eligible_mask: np.ndarray,
    occupied_mask: np.ndarray,
    duration: int,
    rng: np.random.Generator,
    buffer: int = 10,
) -> int:
    """Find a deterministic random start index for a contiguous eligible & unoccupied window."""
    avail = eligible_mask & (~occupied_mask)
    total_len = duration + 2 * buffer
    n = len(avail)
    candidates: List[int] = []

    run = 0
    for idx in range(n):
        if avail[idx]:
            run += 1
        else:
            run = 0
        if run >= total_len:
            candidates.append(idx - total_len + 1 + buffer)

    if not candidates:
        raise RuntimeError(
            f"Unable to locate contiguous window of duration={duration} (buffer={buffer})."
        )
    # Stride selection slightly for variety while remaining 100% deterministic
    chosen_idx = int(rng.integers(0, len(candidates)))
    return candidates[chosen_idx]


def _pick_outlier_value(col: str, cfg: AssetConfig, rng: np.random.Generator) -> float:
    """Return a physically impossible spike value for a given sensor column."""
    lo, hi = cfg.physical_bounds[col]
    if col == "outlet_temp_c":
        return 450.0
    if col == "power_kw":
        return -35.0 if rng.random() < 0.6 else float(round(hi + 420.0, 2))
    if rng.random() < 0.5:
        return float(round(lo - rng.uniform(15.0, 40.0), 2))
    return float(round(hi + rng.uniform(80.0, 250.0), 2))


def _inject_faults_and_glitches(
    df: pd.DataFrame,
    cfg: AssetConfig,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, List[IncidentRecord]]:
    """Inject split-appropriate faults and glitches without overlap."""
    df = df.copy()
    n = len(df)
    splits = df[SPLIT_COL].to_numpy()
    states = df[STATE_COL].to_numpy()
    timestamps = pd.DatetimeIndex(df[TIMESTAMP_COL])

    occupied = np.zeros(n, dtype=bool)
    drop_mask = np.zeros(n, dtype=bool)
    incidents: List[IncidentRecord] = []

    def record_incident(
        split_name: str,
        inc_id: str,
        fault_type: str,
        is_fault: bool,
        start_idx: int,
        end_idx: int,
        details: str,
    ) -> None:
        incidents.append(
            IncidentRecord(
                asset_id=cfg.asset_id,
                split=split_name,
                incident_id=inc_id,
                fault_type=fault_type,
                is_fault=is_fault,
                start_timestamp=timestamps[start_idx],
                end_timestamp=timestamps[end_idx - 1],
                duration_minutes=end_idx - start_idx,
                details=details,
            )
        )

    # ------------------------------------------------------------------
    # 1. Gradual Degradation (Val & Test ONLY; multi-day 5%-30% power drift)
    # ------------------------------------------------------------------
    for split_name, min_days, max_days, end_pct_range, inc_num in [
        ("val", 2.5, 2.9, (0.20, 0.26), 1),
        ("test", 3.0, 3.8, (0.24, 0.30), 1),
    ]:
        dur = int(round(rng.uniform(min_days, max_days) * MINUTES_PER_DAY))
        split_mask = splits == split_name
        start_idx = _find_contiguous_window(split_mask, occupied, dur, rng, buffer=60)
        end_idx = start_idx + dur
        # Reserve only a sub-window? No, gradual degradation spans multiple days,
        # and other faults in val/test sit outside this degradation window so labels stay clean.
        occupied[start_idx:end_idx] = True

        inc_id = f"{cfg.asset_id}_{split_name}_degradation_{inc_num:02d}"
        start_pct = 0.0
        end_pct = float(rng.uniform(*end_pct_range))
        progress = np.linspace(0.0, 1.0, dur)
        # Curved fouling/wear ramp starting gradually from 0% at onset to 20-30%
        mult = 1.0 + start_pct + (end_pct - start_pct) * (progress ** 1.35)

        seg_running = states[start_idx:end_idx] == "RUNNING"
        pwr = df.loc[start_idx : end_idx - 1, "power_kw"].to_numpy()
        pwr_mod = np.where(seg_running, pwr * mult, pwr)
        df.loc[start_idx : end_idx - 1, "power_kw"] = np.round(pwr_mod, 4)
        df.loc[start_idx : end_idx - 1, "is_fault"] = True
        df.loc[start_idx : end_idx - 1, "fault_type"] = "gradual_degradation"
        df.loc[start_idx : end_idx - 1, "incident_id"] = inc_id

        record_incident(
            split_name, inc_id, "gradual_degradation", True, start_idx, end_idx,
            f"Curved power drift +{start_pct*100:.1f}% -> +{end_pct*100:.1f}%",
        )

    # ------------------------------------------------------------------
    # 2. Frozen Sensor (Val & Test ONLY; 45-120 min while RUNNING)
    # ------------------------------------------------------------------
    frozen_specs = [
        ("val", int(rng.integers(50, 91)), 1),
        ("test", int(rng.integers(60, 121)), 1),
        ("test", int(rng.integers(45, 85)), 2),
    ]
    for idx_spec, (split_name, dur, inc_num) in enumerate(frozen_specs):
        eligible = (splits == split_name) & (states == "RUNNING")
        # Need index >= 1 so we freeze to previous minute's exact reading
        eligible[0] = False
        start_idx = _find_contiguous_window(eligible, occupied, dur, rng, buffer=15)
        end_idx = start_idx + dur
        occupied[start_idx:end_idx] = True

        sensor = cfg.primary_frozen_sensors[idx_spec % len(cfg.primary_frozen_sensors)]
        frozen_val = float(df.loc[start_idx - 1, sensor])
        df.loc[start_idx : end_idx - 1, sensor] = frozen_val

        inc_id = f"{cfg.asset_id}_{split_name}_frozen_{inc_num:02d}"
        df.loc[start_idx : end_idx - 1, "is_fault"] = True
        df.loc[start_idx : end_idx - 1, "fault_type"] = "frozen_sensor"
        df.loc[start_idx : end_idx - 1, "incident_id"] = inc_id

        record_incident(
            split_name, inc_id, "frozen_sensor", True, start_idx, end_idx,
            f"Sensor {sensor} frozen at {frozen_val}",
        )

    # ------------------------------------------------------------------
    # 3. Power Surge (Val & Test ONLY; 20-60 min, +25-45% power while RUNNING)
    # ------------------------------------------------------------------
    surge_specs = [
        ("val", int(rng.integers(25, 56)), 1),
        ("val", int(rng.integers(20, 46)), 2),
        ("test", int(rng.integers(25, 61)), 1),
        ("test", int(rng.integers(20, 51)), 2),
    ]
    for split_name, dur, inc_num in surge_specs:
        eligible = (splits == split_name) & (states == "RUNNING")
        start_idx = _find_contiguous_window(eligible, occupied, dur, rng, buffer=15)
        end_idx = start_idx + dur
        occupied[start_idx:end_idx] = True

        surge_pct = float(rng.uniform(0.25, 0.45))
        pwr = df.loc[start_idx : end_idx - 1, "power_kw"].to_numpy()
        df.loc[start_idx : end_idx - 1, "power_kw"] = np.round(pwr * (1.0 + surge_pct), 4)

        inc_id = f"{cfg.asset_id}_{split_name}_surge_{inc_num:02d}"
        df.loc[start_idx : end_idx - 1, "is_fault"] = True
        df.loc[start_idx : end_idx - 1, "fault_type"] = "power_surge"
        df.loc[start_idx : end_idx - 1, "incident_id"] = inc_id

        record_incident(
            split_name, inc_id, "power_surge", True, start_idx, end_idx,
            f"Abrupt +{surge_pct*100:.1f}% power surge without workload increase",
        )

    # ------------------------------------------------------------------
    # 4. Harmless Flicker (1-min isolated power blip, is_fault = False)
    # ------------------------------------------------------------------
    flicker_counts = {"train": 2, "val": 2, "test": 3}
    for split_name, count in flicker_counts.items():
        eligible = (splits == split_name) & (states == "RUNNING")
        for inc_num in range(1, count + 1):
            start_idx = _find_contiguous_window(eligible, occupied, 1, rng, buffer=20)
            end_idx = start_idx + 1
            occupied[max(0, start_idx - 5) : min(n, end_idx + 5)] = True

            blip_pct = float(rng.uniform(0.22, 0.38))
            df.loc[start_idx, "power_kw"] = round(
                float(df.loc[start_idx, "power_kw"]) * (1.0 + blip_pct), 4
            )
            inc_id = f"{cfg.asset_id}_{split_name}_flicker_{inc_num:02d}"
            df.loc[start_idx, "is_fault"] = False
            df.loc[start_idx, "fault_type"] = "harmless_flicker"
            df.loc[start_idx, "incident_id"] = inc_id

            record_incident(
                split_name, inc_id, "harmless_flicker", False, start_idx, end_idx,
                f"1-min power blip +{blip_pct*100:.1f}% (is_fault=False)",
            )

    # ------------------------------------------------------------------
    # 5. Outlier Glitches (single-point impossible values, is_fault = False)
    # ------------------------------------------------------------------
    outlier_counts = {"train": 2, "val": 3, "test": 3}
    for split_name, count in outlier_counts.items():
        eligible = splits == split_name
        for inc_num in range(1, count + 1):
            start_idx = _find_contiguous_window(eligible, occupied, 1, rng, buffer=15)
            end_idx = start_idx + 1
            occupied[start_idx:end_idx] = True

            # Ensure iconic examples appear in chiller_01 / across assets
            if cfg.asset_id == "chiller_01" and split_name == "val" and inc_num == 1:
                col = "outlet_temp_c"
                val = 450.0
            elif inc_num == 2:
                col = "power_kw"
                val = -35.0
            else:
                col = str(rng.choice(cfg.sensor_cols))
                val = _pick_outlier_value(col, cfg, rng)

            df.loc[start_idx, col] = val
            inc_id = f"{cfg.asset_id}_{split_name}_outlier_{inc_num:02d}"
            df.loc[start_idx, "is_fault"] = False
            df.loc[start_idx, "fault_type"] = "outlier"
            df.loc[start_idx, "incident_id"] = inc_id

            record_incident(
                split_name, inc_id, "outlier", False, start_idx, end_idx,
                f"Impossible spike {col}={val} (is_fault=False)",
            )

    # ------------------------------------------------------------------
    # 6. Dropout Glitches (5-25 min dropped communication rows, is_fault = False)
    # ------------------------------------------------------------------
    dropout_specs = [
        ("train", int(rng.integers(5, 13)), 1),
        ("train", int(rng.integers(5, 11)), 2),
        ("val", int(rng.integers(8, 26)), 1),
        ("val", int(rng.integers(6, 20)), 2),
        ("test", int(rng.integers(10, 26)), 1),
        ("test", int(rng.integers(8, 22)), 2),
    ]
    for split_name, dur, inc_num in dropout_specs:
        eligible = splits == split_name
        start_idx = _find_contiguous_window(eligible, occupied, dur, rng, buffer=15)
        end_idx = start_idx + dur
        occupied[start_idx:end_idx] = True
        drop_mask[start_idx:end_idx] = True

        inc_id = f"{cfg.asset_id}_{split_name}_dropout_{inc_num:02d}"
        record_incident(
            split_name, inc_id, "dropout", False, start_idx, end_idx,
            f"Dropped {dur} communication rows ({timestamps[start_idx]} -> {timestamps[end_idx-1]})",
        )

    # Remove dropped communication rows from raw telemetry
    raw_df = df.loc[~drop_mask].reset_index(drop=True)
    return raw_df, incidents


def generate_asset_telemetry(
    asset_id: str,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, List[IncidentRecord]]:
    """Generate 21 days of raw telemetry and incident records for a single asset."""
    if asset_id not in ASSET_CONFIGS:
        raise KeyError(f"Unsupported asset_id '{asset_id}'. Expected one of {ASSET_IDS}.")

    cfg = ASSET_CONFIGS[asset_id]
    timestamps = pd.date_range(
        start=START_TIMESTAMP,
        periods=TOTAL_TIMESTAMPS,
        freq=FREQ_STR,
    )
    splits = _assign_split(timestamps)
    states = _generate_regime_schedule(timestamps, asset_id, rng)

    sensor_df, true_expected_power = _simulate_asset_physics(cfg, timestamps, states, rng)

    full_df = pd.DataFrame(
        {
            TIMESTAMP_COL: timestamps,
            ASSET_ID_COL: asset_id,
            STATE_COL: states,
            SPLIT_COL: splits,
        }
    )
    for col in cfg.sensor_cols:
        full_df[col] = sensor_df[col]

    # Evaluation-only ground-truth columns
    full_df["is_fault"] = False
    full_df["fault_type"] = "none"
    full_df["incident_id"] = "none"
    full_df["true_expected_power_kw"] = true_expected_power

    raw_df, incidents = _inject_faults_and_glitches(full_df, cfg, rng)
    return raw_df, incidents


def generate_all_assets(
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Generate reproducible telemetry for all configured assets using seed 42."""
    master_rng = np.random.default_rng(seed)
    child_rngs = master_rng.spawn(len(ASSET_IDS))

    datasets: Dict[str, pd.DataFrame] = {}
    all_incidents: List[Dict[str, object]] = []

    for asset_id, asset_rng in zip(ASSET_IDS, child_rngs):
        raw_df, incidents = generate_asset_telemetry(asset_id, asset_rng)
        datasets[asset_id] = raw_df
        for rec in incidents:
            all_incidents.append(
                {
                    "asset_id": rec.asset_id,
                    "split": rec.split,
                    "incident_id": rec.incident_id,
                    "fault_type": rec.fault_type,
                    "is_fault": rec.is_fault,
                    "start_timestamp": rec.start_timestamp,
                    "end_timestamp": rec.end_timestamp,
                    "duration_minutes": rec.duration_minutes,
                    "details": rec.details,
                }
            )

    incidents_df = pd.DataFrame(all_incidents)
    return datasets, incidents_df
