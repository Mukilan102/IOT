"""Leakage-free cleaning and causal feature engineering pipeline for train-serve parity.

Provides `transform_telemetry(df, asset_id)`, a deterministic, stateless
transformation that works identically on full historical DataFrames and small
rolling serving windows without using future observations or global statistics.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ASSET_CONFIGS,
    ASSET_ID_COL,
    ASSET_IDS,
    AssetConfig,
    FREQ_STR,
    FROZEN_MIN_PERIODS,
    FROZEN_MIN_RUN_MINUTES,
    FROZEN_ROLLING_WINDOW,
    GROUND_TRUTH_COLS,
    LONG_BASELINE_WINDOW_MIN,
    MAX_INTERPOLATION_GAP_MINUTES,
    SHORT_BASELINE_WINDOW_MIN,
    SPLIT_BOUNDARIES,
    SPLIT_COL,
    STATE_COL,
    TIMESTAMP_COL,
    WORKLOAD_EPSILON,
)


def _fill_short_gaps_only(
    series: pd.Series,
    missing_mask: pd.Series,
    max_gap: int = MAX_INTERPOLATION_GAP_MINUTES,
) -> pd.Series:
    """Forward-fill only contiguous missing runs of length <= max_gap.

    Gaps longer than `max_gap` minutes are never forward-filled or interpolated,
    avoiding synthetic fabrication across prolonged telemetry dropouts.
    """
    if not missing_mask.any():
        return series

    is_gap = series.isna()
    if not is_gap.any():
        return series

    # Identify contiguous NaN segments and compute each segment's total length
    block_ids = (is_gap != is_gap.shift(fill_value=False)).cumsum()
    block_lengths = is_gap.groupby(block_ids).transform("sum")

    eligible_to_fill = is_gap & (block_lengths <= max_gap)
    ffilled = series.ffill()
    return series.where(~eligible_to_fill, ffilled)


def _compute_frozen_run_length(
    values: pd.Series,
    is_running: pd.Series,
) -> pd.Series:
    """Causally count consecutive identical non-NaN readings while RUNNING."""
    vals = values.to_numpy(dtype=float)
    running = is_running.to_numpy(dtype=bool)
    n = len(vals)
    run_lengths = np.zeros(n, dtype=np.int32)

    for i in range(n):
        if not running[i] or np.isnan(vals[i]):
            run_lengths[i] = 0
        elif i > 0 and running[i - 1] and not np.isnan(vals[i - 1]) and vals[i] == vals[i - 1]:
            run_lengths[i] = run_lengths[i - 1] + 1
        else:
            run_lengths[i] = 1

    return pd.Series(run_lengths, index=values.index, dtype="int32")


def _engineer_asset_physics_features(
    df: pd.DataFrame,
    cfg: AssetConfig,
) -> pd.DataFrame:
    """Add asset-specific non-linear physics features from cleaned sensors."""
    out = df.copy()

    if cfg.asset_type == "chiller":
        flow = out["chilled_water_flow_lps"]
        delta_t = out["inlet_temp_c"] - out["outlet_temp_c"]
        out["delta_t_c"] = delta_t
        out["chilled_water_flow_lps_sq"] = flow ** 2
        out["flow_x_delta_t"] = flow * delta_t
        out["delta_t_c_sq"] = delta_t ** 2

    elif cfg.asset_type == "compressor":
        airflow = out["airflow_cfm"]
        pressure = out["discharge_pressure_bar"]
        out["airflow_cfm_sq"] = airflow ** 2
        out["airflow_x_pressure"] = airflow * pressure
        out["discharge_pressure_bar_sq"] = pressure ** 2

    elif cfg.asset_type == "pump":
        flow = out["flow_rate_lpm"]
        dp = out["diff_pressure_bar"]
        out["flow_rate_lpm_sq"] = flow ** 2
        out["flow_x_diff_pressure"] = flow * dp
        out["diff_pressure_bar_sq"] = dp ** 2

    else:
        raise ValueError(f"Unsupported asset_type: {cfg.asset_type}")

    return out


def get_feature_columns(asset_id: str) -> List[str]:
    """Return ordered model input feature names for `asset_id` (excludes targets/IDs)."""
    if asset_id not in ASSET_CONFIGS:
        raise KeyError(f"Unsupported asset_id '{asset_id}'. Expected one of {ASSET_IDS}.")

    cfg = ASSET_CONFIGS[asset_id]
    cols: List[str] = [
        *cfg.sensor_cols,
        "is_running",
        "is_standby",
        "is_off",
        "hour_sin",
        "hour_cos",
        "is_missing",
        "is_outlier",
        "is_frozen_sensor",
        "max_frozen_run_length",
    ]

    for sensor in cfg.primary_frozen_sensors:
        cols.append(f"{sensor}_roll_std_10m")
        cols.append(f"{sensor}_frozen_run_length")

    if cfg.asset_type == "chiller":
        cols.extend([
            "delta_t_c",
            "chilled_water_flow_lps_sq",
            "flow_x_delta_t",
            "delta_t_c_sq",
        ])
    elif cfg.asset_type == "compressor":
        cols.extend([
            "airflow_cfm_sq",
            "airflow_x_pressure",
            "discharge_pressure_bar_sq",
        ])
    elif cfg.asset_type == "pump":
        cols.extend([
            "flow_rate_lpm_sq",
            "flow_x_diff_pressure",
            "diff_pressure_bar_sq",
        ])

    cols.extend([
        "power_to_workload_ratio",
        "pwr_workload_ratio_roll_15m",
        "pwr_workload_ratio_roll_6h",
        "pwr_workload_ratio_roll_24h",
        "pwr_workload_ratio_delta_15m_6h",
        "pwr_workload_ratio_delta_15m_24h",
        "pwr_workload_ratio_delta_6h_24h",
        "pwr_workload_ratio_pct_delta_6h_24h",
        "power_kw_roll_mean_15m",
        "power_kw_roll_std_15m",
        "power_kw_roll_mean_6h",
        "power_kw_roll_mean_24h",
        "power_kw_delta_6h_24h",
    ])

    return cols


def split_features_and_targets(
    transformed_df: pd.DataFrame,
    asset_id: str,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Separate model input features from ground-truth evaluation columns."""
    feature_cols = get_feature_columns(asset_id)
    missing_feats = [c for c in feature_cols if c not in transformed_df.columns]
    if missing_feats:
        raise ValueError(f"Transformed DataFrame missing expected features: {missing_feats}")

    # Safety assertion to guarantee zero ground-truth leakage
    leakage_cols = set(feature_cols).intersection(GROUND_TRUTH_COLS)
    if leakage_cols:
        raise AssertionError(f"Ground-truth columns leaked into features: {leakage_cols}")

    x_df = transformed_df[feature_cols].copy()
    gt_present = [c for c in GROUND_TRUTH_COLS if c in transformed_df.columns]
    y_df = transformed_df[gt_present].copy() if gt_present else None
    return x_df, y_df


def transform_telemetry(df: pd.DataFrame, asset_id: str) -> pd.DataFrame:
    """Clean telemetry and engineer strictly causal features for train-serve parity.

    Parameters
    ----------
    df : pd.DataFrame
        Raw telemetry rows for a single asset. Must include `timestamp`, `state`,
        and the asset's sensor columns from `src.config.ASSET_CONFIGS`. May include
        ground-truth columns (preserved untouched without ever entering features).
    asset_id : str
        Identifier of the asset (`chiller_01`, `compressor_01`, or `pump_01`).

    Returns
    -------
    pd.DataFrame
        Reindexed 1-minute telemetry with safe cleaning flags (`is_missing`,
        `is_outlier`, `is_frozen_sensor`), preserved frozen readings, and causal
        physics + rolling baseline features.
    """
    if asset_id not in ASSET_CONFIGS:
        raise KeyError(f"Unsupported asset_id '{asset_id}'. Expected one of {ASSET_IDS}.")

    cfg = ASSET_CONFIGS[asset_id]
    required_cols = [TIMESTAMP_COL, STATE_COL, *cfg.sensor_cols]
    missing_req = [c for c in required_cols if c not in df.columns]
    if missing_req:
        raise ValueError(f"Input DataFrame missing required columns: {missing_req}")

    if df.empty:
        empty_out = df.copy()
        for col in get_feature_columns(asset_id):
            if col not in empty_out.columns:
                empty_out[col] = pd.Series(dtype="float64")
        return empty_out

    work = df.copy()
    work[TIMESTAMP_COL] = pd.to_datetime(work[TIMESTAMP_COL], utc=True)
    work = work.sort_values(TIMESTAMP_COL).drop_duplicates(
        subset=[TIMESTAMP_COL], keep="last"
    )

    # 1. Explicit 1-minute reindexing & missing flag
    ts_min = work[TIMESTAMP_COL].iloc[0]
    ts_max = work[TIMESTAMP_COL].iloc[-1]
    full_index = pd.date_range(start=ts_min, end=ts_max, freq=FREQ_STR, tz="UTC")

    present_timestamps = set(work[TIMESTAMP_COL])
    work = work.set_index(TIMESTAMP_COL).reindex(full_index)
    work.index.name = TIMESTAMP_COL
    work = work.reset_index()

    is_missing_series = (~work[TIMESTAMP_COL].isin(present_timestamps)).astype("int8")
    work["is_missing"] = is_missing_series

    if ASSET_ID_COL not in work.columns:
        work[ASSET_ID_COL] = asset_id
    else:
        work[ASSET_ID_COL] = work[ASSET_ID_COL].fillna(asset_id)

    # 2. Safe short-gap filling ONLY for gaps <= 2 minutes (never fill > 2 min)
    missing_bool = work["is_missing"] == 1
    work[STATE_COL] = _fill_short_gaps_only(work[STATE_COL], missing_bool)
    for col in cfg.sensor_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        work[col] = _fill_short_gaps_only(work[col], missing_bool)

    # 3. Physically impossible value detection -> is_outlier = 1 & mask to NaN
    outlier_mask = pd.Series(False, index=work.index)
    for col in cfg.sensor_cols:
        lo, hi = cfg.physical_bounds[col]
        invalid = work[col].notna() & ((work[col] < lo) | (work[col] > hi))
        if invalid.any():
            outlier_mask = outlier_mask | invalid
            work.loc[invalid, col] = np.nan
    work["is_outlier"] = outlier_mask.astype("int8")

    # 4. Frozen sensor detection (preserve original readings)
    is_running = work[STATE_COL] == "RUNNING"
    frozen_flag = pd.Series(False, index=work.index)
    run_len_cols: List[str] = []

    for sensor in cfg.primary_frozen_sensors:
        # Evaluate rolling std only on RUNNING samples using strictly backward window
        running_vals = work[sensor].where(is_running)
        roll_std = running_vals.rolling(
            window=FROZEN_ROLLING_WINDOW,
            min_periods=FROZEN_MIN_PERIODS,
        ).std(ddof=0)
        run_len = _compute_frozen_run_length(work[sensor], is_running)

        std_col = f"{sensor}_roll_std_10m"
        len_col = f"{sensor}_frozen_run_length"
        work[std_col] = roll_std
        work[len_col] = run_len
        run_len_cols.append(len_col)

        sensor_frozen = is_running & (run_len >= FROZEN_MIN_RUN_MINUTES)
        frozen_flag = frozen_flag | sensor_frozen

    work["is_frozen_sensor"] = frozen_flag.astype("int8")
    work["max_frozen_run_length"] = work[run_len_cols].max(axis=1).astype("int32")

    # 5. Operating regime indicators & deterministic cyclical time features
    work["is_running"] = (work[STATE_COL] == "RUNNING").astype("int8")
    work["is_standby"] = (work[STATE_COL] == "STANDBY").astype("int8")
    work["is_off"] = (work[STATE_COL] == "OFF").astype("int8")

    hour_of_day = (
        work[TIMESTAMP_COL].dt.hour + work[TIMESTAMP_COL].dt.minute / 60.0
    )
    work["hour_sin"] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour_of_day / 24.0)

    # 6. Asset-specific causal non-linear physics features
    work = _engineer_asset_physics_features(work, cfg)

    # 7. Strictly backward-looking rolling power-to-workload ratio & baseline deltas
    workload = work[cfg.workload_col]
    valid_running = is_running & workload.notna() & (workload > 1.0) & work["power_kw"].notna()

    ratio = pd.Series(np.nan, index=work.index, dtype="float64")
    ratio.loc[valid_running] = work.loc[valid_running, "power_kw"] / (
        workload.loc[valid_running] + WORKLOAD_EPSILON
    )
    work["power_to_workload_ratio"] = ratio

    ratio_15m = ratio.rolling(window=15, min_periods=1).mean()
    ratio_6h = ratio.rolling(window=SHORT_BASELINE_WINDOW_MIN, min_periods=1).mean()
    ratio_24h = ratio.rolling(window=LONG_BASELINE_WINDOW_MIN, min_periods=1).mean()

    work["pwr_workload_ratio_roll_15m"] = ratio_15m
    work["pwr_workload_ratio_roll_6h"] = ratio_6h
    work["pwr_workload_ratio_roll_24h"] = ratio_24h
    work["pwr_workload_ratio_delta_15m_6h"] = ratio_15m - ratio_6h
    work["pwr_workload_ratio_delta_15m_24h"] = ratio_15m - ratio_24h
    work["pwr_workload_ratio_delta_6h_24h"] = ratio_6h - ratio_24h
    work["pwr_workload_ratio_pct_delta_6h_24h"] = (
        (ratio_6h - ratio_24h) / ratio_24h.abs().clip(lower=1e-6)
    )

    running_power = work["power_kw"].where(is_running)
    work["power_kw_roll_mean_15m"] = running_power.rolling(window=15, min_periods=1).mean()
    work["power_kw_roll_std_15m"] = running_power.rolling(window=15, min_periods=1).std(ddof=0)
    pwr_6h = running_power.rolling(window=SHORT_BASELINE_WINDOW_MIN, min_periods=1).mean()
    pwr_24h = running_power.rolling(window=LONG_BASELINE_WINDOW_MIN, min_periods=1).mean()
    work["power_kw_roll_mean_6h"] = pwr_6h
    work["power_kw_roll_mean_24h"] = pwr_24h
    work["power_kw_delta_6h_24h"] = pwr_6h - pwr_24h

    # Ensure ground-truth columns (if present) have safe defaults on reindexed dropout rows
    if "is_fault" in work.columns:
        work["is_fault"] = work["is_fault"].where(work["is_fault"].notna(), False).astype(bool)
    if "fault_type" in work.columns:
        work.loc[missing_bool & work["fault_type"].isna(), "fault_type"] = "dropout"
    if "incident_id" in work.columns:
        work.loc[missing_bool & work["incident_id"].isna(), "incident_id"] = "dropout"
    if SPLIT_COL in work.columns:
        # Fill split on missing rows causally (or from timestamp boundaries) if present
        work[SPLIT_COL] = _fill_short_gaps_only(work[SPLIT_COL], missing_bool)
        if work[SPLIT_COL].isna().any():
            for split_name, (s_ts, e_ts) in SPLIT_BOUNDARIES.items():
                mask = work[SPLIT_COL].isna() & (work[TIMESTAMP_COL] >= s_ts) & (work[TIMESTAMP_COL] < e_ts)
                work.loc[mask, SPLIT_COL] = split_name

    return work
