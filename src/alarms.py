"""Alarm persistence, incident merging, and validation threshold calibration.

Converts noisy minute-level anomaly signals into debounced, merged incident
intervals and calibrates residual z-score thresholds on the Validation split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ASSET_ID_COL,
    DROPOUT_MIN_MINUTES,
    INCIDENT_MERGE_GAP_MIN,
    PERSISTENCE_MIN_COUNT,
    PERSISTENCE_WINDOW_MIN,
    SPLIT_COL,
    STATE_COL,
    THRESHOLD_SWEEP_MAX,
    THRESHOLD_SWEEP_MIN,
    THRESHOLD_SWEEP_STEP,
    TIMESTAMP_COL,
    VAL_DAYS,
)
from src.models import HybridAssetDetector

TRIGGER_TYPES: Tuple[str, ...] = (
    "ml_power_residual",
    "frozen_sensor",
    "state_power_violation",
    "comm_dropout",
)

INCIDENT_COLUMNS: List[str] = [
    "asset_id",
    "start_time",
    "end_time",
    "duration_minutes",
    "max_residual_kw",
    "mean_residual_kw",
    "trigger_type",
]


@dataclass(frozen=True)
class GroundTruthInterval:
    """Ground-truth fault or prolonged dropout episode for incident evaluation."""

    asset_id: str
    incident_id: str
    fault_type: str
    is_fault: bool
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    duration_minutes: int


@dataclass
class CalibrationResult:
    """Output of validation threshold sweep calibration."""

    asset_id: str
    best_threshold: float
    best_f1: float
    best_precision: float
    best_recall: float
    healthy_val_p99: float
    healthy_val_signed_p99: float
    sweep_df: pd.DataFrame


def _extract_channel_intervals(
    timestamps: pd.DatetimeIndex,
    signal: np.ndarray,
    residuals: np.ndarray,
    asset_id: str,
    trigger_type: str,
    persistence_window: int,
    min_count: int,
    merge_gap_minutes: int,
) -> List[Dict[str, Any]]:
    """Apply backward-looking persistence and gap merging for one anomaly channel."""
    n = len(signal)
    if n == 0 or not signal.any():
        return []

    raw_intervals: List[Tuple[int, int]] = []
    active = False
    start_idx = 0
    last_anom_idx = 0

    for i in range(n):
        win_start = max(0, i - persistence_window + 1)
        win_count = int(signal[win_start : i + 1].sum())

        if not active:
            if signal[i] and win_count >= min_count:
                active = True
                start_idx = i
                last_anom_idx = i
        else:
            if signal[i]:
                last_anom_idx = i
            else:
                gap_mins = (timestamps[i] - timestamps[last_anom_idx]).total_seconds() / 60.0
                if gap_mins > merge_gap_minutes:
                    raw_intervals.append((start_idx, last_anom_idx))
                    active = False

    if active:
        raw_intervals.append((start_idx, last_anom_idx))

    if not raw_intervals:
        return []

    # Explicit post-confirmation merge pass for healthy gaps <= merge_gap_minutes
    merged: List[Tuple[int, int]] = [raw_intervals[0]]
    for s_idx, e_idx in raw_intervals[1:]:
        prev_s, prev_e = merged[-1]
        healthy_gap_mins = (timestamps[s_idx] - timestamps[prev_e]).total_seconds() / 60.0 - 1.0
        if healthy_gap_mins <= merge_gap_minutes:
            merged[-1] = (prev_s, e_idx)
        else:
            merged.append((s_idx, e_idx))

    records: List[Dict[str, Any]] = []
    for s_idx, e_idx in merged:
        start_ts = timestamps[s_idx]
        end_ts = timestamps[e_idx]
        duration_min = int(round((end_ts - start_ts).total_seconds() / 60.0)) + 1

        seg_res = residuals[s_idx : e_idx + 1]
        valid_res = seg_res[~np.isnan(seg_res)]
        if len(valid_res) > 0:
            max_res = float(valid_res[int(np.argmax(np.abs(valid_res)))])
            mean_res = float(np.mean(valid_res))
        else:
            max_res = 0.0
            mean_res = 0.0

        records.append(
            {
                "asset_id": asset_id,
                "start_time": start_ts,
                "end_time": end_ts,
                "duration_minutes": duration_min,
                "max_residual_kw": round(max_res, 4),
                "mean_residual_kw": round(mean_res, 4),
                "trigger_type": trigger_type,
            }
        )

    return records


def extract_incidents(
    scored_df: pd.DataFrame,
    asset_id: Optional[str] = None,
    persistence_window: int = PERSISTENCE_WINDOW_MIN,
    min_count: int = PERSISTENCE_MIN_COUNT,
    merge_gap_minutes: int = INCIDENT_MERGE_GAP_MIN,
) -> pd.DataFrame:
    """Extract debounced, merged incident records from scored telemetry.

    Requires at least `min_count` anomalous readings within a backward-looking
    `persistence_window`-minute window before opening an incident (for residual,
    frozen-sensor, and state-violation channels; `comm_dropout` already requires
    >= 5 consecutive missing minutes) and merges incidents separated by healthy
    gaps of at most `merge_gap_minutes`.
    """
    if scored_df.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)

    work = scored_df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    timestamps = pd.DatetimeIndex(pd.to_datetime(work[TIMESTAMP_COL], utc=True))

    resolved_asset_id = asset_id
    if resolved_asset_id is None:
        if ASSET_ID_COL in work.columns and work[ASSET_ID_COL].notna().any():
            resolved_asset_id = str(work[ASSET_ID_COL].dropna().iloc[0])
        else:
            resolved_asset_id = "unknown_asset"

    if "power_residual_kw" in work.columns:
        residuals = pd.to_numeric(work["power_residual_kw"], errors="coerce").to_numpy(dtype=float)
    else:
        residuals = np.full(len(work), np.nan, dtype=float)

    channel_specs = [
        ("ml_power_residual", "ml_power_anomaly", persistence_window, min_count),
        ("frozen_sensor", "frozen_sensor_flag", persistence_window, min_count),
        ("state_power_violation", "state_power_violation", persistence_window, min_count),
        # comm_dropout_flag is already gated on >= DROPOUT_MIN_MINUTES consecutive missing mins
        ("comm_dropout", "comm_dropout_flag", 1, 1),
    ]

    all_records: List[Dict[str, Any]] = []
    for trigger_type, col_name, p_win, p_min in channel_specs:
        if col_name not in work.columns:
            continue
        sig = work[col_name].fillna(False).to_numpy(dtype=bool)
        all_records.extend(
            _extract_channel_intervals(
                timestamps=timestamps,
                signal=sig,
                residuals=residuals,
                asset_id=resolved_asset_id,
                trigger_type=trigger_type,
                persistence_window=p_win,
                min_count=p_min,
                merge_gap_minutes=merge_gap_minutes,
            )
        )

    if not all_records:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)

    incidents_df = pd.DataFrame(all_records, columns=INCIDENT_COLUMNS)
    incidents_df = incidents_df.sort_values(["start_time", "trigger_type"]).reset_index(drop=True)
    return incidents_df


def extract_ground_truth_intervals(
    df: pd.DataFrame,
    asset_id: Optional[str] = None,
    include_dropouts: bool = True,
    min_dropout_minutes: int = DROPOUT_MIN_MINUTES,
) -> List[GroundTruthInterval]:
    """Extract ground-truth fault (and prolonged dropout) intervals from labeled telemetry."""
    if df.empty or "is_fault" not in df.columns:
        return []

    work = df.sort_values(TIMESTAMP_COL).copy()
    work[TIMESTAMP_COL] = pd.to_datetime(work[TIMESTAMP_COL], utc=True)

    resolved_asset_id = asset_id
    if resolved_asset_id is None and ASSET_ID_COL in work.columns:
        resolved_asset_id = str(work[ASSET_ID_COL].dropna().iloc[0])
    resolved_asset_id = resolved_asset_id or "unknown_asset"

    intervals: List[GroundTruthInterval] = []

    if "incident_id" in work.columns and "fault_type" in work.columns:
        is_target = work["is_fault"].astype(bool)
        if include_dropouts:
            is_dropout = work["fault_type"] == "dropout"
            is_target = is_target | is_dropout

        target_rows = work.loc[is_target & (work["incident_id"] != "none")].copy()
        if not target_rows.empty:
            # Reindexed dropout rows share incident_id == "dropout"; split non-contiguous
            # dropout runs so separate dropout episodes remain distinct intervals.
            dt_diff = target_rows[TIMESTAMP_COL].diff()
            is_new_block = (
                (target_rows["incident_id"] != target_rows["incident_id"].shift())
                | ((target_rows["fault_type"] == "dropout") & (dt_diff != pd.Timedelta(minutes=1)))
            )
            target_rows["_gt_group"] = is_new_block.cumsum()

            for _, grp in target_rows.groupby("_gt_group", sort=False):
                f_type = str(grp["fault_type"].iloc[0])
                inc_id = str(grp["incident_id"].iloc[0])
                s_ts = grp[TIMESTAMP_COL].min()
                e_ts = grp[TIMESTAMP_COL].max()
                dur = int(round((e_ts - s_ts).total_seconds() / 60.0)) + 1
                if f_type == "dropout" and dur < min_dropout_minutes:
                    continue
                if inc_id == "dropout":
                    inc_id = f"{resolved_asset_id}_dropout_{s_ts.strftime('%Y%m%d%H%M')}"
                intervals.append(
                    GroundTruthInterval(
                        asset_id=resolved_asset_id,
                        incident_id=inc_id,
                        fault_type=f_type,
                        is_fault=bool(grp["is_fault"].any()),
                        start_time=s_ts,
                        end_time=e_ts,
                        duration_minutes=dur,
                    )
                )
    else:
        # Fallback for simple synthetic test frames with only `is_fault`
        mask = work["is_fault"].astype(bool).to_numpy()
        ts = pd.DatetimeIndex(work[TIMESTAMP_COL])
        block_idx = 0
        in_block = False
        s_i = 0
        for i, flag in enumerate(mask):
            if flag and not in_block:
                in_block = True
                s_i = i
            elif not flag and in_block:
                block_idx += 1
                s_ts, e_ts = ts[s_i], ts[i - 1]
                intervals.append(
                    GroundTruthInterval(
                        asset_id=resolved_asset_id,
                        incident_id=f"{resolved_asset_id}_gt_{block_idx:02d}",
                        fault_type="fault",
                        is_fault=True,
                        start_time=s_ts,
                        end_time=e_ts,
                        duration_minutes=int(round((e_ts - s_ts).total_seconds() / 60.0)) + 1,
                    )
                )
                in_block = False
        if in_block:
            block_idx += 1
            s_ts, e_ts = ts[s_i], ts[-1]
            intervals.append(
                GroundTruthInterval(
                    asset_id=resolved_asset_id,
                    incident_id=f"{resolved_asset_id}_gt_{block_idx:02d}",
                    fault_type="fault",
                    is_fault=True,
                    start_time=s_ts,
                    end_time=e_ts,
                    duration_minutes=int(round((e_ts - s_ts).total_seconds() / 60.0)) + 1,
                )
            )

    intervals.sort(key=lambda g: g.start_time)
    return intervals


def score_incident_overlap(
    pred_incidents: pd.DataFrame,
    gt_intervals: Sequence[GroundTruthInterval],
) -> Dict[str, Any]:
    """Compute incident-level precision, recall, F1, false count, and mean latency."""
    n_pred = len(pred_incidents)
    n_gt = len(gt_intervals)

    if n_pred == 0 and n_gt == 0:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "tp_predicted": 0,
            "false_incidents": 0,
            "tp_ground_truth": 0,
            "missed_ground_truth": 0,
            "mean_latency_minutes": 0.0,
        }

    pred_starts = (
        pd.to_datetime(pred_incidents["start_time"], utc=True).tolist()
        if n_pred > 0
        else []
    )
    pred_ends = (
        pd.to_datetime(pred_incidents["end_time"], utc=True).tolist()
        if n_pred > 0
        else []
    )

    tp_pred = 0
    for p_s, p_e in zip(pred_starts, pred_ends):
        if any(p_s <= g.end_time and p_e >= g.start_time for g in gt_intervals):
            tp_pred += 1
    false_incidents = n_pred - tp_pred

    tp_gt = 0
    latencies: List[float] = []
    for g in gt_intervals:
        overlapping_starts = [
            p_s for p_s, p_e in zip(pred_starts, pred_ends)
            if p_s <= g.end_time and p_e >= g.start_time
        ]
        if overlapping_starts:
            tp_gt += 1
            first_alert = min(overlapping_starts)
            lat_min = max(0.0, (first_alert - g.start_time).total_seconds() / 60.0)
            latencies.append(lat_min)

    missed_gt = n_gt - tp_gt
    precision = tp_pred / n_pred if n_pred > 0 else 0.0
    recall = tp_gt / n_gt if n_gt > 0 else 1.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    mean_latency = float(np.mean(latencies)) if latencies else float("inf")

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp_predicted": tp_pred,
        "false_incidents": false_incidents,
        "tp_ground_truth": tp_gt,
        "missed_ground_truth": missed_gt,
        "mean_latency_minutes": mean_latency,
    }


def calibrate_threshold(
    detector: HybridAssetDetector,
    val_df: pd.DataFrame,
    thresholds: Optional[Sequence[float]] = None,
) -> CalibrationResult:
    """Calibrate the residual_z threshold on the Validation split (Days 11-15).

    Sweeps thresholds from 2.0 to 6.0 in increments of 0.25, applies persistence
    and incident merging, and selects the threshold maximizing incident-level F1
    (with tie-breaking favoring fewer false alarms, threshold >= healthy p99,
    and lower detection latency).
    """
    if SPLIT_COL in val_df.columns:
        val_sub = val_df[val_df[SPLIT_COL] == "val"].copy()
        if val_sub.empty:
            raise ValueError("Validation split DataFrame has no rows with split == 'val'.")
    else:
        val_sub = val_df.copy()

    val_days = float(VAL_DAYS[1] - VAL_DAYS[0] + 1)
    base_scored = detector.score(val_sub)

    # Healthy validation 99th-percentile residual score for reference
    healthy_mask = (
        (base_scored[STATE_COL] == "RUNNING")
        & base_scored["residual_z"].notna()
    )
    if "is_fault" in base_scored.columns:
        healthy_mask &= ~base_scored["is_fault"].astype(bool)
    if "fault_type" in base_scored.columns:
        healthy_mask &= base_scored["fault_type"] == "none"
    if "is_missing" in base_scored.columns:
        healthy_mask &= base_scored["is_missing"] == 0
    if "is_outlier" in base_scored.columns:
        healthy_mask &= base_scored["is_outlier"] == 0
    if "is_frozen_sensor" in base_scored.columns:
        healthy_mask &= base_scored["is_frozen_sensor"] == 0

    healthy_z = base_scored.loc[healthy_mask, "residual_z"]
    if healthy_z.empty:
        healthy_val_abs_p99 = 0.0
        healthy_val_signed_p99 = 0.0
    else:
        healthy_val_abs_p99 = float(np.percentile(healthy_z.abs(), 99))
        healthy_val_signed_p99 = float(np.percentile(healthy_z, 99))

    gt_intervals = extract_ground_truth_intervals(val_sub, asset_id=detector.asset_id)

    if thresholds is None:
        grid = np.round(
            np.arange(
                THRESHOLD_SWEEP_MIN,
                THRESHOLD_SWEEP_MAX + 1e-9,
                THRESHOLD_SWEEP_STEP,
            ),
            4,
        )
    else:
        grid = np.asarray(list(thresholds), dtype=float)

    det_active = (
        base_scored["state_power_violation"]
        | base_scored["frozen_sensor_flag"]
        | base_scored["comm_dropout_flag"]
    )
    is_running = base_scored[STATE_COL] == "RUNNING"
    abs_z = base_scored["residual_z"].abs()

    sweep_rows: List[Dict[str, Any]] = []
    for thr in grid:
        thr_val = float(thr)
        candidate = base_scored.copy()
        candidate["ml_power_anomaly"] = (
            is_running & abs_z.notna() & (abs_z > thr_val) & (~det_active)
        ).astype(bool)

        incidents = extract_incidents(candidate, asset_id=detector.asset_id)
        metrics = score_incident_overlap(incidents, gt_intervals)
        sweep_rows.append(
            {
                "threshold": thr_val,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp_predicted": metrics["tp_predicted"],
                "false_incidents": metrics["false_incidents"],
                "false_alarms_per_day": metrics["false_incidents"] / val_days,
                "tp_ground_truth": metrics["tp_ground_truth"],
                "missed_ground_truth": metrics["missed_ground_truth"],
                "mean_latency_minutes": metrics["mean_latency_minutes"],
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)

    # Select threshold maximizing F1; tie-break by lowest false alarms,
    # above healthy_val_abs_p99, and lowest mean latency.
    max_f1 = float(sweep_df["f1"].max())
    top_df = sweep_df[sweep_df["f1"] >= max_f1 - 1e-9].copy()
    top_df["below_p99"] = (top_df["threshold"] < healthy_val_abs_p99).astype(int)
    top_df = top_df.sort_values(
        by=["false_incidents", "below_p99", "mean_latency_minutes", "threshold"],
        ascending=[True, True, True, True],
    )
    best_row = top_df.iloc[0]
    best_thr = float(best_row["threshold"])

    detector.calibrated_threshold = best_thr
    detector.val_healthy_p99 = healthy_val_abs_p99

    return CalibrationResult(
        asset_id=detector.asset_id,
        best_threshold=best_thr,
        best_f1=float(best_row["f1"]),
        best_precision=float(best_row["precision"]),
        best_recall=float(best_row["recall"]),
        healthy_val_p99=healthy_val_abs_p99,
        healthy_val_signed_p99=healthy_val_signed_p99,
        sweep_df=sweep_df,
    )
