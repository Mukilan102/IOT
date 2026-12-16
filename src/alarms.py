"""Alarm persistence, incident merging, strict 1-to-1 matching, and calibration.

Converts noisy minute-level anomaly signals into debounced, attribution-preserving
incident intervals, performs strict one-to-one bipartite matching against
ground-truth faults, and calibrates thresholds strictly on Validation data.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.config import (
    ASSET_ID_COL,
    DEFAULT_LOW_POWER_THRESHOLD,
    DROPOUT_MIN_MINUTES,
    FROZEN_MIN_RUN_MINUTES,
    GRADUAL_DEGRADATION_DETECTABLE_PCT,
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
    "ml_low_power_residual",
    "frozen_sensor",
    "state_power_violation",
    "comm_dropout",
)

TRIGGER_TO_SOURCE: Dict[str, str] = {
    "ml_power_residual": "ml",
    "ml_low_power_residual": "ml",
    "frozen_sensor": "rule",
    "state_power_violation": "rule",
    "comm_dropout": "rule",
}

INCIDENT_COLUMNS: List[str] = [
    "asset_id",
    "start_time",
    "end_time",
    "duration_minutes",
    "max_residual_kw",
    "mean_residual_kw",
    "trigger_type",
    "detection_source",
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
    detectable_start_time: Optional[pd.Timestamp] = None


@dataclass
class IncidentMatchPair:
    """One-to-one matched pair between a predicted and ground-truth incident."""

    pred_idx: int
    gt_idx: int
    overlap_minutes: float
    latency_from_onset_minutes: float
    latency_from_detectable_minutes: Optional[float]


@dataclass
class IncidentMatchResult:
    """Result of strict one-to-one bipartite matching."""

    matched_pairs: List[IncidentMatchPair]
    unmatched_pred_indices: List[int]
    unmatched_gt_indices: List[int]
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass
class CalibrationResult:
    """Output of validation threshold sweep calibration."""

    asset_id: str
    best_threshold: float
    low_power_threshold: float
    best_f1: float
    best_precision: float
    best_recall: float
    healthy_val_p99: float
    healthy_val_neg_p99: float
    healthy_val_abs_p99: float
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
    """Apply backward-looking persistence and gap merging for one trigger channel."""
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

    # Merge adjacent confirmed intervals within the SAME trigger channel only
    merged: List[Tuple[int, int]] = [raw_intervals[0]]
    for s_idx, e_idx in raw_intervals[1:]:
        prev_s, prev_e = merged[-1]
        healthy_gap_mins = (timestamps[s_idx] - timestamps[prev_e]).total_seconds() / 60.0 - 1.0
        if healthy_gap_mins <= merge_gap_minutes:
            merged[-1] = (prev_s, e_idx)
        else:
            merged.append((s_idx, e_idx))

    detection_source = TRIGGER_TO_SOURCE.get(trigger_type, "unknown")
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
                "detection_source": detection_source,
            }
        )

    return records


def merge_incidents(
    incidents_df: pd.DataFrame,
    merge_gap_minutes: int = INCIDENT_MERGE_GAP_MIN,
) -> pd.DataFrame:
    """Merge nearby incidents ONLY within identical (asset_id, trigger_type) groups.

    Preserves the original `trigger_type` and `detection_source` and prevents
    combining incidents from unrelated detection mechanisms.
    """
    if incidents_df.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)

    work = incidents_df.copy()
    work["start_time"] = pd.to_datetime(work["start_time"], utc=True)
    work["end_time"] = pd.to_datetime(work["end_time"], utc=True)
    if "detection_source" not in work.columns:
        work["detection_source"] = work["trigger_type"].map(
            lambda t: TRIGGER_TO_SOURCE.get(str(t), "unknown")
        )

    merged_rows: List[Dict[str, Any]] = []
    for (aid, trig, src), grp in work.groupby(
        ["asset_id", "trigger_type", "detection_source"], sort=False
    ):
        grp_sorted = grp.sort_values("start_time").reset_index(drop=True)
        cur = grp_sorted.iloc[0].to_dict()

        for idx in range(1, len(grp_sorted)):
            nxt = grp_sorted.iloc[idx]
            gap_mins = (
                nxt["start_time"] - cur["end_time"]
            ).total_seconds() / 60.0 - 1.0
            if gap_mins <= merge_gap_minutes:
                # Weighted mean residual by duration; max by magnitude
                d1 = max(int(cur["duration_minutes"]), 1)
                d2 = max(int(nxt["duration_minutes"]), 1)
                cur_max = float(cur["max_residual_kw"])
                nxt_max = float(nxt["max_residual_kw"])
                cur["max_residual_kw"] = round(
                    cur_max if abs(cur_max) >= abs(nxt_max) else nxt_max, 4
                )
                cur["mean_residual_kw"] = round(
                    (float(cur["mean_residual_kw"]) * d1 + float(nxt["mean_residual_kw"]) * d2)
                    / (d1 + d2),
                    4,
                )
                cur["end_time"] = max(cur["end_time"], nxt["end_time"])
                cur["duration_minutes"] = (
                    int(round((cur["end_time"] - cur["start_time"]).total_seconds() / 60.0)) + 1
                )
            else:
                merged_rows.append(cur)
                cur = nxt.to_dict()
        merged_rows.append(cur)

    out = pd.DataFrame(merged_rows, columns=INCIDENT_COLUMNS)
    return out.sort_values(["start_time", "trigger_type"]).reset_index(drop=True)


def extract_incidents(
    scored_df: pd.DataFrame,
    asset_id: Optional[str] = None,
    mode: str = "hybrid",
    persistence_window: int = PERSISTENCE_WINDOW_MIN,
    min_count: int = PERSISTENCE_MIN_COUNT,
    merge_gap_minutes: int = INCIDENT_MERGE_GAP_MIN,
) -> pd.DataFrame:
    """Extract debounced, merged incident records from scored telemetry.

    Parameters
    ----------
    mode : str
        One of ``"hybrid"`` (ML + deterministic rules), ``"ml_only"`` (pure ML
        residual anomalies), ``"rule_only"`` (pure deterministic rules), or
        ``"low_power"`` (negative residual under-consumption anomalies).
    """
    valid_modes = ("hybrid", "ml_only", "rule_only", "low_power")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {valid_modes}.")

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

    if mode == "ml_only":
        ml_col = "ml_only_power_anomaly" if "ml_only_power_anomaly" in work.columns else "ml_power_anomaly"
        channel_specs = [
            ("ml_power_residual", ml_col, persistence_window, min_count),
        ]
    elif mode == "rule_only":
        channel_specs = [
            ("frozen_sensor", "frozen_sensor_flag", persistence_window, min_count),
            ("state_power_violation", "state_power_violation", persistence_window, min_count),
            ("comm_dropout", "comm_dropout_flag", 1, 1),
        ]
    elif mode == "low_power":
        lo_col = "ml_low_power_anomaly_raw" if "ml_low_power_anomaly_raw" in work.columns else "ml_low_power_anomaly"
        channel_specs = [
            ("ml_low_power_residual", lo_col, persistence_window, min_count),
        ]
    else:  # hybrid
        channel_specs = [
            ("ml_power_residual", "ml_power_anomaly", persistence_window, min_count),
            ("frozen_sensor", "frozen_sensor_flag", persistence_window, min_count),
            ("state_power_violation", "state_power_violation", persistence_window, min_count),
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


def _estimate_detectable_start(
    grp: pd.DataFrame,
    fault_type: str,
    s_ts: pd.Timestamp,
    detectable_sigma: Optional[float],
    train_residual_std: Optional[float],
) -> pd.Timestamp:
    """Determine when a ground-truth fault first becomes detectable under eval criteria."""
    if fault_type == "frozen_sensor":
        if "is_frozen_sensor" in grp.columns:
            frozen_rows = grp.loc[grp["is_frozen_sensor"] == 1, TIMESTAMP_COL]
            if not frozen_rows.empty:
                return pd.Timestamp(frozen_rows.min())
        return min(
            grp[TIMESTAMP_COL].max(),
            s_ts + pd.Timedelta(minutes=max(FROZEN_MIN_RUN_MINUTES - 2, 0)),
        )

    if fault_type == "dropout":
        return min(
            grp[TIMESTAMP_COL].max(),
            s_ts + pd.Timedelta(minutes=max(DROPOUT_MIN_MINUTES - 1, 0)),
        )

    if fault_type == "gradual_degradation":
        if (
            "power_kw" in grp.columns
            and "true_expected_power_kw" in grp.columns
            and STATE_COL in grp.columns
        ):
            running = grp[STATE_COL] == "RUNNING"
            excess = pd.to_numeric(grp["power_kw"], errors="coerce") - pd.to_numeric(
                grp["true_expected_power_kw"], errors="coerce"
            )
            # Use 5-min rolling mean of excess power to filter single-minute noise spikes
            smooth_excess = excess.where(running).rolling(
                window=PERSISTENCE_WINDOW_MIN, min_periods=3
            ).mean()

            if detectable_sigma is not None and train_residual_std is not None:
                req_kw = float(detectable_sigma) * float(train_residual_std)
                det_mask = running & smooth_excess.notna() & (smooth_excess >= req_kw)
            else:
                expected = pd.to_numeric(grp["true_expected_power_kw"], errors="coerce")
                det_mask = (
                    running
                    & smooth_excess.notna()
                    & expected.notna()
                    & (smooth_excess >= GRADUAL_DEGRADATION_DETECTABLE_PCT * expected)
                )

            if det_mask.any():
                return pd.Timestamp(grp.loc[det_mask, TIMESTAMP_COL].min())
        return grp[TIMESTAMP_COL].max()

    return s_ts


def extract_ground_truth_intervals(
    df: pd.DataFrame,
    asset_id: Optional[str] = None,
    include_dropouts: bool = True,
    min_dropout_minutes: int = DROPOUT_MIN_MINUTES,
    detectable_sigma: Optional[float] = None,
    train_residual_std: Optional[float] = None,
) -> List[GroundTruthInterval]:
    """Extract ground-truth fault (and prolonged dropout) intervals with exact onset timestamps."""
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
                det_ts = _estimate_detectable_start(
                    grp, f_type, s_ts, detectable_sigma, train_residual_std
                )
                intervals.append(
                    GroundTruthInterval(
                        asset_id=resolved_asset_id,
                        incident_id=inc_id,
                        fault_type=f_type,
                        is_fault=bool(grp["is_fault"].any()),
                        start_time=s_ts,
                        end_time=e_ts,
                        duration_minutes=dur,
                        detectable_start_time=det_ts,
                    )
                )
    else:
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
                        detectable_start_time=s_ts,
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
                    detectable_start_time=s_ts,
                )
            )

    intervals.sort(key=lambda g: g.start_time)
    return intervals


def match_incidents_one_to_one(
    pred_incidents: pd.DataFrame,
    gt_intervals: Sequence[GroundTruthInterval],
) -> IncidentMatchResult:
    """Perform strict one-to-one maximum-cardinality bipartite incident matching.

    Each ground-truth incident matches at most one predicted incident and each
    predicted incident matches at most one ground-truth incident. Temporal overlap
    (`p.start_time <= g.end_time and p.end_time >= g.start_time`) defines valid
    edges. Among maximum-cardinality matchings, ties favor earlier detections and
    larger overlaps. Unmatched predictions are False Positives; unmatched ground-truth
    intervals are False Negatives.
    """
    n_pred = len(pred_incidents)
    n_gt = len(gt_intervals)

    if n_pred == 0 and n_gt == 0:
        return IncidentMatchResult([], [], [], 0, 0, 0, 1.0, 1.0, 1.0)
    if n_pred == 0:
        return IncidentMatchResult(
            [], [], list(range(n_gt)), 0, 0, n_gt, 0.0, 0.0, 0.0
        )
    if n_gt == 0:
        return IncidentMatchResult(
            [], list(range(n_pred)), [], 0, n_pred, 0, 0.0, 1.0, 0.0
        )

    pred_starts = pd.to_datetime(pred_incidents["start_time"], utc=True).tolist()
    pred_ends = pd.to_datetime(pred_incidents["end_time"], utc=True).tolist()

    # Build bipartite assignment cost matrix: valid overlaps get -1e9 + tie-breakers
    cost = np.zeros((n_pred, n_gt), dtype=float)
    overlap_flags = np.zeros((n_pred, n_gt), dtype=bool)
    overlap_mins_mat = np.zeros((n_pred, n_gt), dtype=float)

    for i, (p_s, p_e) in enumerate(zip(pred_starts, pred_ends)):
        for j, g in enumerate(gt_intervals):
            if p_s <= g.end_time and p_e >= g.start_time:
                overlap_flags[i, j] = True
                ov_min = (
                    min(p_e, g.end_time) - max(p_s, g.start_time)
                ).total_seconds() / 60.0 + 1.0
                overlap_mins_mat[i, j] = ov_min
                start_offset_min = max(0.0, (p_s - g.start_time).total_seconds() / 60.0)
                # Primary objective: max cardinality (-1e9 per matched edge)
                # Secondary tie-breaker: prefer earlier alert, then larger overlap
                cost[i, j] = -1e9 + start_offset_min * 1e-4 - ov_min * 1e-6

    row_ind, col_ind = linear_sum_assignment(cost)

    matched_pairs: List[IncidentMatchPair] = []
    matched_preds = set()
    matched_gts = set()

    for i, j in zip(row_ind.tolist(), col_ind.tolist()):
        if not overlap_flags[i, j]:
            continue
        p_s = pred_starts[i]
        g = gt_intervals[j]
        lat_onset = max(0.0, (p_s - g.start_time).total_seconds() / 60.0)
        lat_det = (
            max(0.0, (p_s - g.detectable_start_time).total_seconds() / 60.0)
            if g.detectable_start_time is not None
            else None
        )
        matched_pairs.append(
            IncidentMatchPair(
                pred_idx=i,
                gt_idx=j,
                overlap_minutes=float(overlap_mins_mat[i, j]),
                latency_from_onset_minutes=float(lat_onset),
                latency_from_detectable_minutes=float(lat_det) if lat_det is not None else None,
            )
        )
        matched_preds.add(i)
        matched_gts.add(j)

    matched_pairs.sort(key=lambda m: m.gt_idx)
    unmatched_preds = [i for i in range(n_pred) if i not in matched_preds]
    unmatched_gts = [j for j in range(n_gt) if j not in matched_gts]

    tp = len(matched_pairs)
    fp = len(unmatched_preds)
    fn = len(unmatched_gts)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0

    return IncidentMatchResult(
        matched_pairs=matched_pairs,
        unmatched_pred_indices=unmatched_preds,
        unmatched_gt_indices=unmatched_gts,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
    )


def score_incident_overlap(
    pred_incidents: pd.DataFrame,
    gt_intervals: Sequence[GroundTruthInterval],
) -> Dict[str, Any]:
    """Compute strict one-to-one incident-level precision, recall, F1, FP, FN, and latency."""
    match_res = match_incidents_one_to_one(pred_incidents, gt_intervals)
    latencies = [m.latency_from_onset_minutes for m in match_res.matched_pairs]
    mean_latency = float(np.mean(latencies)) if latencies else float("inf")

    return {
        "precision": match_res.precision,
        "recall": match_res.recall,
        "f1": match_res.f1,
        "tp": match_res.tp,
        "fp": match_res.fp,
        "fn": match_res.fn,
        "tp_predicted": match_res.tp,
        "false_incidents": match_res.fp,
        "tp_ground_truth": match_res.tp,
        "missed_ground_truth": match_res.fn,
        "mean_latency_minutes": mean_latency,
        "match_result": match_res,
    }


def calibrate_threshold(
    detector: HybridAssetDetector,
    val_df: pd.DataFrame,
    thresholds: Optional[Sequence[float]] = None,
) -> CalibrationResult:
    """Calibrate high-power and low-power thresholds strictly on the Validation split.

    Sweeps `positive_residual_z` thresholds from 2.0 to 6.0 in steps of 0.25,
    applies persistence and merging, and selects the threshold maximizing strict
    one-to-one incident-level F1-score against Validation ground-truth intervals.
    Also calibrates `low_power_threshold` from Validation healthy `negative_residual_z`.
    """
    if SPLIT_COL in val_df.columns:
        val_sub = val_df[val_df[SPLIT_COL] == "val"].copy()
        if val_sub.empty:
            raise ValueError("Validation split DataFrame has no rows with split == 'val'.")
    else:
        val_sub = val_df.copy()

    val_days = float(VAL_DAYS[1] - VAL_DAYS[0] + 1)
    base_scored = detector.score(val_sub)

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

    healthy_pos_z = base_scored.loc[healthy_mask, "positive_residual_z"]
    healthy_neg_z = base_scored.loc[healthy_mask, "negative_residual_z"]
    healthy_abs_z = base_scored.loc[healthy_mask, "absolute_residual_z"]

    healthy_val_pos_p99 = float(np.percentile(healthy_pos_z, 99)) if not healthy_pos_z.empty else 0.0
    healthy_val_neg_p99 = float(np.percentile(healthy_neg_z, 99)) if not healthy_neg_z.empty else 0.0
    healthy_val_abs_p99 = float(np.percentile(healthy_abs_z, 99)) if not healthy_abs_z.empty else 0.0

    # Independently calibrate low-power threshold from Validation healthy negative residuals
    neg_quant_ceil = math.ceil(healthy_val_neg_p99 * 4.0) / 4.0
    calibrated_low_thr = float(max(DEFAULT_LOW_POWER_THRESHOLD, neg_quant_ceil))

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
    pos_z = base_scored["positive_residual_z"]

    sweep_rows: List[Dict[str, Any]] = []
    for thr in grid:
        thr_val = float(thr)
        candidate = base_scored.copy()
        candidate["ml_power_anomaly"] = (
            is_running
            & detector.enable_high_power_detection
            & pos_z.notna()
            & (pos_z > thr_val)
            & (~det_active)
        ).astype(bool)

        incidents = extract_incidents(candidate, asset_id=detector.asset_id, mode="hybrid")
        metrics = score_incident_overlap(incidents, gt_intervals)
        sweep_rows.append(
            {
                "threshold": thr_val,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "false_alarms_per_day": metrics["fp"] / val_days,
                "mean_latency_minutes": metrics["mean_latency_minutes"],
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)

    max_f1 = float(sweep_df["f1"].max())
    top_df = sweep_df[sweep_df["f1"] >= max_f1 - 1e-9].copy()
    top_df["below_p99"] = (top_df["threshold"] < healthy_val_pos_p99).astype(int)
    top_df = top_df.sort_values(
        by=["fp", "below_p99", "mean_latency_minutes", "threshold"],
        ascending=[True, True, True, True],
    )
    best_row = top_df.iloc[0]
    best_thr = float(best_row["threshold"])

    detector.high_power_threshold = best_thr
    detector.low_power_threshold = calibrated_low_thr
    detector.val_healthy_p99 = healthy_val_pos_p99
    detector.val_healthy_neg_p99 = healthy_val_neg_p99

    return CalibrationResult(
        asset_id=detector.asset_id,
        best_threshold=best_thr,
        low_power_threshold=calibrated_low_thr,
        best_f1=float(best_row["f1"]),
        best_precision=float(best_row["precision"]),
        best_recall=float(best_row["recall"]),
        healthy_val_p99=healthy_val_pos_p99,
        healthy_val_neg_p99=healthy_val_neg_p99,
        healthy_val_abs_p99=healthy_val_abs_p99,
        sweep_df=sweep_df,
    )
