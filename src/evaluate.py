"""Evaluation metrics, ML vs Rule attribution, latency audit, and diagnostic plots."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.alarms import (
    CalibrationResult,
    GroundTruthInterval,
    IncidentMatchResult,
    extract_ground_truth_intervals,
    extract_incidents,
    match_incidents_one_to_one,
)
from src.config import (
    ASSET_CONFIGS,
    ELECTRICITY_COST_PER_KWH,
    FIGURES_DIR,
    REPORTS_DIR,
    SPLIT_COL,
    STATE_COL,
    TEST_DAYS,
    TIMESTAMP_COL,
)
from src.energy import compute_interval_excess_energy, summarize_audit
from src.models import HybridAssetDetector

FAULT_LATENCY_TYPES: Tuple[str, ...] = (
    "power_surge",
    "gradual_degradation",
    "frozen_sensor",
    "dropout",
)

DETECTION_MODES: Tuple[str, ...] = ("ml_only", "rule_only", "hybrid")


@dataclass
class AssetEvaluationResult:
    """Complete evaluation outputs for one asset on the held-out Test split."""

    asset_id: str
    metrics: Dict[str, Any]
    pred_incidents_by_mode: Dict[str, pd.DataFrame]
    low_power_incidents: pd.DataFrame
    gt_intervals: List[GroundTruthInterval]
    scored_df: pd.DataFrame


def _summarize_mode_against_gt(
    pred_incidents: pd.DataFrame,
    gt_intervals: Sequence[GroundTruthInterval],
    test_days: float,
) -> Tuple[Dict[str, Any], IncidentMatchResult]:
    """Compute strict 1-to-1 metrics and onset/detectable latency breakdown for one mode."""
    match_res = match_incidents_one_to_one(pred_incidents, gt_intervals)
    gt_idx_to_pair = {m.gt_idx: m for m in match_res.matched_pairs}

    onset_lats = [m.latency_from_onset_minutes for m in match_res.matched_pairs]
    det_lats = [
        m.latency_from_detectable_minutes
        for m in match_res.matched_pairs
        if m.latency_from_detectable_minutes is not None
    ]

    mean_onset_m = float(np.mean(onset_lats)) if onset_lats else None
    mean_det_m = float(np.mean(det_lats)) if det_lats else None

    by_type: Dict[str, Dict[str, Any]] = {}
    for f_type in FAULT_LATENCY_TYPES:
        gt_indices = [idx for idx, g in enumerate(gt_intervals) if g.fault_type == f_type]
        matched_for_type = [gt_idx_to_pair[i] for i in gt_indices if i in gt_idx_to_pair]

        type_onset = [m.latency_from_onset_minutes for m in matched_for_type]
        type_det = [
            m.latency_from_detectable_minutes
            for m in matched_for_type
            if m.latency_from_detectable_minutes is not None
        ]

        if type_onset:
            mo = float(np.mean(type_onset))
            md = float(np.mean(type_det)) if type_det else None
            by_type[f_type] = {
                "total_incidents": len(gt_indices),
                "detected_incidents": len(matched_for_type),
                "mean_latency_from_onset_minutes": round(mo, 2),
                "mean_latency_from_onset_hours": round(mo / 60.0, 4),
                "min_latency_from_onset_minutes": round(float(np.min(type_onset)), 2),
                "max_latency_from_onset_minutes": round(float(np.max(type_onset)), 2),
                "mean_latency_from_detectable_minutes": round(md, 2) if md is not None else None,
                "mean_latency_from_detectable_hours": round(md / 60.0, 4) if md is not None else None,
            }
        else:
            by_type[f_type] = {
                "total_incidents": len(gt_indices),
                "detected_incidents": 0,
                "mean_latency_from_onset_minutes": None,
                "mean_latency_from_onset_hours": None,
                "min_latency_from_onset_minutes": None,
                "max_latency_from_onset_minutes": None,
                "mean_latency_from_detectable_minutes": None,
                "mean_latency_from_detectable_hours": None,
            }

    summary = {
        "precision": round(match_res.precision, 4),
        "recall": round(match_res.recall, 4),
        "f1": round(match_res.f1, 4),
        "tp": int(match_res.tp),
        "fp": int(match_res.fp),
        "fn": int(match_res.fn),
        "total_predicted_incidents": int(len(pred_incidents)),
        "total_ground_truth_intervals": int(len(gt_intervals)),
        "false_alarms_per_day": round(match_res.fp / max(test_days, 1e-6), 4),
        "mean_latency_from_onset_minutes": round(mean_onset_m, 2) if mean_onset_m is not None else None,
        "mean_latency_from_onset_hours": (
            round(mean_onset_m / 60.0, 4) if mean_onset_m is not None else None
        ),
        "mean_latency_from_detectable_minutes": (
            round(mean_det_m, 2) if mean_det_m is not None else None
        ),
        "mean_latency_from_detectable_hours": (
            round(mean_det_m / 60.0, 4) if mean_det_m is not None else None
        ),
        "latency_by_fault_type": by_type,
    }
    return summary, match_res


def _serialize_incidents(incidents_df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for _, row in incidents_df.iterrows():
        records.append(
            {
                "asset_id": str(row["asset_id"]),
                "start_time": pd.Timestamp(row["start_time"]).isoformat(),
                "end_time": pd.Timestamp(row["end_time"]).isoformat(),
                "duration_minutes": int(row["duration_minutes"]),
                "max_residual_kw": float(row["max_residual_kw"]),
                "mean_residual_kw": float(row["mean_residual_kw"]),
                "trigger_type": str(row["trigger_type"]),
                "detection_source": str(row.get("detection_source", "unknown")),
            }
        )
    return records


def evaluate_asset_test(
    detector: HybridAssetDetector,
    test_df: pd.DataFrame,
    test_days: Optional[float] = None,
) -> AssetEvaluationResult:
    """Evaluate ML-only, Rule-only, and Hybrid detection on the held-out Test split."""
    if SPLIT_COL in test_df.columns:
        test_sub = test_df[test_df[SPLIT_COL] == "test"].copy()
        if test_sub.empty:
            raise ValueError("Test DataFrame has no rows with split == 'test'.")
    else:
        test_sub = test_df.copy()

    days = float(TEST_DAYS[1] - TEST_DAYS[0] + 1) if test_days is None else float(test_days)
    scored_df = detector.score(test_sub)

    gt_intervals = extract_ground_truth_intervals(
        test_sub,
        asset_id=detector.asset_id,
        detectable_sigma=detector.high_power_threshold,
        train_residual_std=detector.train_residual_std,
    )

    pred_by_mode: Dict[str, pd.DataFrame] = {
        mode: extract_incidents(scored_df, asset_id=detector.asset_id, mode=mode)
        for mode in DETECTION_MODES
    }
    low_power_incidents = extract_incidents(scored_df, asset_id=detector.asset_id, mode="low_power")

    mode_summaries: Dict[str, Dict[str, Any]] = {}
    mode_matches: Dict[str, IncidentMatchResult] = {}
    for mode in DETECTION_MODES:
        summary, match_res = _summarize_mode_against_gt(pred_by_mode[mode], gt_intervals, days)
        mode_summaries[mode] = summary
        mode_matches[mode] = match_res

    # Per-ground-truth-incident attribution across mechanisms
    gt_attribution: List[Dict[str, Any]] = []
    match_maps = {
        mode: {m.gt_idx: m for m in mode_matches[mode].matched_pairs}
        for mode in DETECTION_MODES
    }

    for gt_idx, g in enumerate(gt_intervals):
        entry: Dict[str, Any] = {
            "incident_id": g.incident_id,
            "fault_type": g.fault_type,
            "fault_start_time": g.start_time.isoformat(),
            "fault_end_time": g.end_time.isoformat(),
            "detectable_start_time": (
                g.detectable_start_time.isoformat()
                if g.detectable_start_time is not None
                else None
            ),
            "duration_minutes": g.duration_minutes,
        }

        for mode in DETECTION_MODES:
            pair = match_maps[mode].get(gt_idx)
            if pair is not None:
                pred_row = pred_by_mode[mode].iloc[pair.pred_idx]
                entry[f"detected_by_{mode}"] = True
                entry[f"{mode}_trigger_type"] = str(pred_row["trigger_type"])
                entry[f"{mode}_detection_source"] = str(pred_row["detection_source"])
                entry[f"{mode}_first_alert_time"] = pd.Timestamp(pred_row["start_time"]).isoformat()
                entry[f"{mode}_latency_from_onset_minutes"] = round(
                    pair.latency_from_onset_minutes, 2
                )
                entry[f"{mode}_latency_from_onset_hours"] = round(
                    pair.latency_from_onset_minutes / 60.0, 4
                )
                entry[f"{mode}_latency_from_detectable_minutes"] = (
                    round(pair.latency_from_detectable_minutes, 2)
                    if pair.latency_from_detectable_minutes is not None
                    else None
                )
                entry[f"{mode}_latency_from_detectable_hours"] = (
                    round(pair.latency_from_detectable_minutes / 60.0, 4)
                    if pair.latency_from_detectable_minutes is not None
                    else None
                )
            else:
                entry[f"detected_by_{mode}"] = False
                entry[f"{mode}_trigger_type"] = None
                entry[f"{mode}_detection_source"] = None
                entry[f"{mode}_first_alert_time"] = None
                entry[f"{mode}_latency_from_onset_minutes"] = None
                entry[f"{mode}_latency_from_onset_hours"] = None
                entry[f"{mode}_latency_from_detectable_minutes"] = None
                entry[f"{mode}_latency_from_detectable_hours"] = None

        gt_attribution.append(entry)

    # Healthy RUNNING regression accuracy on Test
    healthy_run = (
        (scored_df[STATE_COL] == "RUNNING")
        & scored_df["expected_power_kw"].notna()
        & scored_df["power_kw"].notna()
    )
    if "is_fault" in scored_df.columns:
        healthy_run &= ~scored_df["is_fault"].astype(bool)
    if "fault_type" in scored_df.columns:
        healthy_run &= scored_df["fault_type"] == "none"

    healthy_rmse = (
        float(
            np.sqrt(
                np.mean(
                    (
                        scored_df.loc[healthy_run, "power_kw"]
                        - scored_df.loc[healthy_run, "expected_power_kw"]
                    ) ** 2
                )
            )
        )
        if healthy_run.any()
        else 0.0
    )

    # Energy Waste & Root-Cause Diagnostics (confirmed hybrid incidents vs ground-truth)
    audit = summarize_audit(
        scored_df=scored_df,
        incidents_df=pred_by_mode["hybrid"],
        asset_id=detector.asset_id,
        tariff_usd_per_kwh=ELECTRICITY_COST_PER_KWH,
    )

    if "fault_type" in test_sub.columns and "true_expected_power_kw" in test_sub.columns:
        gt_phys_mask = test_sub["fault_type"].isin(["power_surge", "gradual_degradation"])
        gt_excess_kwh, gt_waste_cost_usd = compute_interval_excess_energy(
            seg=test_sub.loc[gt_phys_mask],
            tariff_usd_per_kwh=ELECTRICITY_COST_PER_KWH,
            expected_col="true_expected_power_kw",
        )
    else:
        gt_excess_kwh, gt_waste_cost_usd = 0.0, 0.0

    # Verify $0.00 phantom waste on healthy days and sensor/telemetry glitches
    gt_phys_intervals = [
        g for g in gt_intervals if g.fault_type in ("power_surge", "gradual_degradation")
    ]
    healthy_phantom_usd = 0.0
    for inc in audit["incidents"]:
        s_t = pd.Timestamp(inc["start_time"])
        e_t = pd.Timestamp(inc["end_time"])
        overlaps_phys = any(s_t <= g.end_time and e_t >= g.start_time for g in gt_phys_intervals)
        if not overlaps_phys:
            healthy_phantom_usd += float(inc["waste_cost_usd"])

    bd = audit["breakdown_by_root_cause"]
    frozen_waste_usd = float(bd.get("frozen_sensor", {}).get("waste_cost_usd", 0.0))
    dropout_waste_usd = float(bd.get("comm_dropout", {}).get("waste_cost_usd", 0.0))
    pred_kwh = float(audit["total_excess_kwh"])
    pred_usd = float(audit["total_waste_cost_usd"])
    err_kwh = round(pred_kwh - gt_excess_kwh, 4)
    err_pct = round(100.0 * err_kwh / gt_excess_kwh, 2) if gt_excess_kwh > 0.0 else 0.0

    energy_audit = {
        **audit,
        "ground_truth_excess_kwh": gt_excess_kwh,
        "ground_truth_waste_cost_usd": gt_waste_cost_usd,
        "energy_estimation_error_kwh": err_kwh,
        "energy_estimation_error_pct": err_pct,
        "healthy_phantom_waste_cost_usd": round(healthy_phantom_usd, 4),
        "frozen_sensor_waste_cost_usd": round(frozen_waste_usd, 4),
        "comm_dropout_waste_cost_usd": round(dropout_waste_usd, 4),
    }

    hybrid_m = mode_summaries["hybrid"]
    metrics: Dict[str, Any] = {
        "asset_id": detector.asset_id,
        "test_days": days,
        "high_power_threshold": float(detector.high_power_threshold),
        "low_power_threshold": float(detector.low_power_threshold),
        "calibrated_threshold": float(detector.high_power_threshold),
        "val_healthy_p99": detector.val_healthy_p99,
        "val_healthy_neg_p99": detector.val_healthy_neg_p99,
        "train_r2": round(detector.train_r2, 6),
        "train_rmse_kw": round(detector.train_rmse_kw, 4),
        "train_residual_std_kw": round(detector.train_residual_std, 4),
        "test_healthy_rmse_kw": round(healthy_rmse, 4),
        # Top-level hybrid summary (1-to-1 matched)
        **hybrid_m,
        "by_mechanism": mode_summaries,
        "energy_audit": energy_audit,
        "low_power_anomalies": {
            "count": int(len(low_power_incidents)),
            "incidents": _serialize_incidents(low_power_incidents),
        },
        "ground_truth_incidents": gt_attribution,
        "predicted_incidents": _serialize_incidents(pred_by_mode["hybrid"]),
    }

    return AssetEvaluationResult(
        asset_id=detector.asset_id,
        metrics=metrics,
        pred_incidents_by_mode=pred_by_mode,
        low_power_incidents=low_power_incidents,
        gt_intervals=gt_intervals,
        scored_df=scored_df,
    )


def _aggregate_system_mode(
    asset_results: Dict[str, AssetEvaluationResult],
    mode: str,
) -> Dict[str, Any]:
    """Aggregate one detection mode (ml_only / rule_only / hybrid) across all assets."""
    tot_tp = 0
    tot_fp = 0
    tot_fn = 0
    tot_pred = 0
    tot_gt = 0
    tot_asset_days = 0.0
    days_per_asset = 0.0

    all_onset_lats: List[float] = []
    all_det_lats: List[float] = []
    all_gt_entries: List[Dict[str, Any]] = []

    for res in asset_results.values():
        m_mode = res.metrics["by_mechanism"][mode]
        tot_tp += m_mode["tp"]
        tot_fp += m_mode["fp"]
        tot_fn += m_mode["fn"]
        tot_pred += m_mode["total_predicted_incidents"]
        tot_gt += m_mode["total_ground_truth_intervals"]
        days_per_asset = res.metrics["test_days"]
        tot_asset_days += days_per_asset

        for g_entry in res.metrics["ground_truth_incidents"]:
            all_gt_entries.append(g_entry)
            if g_entry.get(f"detected_by_{mode}"):
                all_onset_lats.append(float(g_entry[f"{mode}_latency_from_onset_minutes"]))
                if g_entry.get(f"{mode}_latency_from_detectable_minutes") is not None:
                    all_det_lats.append(float(g_entry[f"{mode}_latency_from_detectable_minutes"]))

    precision = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0

    mean_onset = float(np.mean(all_onset_lats)) if all_onset_lats else None
    mean_det = float(np.mean(all_det_lats)) if all_det_lats else None

    by_type: Dict[str, Dict[str, Any]] = {}
    for f_type in FAULT_LATENCY_TYPES:
        sub = [g for g in all_gt_entries if g["fault_type"] == f_type]
        det_sub = [g for g in sub if g.get(f"detected_by_{mode}")]
        onset_list = [float(g[f"{mode}_latency_from_onset_minutes"]) for g in det_sub]
        det_list = [
            float(g[f"{mode}_latency_from_detectable_minutes"])
            for g in det_sub
            if g.get(f"{mode}_latency_from_detectable_minutes") is not None
        ]
        if onset_list:
            mo = float(np.mean(onset_list))
            md = float(np.mean(det_list)) if det_list else None
            by_type[f_type] = {
                "total_incidents": len(sub),
                "detected_incidents": len(det_sub),
                "mean_latency_from_onset_minutes": round(mo, 2),
                "mean_latency_from_onset_hours": round(mo / 60.0, 4),
                "mean_latency_from_detectable_minutes": round(md, 2) if md is not None else None,
                "mean_latency_from_detectable_hours": round(md / 60.0, 4) if md is not None else None,
            }
        else:
            by_type[f_type] = {
                "total_incidents": len(sub),
                "detected_incidents": 0,
                "mean_latency_from_onset_minutes": None,
                "mean_latency_from_onset_hours": None,
                "mean_latency_from_detectable_minutes": None,
                "mean_latency_from_detectable_hours": None,
            }

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "total_predicted_incidents": tot_pred,
        "total_ground_truth_intervals": tot_gt,
        "false_alarms_per_day_system": round(tot_fp / max(days_per_asset, 1.0), 4),
        "false_alarms_per_asset_day": round(tot_fp / max(tot_asset_days, 1.0), 4),
        "mean_latency_from_onset_minutes": round(mean_onset, 2) if mean_onset is not None else None,
        "mean_latency_from_onset_hours": (
            round(mean_onset / 60.0, 4) if mean_onset is not None else None
        ),
        "mean_latency_from_detectable_minutes": round(mean_det, 2) if mean_det is not None else None,
        "mean_latency_from_detectable_hours": (
            round(mean_det / 60.0, 4) if mean_det is not None else None
        ),
        "latency_by_fault_type": by_type,
    }


def evaluate_system(
    asset_results: Dict[str, AssetEvaluationResult],
    calibration_results: Optional[Dict[str, CalibrationResult]] = None,
) -> Dict[str, Any]:
    """Build combined per-asset and system-level evaluation report."""
    per_asset: Dict[str, Any] = {}
    for asset_id, res in asset_results.items():
        m = dict(res.metrics)
        if calibration_results and asset_id in calibration_results:
            cal = calibration_results[asset_id]
            m["calibration"] = {
                "best_threshold": cal.best_threshold,
                "low_power_threshold": cal.low_power_threshold,
                "val_f1": round(cal.best_f1, 4),
                "val_precision": round(cal.best_precision, 4),
                "val_recall": round(cal.best_recall, 4),
                "healthy_val_pos_z_p99": round(cal.healthy_val_p99, 4),
                "healthy_val_neg_z_p99": round(cal.healthy_val_neg_p99, 4),
                "healthy_val_abs_z_p99": round(cal.healthy_val_abs_p99, 4),
            }
        per_asset[asset_id] = m

    by_mechanism = {
        mode: _aggregate_system_mode(asset_results, mode) for mode in DETECTION_MODES
    }
    hybrid_sys = by_mechanism["hybrid"]
    first_days = next(iter(asset_results.values())).metrics["test_days"] if asset_results else 0.0

    # Portfolio-level energy waste & root-cause summary
    port_pred_kwh = round(
        sum(r.metrics["energy_audit"]["total_excess_kwh"] for r in asset_results.values()), 4
    )
    port_pred_usd = round(
        sum(r.metrics["energy_audit"]["total_waste_cost_usd"] for r in asset_results.values()), 4
    )
    port_gt_kwh = round(
        sum(r.metrics["energy_audit"]["ground_truth_excess_kwh"] for r in asset_results.values()), 4
    )
    port_gt_usd = round(
        sum(r.metrics["energy_audit"]["ground_truth_waste_cost_usd"] for r in asset_results.values()), 4
    )
    port_phantom_usd = round(
        sum(r.metrics["energy_audit"]["healthy_phantom_waste_cost_usd"] for r in asset_results.values()), 4
    )
    port_frozen_usd = round(
        sum(r.metrics["energy_audit"]["frozen_sensor_waste_cost_usd"] for r in asset_results.values()), 4
    )
    port_dropout_usd = round(
        sum(r.metrics["energy_audit"]["comm_dropout_waste_cost_usd"] for r in asset_results.values()), 4
    )
    port_err_kwh = round(port_pred_kwh - port_gt_kwh, 4)
    port_err_pct = round(100.0 * port_err_kwh / port_gt_kwh, 2) if port_gt_kwh > 0.0 else 0.0

    port_breakdown: Dict[str, Dict[str, Any]] = {}
    for r in asset_results.values():
        for code, info in r.metrics["energy_audit"]["breakdown_by_root_cause"].items():
            if code not in port_breakdown:
                port_breakdown[code] = {
                    "count": 0,
                    "is_physical_fault": info["is_physical_fault"],
                    "excess_kwh": 0.0,
                    "waste_cost_usd": 0.0,
                }
            port_breakdown[code]["count"] += int(info["count"])
            port_breakdown[code]["excess_kwh"] = round(
                port_breakdown[code]["excess_kwh"] + float(info["excess_kwh"]), 4
            )
            port_breakdown[code]["waste_cost_usd"] = round(
                port_breakdown[code]["waste_cost_usd"] + float(info["waste_cost_usd"]), 4
            )

    portfolio_energy_audit = {
        "tariff_usd_per_kwh": ELECTRICITY_COST_PER_KWH,
        "total_incidents": sum(
            r.metrics["energy_audit"]["total_incidents"] for r in asset_results.values()
        ),
        "physical_fault_count": sum(
            r.metrics["energy_audit"]["physical_fault_count"] for r in asset_results.values()
        ),
        "sensor_glitch_count": sum(
            r.metrics["energy_audit"]["sensor_glitch_count"] for r in asset_results.values()
        ),
        "predicted_excess_kwh": port_pred_kwh,
        "predicted_waste_cost_usd": port_pred_usd,
        "ground_truth_excess_kwh": port_gt_kwh,
        "ground_truth_waste_cost_usd": port_gt_usd,
        "energy_estimation_error_kwh": port_err_kwh,
        "energy_estimation_error_pct": port_err_pct,
        "healthy_phantom_waste_cost_usd": port_phantom_usd,
        "frozen_sensor_waste_cost_usd": port_frozen_usd,
        "comm_dropout_waste_cost_usd": port_dropout_usd,
        "breakdown_by_root_cause": port_breakdown,
    }

    system_summary: Dict[str, Any] = {
        "n_assets": len(asset_results),
        "test_days_per_asset": first_days,
        "total_asset_days": first_days * len(asset_results),
        **hybrid_sys,
        "by_mechanism": by_mechanism,
        "energy_audit": portfolio_energy_audit,
    }

    return {
        "system_summary": system_summary,
        "assets": per_asset,
    }


def save_evaluation_report(
    report: Dict[str, Any],
    output_path: Path | str = REPORTS_DIR / "evaluation_metrics.json",
) -> Path:
    """Write evaluation report to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out


def plot_asset_diagnostics(
    scored_df: pd.DataFrame,
    pred_incidents: pd.DataFrame,
    gt_intervals: Sequence[GroundTruthInterval],
    threshold: float,
    asset_id: str,
    low_power_threshold: Optional[float] = None,
    output_path: Optional[Path | str] = None,
) -> Path:
    """Generate two-panel diagnostic PNG comparing power, residuals, and fault intervals."""
    out_path = (
        Path(output_path)
        if output_path is not None
        else FIGURES_DIR / f"{asset_id}_diagnostics.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = scored_df.sort_values(TIMESTAMP_COL).copy()
    ts = pd.to_datetime(df[TIMESTAMP_COL], utc=True)

    cfg = ASSET_CONFIGS[asset_id]
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(16, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )

    ax_top.plot(
        ts,
        df["power_kw"],
        color="#1e293b",
        linewidth=0.85,
        alpha=0.9,
        label="Observed power_kw",
        zorder=3,
    )
    ax_top.plot(
        ts,
        df["expected_power_kw"],
        color="#f97316",
        linewidth=0.9,
        linestyle="--",
        alpha=0.85,
        label="Predicted expected_power_kw",
        zorder=4,
    )

    match_res = match_incidents_one_to_one(pred_incidents, gt_intervals)
    matched_gt_set = {m.gt_idx for m in match_res.matched_pairs}

    gt_labeled = False
    missed_labeled = False
    for gt_idx, g in enumerate(gt_intervals):
        is_detected = gt_idx in matched_gt_set
        end_vis = g.end_time + pd.Timedelta(minutes=1)
        if is_detected:
            lbl = "Ground-Truth Fault / Dropout" if not gt_labeled else None
            gt_labeled = True
            ax_top.axvspan(
                g.start_time, end_vis, color="#ef4444", alpha=0.18, label=lbl, zorder=1
            )
            ax_bot.axvspan(g.start_time, end_vis, color="#ef4444", alpha=0.12, zorder=1)
        else:
            lbl = "Missed Ground-Truth Fault" if not missed_labeled else None
            missed_labeled = True
            ax_top.axvspan(
                g.start_time,
                end_vis,
                facecolor="#dc2626",
                alpha=0.28,
                edgecolor="#991b1b",
                linestyle=":",
                linewidth=1.5,
                label=lbl,
                zorder=2,
            )
            ax_bot.axvspan(g.start_time, end_vis, color="#dc2626", alpha=0.22, zorder=2)

    det_labeled = False
    for _, inc in pred_incidents.iterrows():
        s_t = pd.Timestamp(inc["start_time"])
        e_t = pd.Timestamp(inc["end_time"]) + pd.Timedelta(minutes=1)
        lbl = "Detected Incident (Hybrid)" if not det_labeled else None
        det_labeled = True
        ax_top.axvspan(
            s_t,
            e_t,
            facecolor="#0ea5e9",
            alpha=0.20,
            hatch="///",
            edgecolor="#0284c7",
            linewidth=0.8,
            label=lbl,
            zorder=2,
        )
        ax_bot.axvspan(
            s_t,
            e_t,
            facecolor="#0ea5e9",
            alpha=0.14,
            hatch="///",
            edgecolor="#0284c7",
            linewidth=0.6,
            zorder=2,
        )

    if "fault_type" in df.columns:
        flickers = df[df["fault_type"] == "harmless_flicker"]
        if not flickers.empty:
            ax_top.scatter(
                pd.to_datetime(flickers[TIMESTAMP_COL], utc=True),
                flickers["power_kw"],
                color="#eab308",
                edgecolor="#713f12",
                marker="v",
                s=55,
                zorder=5,
                label="Harmless Flicker (Debounced)",
            )

    ax_top.set_title(
        f"{cfg.display_name} ({asset_id}) — Held-Out Test Diagnostics (Days 16–21)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax_top.set_ylabel("Power (kW)", fontsize=11)
    ax_top.grid(True, linestyle=":", alpha=0.5)
    ax_top.legend(loc="upper left", ncol=3, fontsize=9, framealpha=0.92)

    ax_bot.plot(
        ts,
        df["residual_z"],
        color="#4f46e5",
        linewidth=0.8,
        alpha=0.88,
        label="Signed Residual (residual_z)",
        zorder=3,
    )
    ax_bot.axhline(
        threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"High-Power Threshold (+{threshold:.2f}σ)",
        zorder=4,
    )
    if low_power_threshold is not None:
        ax_bot.axhline(
            -low_power_threshold,
            color="#0d9488",
            linestyle=":",
            linewidth=1.2,
            label=f"Low-Power Reference (-{low_power_threshold:.2f}σ)",
            zorder=4,
        )
    ax_bot.axhline(0.0, color="#64748b", linewidth=0.7, alpha=0.6, zorder=2)

    if "fault_type" in df.columns:
        flickers = df[(df["fault_type"] == "harmless_flicker") & df["residual_z"].notna()]
        if not flickers.empty:
            ax_bot.scatter(
                pd.to_datetime(flickers[TIMESTAMP_COL], utc=True),
                flickers["residual_z"],
                color="#eab308",
                edgecolor="#713f12",
                marker="v",
                s=50,
                zorder=5,
                label="Harmless Flicker Spike",
            )

    ax_bot.set_ylabel("Signed Residual Z-Score (σ)", fontsize=11)
    ax_bot.set_xlabel("Timestamp (UTC)", fontsize=11)
    ax_bot.grid(True, linestyle=":", alpha=0.5)
    ax_bot.legend(loc="upper left", ncol=3, fontsize=9, framealpha=0.92)

    ax_bot.xaxis.set_major_locator(mdates.DayLocator())
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _fmt_num(val: Optional[float], fmt: str = ".2f") -> str:
    return f"{val:{fmt}}" if val is not None else "N/A"


def format_evaluation_summary(report: Dict[str, Any]) -> str:
    """Format strict 1-to-1 per-asset and system metrics across ML, Rule, and Hybrid."""
    lines: List[str] = []
    sep = "=" * 116
    sub_sep = "-" * 116

    lines.append(sep)
    lines.append("HELD-OUT TEST EVALUATION (STRICT 1-TO-1 INCIDENT MATCHING, DAYS 16–21)")
    lines.append(sep)
    lines.append(
        f"{'Asset':<14} | {'Mode':<9} | {'Prec':>6} | {'Recall':>6} | {'F1':>6} | "
        f"{'TP':>3} | {'FP':>3} | {'FN':>3} | {'False/Day':>9} | "
        f"{'OnsetLat(m/h)':>15} | {'DetLat(m/h)':>15}"
    )
    lines.append(sub_sep)

    for asset_id, m in report["assets"].items():
        for mode in DETECTION_MODES:
            mm = m["by_mechanism"][mode]
            onset_str = (
                f"{mm['mean_latency_from_onset_minutes']:.1f}m / "
                f"{mm['mean_latency_from_onset_hours']:.2f}h"
                if mm["mean_latency_from_onset_minutes"] is not None
                else "N/A"
            )
            det_str = (
                f"{mm['mean_latency_from_detectable_minutes']:.1f}m / "
                f"{mm['mean_latency_from_detectable_hours']:.2f}h"
                if mm["mean_latency_from_detectable_minutes"] is not None
                else "N/A"
            )
            lines.append(
                f"{asset_id:<14} | {mode:<9} | {mm['precision']:>6.4f} | {mm['recall']:>6.4f} | "
                f"{mm['f1']:>6.4f} | {mm['tp']:>3} | {mm['fp']:>3} | {mm['fn']:>3} | "
                f"{mm['false_alarms_per_day']:>9.4f} | {onset_str:>15} | {det_str:>15}"
            )
        lines.append(sub_sep)

    sys_m = report["system_summary"]
    for mode in DETECTION_MODES:
        sm = sys_m["by_mechanism"][mode]
        onset_str = (
            f"{sm['mean_latency_from_onset_minutes']:.1f}m / "
            f"{sm['mean_latency_from_onset_hours']:.2f}h"
            if sm["mean_latency_from_onset_minutes"] is not None
            else "N/A"
        )
        det_str = (
            f"{sm['mean_latency_from_detectable_minutes']:.1f}m / "
            f"{sm['mean_latency_from_detectable_hours']:.2f}h"
            if sm["mean_latency_from_detectable_minutes"] is not None
            else "N/A"
        )
        lines.append(
            f"{'SYSTEM TOTAL':<14} | {mode:<9} | {sm['precision']:>6.4f} | {sm['recall']:>6.4f} | "
            f"{sm['f1']:>6.4f} | {sm['tp']:>3} | {sm['fp']:>3} | {sm['fn']:>3} | "
            f"{sm['false_alarms_per_day_system']:>9.4f} | {onset_str:>15} | {det_str:>15}"
        )

    lines.append(sep)
    lines.append("SYSTEM LATENCY BREAKDOWN BY FAULT TYPE & DETECTION MECHANISM")
    lines.append(sub_sep)
    lines.append(
        f"{'Mechanism':<10} | {'Fault Type':<20} | {'Detected':>8} | "
        f"{'Onset Lat (min)':>15} | {'Onset Lat (hr)':>14} | "
        f"{'DetLat (min)':>12} | {'DetLat (hr)':>11}"
    )
    lines.append(sub_sep)

    for mode in DETECTION_MODES:
        for f_type in FAULT_LATENCY_TYPES:
            info = sys_m["by_mechanism"][mode]["latency_by_fault_type"][f_type]
            det_cnt = f"{info['detected_incidents']}/{info['total_incidents']}"
            lines.append(
                f"{mode:<10} | {f_type:<20} | {det_cnt:>8} | "
                f"{_fmt_num(info['mean_latency_from_onset_minutes']):>15} | "
                f"{_fmt_num(info['mean_latency_from_onset_hours'], '.3f'):>14} | "
                f"{_fmt_num(info['mean_latency_from_detectable_minutes']):>12} | "
                f"{_fmt_num(info['mean_latency_from_detectable_hours'], '.3f'):>11}"
            )
        lines.append(sub_sep)

    lines.append("GROUND-TRUTH INCIDENT ATTRIBUTION (TEST SPLIT)")
    lines.append(sub_sep)
    lines.append(
        f"{'Incident ID':<32} | {'Fault Type':<20} | {'Hybrid Trigger':<20} | "
        f"{'ML':>3} | {'Rule':>4} | {'OnsetLat':>10} | {'DetLat':>9}"
    )
    lines.append(sub_sep)
    for asset_id, m in report["assets"].items():
        for g in m["ground_truth_incidents"]:
            trig = g["hybrid_trigger_type"] or "MISSED"
            ml_ok = "Yes" if g["detected_by_ml_only"] else "No"
            ru_ok = "Yes" if g["detected_by_rule_only"] else "No"
            olat = (
                f"{g['hybrid_latency_from_onset_minutes']:.1f}m"
                if g["hybrid_latency_from_onset_minutes"] is not None
                else "N/A"
            )
            dlat = (
                f"{g['hybrid_latency_from_detectable_minutes']:.1f}m"
                if g["hybrid_latency_from_detectable_minutes"] is not None
                else "N/A"
            )
            lines.append(
                f"{g['incident_id']:<32} | {g['fault_type']:<20} | {trig:<20} | "
                f"{ml_ok:>3} | {ru_ok:>4} | {olat:>10} | {dlat:>9}"
            )
    lines.append(sep)
    return "\n".join(lines)


def format_energy_audit_summary(report: Dict[str, Any]) -> str:
    """Format Test split energy waste & root-cause diagnostics summary tables."""
    lines: List[str] = []
    sep = "=" * 116
    sub_sep = "-" * 116

    lines.append(sep)
    lines.append("ENERGY WASTE & ROOT-CAUSE DIAGNOSTICS AUDIT (HELD-OUT TEST SPLIT, $0.12/kWh)")
    lines.append(sep)
    lines.append(
        f"{'Asset':<14} | {'Incidents':>9} | {'Phys':>4} | {'Glitch':>6} | "
        f"{'Pred kWh':>10} | {'GT kWh':>10} | {'Pred Cost':>10} | {'GT Cost':>10} | "
        f"{'Err %':>7} | {'Phantom($)':>10}"
    )
    lines.append(sub_sep)

    for asset_id, m in report["assets"].items():
        ea = m["energy_audit"]
        lines.append(
            f"{asset_id:<14} | {ea['total_incidents']:>9} | {ea['physical_fault_count']:>4} | "
            f"{ea['sensor_glitch_count']:>6} | {ea['total_excess_kwh']:>10.2f} | "
            f"{ea['ground_truth_excess_kwh']:>10.2f} | ${ea['total_waste_cost_usd']:>9.2f} | "
            f"${ea['ground_truth_waste_cost_usd']:>9.2f} | "
            f"{ea['energy_estimation_error_pct']:>6.2f}% | "
            f"${ea['healthy_phantom_waste_cost_usd']:>9.2f}"
        )

    pea = report["system_summary"]["energy_audit"]
    lines.append(sub_sep)
    lines.append(
        f"{'PORTFOLIO':<14} | {pea['total_incidents']:>9} | {pea['physical_fault_count']:>4} | "
        f"{pea['sensor_glitch_count']:>6} | {pea['predicted_excess_kwh']:>10.2f} | "
        f"{pea['ground_truth_excess_kwh']:>10.2f} | ${pea['predicted_waste_cost_usd']:>9.2f} | "
        f"${pea['ground_truth_waste_cost_usd']:>9.2f} | "
        f"{pea['energy_estimation_error_pct']:>6.2f}% | "
        f"${pea['healthy_phantom_waste_cost_usd']:>9.2f}"
    )

    lines.append(sep)
    lines.append("PORTFOLIO ROOT-CAUSE BREAKDOWN")
    lines.append(sub_sep)
    lines.append(
        f"{'Root Cause Code':<25} | {'Category':<14} | {'Count':>5} | "
        f"{'Excess kWh':>12} | {'Waste Cost ($)':>14}"
    )
    lines.append(sub_sep)
    for code, info in sorted(pea["breakdown_by_root_cause"].items()):
        cat = "Physical" if info["is_physical_fault"] else "Sensor/Comms"
        lines.append(
            f"{code:<25} | {cat:<14} | {info['count']:>5} | "
            f"{info['excess_kwh']:>12.2f} | ${info['waste_cost_usd']:>13.2f}"
        )
    lines.append(sep)
    return "\n".join(lines)
