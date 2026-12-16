"""Evaluation metrics, latency breakdown, JSON reporting, and diagnostic plots."""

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
    extract_ground_truth_intervals,
    extract_incidents,
    score_incident_overlap,
)
from src.config import (
    ASSET_CONFIGS,
    FIGURES_DIR,
    REPORTS_DIR,
    SPLIT_COL,
    STATE_COL,
    TEST_DAYS,
    TIMESTAMP_COL,
)
from src.models import HybridAssetDetector

FAULT_LATENCY_TYPES: Tuple[str, ...] = (
    "power_surge",
    "gradual_degradation",
    "frozen_sensor",
    "dropout",
)


@dataclass
class AssetEvaluationResult:
    """Complete evaluation outputs for one asset on the held-out Test split."""

    asset_id: str
    metrics: Dict[str, Any]
    latency_by_fault_type: Dict[str, Dict[str, Any]]
    pred_incidents: pd.DataFrame
    gt_intervals: List[GroundTruthInterval]
    scored_df: pd.DataFrame


def _compute_latency_breakdown(
    pred_incidents: pd.DataFrame,
    gt_intervals: Sequence[GroundTruthInterval],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Compute per-incident and per-fault-type detection latencies."""
    pred_starts = (
        pd.to_datetime(pred_incidents["start_time"], utc=True).tolist()
        if not pred_incidents.empty
        else []
    )
    pred_ends = (
        pd.to_datetime(pred_incidents["end_time"], utc=True).tolist()
        if not pred_incidents.empty
        else []
    )

    per_gt_records: List[Dict[str, Any]] = []
    for g in gt_intervals:
        overlapping = [
            p_s for p_s, p_e in zip(pred_starts, pred_ends)
            if p_s <= g.end_time and p_e >= g.start_time
        ]
        detected = len(overlapping) > 0
        if detected:
            first_alert = min(overlapping)
            lat_min = max(0.0, (first_alert - g.start_time).total_seconds() / 60.0)
            lat_hr = lat_min / 60.0
        else:
            first_alert = None
            lat_min = None
            lat_hr = None

        per_gt_records.append(
            {
                "incident_id": g.incident_id,
                "fault_type": g.fault_type,
                "start_time": g.start_time.isoformat(),
                "end_time": g.end_time.isoformat(),
                "duration_minutes": g.duration_minutes,
                "detected": detected,
                "first_alert_time": first_alert.isoformat() if first_alert is not None else None,
                "latency_minutes": round(lat_min, 2) if lat_min is not None else None,
                "latency_hours": round(lat_hr, 4) if lat_hr is not None else None,
            }
        )

    by_type: Dict[str, Dict[str, Any]] = {}
    for f_type in FAULT_LATENCY_TYPES:
        subset = [r for r in per_gt_records if r["fault_type"] == f_type]
        detected_lats = [r["latency_minutes"] for r in subset if r["latency_minutes"] is not None]
        if detected_lats:
            mean_m = float(np.mean(detected_lats))
            min_m = float(np.min(detected_lats))
            max_m = float(np.max(detected_lats))
            by_type[f_type] = {
                "total_incidents": len(subset),
                "detected_incidents": len(detected_lats),
                "mean_latency_minutes": round(mean_m, 2),
                "mean_latency_hours": round(mean_m / 60.0, 4),
                "min_latency_minutes": round(min_m, 2),
                "max_latency_minutes": round(max_m, 2),
            }
        else:
            by_type[f_type] = {
                "total_incidents": len(subset),
                "detected_incidents": 0,
                "mean_latency_minutes": None,
                "mean_latency_hours": None,
                "min_latency_minutes": None,
                "max_latency_minutes": None,
            }

    return per_gt_records, by_type


def evaluate_asset_test(
    detector: HybridAssetDetector,
    test_df: pd.DataFrame,
    test_days: Optional[float] = None,
) -> AssetEvaluationResult:
    """Evaluate a calibrated detector on the held-out Test split."""
    if SPLIT_COL in test_df.columns:
        test_sub = test_df[test_df[SPLIT_COL] == "test"].copy()
        if test_sub.empty:
            raise ValueError("Test DataFrame has no rows with split == 'test'.")
    else:
        test_sub = test_df.copy()

    days = float(TEST_DAYS[1] - TEST_DAYS[0] + 1) if test_days is None else float(test_days)
    scored_df = detector.score(test_sub)
    pred_incidents = extract_incidents(scored_df, asset_id=detector.asset_id)
    gt_intervals = extract_ground_truth_intervals(test_sub, asset_id=detector.asset_id)

    overlap = score_incident_overlap(pred_incidents, gt_intervals)
    per_gt_records, by_type = _compute_latency_breakdown(pred_incidents, gt_intervals)

    detected_lats = [r["latency_minutes"] for r in per_gt_records if r["latency_minutes"] is not None]
    mean_lat_min = float(np.mean(detected_lats)) if detected_lats else None
    mean_lat_hr = mean_lat_min / 60.0 if mean_lat_min is not None else None

    # Healthy RUNNING regression accuracy on Test (sanity check)
    healthy_run = (
        (scored_df[STATE_COL] == "RUNNING")
        & scored_df["expected_power_kw"].notna()
        & scored_df["power_kw"].notna()
    )
    if "is_fault" in scored_df.columns:
        healthy_run &= ~scored_df["is_fault"].astype(bool)
    if "fault_type" in scored_df.columns:
        healthy_run &= scored_df["fault_type"] == "none"

    if healthy_run.any():
        healthy_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        scored_df.loc[healthy_run, "power_kw"]
                        - scored_df.loc[healthy_run, "expected_power_kw"]
                    ) ** 2
                )
            )
        )
    else:
        healthy_rmse = 0.0

    # Serialize predicted incidents cleanly
    pred_records: List[Dict[str, Any]] = []
    for _, row in pred_incidents.iterrows():
        pred_records.append(
            {
                "asset_id": str(row["asset_id"]),
                "start_time": pd.Timestamp(row["start_time"]).isoformat(),
                "end_time": pd.Timestamp(row["end_time"]).isoformat(),
                "duration_minutes": int(row["duration_minutes"]),
                "max_residual_kw": float(row["max_residual_kw"]),
                "mean_residual_kw": float(row["mean_residual_kw"]),
                "trigger_type": str(row["trigger_type"]),
            }
        )

    metrics: Dict[str, Any] = {
        "asset_id": detector.asset_id,
        "test_days": days,
        "calibrated_threshold": float(detector.calibrated_threshold),
        "val_healthy_p99": detector.val_healthy_p99,
        "train_r2": round(detector.train_r2, 6),
        "train_rmse_kw": round(detector.train_rmse_kw, 4),
        "train_residual_std_kw": round(detector.train_residual_std, 4),
        "test_healthy_rmse_kw": round(healthy_rmse, 4),
        "precision": round(overlap["precision"], 4),
        "recall": round(overlap["recall"], 4),
        "f1": round(overlap["f1"], 4),
        "tp_predicted": int(overlap["tp_predicted"]),
        "false_incidents": int(overlap["false_incidents"]),
        "false_alarms_per_day": round(overlap["false_incidents"] / days, 4),
        "tp_ground_truth": int(overlap["tp_ground_truth"]),
        "missed_ground_truth": int(overlap["missed_ground_truth"]),
        "total_predicted_incidents": int(len(pred_incidents)),
        "total_ground_truth_intervals": int(len(gt_intervals)),
        "mean_latency_minutes": round(mean_lat_min, 2) if mean_lat_min is not None else None,
        "mean_latency_hours": round(mean_lat_hr, 4) if mean_lat_hr is not None else None,
        "latency_by_fault_type": by_type,
        "ground_truth_incidents": per_gt_records,
        "predicted_incidents": pred_records,
    }

    return AssetEvaluationResult(
        asset_id=detector.asset_id,
        metrics=metrics,
        latency_by_fault_type=by_type,
        pred_incidents=pred_incidents,
        gt_intervals=gt_intervals,
        scored_df=scored_df,
    )


def evaluate_system(
    asset_results: Dict[str, AssetEvaluationResult],
    calibration_results: Optional[Dict[str, CalibrationResult]] = None,
) -> Dict[str, Any]:
    """Build combined per-asset and system-level evaluation report."""
    per_asset: Dict[str, Any] = {}
    all_gt_records: List[Dict[str, Any]] = []

    tot_tp_pred = 0
    tot_fp_pred = 0
    tot_tp_gt = 0
    tot_fn_gt = 0
    tot_days = 0.0
    test_days_per_asset = 0.0

    for asset_id, res in asset_results.items():
        m = dict(res.metrics)
        if calibration_results and asset_id in calibration_results:
            cal = calibration_results[asset_id]
            m["calibration"] = {
                "best_threshold": cal.best_threshold,
                "val_f1": round(cal.best_f1, 4),
                "val_precision": round(cal.best_precision, 4),
                "val_recall": round(cal.best_recall, 4),
                "healthy_val_abs_z_p99": round(cal.healthy_val_p99, 4),
                "healthy_val_signed_z_p99": round(cal.healthy_val_signed_p99, 4),
            }
        per_asset[asset_id] = m

        tot_tp_pred += m["tp_predicted"]
        tot_fp_pred += m["false_incidents"]
        tot_tp_gt += m["tp_ground_truth"]
        tot_fn_gt += m["missed_ground_truth"]
        tot_days += m["test_days"]
        test_days_per_asset = m["test_days"]
        all_gt_records.extend(m["ground_truth_incidents"])

    total_pred = tot_tp_pred + tot_fp_pred
    total_gt = tot_tp_gt + tot_fn_gt

    sys_precision = tot_tp_pred / total_pred if total_pred > 0 else 1.0
    sys_recall = tot_tp_gt / total_gt if total_gt > 0 else 1.0
    sys_f1 = (
        2.0 * sys_precision * sys_recall / (sys_precision + sys_recall)
        if (sys_precision + sys_recall) > 0.0
        else 0.0
    )

    all_lats = [r["latency_minutes"] for r in all_gt_records if r["latency_minutes"] is not None]
    sys_lat_min = float(np.mean(all_lats)) if all_lats else None
    sys_lat_hr = sys_lat_min / 60.0 if sys_lat_min is not None else None

    sys_latency_by_type: Dict[str, Dict[str, Any]] = {}
    for f_type in FAULT_LATENCY_TYPES:
        sub = [r for r in all_gt_records if r["fault_type"] == f_type]
        lats = [r["latency_minutes"] for r in sub if r["latency_minutes"] is not None]
        if lats:
            mean_m = float(np.mean(lats))
            sys_latency_by_type[f_type] = {
                "total_incidents": len(sub),
                "detected_incidents": len(lats),
                "mean_latency_minutes": round(mean_m, 2),
                "mean_latency_hours": round(mean_m / 60.0, 4),
            }
        else:
            sys_latency_by_type[f_type] = {
                "total_incidents": len(sub),
                "detected_incidents": 0,
                "mean_latency_minutes": None,
                "mean_latency_hours": None,
            }

    system_summary: Dict[str, Any] = {
        "n_assets": len(asset_results),
        "test_days_per_asset": test_days_per_asset,
        "total_asset_days": tot_days,
        "precision": round(sys_precision, 4),
        "recall": round(sys_recall, 4),
        "f1": round(sys_f1, 4),
        "tp_predicted": tot_tp_pred,
        "false_incidents": tot_fp_pred,
        "false_alarms_per_day_system": round(
            tot_fp_pred / max(test_days_per_asset, 1.0), 4
        ),
        "false_alarms_per_asset_day": round(tot_fp_pred / max(tot_days, 1.0), 4),
        "tp_ground_truth": tot_tp_gt,
        "missed_ground_truth": tot_fn_gt,
        "mean_latency_minutes": round(sys_lat_min, 2) if sys_lat_min is not None else None,
        "mean_latency_hours": round(sys_lat_hr, 4) if sys_lat_hr is not None else None,
        "latency_by_fault_type": sys_latency_by_type,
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

    # ---- Top Panel: Raw Power vs Predicted Expected Power ----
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

    # Ground-truth fault / dropout shaded regions (light red)
    pred_starts = (
        pd.to_datetime(pred_incidents["start_time"], utc=True).tolist()
        if not pred_incidents.empty
        else []
    )
    pred_ends = (
        pd.to_datetime(pred_incidents["end_time"], utc=True).tolist()
        if not pred_incidents.empty
        else []
    )

    gt_labeled = False
    missed_labeled = False
    for g in gt_intervals:
        is_detected = any(
            p_s <= g.end_time and p_e >= g.start_time
            for p_s, p_e in zip(pred_starts, pred_ends)
        )
        # Pad 1-min visual width slightly for short events so shading remains legible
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

    # Detected incident regions (light teal/blue-green hatched)
    det_labeled = False
    for _, inc in pred_incidents.iterrows():
        s_t = pd.Timestamp(inc["start_time"])
        e_t = pd.Timestamp(inc["end_time"]) + pd.Timedelta(minutes=1)
        lbl = "Detected Incident" if not det_labeled else None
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

    # Mark harmless flickers to show debouncing against 1-min blips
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

    # ---- Bottom Panel: Normalized Residual Score (residual_z) & Threshold ----
    ax_bot.plot(
        ts,
        df["residual_z"],
        color="#4f46e5",
        linewidth=0.8,
        alpha=0.88,
        label="Normalized Residual (residual_z)",
        zorder=3,
    )
    ax_bot.axhline(
        threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Calibrated Threshold (±{threshold:.2f}σ)",
        zorder=4,
    )
    ax_bot.axhline(
        -threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=1.1,
        alpha=0.75,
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

    ax_bot.set_ylabel("Residual Z-Score (σ)", fontsize=11)
    ax_bot.set_xlabel("Timestamp (UTC)", fontsize=11)
    ax_bot.grid(True, linestyle=":", alpha=0.5)
    ax_bot.legend(loc="upper left", ncol=3, fontsize=9, framealpha=0.92)

    ax_bot.xaxis.set_major_locator(mdates.DayLocator())
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def format_evaluation_summary(report: Dict[str, Any]) -> str:
    """Format per-asset and system-level Test metrics as readable console tables."""
    lines: List[str] = []
    sep = "=" * 100
    sub_sep = "-" * 100

    lines.append(sep)
    lines.append("HELD-OUT TEST EVALUATION SUMMARY (DAYS 16–21)")
    lines.append(sep)
    lines.append(
        f"{'Asset':<15} | {'Thresh':>6} | {'ValP99':>6} | {'Prec':>6} | "
        f"{'Recall':>6} | {'F1':>6} | {'False/Day':>9} | {'MeanLat(m)':>10} | {'MeanLat(h)':>10}"
    )
    lines.append(sub_sep)

    for asset_id, m in report["assets"].items():
        val_p99 = f"{m['val_healthy_p99']:.2f}" if m["val_healthy_p99"] is not None else "N/A"
        lat_m = f"{m['mean_latency_minutes']:.2f}" if m["mean_latency_minutes"] is not None else "N/A"
        lat_h = f"{m['mean_latency_hours']:.3f}" if m["mean_latency_hours"] is not None else "N/A"
        lines.append(
            f"{asset_id:<15} | {m['calibrated_threshold']:>6.2f} | {val_p99:>6} | "
            f"{m['precision']:>6.4f} | {m['recall']:>6.4f} | {m['f1']:>6.4f} | "
            f"{m['false_alarms_per_day']:>9.4f} | {lat_m:>10} | {lat_h:>10}"
        )

    sys_m = report["system_summary"]
    sys_lat_m = (
        f"{sys_m['mean_latency_minutes']:.2f}"
        if sys_m["mean_latency_minutes"] is not None
        else "N/A"
    )
    sys_lat_h = (
        f"{sys_m['mean_latency_hours']:.3f}"
        if sys_m["mean_latency_hours"] is not None
        else "N/A"
    )
    lines.append(sub_sep)
    lines.append(
        f"{'SYSTEM TOTAL':<15} | {'--':>6} | {'--':>6} | "
        f"{sys_m['precision']:>6.4f} | {sys_m['recall']:>6.4f} | {sys_m['f1']:>6.4f} | "
        f"{sys_m['false_alarms_per_day_system']:>9.4f} | {sys_lat_m:>10} | {sys_lat_h:>10}"
    )
    lines.append(sep)
    lines.append("DETECTION LATENCY BREAKDOWN BY FAULT TYPE (TEST SPLIT)")
    lines.append(sub_sep)
    lines.append(
        f"{'Scope':<15} | {'Fault Type':<22} | {'Detected':>8} | "
        f"{'MeanLat(m)':>10} | {'MeanLat(h)':>10}"
    )
    lines.append(sub_sep)

    for asset_id, m in report["assets"].items():
        for f_type in FAULT_LATENCY_TYPES:
            info = m["latency_by_fault_type"][f_type]
            det_str = f"{info['detected_incidents']}/{info['total_incidents']}"
            lm = f"{info['mean_latency_minutes']:.2f}" if info["mean_latency_minutes"] is not None else "N/A"
            lh = f"{info['mean_latency_hours']:.3f}" if info["mean_latency_hours"] is not None else "N/A"
            lines.append(f"{asset_id:<15} | {f_type:<22} | {det_str:>8} | {lm:>10} | {lh:>10}")

    lines.append(sub_sep)
    for f_type in FAULT_LATENCY_TYPES:
        info = sys_m["latency_by_fault_type"][f_type]
        det_str = f"{info['detected_incidents']}/{info['total_incidents']}"
        lm = f"{info['mean_latency_minutes']:.2f}" if info["mean_latency_minutes"] is not None else "N/A"
        lh = f"{info['mean_latency_hours']:.3f}" if info["mean_latency_hours"] is not None else "N/A"
        lines.append(f"{'SYSTEM':<15} | {f_type:<22} | {det_str:>8} | {lm:>10} | {lh:>10}")
    lines.append(sep)
    return "\n".join(lines)
