"""Tests for hybrid anomaly detection, incident debouncing, calibration, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.alarms import (
    calibrate_threshold,
    extract_incidents,
)
from src.config import ASSET_IDS, RANDOM_SEED, SPLIT_COL
from src.data_gen import generate_all_assets
from src.evaluate import (
    evaluate_asset_test,
    evaluate_system,
    plot_asset_diagnostics,
)
from src.features import transform_telemetry
from src.models import HybridAssetDetector, load_artifacts, save_artifacts


def _get_transformed_chiller() -> pd.DataFrame:
    datasets, _ = generate_all_assets(seed=RANDOM_SEED)
    return transform_telemetry(datasets["chiller_01"], "chiller_01")


def test_hybrid_detector_fit_and_deterministic_rules() -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()

    detector = HybridAssetDetector("chiller_01").fit(train_df)
    assert detector.train_r2 > 0.99
    assert 0.5 < detector.train_residual_std < 4.0

    # Construct synthetic test scenarios for OFF, STANDBY, dropout, and frozen rules
    ts = pd.date_range("2026-01-25 00:00:00", periods=14, freq="1min", tz="UTC")
    syn = pd.DataFrame(
        {
            "timestamp": ts,
            "asset_id": ["chiller_01"] * 14,
            "state": ["OFF"] * 4 + ["STANDBY"] * 4 + ["RUNNING"] * 6,
            "chilled_water_flow_lps": [0.0] * 4 + [3.5] * 4 + [40.0] * 6,
            "inlet_temp_c": [22.0] * 4 + [15.0] * 4 + [14.0] * 6,
            "outlet_temp_c": [22.0] * 4 + [14.5] * 4 + [7.5] * 6,
            "delta_t_c": [0.0] * 4 + [0.5] * 4 + [6.5] * 6,
            "power_kw": [0.0, 2.5, 2.5, 2.5, 8.5, 16.0, 2.0, 16.0, 185.0, 185.0, 185.0, 185.0, 185.0, 185.0],
            "is_missing": [0] * 8 + [1, 1, 1, 1, 1, 0],
            "is_frozen_sensor": [0] * 14,
        }
    )

    scored = detector.score(syn)
    # OFF violation on rows 1..3 (power_kw=2.5 > 1.0)
    assert scored.loc[0, "state_power_violation"] == False  # noqa: E712
    assert scored.loc[1:3, "state_power_violation"].all()
    # STANDBY violation on rows 5, 6, 7 (outside [5.0, 12.0])
    assert scored.loc[4, "state_power_violation"] == False  # noqa: E712
    assert scored.loc[5:7, "state_power_violation"].all()
    # Dropout >= 5 consecutive missing minutes triggers only at index 12 (5th missing min)
    assert not scored.loc[8:11, "comm_dropout_flag"].any()
    assert scored.loc[12, "comm_dropout_flag"] == True  # noqa: E712


def test_artifact_save_and_load_parity(tmp_path: Path) -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()
    val_df = df[df[SPLIT_COL] == "val"].copy()
    test_df = df[df[SPLIT_COL] == "test"].iloc[:500].copy()

    detector = HybridAssetDetector("chiller_01").fit(train_df)
    calibrate_threshold(detector, val_df)

    save_artifacts({"chiller_01": detector}, artifacts_dir=tmp_path)
    assert (tmp_path / "chiller_01_model.joblib").exists()
    assert (tmp_path / "chiller_01_metadata.json").exists()

    loaded = load_artifacts(artifacts_dir=tmp_path, asset_ids=["chiller_01"])["chiller_01"]
    assert loaded.calibrated_threshold == detector.calibrated_threshold
    assert np.isclose(loaded.train_residual_std, detector.train_residual_std)

    s_orig = detector.score(test_df)
    s_load = loaded.score(test_df)
    pd.testing.assert_frame_equal(s_orig, s_load)


def test_incident_persistence_debouncing_and_merging() -> None:
    ts = pd.date_range("2026-01-15 00:00:00", periods=30, freq="1min", tz="UTC")
    ml_anom = np.zeros(30, dtype=bool)
    # Harmless 1-min flicker at idx 1 & 2-min blip at idx 7-8 -> debounced (need >= 3 in 5 min)
    ml_anom[1] = True
    ml_anom[7:9] = True

    # Confirmed cluster 1: idx 12, 13, 14, 15; then 2-min healthy gap (16, 17); then cluster 2: 18, 19, 20
    # -> Should merge into ONE incident from idx 14 (confirm time) to idx 20!
    ml_anom[12:16] = True
    ml_anom[18:21] = True

    # 3-min healthy gap (21, 22, 23) followed by cluster 3: 24, 25, 26 -> SEPARATE incident (confirm at 26)
    ml_anom[24:27] = True

    scored = pd.DataFrame(
        {
            "timestamp": ts,
            "asset_id": ["pump_01"] * 30,
            "power_residual_kw": np.where(ml_anom, 12.5, 0.2),
            "ml_power_anomaly": ml_anom,
            "frozen_sensor_flag": np.zeros(30, dtype=bool),
            "state_power_violation": np.zeros(30, dtype=bool),
            "comm_dropout_flag": np.zeros(30, dtype=bool),
        }
    )

    inc = extract_incidents(scored, asset_id="pump_01")
    assert len(inc) == 2

    # First merged incident starts at confirmation idx 14 and ends at idx 20 (7 min)
    assert inc.loc[0, "start_time"] == ts[14]
    assert inc.loc[0, "end_time"] == ts[20]
    assert inc.loc[0, "duration_minutes"] == 7
    assert inc.loc[0, "trigger_type"] == "ml_power_residual"

    # Second separate incident starts at confirmation idx 26 and ends at idx 26 (1 min)
    assert inc.loc[1, "start_time"] == ts[26]
    assert inc.loc[1, "end_time"] == ts[26]


def test_calibration_evaluation_and_diagnostic_plot(tmp_path: Path) -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()
    val_df = df[df[SPLIT_COL] == "val"].copy()
    test_df = df[df[SPLIT_COL] == "test"].copy()

    detector = HybridAssetDetector("chiller_01").fit(train_df)
    cal = calibrate_threshold(detector, val_df)

    assert len(cal.sweep_df) == 17  # 2.0 to 6.0 step 0.25
    assert 2.0 <= cal.best_threshold <= 6.0
    assert cal.healthy_val_p99 > 1.5

    res = evaluate_asset_test(detector, test_df)
    report = evaluate_system({"chiller_01": res}, {"chiller_01": cal})

    assert res.metrics["precision"] > 0.7
    assert res.metrics["recall"] > 0.7
    assert "power_surge" in res.metrics["latency_by_fault_type"]
    assert "gradual_degradation" in res.metrics["latency_by_fault_type"]
    assert "frozen_sensor" in res.metrics["latency_by_fault_type"]
    assert "dropout" in res.metrics["latency_by_fault_type"]
    assert report["system_summary"]["n_assets"] == 1

    fig_path = plot_asset_diagnostics(
        scored_df=res.scored_df,
        pred_incidents=res.pred_incidents,
        gt_intervals=res.gt_intervals,
        threshold=detector.calibrated_threshold,
        asset_id="chiller_01",
        output_path=tmp_path / "chiller_01_diagnostics.png",
    )
    assert fig_path.exists()
    assert fig_path.stat().st_size > 10_000
