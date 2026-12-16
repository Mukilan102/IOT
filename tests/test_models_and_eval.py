"""Tests for hybrid anomaly detection, 1-to-1 matching, signed residuals, latency, and attribution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.alarms import (
    GroundTruthInterval,
    calibrate_threshold,
    extract_incidents,
    match_incidents_one_to_one,
    merge_incidents,
)
from src.config import RANDOM_SEED, SPLIT_COL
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
    assert scored.loc[0, "state_power_violation"] == False  # noqa: E712
    assert scored.loc[1:3, "state_power_violation"].all()
    assert scored.loc[4, "state_power_violation"] == False  # noqa: E712
    assert scored.loc[5:7, "state_power_violation"].all()
    assert not scored.loc[8:11, "comm_dropout_flag"].any()
    assert scored.loc[12, "comm_dropout_flag"] == True  # noqa: E712


def test_signed_and_absolute_residual_scores() -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()

    # High-power focused (low-power reported separately)
    detector = HybridAssetDetector(
        "chiller_01",
        high_power_threshold=3.0,
        low_power_threshold=2.5,
        enable_high_power_detection=True,
        enable_low_power_detection=True,
        include_low_power_in_primary_ml=False,
    ).fit(train_df)

    ts = pd.date_range("2026-01-25 00:00:00", periods=12, freq="1min", tz="UTC")
    base_row = train_df[train_df["state"] == "RUNNING"].iloc[0]
    expected_nominal = float(detector.pipeline.predict(
        np.array([[
            base_row["chilled_water_flow_lps"],
            base_row["inlet_temp_c"],
            base_row["outlet_temp_c"],
            base_row["delta_t_c"],
        ]])
    )[0])

    # Rows 0-3: healthy; Rows 4-7: +20 kW excess; Rows 8-11: -20 kW under-consumption
    power_vals = (
        [expected_nominal] * 4
        + [expected_nominal + 20.0] * 4
        + [expected_nominal - 20.0] * 4
    )
    syn = pd.DataFrame(
        {
            "timestamp": ts,
            "asset_id": ["chiller_01"] * 12,
            "state": ["RUNNING"] * 12,
            "chilled_water_flow_lps": [float(base_row["chilled_water_flow_lps"])] * 12,
            "inlet_temp_c": [float(base_row["inlet_temp_c"])] * 12,
            "outlet_temp_c": [float(base_row["outlet_temp_c"])] * 12,
            "delta_t_c": [float(base_row["delta_t_c"])] * 12,
            "power_kw": power_vals,
            "is_missing": [0] * 12,
            "is_frozen_sensor": [0] * 12,
        }
    )

    scored = detector.score(syn)
    # Signed residual preserved
    assert (scored.loc[4:7, "power_residual_kw"] > 15.0).all()
    assert (scored.loc[8:11, "power_residual_kw"] < -15.0).all()

    # Positive/negative/absolute z-scores
    assert (scored.loc[4:7, "positive_residual_z"] > 5.0).all()
    assert (scored.loc[4:7, "negative_residual_z"] == 0.0).all()
    assert (scored.loc[8:11, "negative_residual_z"] > 5.0).all()
    assert (scored.loc[8:11, "positive_residual_z"] == 0.0).all()
    assert np.allclose(
        scored["absolute_residual_z"],
        np.maximum(scored["positive_residual_z"], scored["negative_residual_z"]),
    )

    # Energy inefficiency ml_power_anomaly flags ONLY high power; low power reported separately
    assert scored.loc[4:7, "ml_power_anomaly"].all()
    assert not scored.loc[8:11, "ml_power_anomaly"].any()
    assert scored.loc[8:11, "ml_low_power_anomaly"].all()

    high_inc = extract_incidents(scored, "chiller_01", mode="ml_only")
    low_inc = extract_incidents(scored, "chiller_01", mode="low_power")
    assert len(high_inc) == 1 and high_inc.loc[0, "trigger_type"] == "ml_power_residual"
    assert len(low_inc) == 1 and low_inc.loc[0, "trigger_type"] == "ml_low_power_residual"


def test_strict_one_to_one_matching_edge_cases() -> None:
    t0 = pd.Timestamp("2026-01-16 00:00:00", tz="UTC")

    def gt(inc_id: str, s_m: int, e_m: int) -> GroundTruthInterval:
        return GroundTruthInterval(
            asset_id="chiller_01",
            incident_id=inc_id,
            fault_type="power_surge",
            is_fault=True,
            start_time=t0 + pd.Timedelta(minutes=s_m),
            end_time=t0 + pd.Timedelta(minutes=e_m),
            duration_minutes=e_m - s_m + 1,
            detectable_start_time=t0 + pd.Timedelta(minutes=s_m),
        )

    def pred_df(spans: list[tuple[int, int, str]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "asset_id": "chiller_01",
                    "start_time": t0 + pd.Timedelta(minutes=s),
                    "end_time": t0 + pd.Timedelta(minutes=e),
                    "duration_minutes": e - s + 1,
                    "max_residual_kw": 20.0,
                    "mean_residual_kw": 15.0,
                    "trigger_type": trig,
                    "detection_source": "ml" if "ml" in trig else "rule",
                }
                for s, e, trig in spans
            ]
        )

    # 1) 3 predicted segments overlapping 1 GT -> TP=1, FP=2, FN=0 (Precision=1/3, Recall=1.0)
    res_frag = match_incidents_one_to_one(
        pred_df([(5, 20, "ml_power_residual"), (30, 45, "ml_power_residual"), (60, 80, "ml_power_residual")]),
        [gt("g1", 0, 100)],
    )
    assert res_frag.tp == 1 and res_frag.fp == 2 and res_frag.fn == 0
    assert np.isclose(res_frag.precision, 1.0 / 3.0)
    assert np.isclose(res_frag.recall, 1.0)
    assert res_frag.matched_pairs[0].pred_idx == 0  # earliest alert matched

    # 2) 1 wide predicted incident spanning 2 GT incidents -> TP=1, FP=0, FN=1
    res_wide = match_incidents_one_to_one(
        pred_df([(0, 100, "ml_power_residual")]),
        [gt("g1", 5, 20), gt("g2", 50, 70)],
    )
    assert res_wide.tp == 1 and res_wide.fp == 0 and res_wide.fn == 1
    assert np.isclose(res_wide.precision, 1.0)
    assert np.isclose(res_wide.recall, 0.5)

    # 3) Duplicate identical predictions -> TP=1, FP=1
    res_dup = match_incidents_one_to_one(
        pred_df([(2, 15, "ml_power_residual"), (2, 15, "frozen_sensor")]),
        [gt("g1", 0, 20)],
    )
    assert res_dup.tp == 1 and res_dup.fp == 1 and res_dup.fn == 0

    # 4) Bipartite optimality: p0 overlaps [g0, g1], p1 overlaps [g1] -> TP=2
    res_bip = match_incidents_one_to_one(
        pred_df([(0, 60, "ml_power_residual"), (55, 65, "ml_power_residual")]),
        [gt("g0", 0, 15), gt("g1", 50, 70)],
    )
    assert res_bip.tp == 2 and res_bip.fp == 0 and res_bip.fn == 0


def test_merge_preserves_trigger_type_and_source() -> None:
    t0 = pd.Timestamp("2026-01-16 00:00:00", tz="UTC")
    df = pd.DataFrame(
        [
            {
                "asset_id": "pump_01",
                "start_time": t0,
                "end_time": t0 + pd.Timedelta(minutes=10),
                "duration_minutes": 11,
                "max_residual_kw": 10.0,
                "mean_residual_kw": 8.0,
                "trigger_type": "ml_power_residual",
                "detection_source": "ml",
            },
            {
                # Only 1-min gap, but DIFFERENT trigger_type -> must NOT merge!
                "asset_id": "pump_01",
                "start_time": t0 + pd.Timedelta(minutes=12),
                "end_time": t0 + pd.Timedelta(minutes=20),
                "duration_minutes": 9,
                "max_residual_kw": 0.0,
                "mean_residual_kw": 0.0,
                "trigger_type": "frozen_sensor",
                "detection_source": "rule",
            },
            {
                # 2-min gap from first ml_power_residual? Wait: 10 -> 13 is 2 healthy mins -> merges with first!
                "asset_id": "pump_01",
                "start_time": t0 + pd.Timedelta(minutes=13),
                "end_time": t0 + pd.Timedelta(minutes=18),
                "duration_minutes": 6,
                "max_residual_kw": 14.0,
                "mean_residual_kw": 12.0,
                "trigger_type": "ml_power_residual",
                "detection_source": "ml",
            },
        ]
    )
    merged = merge_incidents(df, merge_gap_minutes=2)
    assert len(merged) == 2
    assert set(merged["trigger_type"]) == {"ml_power_residual", "frozen_sensor"}
    ml_row = merged[merged["trigger_type"] == "ml_power_residual"].iloc[0]
    assert ml_row["detection_source"] == "ml"
    assert ml_row["end_time"] == t0 + pd.Timedelta(minutes=18)


def test_gradual_degradation_latency_audit_and_synthetic_timestamps() -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()
    val_df = df[df[SPLIT_COL] == "val"].copy()
    test_df = df[df[SPLIT_COL] == "test"].copy()

    detector = HybridAssetDetector("chiller_01").fit(train_df)
    calibrate_threshold(detector, val_df)

    # Synthetic test verifying onset latency vs detectable-onset latency with known timestamps
    base_row = train_df[train_df["state"] == "RUNNING"].iloc[0]
    expected_nom = float(detector.pipeline.predict(
        np.array([[
            base_row["chilled_water_flow_lps"],
            base_row["inlet_temp_c"],
            base_row["outlet_temp_c"],
            base_row["delta_t_c"],
        ]])
    )[0])

    n = 100
    ts = pd.date_range("2026-01-25 00:00:00", periods=n, freq="1min", tz="UTC")
    # Gradual ramp over 100 minutes: 0% for first 60 min, then exceeds threshold at idx 60
    excess_kw = np.zeros(n, dtype=float)
    excess_kw[10:60] = np.linspace(0.0, 3.0, 50)  # < threshold * std (~11.6 kW)
    excess_kw[60:] = 25.0  # clearly detectable starting at idx 60; 3-of-5 confirms at idx 62

    syn = pd.DataFrame(
        {
            "timestamp": ts,
            "asset_id": ["chiller_01"] * n,
            "state": ["RUNNING"] * n,
            "chilled_water_flow_lps": [float(base_row["chilled_water_flow_lps"])] * n,
            "inlet_temp_c": [float(base_row["inlet_temp_c"])] * n,
            "outlet_temp_c": [float(base_row["outlet_temp_c"])] * n,
            "delta_t_c": [float(base_row["delta_t_c"])] * n,
            "power_kw": expected_nom + excess_kw,
            "true_expected_power_kw": [expected_nom] * n,
            "is_missing": [0] * n,
            "is_frozen_sensor": [0] * n,
            "is_fault": [i >= 10 for i in range(n)],
            "fault_type": ["gradual_degradation" if i >= 10 else "none" for i in range(n)],
            "incident_id": ["syn_deg_01" if i >= 10 else "none" for i in range(n)],
        }
    )

    res_syn = evaluate_asset_test(detector, syn, test_days=1.0)
    gt_info = res_syn.metrics["ground_truth_incidents"][0]
    # Injection started at idx 10, 5-min smoothed excess crosses detectability at idx 61,
    # and 3-of-5 persistence confirms at idx 62 -> 52.0m from onset vs 1.0m from detectable
    assert gt_info["hybrid_trigger_type"] == "ml_power_residual"
    assert gt_info["hybrid_latency_from_onset_minutes"] == 52.0
    assert gt_info["hybrid_latency_from_detectable_minutes"] == 1.0

    # Real Test split audit: gradual degradation detected by ML with multi-hour onset latency
    res_real = evaluate_asset_test(detector, test_df)
    deg_entries = [
        g for g in res_real.metrics["ground_truth_incidents"]
        if g["fault_type"] == "gradual_degradation"
    ]
    assert len(deg_entries) == 1
    deg = deg_entries[0]
    assert deg["detected_by_ml_only"] is True
    assert deg["detected_by_rule_only"] is False
    assert deg["hybrid_trigger_type"] == "ml_power_residual"
    assert deg["hybrid_latency_from_onset_minutes"] > 120.0


def test_artifact_save_and_load_parity(tmp_path: Path) -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()
    val_df = df[df[SPLIT_COL] == "val"].copy()
    test_df = df[df[SPLIT_COL] == "test"].iloc[:500].copy()

    detector = HybridAssetDetector("chiller_01").fit(train_df)
    calibrate_threshold(detector, val_df)

    save_artifacts({"chiller_01": detector}, artifacts_dir=tmp_path)
    loaded = load_artifacts(artifacts_dir=tmp_path, asset_ids=["chiller_01"])["chiller_01"]
    assert loaded.high_power_threshold == detector.high_power_threshold
    assert loaded.low_power_threshold == detector.low_power_threshold
    assert np.isclose(loaded.train_residual_std, detector.train_residual_std)

    pd.testing.assert_frame_equal(detector.score(test_df), loaded.score(test_df))


def test_calibration_evaluation_and_diagnostic_plot(tmp_path: Path) -> None:
    df = _get_transformed_chiller()
    train_df = df[df[SPLIT_COL] == "train"].copy()
    val_df = df[df[SPLIT_COL] == "val"].copy()
    test_df = df[df[SPLIT_COL] == "test"].copy()

    detector = HybridAssetDetector("chiller_01").fit(train_df)
    cal = calibrate_threshold(detector, val_df)

    assert len(cal.sweep_df) == 17
    assert 2.0 <= cal.best_threshold <= 6.0
    assert cal.healthy_val_p99 > 1.5

    res = evaluate_asset_test(detector, test_df)
    report = evaluate_system({"chiller_01": res}, {"chiller_01": cal})

    assert set(res.metrics["by_mechanism"].keys()) == {"ml_only", "rule_only", "hybrid"}
    assert set(report["system_summary"]["by_mechanism"].keys()) == {"ml_only", "rule_only", "hybrid"}
    assert res.metrics["recall"] == 1.0

    fig_path = plot_asset_diagnostics(
        scored_df=res.scored_df,
        pred_incidents=res.pred_incidents_by_mode["hybrid"],
        gt_intervals=res.gt_intervals,
        threshold=detector.high_power_threshold,
        low_power_threshold=detector.low_power_threshold,
        asset_id="chiller_01",
        output_path=tmp_path / "chiller_01_diagnostics.png",
    )
    assert fig_path.exists()
    assert fig_path.stat().st_size > 10_000
