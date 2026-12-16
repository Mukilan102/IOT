"""Tests for leakage-free cleaning, frozen-sensor detection, and train-serve parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ASSET_CONFIGS, ASSET_IDS, GROUND_TRUTH_COLS, RANDOM_SEED, TOTAL_TIMESTAMPS
from src.data_gen import generate_all_assets
from src.features import get_feature_columns, split_features_and_targets, transform_telemetry


def test_full_dataset_reindexing_and_target_separation() -> None:
    datasets, _ = generate_all_assets(seed=RANDOM_SEED)
    for asset_id in ASSET_IDS:
        raw_df = datasets[asset_id]
        transformed = transform_telemetry(raw_df, asset_id)

        assert len(transformed) == TOTAL_TIMESTAMPS
        assert int(transformed["is_missing"].sum()) == TOTAL_TIMESTAMPS - len(raw_df)
        assert int(transformed["is_outlier"].sum()) == 8

        x_df, y_df = split_features_and_targets(transformed, asset_id)
        assert list(x_df.columns) == get_feature_columns(asset_id)
        assert not any(col in x_df.columns for col in GROUND_TRUTH_COLS)
        assert y_df is not None and set(GROUND_TRUTH_COLS).issubset(y_df.columns)


def test_prefix_invariance_train_serve_parity() -> None:
    """Transforming prefix [0..cutoff] must equal transforming full history sliced at cutoff."""
    datasets, _ = generate_all_assets(seed=RANDOM_SEED)
    raw_df = datasets["chiller_01"]
    full_transformed = transform_telemetry(raw_df, "chiller_01")

    # Test multiple cutoffs spanning val & test (including post-dropout & degradation)
    feature_cols = get_feature_columns("chiller_01")
    for cutoff_idx in (15000, 20000, 25000):
        prefix_raw = raw_df.iloc[:cutoff_idx].copy()
        last_ts = pd.to_datetime(prefix_raw["timestamp"].iloc[-1], utc=True)

        prefix_transformed = transform_telemetry(prefix_raw, "chiller_01")
        full_slice = full_transformed[full_transformed["timestamp"] <= last_ts].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            prefix_transformed[feature_cols].reset_index(drop=True),
            full_slice[feature_cols],
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )


def test_serving_window_without_ground_truth_columns() -> None:
    """Live API serving window lacks split and ground-truth columns."""
    datasets, _ = generate_all_assets(seed=RANDOM_SEED)
    raw_df = datasets["compressor_01"]
    live_window = raw_df.drop(columns=["split", *GROUND_TRUTH_COLS]).iloc[1000:1120].copy()

    transformed = transform_telemetry(live_window, "compressor_01")
    x_df, y_df = split_features_and_targets(transformed, "compressor_01")

    assert y_df is None
    assert len(x_df) >= 120
    assert list(x_df.columns) == get_feature_columns("compressor_01")


def test_gap_handling_never_fabricates_over_two_minutes() -> None:
    ts = pd.date_range("2026-01-01 00:00:00", periods=15, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "state": ["RUNNING"] * 15,
            "flow_rate_lpm": [1000.0 + i for i in range(15)],
            "diff_pressure_bar": [4.0] * 15,
            "vibration_mms": [2.0] * 15,
            "power_kw": [40.0 + i * 0.2 for i in range(15)],
        }
    )
    # Drop 2 minutes (indices 3, 4) -> should be forward-filled
    # Drop 5 minutes (indices 8, 9, 10, 11, 12) -> must NOT be forward-filled
    keep_mask = ~df.index.isin([3, 4, 8, 9, 10, 11, 12])
    gapped = df.loc[keep_mask].reset_index(drop=True)

    out = transform_telemetry(gapped, "pump_01")
    assert len(out) == 15

    # Short 2-min gap flagged as missing and forward-filled
    assert list(out.loc[[3, 4], "is_missing"]) == [1, 1]
    assert out.loc[3, "flow_rate_lpm"] == 1002.0
    assert out.loc[4, "flow_rate_lpm"] == 1002.0

    # Long 5-min gap flagged as missing and NEVER forward-filled or interpolated
    assert list(out.loc[[8, 9, 10, 11, 12], "is_missing"]) == [1, 1, 1, 1, 1]
    assert out.loc[8:12, "flow_rate_lpm"].isna().all()
    assert out.loc[8:12, "power_kw"].isna().all()
    assert out.loc[8:12, "state"].isna().all()


def test_outlier_masking_and_frozen_sensor_preservation() -> None:
    ts = pd.date_range("2026-01-01 00:00:00", periods=15, freq="1min", tz="UTC")
    flows = [40.0 + i * 0.1 for i in range(15)]
    inlet = [14.0 + i * 0.05 for i in range(15)]
    outlet = [7.0 + i * 0.03 for i in range(15)]
    power = [180.0 + i * 0.5 for i in range(15)]

    # Inject impossible outlier at idx 2 and frozen outlet_temp_c across idx 5..11
    outlet[2] = 450.0
    power[3] = -35.0
    for idx in range(5, 12):
        outlet[idx] = 7.1234

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "state": ["RUNNING"] * 15,
            "chilled_water_flow_lps": flows,
            "inlet_temp_c": inlet,
            "outlet_temp_c": outlet,
            "power_kw": power,
        }
    )

    out = transform_telemetry(df, "chiller_01")

    # Outliers flagged and replaced with NaN
    assert out.loc[2, "is_outlier"] == 1
    assert np.isnan(out.loc[2, "outlet_temp_c"])
    assert out.loc[3, "is_outlier"] == 1
    assert np.isnan(out.loc[3, "power_kw"])

    # Frozen sensor triggers starting at 5th consecutive identical RUNNING minute (idx 9..11)
    assert out.loc[8, "is_frozen_sensor"] == 0
    assert list(out.loc[9:11, "is_frozen_sensor"]) == [1, 1, 1]
    assert out.loc[9, "outlet_temp_c_frozen_run_length"] == 5
    # Original frozen reading is preserved (not masked to NaN)
    assert (out.loc[5:11, "outlet_temp_c"] == 7.1234).all()

    # Non-RUNNING identical readings must NOT trigger is_frozen_sensor
    df_off = df.copy()
    df_off["state"] = "OFF"
    df_off["outlet_temp_c"] = 22.0
    out_off = transform_telemetry(df_off, "chiller_01")
    assert (out_off["is_frozen_sensor"] == 0).all()
