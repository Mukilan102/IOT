"""Tests for reproducible synthetic telemetry generation and fault injection."""

from __future__ import annotations

import pandas as pd

from src.config import ASSET_CONFIGS, ASSET_IDS, GROUND_TRUTH_COLS, RANDOM_SEED, TOTAL_TIMESTAMPS
from src.data_gen import generate_all_assets


def test_generation_reproducibility() -> None:
    datasets_a, inc_a = generate_all_assets(seed=RANDOM_SEED)
    datasets_b, inc_b = generate_all_assets(seed=RANDOM_SEED)

    pd.testing.assert_frame_equal(inc_a, inc_b)
    for asset_id in ASSET_IDS:
        pd.testing.assert_frame_equal(datasets_a[asset_id], datasets_b[asset_id])


def test_splits_regimes_and_fault_taxonomy() -> None:
    datasets, incidents_df = generate_all_assets(seed=RANDOM_SEED)

    for asset_id in ASSET_IDS:
        df = datasets[asset_id]
        cfg = ASSET_CONFIGS[asset_id]

        # Required columns & ground-truth presence
        for col in ("timestamp", "asset_id", "state", "split", *cfg.sensor_cols, *GROUND_TRUTH_COLS):
            assert col in df.columns

        # Dropouts removed rows from raw telemetry, so total < TOTAL_TIMESTAMPS
        asset_inc = incidents_df[incidents_df["asset_id"] == asset_id]
        dropped_mins = int(asset_inc.loc[asset_inc["fault_type"] == "dropout", "duration_minutes"].sum())
        assert len(df) + dropped_mins == TOTAL_TIMESTAMPS

        # Train split: zero true faults
        train_df = df[df["split"] == "train"]
        assert int(train_df["is_fault"].sum()) == 0

        # All 3 operating regimes present in every split
        for split_name in ("train", "val", "test"):
            sub = df[df["split"] == split_name]
            states_present = set(sub["state"].unique())
            assert states_present == {"RUNNING", "STANDBY", "OFF"}

        # Val and Test each have all true fault types and all glitch types
        for split_name in ("val", "test"):
            split_inc = asset_inc[asset_inc["split"] == split_name]
            types_present = set(split_inc["fault_type"].unique())
            assert {
                "frozen_sensor",
                "power_surge",
                "gradual_degradation",
                "dropout",
                "outlier",
                "harmless_flicker",
            }.issubset(types_present)

        # Harmless flickers & glitches must never be marked as faults
        flickers = df[df["fault_type"] == "harmless_flicker"]
        assert not flickers.empty
        assert (flickers["is_fault"] == False).all()  # noqa: E712

        outliers = df[df["fault_type"] == "outlier"]
        assert not outliers.empty
        assert (outliers["is_fault"] == False).all()  # noqa: E712


def test_healthy_off_and_standby_physics() -> None:
    datasets, _ = generate_all_assets(seed=RANDOM_SEED)
    for asset_id in ASSET_IDS:
        df = datasets[asset_id]
        healthy = df[df["fault_type"] == "none"]
        off_rows = healthy[healthy["state"] == "OFF"]
        standby_rows = healthy[healthy["state"] == "STANDBY"]

        assert (off_rows["true_expected_power_kw"] == 0.0).all()
        assert off_rows["power_kw"].max() < 0.2

        cfg = ASSET_CONFIGS[asset_id]
        assert (standby_rows["true_expected_power_kw"] == cfg.standby_power_kw).all()
        assert abs(standby_rows["power_kw"].mean() - cfg.standby_power_kw) < 0.2
