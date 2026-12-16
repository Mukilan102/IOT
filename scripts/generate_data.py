"""CLI entrypoint to generate, transform, save, and summarize IoT telemetry datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

# Ensure repo root is on sys.path when invoked as `python scripts/generate_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import (
    ASSET_CONFIGS,
    ASSET_IDS,
    DATA_DIR,
    RANDOM_SEED,
    SPLIT_COL,
    STATE_COL,
    TIMESTAMP_COL,
)
from src.data_gen import generate_all_assets
from src.features import split_features_and_targets, transform_telemetry


def _format_asset_summary(
    asset_id: str,
    raw_df: pd.DataFrame,
    transformed_df: pd.DataFrame,
    asset_incidents: pd.DataFrame,
) -> str:
    """Build a readable summary report for one asset across Train, Val, and Test."""
    lines: List[str] = []
    sep = "=" * 88
    sub_sep = "-" * 88
    lines.append(sep)
    lines.append(f"ASSET SUMMARY: {asset_id}")
    lines.append(sep)

    total_raw = len(raw_df)
    total_reindexed = len(transformed_df)
    total_missing = int(transformed_df["is_missing"].sum())
    total_outliers = int(transformed_df["is_outlier"].sum())
    total_frozen_flagged = int(transformed_df["is_frozen_sensor"].sum())
    total_fault_rows = int(raw_df["is_fault"].sum())

    lines.append(
        f"Raw Rows: {total_raw:,} | Reindexed 1-min Rows: {total_reindexed:,} | "
        f"Dropout Rows: {total_missing:,} | Detected Outliers: {total_outliers:,} | "
        f"Frozen-Flagged Rows: {total_frozen_flagged:,} | True Fault Rows: {total_fault_rows:,}"
    )
    lines.append(sub_sep)
    lines.append(
        f"{'Split':<8} | {'RawRows':>8} | {'GridRows':>8} | "
        f"{'RUNNING':>14} | {'STANDBY':>14} | {'OFF':>14} | {'FaultRows':>9}"
    )
    lines.append(sub_sep)

    for split_name in ("train", "val", "test", "ALL"):
        if split_name == "ALL":
            r_sub = raw_df
            t_sub = transformed_df
        else:
            r_sub = raw_df[raw_df[SPLIT_COL] == split_name]
            t_sub = transformed_df[transformed_df[SPLIT_COL] == split_name]

        n_raw = len(r_sub)
        n_grid = len(t_sub)
        state_counts = r_sub[STATE_COL].value_counts()
        run_c = int(state_counts.get("RUNNING", 0))
        sb_c = int(state_counts.get("STANDBY", 0))
        off_c = int(state_counts.get("OFF", 0))
        fault_c = int(r_sub["is_fault"].sum())

        denom = max(n_raw, 1)
        lines.append(
            f"{split_name:<8} | {n_raw:>8,} | {n_grid:>8,} | "
            f"{run_c:>6,} ({100*run_c/denom:5.1f}%) | "
            f"{sb_c:>6,} ({100*sb_c/denom:5.1f}%) | "
            f"{off_c:>6,} ({100*off_c/denom:5.1f}%) | "
            f"{fault_c:>9,}"
        )

    lines.append(sub_sep)
    lines.append("Injected Faults & Glitches by Split:")
    lines.append(
        f"{'Split':<8} | {'Fault / Glitch Type':<22} | {'is_fault':<8} | "
        f"{'Incidents':>9} | {'Minutes':>9}"
    )
    lines.append(sub_sep)

    if not asset_incidents.empty:
        grouped = (
            asset_incidents.groupby(["split", "fault_type", "is_fault"], sort=False)
            .agg(
                incidents=("incident_id", "count"),
                minutes=("duration_minutes", "sum"),
            )
            .reset_index()
        )
        split_order = {"train": 0, "val": 1, "test": 2}
        grouped["_order"] = grouped["split"].map(split_order)
        grouped = grouped.sort_values(["_order", "is_fault", "fault_type"], ascending=[True, False, True])

        for _, row in grouped.iterrows():
            lines.append(
                f"{row['split']:<8} | {row['fault_type']:<22} | "
                f"{str(bool(row['is_fault'])):<8} | {int(row['incidents']):>9} | "
                f"{int(row['minutes']):>9,}"
            )
    else:
        lines.append("No incidents recorded.")

    return "\n".join(lines)


def save_datasets(
    datasets: Dict[str, pd.DataFrame],
    transformed: Dict[str, pd.DataFrame],
    incidents_df: pd.DataFrame,
    output_dir: Path,
    file_format: str = "both",
) -> None:
    """Persist generated raw telemetry, engineered features, and incident manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for asset_id, raw_df in datasets.items():
        if file_format in ("csv", "both"):
            raw_df.to_csv(output_dir / f"{asset_id}_raw.csv", index=False)
            cfg = ASSET_CONFIGS[asset_id]
            sample_cols = [TIMESTAMP_COL, "asset_id", STATE_COL, *cfg.sensor_cols]
            test_sample = raw_df.loc[raw_df[SPLIT_COL] == "test", sample_cols]
            test_sample.to_csv(output_dir / f"test_sample_{asset_id}.csv", index=False)
        if file_format in ("parquet", "both"):
            raw_df.to_parquet(output_dir / f"{asset_id}_raw.parquet", index=False)
            transformed[asset_id].to_parquet(
                output_dir / f"{asset_id}_features.parquet", index=False
            )

    if file_format in ("csv", "both"):
        incidents_df.to_csv(output_dir / "incidents_manifest.csv", index=False)
    if file_format in ("parquet", "both"):
        incidents_df.to_parquet(output_dir / "incidents_manifest.parquet", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic industrial IoT telemetry datasets and summary tables."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducible generation (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory to save CSV/Parquet files (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "parquet", "both"),
        default="both",
        help="Output file format (default: both).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets, incidents_df = generate_all_assets(seed=args.seed)

    transformed: Dict[str, pd.DataFrame] = {}
    for asset_id in ASSET_IDS:
        t_df = transform_telemetry(datasets[asset_id], asset_id=asset_id)
        # Verify feature/target separation works cleanly
        x_df, y_df = split_features_and_targets(t_df, asset_id=asset_id)
        assert not x_df.empty and y_df is not None
        transformed[asset_id] = t_df

    save_datasets(
        datasets=datasets,
        transformed=transformed,
        incidents_df=incidents_df,
        output_dir=args.output_dir,
        file_format=args.format,
    )

    print(f"\nGenerated datasets saved to: {args.output_dir} (seed={args.seed})\n")
    for asset_id in ASSET_IDS:
        asset_inc = incidents_df[incidents_df["asset_id"] == asset_id]
        print(
            _format_asset_summary(
                asset_id=asset_id,
                raw_df=datasets[asset_id],
                transformed_df=transformed[asset_id],
                asset_incidents=asset_inc,
            )
        )
        print()


if __name__ == "__main__":
    main()
