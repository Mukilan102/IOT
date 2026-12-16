"""End-to-end training, threshold calibration, artifact saving, and held-out evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict

# Ensure repo root is on sys.path when invoked as `python scripts/train_and_evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.alarms import CalibrationResult, calibrate_threshold
from src.config import (
    ARTIFACTS_DIR,
    ASSET_CONFIGS,
    ASSET_IDS,
    DATA_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLIT_COL,
    STATE_COL,
    TIMESTAMP_COL,
)
from src.data_gen import generate_all_assets
from src.evaluate import (
    AssetEvaluationResult,
    evaluate_asset_test,
    evaluate_system,
    format_energy_audit_summary,
    format_evaluation_summary,
    plot_asset_diagnostics,
    save_evaluation_report,
)
from src.features import transform_telemetry
from src.models import HybridAssetDetector, save_artifacts


def _load_or_generate_transformed_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load raw telemetry from `data_dir` (or generate if absent) and apply cleaning/features."""
    raw_paths = {aid: data_dir / f"{aid}_raw.parquet" for aid in ASSET_IDS}
    if all(p.exists() for p in raw_paths.values()):
        raw_datasets = {aid: pd.read_parquet(p) for aid, p in raw_paths.items()}
    else:
        raw_datasets, _ = generate_all_assets(seed=RANDOM_SEED)

    return {
        aid: transform_telemetry(raw_datasets[aid], asset_id=aid)
        for aid in ASSET_IDS
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train per-asset hybrid anomaly detectors, calibrate thresholds, and evaluate on Test."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transformed = _load_or_generate_transformed_data(args.data_dir)

    detectors: Dict[str, HybridAssetDetector] = {}
    calibration_results: Dict[str, CalibrationResult] = {}
    eval_results: Dict[str, AssetEvaluationResult] = {}

    print("\n=== STEP 1 & 2: TRAINING (DAYS 1–10) & VALIDATION CALIBRATION (DAYS 11–15) ===")
    for asset_id in ASSET_IDS:
        df = transformed[asset_id]
        train_df = df[df[SPLIT_COL] == "train"].copy()
        val_df = df[df[SPLIT_COL] == "val"].copy()

        detector = HybridAssetDetector(asset_id=asset_id).fit(train_df)
        cal_res = calibrate_threshold(detector, val_df)

        detectors[asset_id] = detector
        calibration_results[asset_id] = cal_res

        print(
            f"[{asset_id}] Train RUNNING samples={detector.n_train_samples:,}, "
            f"R2={detector.train_r2:.5f}, RMSE={detector.train_rmse_kw:.3f} kW, "
            f"ResidualStd={detector.train_residual_std:.3f} kW | "
            f"Val Healthy P99(+z)={cal_res.healthy_val_p99:.2f}σ, "
            f"P99(-z)={cal_res.healthy_val_neg_p99:.2f}σ -> "
            f"HighThr={cal_res.best_threshold:.2f}σ, LowThr={cal_res.low_power_threshold:.2f}σ "
            f"(Val Hybrid F1={cal_res.best_f1:.4f}, P={cal_res.best_precision:.4f}, R={cal_res.best_recall:.4f})"
        )

    saved = save_artifacts(detectors, artifacts_dir=args.artifacts_dir)
    print(f"\nSaved model artifacts (.joblib + metadata .json) to: {args.artifacts_dir}")
    for asset_id, (m_path, meta_path) in saved.items():
        print(f"  - {asset_id}: {m_path.name}, {meta_path.name}")

    print("\n=== STEP 3: HELD-OUT TEST EVALUATION (DAYS 16–21) ===")
    for asset_id in ASSET_IDS:
        df = transformed[asset_id]
        test_df = df[df[SPLIT_COL] == "test"].copy()
        # Export clean Test sample CSV (without ground-truth columns) for API/UI demo
        args.data_dir.mkdir(parents=True, exist_ok=True)
        raw_test_path = args.data_dir / f"{asset_id}_raw.parquet"
        if raw_test_path.exists():
            raw_df = pd.read_parquet(raw_test_path)
            cfg = ASSET_CONFIGS[asset_id]
            sample_cols = [TIMESTAMP_COL, "asset_id", STATE_COL, *cfg.sensor_cols]
            raw_df.loc[raw_df[SPLIT_COL] == "test", sample_cols].to_csv(
                args.data_dir / f"test_sample_{asset_id}.csv", index=False
            )
        res = evaluate_asset_test(detectors[asset_id], test_df)
        eval_results[asset_id] = res

        fig_path = plot_asset_diagnostics(
            scored_df=res.scored_df,
            pred_incidents=res.pred_incidents_by_mode["hybrid"],
            gt_intervals=res.gt_intervals,
            threshold=detectors[asset_id].high_power_threshold,
            low_power_threshold=detectors[asset_id].low_power_threshold,
            asset_id=asset_id,
            output_path=args.figures_dir / f"{asset_id}_diagnostics.png",
        )
        print(f"Saved diagnostic plot: {fig_path}")

    report = evaluate_system(eval_results, calibration_results=calibration_results)
    report_path = save_evaluation_report(
        report, output_path=args.reports_dir / "evaluation_metrics.json"
    )
    print(f"Saved evaluation metrics JSON: {report_path}\n")
    print(format_evaluation_summary(report))
    print()
    print(format_energy_audit_summary(report))


if __name__ == "__main__":
    main()
