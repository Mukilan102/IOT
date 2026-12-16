"""Per-asset hybrid anomaly detector combining deterministic physics rules and Ridge ML.

Combines:
1. Deterministic state/power rules for OFF and STANDBY regimes.
2. Deterministic sensor/telemetry glitch flags (frozen sensor, prolonged dropout).
3. Polynomial Ridge Regression baseline for RUNNING power prediction with signed
   (`positive_residual_z`, `negative_residual_z`) and `absolute_residual_z` scores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    ASSET_CONFIGS,
    ASSET_IDS,
    DEFAULT_HIGH_POWER_THRESHOLD,
    DEFAULT_LOW_POWER_THRESHOLD,
    DROPOUT_MIN_MINUTES,
    STATE_COL,
)


def build_ridge_pipeline() -> Pipeline:
    """Create the standardized degree-2 polynomial Ridge regression pipeline."""
    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )


def compute_missing_run_length(is_missing: pd.Series) -> pd.Series:
    """Causally count consecutive missing minutes (`is_missing == 1`)."""
    arr = is_missing.to_numpy(dtype=np.int8)
    n = len(arr)
    runs = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if arr[i] == 1:
            runs[i] = runs[i - 1] + 1 if i > 0 else 1
        else:
            runs[i] = 0
    return pd.Series(runs, index=is_missing.index, dtype="int32")


@dataclass
class DetectorMetadata:
    """JSON-serializable metadata for a trained per-asset hybrid detector."""

    asset_id: str
    feature_cols: Tuple[str, ...]
    train_residual_std: float
    train_residual_mean: float
    train_rmse_kw: float
    train_r2: float
    n_train_samples: int
    calibrated_threshold: float
    high_power_threshold: float
    low_power_threshold: float
    enable_high_power_detection: bool
    enable_low_power_detection: bool
    include_low_power_in_primary_ml: bool
    val_healthy_p99: Optional[float]
    val_healthy_neg_p99: Optional[float]
    off_power_max_kw: float
    standby_power_min_kw: float
    standby_power_max_kw: float
    standby_power_kw: float
    off_power_kw: float
    trained_at_utc: str


class HybridAssetDetector:
    """Hybrid deterministic + Polynomial Ridge anomaly detector for a single asset."""

    def __init__(
        self,
        asset_id: str,
        calibrated_threshold: float = DEFAULT_HIGH_POWER_THRESHOLD,
        high_power_threshold: Optional[float] = None,
        low_power_threshold: float = DEFAULT_LOW_POWER_THRESHOLD,
        enable_high_power_detection: bool = True,
        enable_low_power_detection: bool = True,
        include_low_power_in_primary_ml: bool = False,
    ) -> None:
        if asset_id not in ASSET_CONFIGS:
            raise KeyError(f"Unsupported asset_id '{asset_id}'. Expected one of {ASSET_IDS}.")

        self.asset_id = asset_id
        self.cfg = ASSET_CONFIGS[asset_id]
        self.feature_cols = self.cfg.model_feature_cols
        self.pipeline: Pipeline = build_ridge_pipeline()

        resolved_high = (
            float(calibrated_threshold)
            if high_power_threshold is None
            else float(high_power_threshold)
        )
        self.high_power_threshold: float = resolved_high
        self.low_power_threshold: float = float(low_power_threshold)
        self.enable_high_power_detection: bool = bool(enable_high_power_detection)
        self.enable_low_power_detection: bool = bool(enable_low_power_detection)
        self.include_low_power_in_primary_ml: bool = bool(include_low_power_in_primary_ml)

        self.val_healthy_p99: Optional[float] = None
        self.val_healthy_neg_p99: Optional[float] = None

        self.train_residual_std: float = 1.0
        self.train_residual_mean: float = 0.0
        self.train_rmse_kw: float = 0.0
        self.train_r2: float = 0.0
        self.n_train_samples: int = 0
        self.trained_at_utc: str = ""
        self._is_fitted: bool = False

    @property
    def calibrated_threshold(self) -> float:
        """Primary calibrated high-power residual z-score threshold."""
        return self.high_power_threshold

    @calibrated_threshold.setter
    def calibrated_threshold(self, value: float) -> None:
        self.high_power_threshold = float(value)

    def fit(self, train_df: pd.DataFrame) -> "HybridAssetDetector":
        """Fit the Polynomial Ridge baseline on healthy Train RUNNING observations."""
        required = [*self.feature_cols, STATE_COL, "power_kw"]
        missing_cols = [c for c in required if c not in train_df.columns]
        if missing_cols:
            raise ValueError(f"Training DataFrame missing required columns: {missing_cols}")

        mask = train_df[STATE_COL] == "RUNNING"
        if "is_missing" in train_df.columns:
            mask &= train_df["is_missing"] == 0
        if "is_outlier" in train_df.columns:
            mask &= train_df["is_outlier"] == 0
        if "is_frozen_sensor" in train_df.columns:
            mask &= train_df["is_frozen_sensor"] == 0
        if "is_fault" in train_df.columns:
            mask &= ~train_df["is_fault"].astype(bool)

        for col in [*self.feature_cols, "power_kw"]:
            mask &= train_df[col].notna()

        fit_df = train_df.loc[mask]
        if fit_df.empty:
            raise ValueError(f"No valid healthy RUNNING rows available to fit {self.asset_id}.")

        x_train = fit_df[list(self.feature_cols)].to_numpy(dtype=float)
        y_train = fit_df["power_kw"].to_numpy(dtype=float)

        self.pipeline = build_ridge_pipeline()
        self.pipeline.fit(x_train, y_train)
        y_pred = self.pipeline.predict(x_train)

        residuals = y_train - y_pred
        self.train_residual_mean = float(np.mean(residuals))
        self.train_residual_std = float(max(np.std(residuals, ddof=1), 1e-6))
        self.train_rmse_kw = float(root_mean_squared_error(y_train, y_pred))
        self.train_r2 = float(r2_score(y_train, y_pred))
        self.n_train_samples = int(len(fit_df))
        self.trained_at_utc = datetime.now(timezone.utc).isoformat()
        self._is_fitted = True
        return self

    def score(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
        high_power_threshold: Optional[float] = None,
        low_power_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score telemetry with expected power, signed/absolute z-scores, and rule flags."""
        if not self._is_fitted:
            raise RuntimeError(f"Detector for '{self.asset_id}' must be fitted before scoring.")

        if high_power_threshold is not None:
            hi_thr = float(high_power_threshold)
        elif threshold is not None:
            hi_thr = float(threshold)
        else:
            hi_thr = float(self.high_power_threshold)

        lo_thr = (
            float(self.low_power_threshold)
            if low_power_threshold is None
            else float(low_power_threshold)
        )

        out = df.copy()
        n = len(out)

        expected = np.full(n, np.nan, dtype=float)
        states = out[STATE_COL]

        # 1. RUNNING baseline predictions from Polynomial Ridge
        valid_feature_mask = np.ones(n, dtype=bool)
        for col in self.feature_cols:
            valid_feature_mask &= out[col].notna().to_numpy()
        running_valid = (states == "RUNNING").to_numpy() & valid_feature_mask

        if running_valid.any():
            x_run = out.loc[running_valid, list(self.feature_cols)].to_numpy(dtype=float)
            expected[running_valid] = self.pipeline.predict(x_run)

        # 2. Nominal baselines for STANDBY and OFF
        standby_mask = (states == "STANDBY").to_numpy()
        off_mask = (states == "OFF").to_numpy()
        expected[standby_mask] = self.cfg.standby_power_kw
        expected[off_mask] = self.cfg.off_power_kw

        out["expected_power_kw"] = expected
        power_vals = pd.to_numeric(out["power_kw"], errors="coerce")

        # Preserve signed residual and provide signed + absolute z-scores
        signed_res = power_vals - out["expected_power_kw"]
        signed_z = signed_res / self.train_residual_std
        out["power_residual_kw"] = signed_res
        out["residual_z"] = signed_z
        out["positive_residual_z"] = signed_z.clip(lower=0.0)
        out["negative_residual_z"] = (-signed_z).clip(lower=0.0)
        out["absolute_residual_z"] = signed_z.abs()

        # 3. Deterministic Physics & Sensor Rules
        off_violation = (
            (states == "OFF")
            & power_vals.notna()
            & (power_vals > self.cfg.off_power_max_kw)
        )
        standby_violation = (
            (states == "STANDBY")
            & power_vals.notna()
            & (
                (power_vals < self.cfg.standby_power_min_kw)
                | (power_vals > self.cfg.standby_power_max_kw)
            )
        )
        out["state_power_violation"] = (off_violation | standby_violation).astype(bool)

        if "is_frozen_sensor" in out.columns:
            out["frozen_sensor_flag"] = (out["is_frozen_sensor"] == 1).astype(bool)
        else:
            out["frozen_sensor_flag"] = False

        if "is_missing" in out.columns:
            miss_runs = compute_missing_run_length(out["is_missing"])
        else:
            miss_runs = pd.Series(0, index=out.index, dtype="int32")
        out["missing_run_length"] = miss_runs
        out["comm_dropout_flag"] = (miss_runs >= DROPOUT_MIN_MINUTES).astype(bool)

        det_active = (
            out["state_power_violation"]
            | out["frozen_sensor_flag"]
            | out["comm_dropout_flag"]
        )
        out["rule_anomaly"] = det_active.astype(bool)

        # 4. Pure ML residual anomaly flags (RUNNING only)
        is_running = states == "RUNNING"
        ml_high_raw = (
            is_running
            & self.enable_high_power_detection
            & out["positive_residual_z"].notna()
            & (out["positive_residual_z"] > hi_thr)
        )
        ml_low_raw = (
            is_running
            & self.enable_low_power_detection
            & out["negative_residual_z"].notna()
            & (out["negative_residual_z"] > lo_thr)
        )

        # Unmasked ML signals (for standalone ML-only evaluation)
        out["ml_high_power_anomaly_raw"] = ml_high_raw.astype(bool)
        out["ml_low_power_anomaly_raw"] = ml_low_raw.astype(bool)
        out["ml_only_power_anomaly"] = (
            (ml_high_raw | ml_low_raw)
            if self.include_low_power_in_primary_ml
            else ml_high_raw
        ).astype(bool)

        # Hybrid ML flags (avoid duplicate triggers when deterministic rule is active)
        out["ml_high_power_anomaly"] = (ml_high_raw & (~det_active)).astype(bool)
        out["ml_low_power_anomaly"] = (ml_low_raw & (~det_active)).astype(bool)
        out["ml_power_anomaly"] = (
            (out["ml_high_power_anomaly"] | out["ml_low_power_anomaly"])
            if self.include_low_power_in_primary_ml
            else out["ml_high_power_anomaly"]
        ).astype(bool)

        out["is_anomaly"] = (det_active | out["ml_power_anomaly"]).astype(bool)
        return out

    def get_metadata(self) -> DetectorMetadata:
        """Return structured metadata for serialization."""
        return DetectorMetadata(
            asset_id=self.asset_id,
            feature_cols=tuple(self.feature_cols),
            train_residual_std=self.train_residual_std,
            train_residual_mean=self.train_residual_mean,
            train_rmse_kw=self.train_rmse_kw,
            train_r2=self.train_r2,
            n_train_samples=self.n_train_samples,
            calibrated_threshold=self.high_power_threshold,
            high_power_threshold=self.high_power_threshold,
            low_power_threshold=self.low_power_threshold,
            enable_high_power_detection=self.enable_high_power_detection,
            enable_low_power_detection=self.enable_low_power_detection,
            include_low_power_in_primary_ml=self.include_low_power_in_primary_ml,
            val_healthy_p99=self.val_healthy_p99,
            val_healthy_neg_p99=self.val_healthy_neg_p99,
            off_power_max_kw=self.cfg.off_power_max_kw,
            standby_power_min_kw=self.cfg.standby_power_min_kw,
            standby_power_max_kw=self.cfg.standby_power_max_kw,
            standby_power_kw=self.cfg.standby_power_kw,
            off_power_kw=self.cfg.off_power_kw,
            trained_at_utc=self.trained_at_utc,
        )

    def save_artifacts(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> Tuple[Path, Path]:
        """Persist trained pipeline (.joblib) and metadata (.json) to `artifacts_dir`."""
        if not self._is_fitted:
            raise RuntimeError(f"Cannot save unfitted detector for '{self.asset_id}'.")

        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        model_path = out_dir / f"{self.asset_id}_model.joblib"
        meta_path = out_dir / f"{self.asset_id}_metadata.json"

        joblib.dump(self.pipeline, model_path)
        meta_dict = asdict(self.get_metadata())
        meta_dict["feature_cols"] = list(meta_dict["feature_cols"])
        meta_path.write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")
        return model_path, meta_path

    @classmethod
    def load_from_artifacts(
        cls,
        asset_id: str,
        artifacts_dir: Path | str = ARTIFACTS_DIR,
    ) -> "HybridAssetDetector":
        """Load a trained detector and metadata for `asset_id` from `artifacts_dir`."""
        in_dir = Path(artifacts_dir)
        model_path = in_dir / f"{asset_id}_model.joblib"
        meta_path = in_dir / f"{asset_id}_metadata.json"

        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing artifacts for '{asset_id}' in {in_dir} "
                f"(expected {model_path.name} and {meta_path.name})."
            )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        hi_thr = float(meta.get("high_power_threshold", meta["calibrated_threshold"]))
        lo_thr = float(meta.get("low_power_threshold", DEFAULT_LOW_POWER_THRESHOLD))
        detector = cls(
            asset_id=asset_id,
            calibrated_threshold=hi_thr,
            high_power_threshold=hi_thr,
            low_power_threshold=lo_thr,
            enable_high_power_detection=bool(meta.get("enable_high_power_detection", True)),
            enable_low_power_detection=bool(meta.get("enable_low_power_detection", True)),
            include_low_power_in_primary_ml=bool(
                meta.get("include_low_power_in_primary_ml", False)
            ),
        )
        detector.pipeline = joblib.load(model_path)
        detector.feature_cols = tuple(meta["feature_cols"])
        detector.train_residual_std = float(meta["train_residual_std"])
        detector.train_residual_mean = float(meta["train_residual_mean"])
        detector.train_rmse_kw = float(meta["train_rmse_kw"])
        detector.train_r2 = float(meta["train_r2"])
        detector.n_train_samples = int(meta["n_train_samples"])
        detector.val_healthy_p99 = (
            float(meta["val_healthy_p99"]) if meta.get("val_healthy_p99") is not None else None
        )
        detector.val_healthy_neg_p99 = (
            float(meta["val_healthy_neg_p99"])
            if meta.get("val_healthy_neg_p99") is not None
            else None
        )
        detector.trained_at_utc = str(meta["trained_at_utc"])
        detector._is_fitted = True
        return detector


def save_artifacts(
    detectors: Dict[str, HybridAssetDetector],
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> Dict[str, Tuple[Path, Path]]:
    """Save a dictionary of per-asset HybridAssetDetector objects to `artifacts_dir`."""
    saved: Dict[str, Tuple[Path, Path]] = {}
    for asset_id, detector in detectors.items():
        saved[asset_id] = detector.save_artifacts(artifacts_dir)
    return saved


def load_artifacts(
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    asset_ids: Iterable[str] = ASSET_IDS,
) -> Dict[str, HybridAssetDetector]:
    """Load saved per-asset detectors from `artifacts_dir`."""
    loaded: Dict[str, HybridAssetDetector] = {}
    for asset_id in asset_ids:
        loaded[asset_id] = HybridAssetDetector.load_from_artifacts(asset_id, artifacts_dir)
    return loaded
