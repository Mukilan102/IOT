"""FastAPI inference and batch energy audit service with train-serve parity."""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd

from app.schemas import (
    AssetAuditSummaryOut,
    BatchAuditRequest,
    BatchAuditResponse,
    BatchIncidentOut,
    HealthResponse,
    PortfolioAuditSummaryOut,
    SeriesPointOut,
    SinglePredictRequest,
    SinglePredictResponse,
    TelemetryReading,
)
from src.alarms import extract_incidents
from src.config import (
    ARTIFACTS_DIR,
    ASSET_CONFIGS,
    ASSET_IDS,
    DATA_DIR,
    ELECTRICITY_COST_PER_KWH,
    FIGURES_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    STATE_COL,
    TIMESTAMP_COL,
)
from src.energy import RECOMMENDATIONS, classify_incident_root_cause, summarize_audit
from src.features import transform_telemetry
from src.models import HybridAssetDetector, load_artifacts

ROLLING_BUFFER_MAXLEN = 60
ROLLING_READY_MIN_POINTS = 10
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


def _init_buffers() -> Dict[str, Deque[Dict[str, Any]]]:
    return {aid: deque(maxlen=ROLLING_BUFFER_MAXLEN) for aid in ASSET_IDS}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load persisted model artifacts and initialize per-asset sliding buffers."""
    detectors = load_artifacts(ARTIFACTS_DIR, asset_ids=ASSET_IDS)
    app.state.detectors = detectors
    app.state.buffers = _init_buffers()
    yield
    app.state.buffers.clear()


app = FastAPI(
    title="Industrial IoT Anomaly Detection & Energy Intelligence API",
    version="1.0.0",
    description=(
        "Production inference and batch energy-waste audit API sharing exact "
        "causal feature engineering and hybrid physics/ML scoring."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_detectors() -> Dict[str, HybridAssetDetector]:
    detectors = getattr(app.state, "detectors", None)
    if not detectors:
        detectors = load_artifacts(ARTIFACTS_DIR, asset_ids=ASSET_IDS)
        app.state.detectors = detectors
    return detectors


def _get_buffers() -> Dict[str, Deque[Dict[str, Any]]]:
    buffers = getattr(app.state, "buffers", None)
    if buffers is None:
        buffers = _init_buffers()
        app.state.buffers = buffers
    return buffers


def _reading_to_row(reading: TelemetryReading) -> Dict[str, Any]:
    cfg = ASSET_CONFIGS[reading.asset_id]
    row: Dict[str, Any] = {
        TIMESTAMP_COL: reading.timestamp,
        "asset_id": reading.asset_id,
        STATE_COL: reading.state,
    }
    raw_dict = reading.model_dump()
    missing_sensors = [col for col in cfg.sensor_cols if raw_dict.get(col) is None]
    if missing_sensors:
        raise HTTPException(
            status_code=422,
            detail=f"Reading for '{reading.asset_id}' missing sensor fields: {missing_sensors}",
        )
    for col in cfg.sensor_cols:
        row[col] = float(raw_dict[col])
    return row


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return None
    return round(float(val), 4)


def _downsample_series(scored_df: pd.DataFrame, max_points: int) -> List[SeriesPointOut]:
    """Downsample telemetry deterministically while preserving anomaly rows."""
    n = len(scored_df)
    if n == 0:
        return []

    if n <= max_points:
        selected = scored_df
    else:
        step = max(1, n // max_points)
        stride_idx = set(range(0, n, step))
        anom_idx = set(np.flatnonzero(scored_df["is_anomaly"].to_numpy(dtype=bool)).tolist())
        # Cap anomaly retention if huge so payload remains responsive
        if len(anom_idx) > max_points:
            anom_step = max(1, len(anom_idx) // (max_points // 2))
            anom_idx = set(sorted(anom_idx)[::anom_step])
        keep_indices = sorted(stride_idx | anom_idx | {0, n - 1})
        selected = scored_df.iloc[keep_indices]

    points: List[SeriesPointOut] = []
    for _, row in selected.iterrows():
        state_val = row.get(STATE_COL)
        points.append(
            SeriesPointOut(
                timestamp=pd.Timestamp(row[TIMESTAMP_COL]).isoformat(),
                state=str(state_val) if pd.notna(state_val) else None,
                power_kw=_safe_float(row.get("power_kw")),
                expected_power_kw=_safe_float(row.get("expected_power_kw")),
                residual_z=_safe_float(row.get("residual_z")),
                is_anomaly=bool(row.get("is_anomaly", False)),
            )
        )
    return points


def _run_batch_audit(
    raw_df: pd.DataFrame,
    max_series_points: int = 800,
) -> BatchAuditResponse:
    """Execute shared transform -> score -> debounced incidents -> energy audit pipeline."""
    detectors = _get_detectors()
    if raw_df.empty:
        raise HTTPException(status_code=400, detail="Batch input contains zero rows.")
    if "asset_id" not in raw_df.columns:
        raise HTTPException(status_code=400, detail="Batch input must include 'asset_id' column.")

    asset_summaries: Dict[str, AssetAuditSummaryOut] = {}
    all_incidents: List[BatchIncidentOut] = []
    series_by_asset: Dict[str, List[SeriesPointOut]] = {}

    tot_incidents = 0
    tot_phys = 0
    tot_glitch = 0
    tot_kwh = 0.0
    tot_usd = 0.0
    audited_assets: List[str] = []

    for asset_id, asset_df in raw_df.groupby("asset_id", sort=False):
        aid = str(asset_id)
        if aid not in detectors:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported asset_id '{aid}'. Loaded assets: {list(detectors.keys())}",
            )

        cfg = ASSET_CONFIGS[aid]
        required = [TIMESTAMP_COL, STATE_COL, *cfg.sensor_cols]
        missing_cols = [c for c in required if c not in asset_df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Asset '{aid}' missing required columns: {missing_cols}",
            )

        transformed = transform_telemetry(asset_df, asset_id=aid)
        scored = detectors[aid].score(transformed)
        incidents_df = extract_incidents(scored, asset_id=aid, mode="hybrid")
        audit = summarize_audit(
            scored_df=scored,
            incidents_df=incidents_df,
            asset_id=aid,
            tariff_usd_per_kwh=ELECTRICITY_COST_PER_KWH,
        )

        audited_assets.append(aid)
        asset_summaries[aid] = AssetAuditSummaryOut(
            asset_id=aid,
            row_count=len(transformed),
            total_incidents=audit["total_incidents"],
            physical_fault_count=audit["physical_fault_count"],
            sensor_glitch_count=audit["sensor_glitch_count"],
            total_excess_kwh=audit["total_excess_kwh"],
            total_waste_cost_usd=audit["total_waste_cost_usd"],
            breakdown_by_root_cause=audit["breakdown_by_root_cause"],
        )

        for item in audit["incidents"]:
            all_incidents.append(
                BatchIncidentOut(
                    asset_id=item["asset_id"],
                    start_time=item["start_time"],
                    end_time=item["end_time"],
                    duration_minutes=item["duration_minutes"],
                    trigger_type=item["trigger_type"],
                    detection_source=item["detection_source"],
                    root_cause_code=item["root_cause_code"],
                    is_physical_fault=item["is_physical_fault"],
                    excess_kwh=item["excess_kwh"],
                    waste_cost_usd=item["waste_cost_usd"],
                    max_residual_kw=item["max_residual_kw"],
                    mean_residual_kw=item["mean_residual_kw"],
                    diagnostic_message=item["recommendation"],
                )
            )

        series_by_asset[aid] = _downsample_series(scored, max_points=max_series_points)

        tot_incidents += audit["total_incidents"]
        tot_phys += audit["physical_fault_count"]
        tot_glitch += audit["sensor_glitch_count"]
        tot_kwh += audit["total_excess_kwh"]
        tot_usd += audit["total_waste_cost_usd"]

    all_incidents.sort(key=lambda x: x.start_time)
    return BatchAuditResponse(
        portfolio_summary=PortfolioAuditSummaryOut(
            tariff_usd_per_kwh=ELECTRICITY_COST_PER_KWH,
            assets_audited=audited_assets,
            total_incidents=tot_incidents,
            physical_fault_count=tot_phys,
            sensor_glitch_count=tot_glitch,
            total_excess_kwh=round(tot_kwh, 4),
            total_waste_cost_usd=round(tot_usd, 4),
        ),
        asset_summaries=asset_summaries,
        incidents=all_incidents,
        series_by_asset=series_by_asset,
    )


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service status, loaded asset IDs, and artifact metadata."""
    detectors = _get_detectors()
    artifacts_meta = {
        aid: asdict(det.get_metadata()) for aid, det in detectors.items()
    }
    return HealthResponse(
        status="ok",
        loaded_assets=list(detectors.keys()),
        artifacts=artifacts_meta,
    )


@app.post("/predict/reset")
def reset_sliding_buffers(asset_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    """Reset in-memory sliding telemetry buffers (all assets or one asset)."""
    buffers = _get_buffers()
    if asset_id is not None:
        if asset_id not in buffers:
            raise HTTPException(status_code=404, detail=f"Unknown asset_id '{asset_id}'.")
        buffers[asset_id].clear()
        return {"reset": [asset_id]}
    for buf in buffers.values():
        buf.clear()
    return {"reset": list(buffers.keys())}


@app.post("/predict/single", response_model=SinglePredictResponse)
def predict_single(request: SinglePredictRequest) -> SinglePredictResponse:
    """Score a single telemetry reading using shared causal pipeline and sliding buffer."""
    detectors = _get_detectors()
    buffers = _get_buffers()

    aid = request.asset_id
    detector = detectors[aid]
    current_row = _reading_to_row(request)

    if request.recent_history is not None:
        history_rows = []
        for h in request.recent_history:
            if h.asset_id != aid:
                raise HTTPException(
                    status_code=400,
                    detail=f"History reading asset_id '{h.asset_id}' does not match '{aid}'.",
                )
            history_rows.append(_reading_to_row(h))
        window_rows = (history_rows + [current_row])[-ROLLING_BUFFER_MAXLEN:]
    else:
        buffers[aid].append(current_row)
        window_rows = list(buffers[aid])

    window_df = pd.DataFrame(window_rows)
    transformed = transform_telemetry(window_df, asset_id=aid)
    scored = detector.score(transformed)
    last_row = scored.iloc[-1]

    buffered_points = len(window_rows)
    rolling_ready = buffered_points >= ROLLING_READY_MIN_POINTS

    if rolling_ready:
        parity_note = (
            f"Full causal 10-min rolling window active ({buffered_points} buffered points); "
            "exact train-serve parity with offline transform_telemetry()."
        )
    else:
        parity_note = (
            f"Cold-start warm-up mode ({buffered_points}/{ROLLING_READY_MIN_POINTS} points buffered): "
            "instantaneous state, bounds, and Ridge residual checks are active; "
            "frozen-sensor detection requires >= 5 consecutive RUNNING readings "
            f"(full 10-min window at {ROLLING_READY_MIN_POINTS} points)."
        )

    is_outlier = bool(last_row.get("is_outlier", 0) == 1)
    is_frozen = bool(last_row.get("frozen_sensor_flag", False))
    is_dropout = bool(last_row.get("comm_dropout_flag", False))
    is_state_viol = bool(last_row.get("state_power_violation", False))
    is_ml_high = bool(last_row.get("ml_power_anomaly", False))
    is_ml_low = bool(last_row.get("ml_low_power_anomaly", False))

    actual_pwr = _safe_float(last_row.get("power_kw"))
    expected_pwr = _safe_float(last_row.get("expected_power_kw"))
    res_z = _safe_float(last_row.get("residual_z"))
    pos_z = _safe_float(last_row.get("positive_residual_z"))
    neg_z = _safe_float(last_row.get("negative_residual_z"))

    instant_excess_kw = 0.0
    if is_outlier:
        is_anomaly = True
        root_cause_code = "sensor_outlier"
        diagnostic_message = (
            "Sensor Outlier: Physically impossible sensor reading detected and masked "
            "prior to rolling feature computation."
        )
    elif is_frozen:
        is_anomaly = True
        root_cause_code = "frozen_sensor"
        diagnostic_message = RECOMMENDATIONS["frozen_sensor"]
    elif is_dropout:
        is_anomaly = True
        root_cause_code = "comm_dropout"
        diagnostic_message = RECOMMENDATIONS["comm_dropout"]
    elif is_state_viol:
        is_anomaly = True
        root_cause_code = "state_power_violation"
        diagnostic_message = RECOMMENDATIONS["state_power_violation"]
        if actual_pwr is not None and expected_pwr is not None:
            instant_excess_kw = round(max(0.0, actual_pwr - expected_pwr), 4)
    elif is_ml_high:
        is_anomaly = True
        # Find contiguous trailing ml_power_anomaly segment for onset classification
        ml_flags = scored["ml_power_anomaly"].to_numpy(dtype=bool)
        seg_start_idx = len(ml_flags) - 1
        while seg_start_idx > 0 and ml_flags[seg_start_idx - 1]:
            seg_start_idx -= 1
        anom_seg = scored.iloc[seg_start_idx:]
        s_ts = pd.Timestamp(anom_seg[TIMESTAMP_COL].iloc[0])
        run_len_anom = len(anom_seg)
        root_cause_code, _, diagnostic_message = classify_incident_root_cause(
            scored_df=scored,
            seg=anom_seg,
            trigger_type="ml_power_residual",
            start_time=s_ts,
            duration_minutes=run_len_anom,
        )
        if actual_pwr is not None and expected_pwr is not None:
            instant_excess_kw = round(max(0.0, actual_pwr - expected_pwr), 4)
    elif is_ml_low:
        is_anomaly = False
        root_cause_code = "low_power_anomaly"
        diagnostic_message = (
            "Low Power Observation: Observed power is below expected baseline "
            "(reported separately from excess energy waste)."
        )
    else:
        is_anomaly = False
        root_cause_code = "normal"
        diagnostic_message = (
            "Normal Operation: Telemetry within expected physical and statistical envelope."
        )

    return SinglePredictResponse(
        asset_id=aid,
        timestamp=pd.Timestamp(last_row[TIMESTAMP_COL]).isoformat(),
        state=str(last_row[STATE_COL]),
        is_anomaly=is_anomaly,
        residual_z=res_z,
        positive_residual_z=pos_z,
        negative_residual_z=neg_z,
        expected_power_kw=expected_pwr,
        instant_excess_kw=instant_excess_kw,
        root_cause_code=root_cause_code,
        diagnostic_message=diagnostic_message,
        rolling_window_ready=rolling_ready,
        buffered_points=buffered_points,
        parity_note=parity_note,
    )


@app.post("/audit/batch", response_model=BatchAuditResponse)
def audit_batch_json(payload: BatchAuditRequest) -> BatchAuditResponse:
    """Run batch cleaning, hybrid detection, and energy-waste audit on JSON telemetry."""
    if not payload.records:
        raise HTTPException(status_code=400, detail="Payload 'records' list must not be empty.")
    rows = [_reading_to_row(r) for r in payload.records]
    raw_df = pd.DataFrame(rows)
    return _run_batch_audit(raw_df, max_series_points=payload.max_series_points)


@app.post("/audit/batch/csv", response_model=BatchAuditResponse)
async def audit_batch_csv(
    file: UploadFile = File(...),
    max_series_points: int = Query(default=800, ge=50, le=5000),
) -> BatchAuditResponse:
    """Run batch cleaning, hybrid detection, and energy-waste audit on uploaded CSV."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    try:
        raw_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    return _run_batch_audit(raw_df, max_series_points=max_series_points)


@app.get("/api/demo-results")
def get_demo_results() -> Dict[str, Any]:
    """Serve saved held-out Test evaluation metrics and available Test sample CSVs."""
    metrics_path = REPORTS_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="evaluation_metrics.json not found. Run scripts/train_and_evaluate.py first.",
        )

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    available_samples = [
        aid for aid in ASSET_IDS if (DATA_DIR / f"test_sample_{aid}.csv").exists()
    ]
    return {
        "evaluation_metrics": report,
        "available_test_samples": available_samples,
        "sample_endpoints": {
            aid: f"/api/demo-sample/{aid}" for aid in available_samples
        },
        "figure_urls": {
            aid: f"/api/figures/{aid}_diagnostics.png"
            for aid in ASSET_IDS
            if (FIGURES_DIR / f"{aid}_diagnostics.png").exists()
        },
    }


@app.get("/api/demo-sample/{asset_id}", response_model=BatchAuditResponse)
def audit_demo_sample(
    asset_id: str,
    max_series_points: int = Query(default=800, ge=50, le=5000),
) -> BatchAuditResponse:
    """Run one-click batch audit on the saved Test-split sample CSV for `asset_id`."""
    if asset_id not in ASSET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Unknown asset_id '{asset_id}'.")

    sample_path = DATA_DIR / f"test_sample_{asset_id}.csv"
    if not sample_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Sample file {sample_path.name} not found. Run scripts/generate_data.py.",
        )

    raw_df = pd.read_csv(sample_path)
    return _run_batch_audit(raw_df, max_series_points=max_series_points)


@app.get("/api/figures/{filename}")
def get_diagnostic_figure(filename: str) -> FileResponse:
    """Serve diagnostic PNG charts from reports/figures/."""
    safe_name = Path(filename).name
    fig_path = FIGURES_DIR / safe_name
    if not fig_path.exists():
        raise HTTPException(status_code=404, detail=f"Diagnostic figure '{safe_name}' not found.")
    return FileResponse(fig_path, media_type="image/png")


# Mount React Vite static bundle last so API routes take precedence
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
