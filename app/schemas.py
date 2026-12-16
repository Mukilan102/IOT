"""Pydantic v2 request and response schemas for the Industrial IoT API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

AssetLiteral = Literal["chiller_01", "compressor_01", "pump_01"]
StateLiteral = Literal["RUNNING", "STANDBY", "OFF"]


class TelemetryReading(BaseModel):
    """Single 1-minute telemetry observation for an industrial asset."""

    asset_id: AssetLiteral
    timestamp: str
    state: StateLiteral
    power_kw: float

    # Chiller sensors
    chilled_water_flow_lps: Optional[float] = None
    inlet_temp_c: Optional[float] = None
    outlet_temp_c: Optional[float] = None

    # Compressor sensors
    airflow_cfm: Optional[float] = None
    discharge_pressure_bar: Optional[float] = None
    motor_temp_c: Optional[float] = None

    # Pump sensors
    flow_rate_lpm: Optional[float] = None
    diff_pressure_bar: Optional[float] = None
    vibration_mms: Optional[float] = None


class SinglePredictRequest(TelemetryReading):
    """Single-reading inference request with optional caller-provided history window."""

    recent_history: Optional[List[TelemetryReading]] = Field(
        default=None,
        description="Optional prior chronological readings for stateless parity inference.",
    )


class SinglePredictResponse(BaseModel):
    """Real-time single-reading prediction with explicit train-serve parity status."""

    asset_id: str
    timestamp: str
    state: str
    is_anomaly: bool
    residual_z: Optional[float]
    positive_residual_z: Optional[float]
    negative_residual_z: Optional[float]
    expected_power_kw: Optional[float]
    instant_excess_kw: float
    root_cause_code: str
    diagnostic_message: str
    rolling_window_ready: bool
    buffered_points: int
    parity_note: str


class HealthResponse(BaseModel):
    """Service health and loaded model metadata."""

    status: str
    loaded_assets: List[str]
    artifacts: Dict[str, Dict[str, Any]]


class BatchAuditRequest(BaseModel):
    """JSON batch audit request containing multi-row telemetry."""

    records: List[TelemetryReading]
    max_series_points: int = Field(default=800, ge=50, le=5000)


class BatchIncidentOut(BaseModel):
    """Enriched incident record returned by batch energy & fault audit."""

    asset_id: str
    start_time: str
    end_time: str
    duration_minutes: int
    trigger_type: str
    detection_source: str
    root_cause_code: str
    is_physical_fault: bool
    excess_kwh: float
    waste_cost_usd: float
    max_residual_kw: float
    mean_residual_kw: float
    diagnostic_message: str


class SeriesPointOut(BaseModel):
    """Downsampled telemetry point for interactive UI time-series plotting."""

    timestamp: str
    state: Optional[str]
    power_kw: Optional[float]
    expected_power_kw: Optional[float]
    residual_z: Optional[float]
    is_anomaly: bool


class AssetAuditSummaryOut(BaseModel):
    """Per-asset batch audit summary."""

    asset_id: str
    row_count: int
    total_incidents: int
    physical_fault_count: int
    sensor_glitch_count: int
    total_excess_kwh: float
    total_waste_cost_usd: float
    breakdown_by_root_cause: Dict[str, Dict[str, Any]]


class PortfolioAuditSummaryOut(BaseModel):
    """Portfolio-wide batch audit summary."""

    tariff_usd_per_kwh: float
    assets_audited: List[str]
    total_incidents: int
    physical_fault_count: int
    sensor_glitch_count: int
    total_excess_kwh: float
    total_waste_cost_usd: float


class BatchAuditResponse(BaseModel):
    """Complete structured batch energy and fault audit response."""

    portfolio_summary: PortfolioAuditSummaryOut
    asset_summaries: Dict[str, AssetAuditSummaryOut]
    incidents: List[BatchIncidentOut]
    series_by_asset: Dict[str, List[SeriesPointOut]]
