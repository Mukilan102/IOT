"""API integration tests for FastAPI service, train-serve parity, and batch audit."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app


def _make_chiller_reading(
    minute_offset: int,
    flow: float = 42.0,
    inlet: float = 13.2,
    outlet: float = 7.2,
    power: float = 199.0,
    state: str = "RUNNING",
) -> dict:
    ts = (
        pd.Timestamp("2026-01-22 12:00:00", tz="UTC")
        + pd.Timedelta(minutes=minute_offset)
    ).isoformat()
    return {
        "asset_id": "chiller_01",
        "timestamp": ts,
        "state": state,
        "chilled_water_flow_lps": flow,
        "inlet_temp_c": inlet,
        "outlet_temp_c": outlet,
        "power_kw": power,
    }


def test_health_endpoint_loads_all_assets() -> None:
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["loaded_assets"] == ["chiller_01", "compressor_01", "pump_01"]
        for aid in body["loaded_assets"]:
            assert "calibrated_threshold" in body["artifacts"][aid]
            assert "train_residual_std" in body["artifacts"][aid]


def test_predict_single_cold_start_warmup_and_frozen_probe() -> None:
    with TestClient(app) as client:
        reset_res = client.post("/predict/reset?asset_id=chiller_01")
        assert reset_res.status_code == 200

        # 1st reading: cold-start warm-up
        r1 = client.post("/predict/single", json=_make_chiller_reading(0, flow=42.0))
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["rolling_window_ready"] is False
        assert b1["buffered_points"] == 1
        assert "Cold-start" in b1["parity_note"]
        assert b1["is_anomaly"] is False
        assert b1["expected_power_kw"] is not None

        # Readings 2..10: naturally varying sensors -> buffer warms up at 10
        for m in range(1, 10):
            rm = client.post(
                "/predict/single",
                json=_make_chiller_reading(
                    m,
                    flow=42.0 + m * 0.15,
                    inlet=13.2 + np.sin(m) * 0.1,
                    outlet=7.2 + np.cos(m) * 0.08,
                ),
            )
            assert rm.status_code == 200
        b10 = rm.json()
        assert b10["rolling_window_ready"] is True
        assert b10["buffered_points"] == 10
        assert "Full causal" in b10["parity_note"]
        assert b10["is_anomaly"] is False

        # Send 5 consecutive identical readings -> triggers frozen_sensor at 5th
        for m in range(10, 15):
            rf = client.post(
                "/predict/single",
                json=_make_chiller_reading(
                    m,
                    flow=43.5555,
                    inlet=13.2 + np.sin(m) * 0.1,
                    outlet=7.2 + np.cos(m) * 0.08,
                ),
            )
            assert rf.status_code == 200
        bf = rf.json()
        assert bf["is_anomaly"] is True
        assert bf["root_cause_code"] == "frozen_sensor"
        assert bf["instant_excess_kw"] == 0.0

        # Stateless recent_history surge check
        hist = [
            _make_chiller_reading(
                k,
                flow=42.0 + k * 0.1,
                inlet=13.2 + np.sin(k) * 0.1,
                outlet=7.2 + np.cos(k) * 0.08,
            )
            for k in range(10)
        ]
        surge_req = _make_chiller_reading(
            10, flow=43.0, inlet=13.25, outlet=7.22, power=295.0
        )
        surge_req["recent_history"] = hist
        rs = client.post("/predict/single", json=surge_req)
        assert rs.status_code == 200
        bs = rs.json()
        assert bs["rolling_window_ready"] is True
        assert bs["is_anomaly"] is True
        assert bs["root_cause_code"] == "sudden_power_surge"
        assert bs["instant_excess_kw"] > 50.0


def test_audit_batch_json_and_csv() -> None:
    # Build 120-min telemetry with 1 physical power surge (30 min) and 1 frozen sensor (20 min)
    records = []
    for m in range(120):
        flow = 42.0 + 0.15 * np.sin(m / 4.0)
        inlet = 13.2 + 0.12 * np.cos(m / 5.0)
        outlet = 7.2 + 0.08 * np.sin(m / 3.0)
        # Healthy chiller expected power around ~198 kW at Q=42, dT=6
        power = 198.0
        if 20 <= m < 50:
            power = 265.0  # +67 kW power surge for 30 min
        if 75 <= m < 95:
            flow = 42.1234  # frozen flow for 20 min while RUNNING
        records.append(
            _make_chiller_reading(
                m,
                flow=float(round(flow, 4)),
                inlet=float(round(inlet, 4)),
                outlet=float(round(outlet, 4)),
                power=power,
            )
        )

    with TestClient(app) as client:
        res_json = client.post("/audit/batch", json={"records": records})
        assert res_json.status_code == 200
        data = res_json.json()

        ps = data["portfolio_summary"]
        assert ps["assets_audited"] == ["chiller_01"]
        assert ps["physical_fault_count"] == 1
        assert ps["sensor_glitch_count"] == 1
        assert ps["total_excess_kwh"] > 20.0
        assert ps["total_waste_cost_usd"] > 2.4

        by_code = {inc["root_cause_code"]: inc for inc in data["incidents"]}
        assert "sudden_power_surge" in by_code
        assert "frozen_sensor" in by_code
        assert by_code["frozen_sensor"]["excess_kwh"] == 0.0
        assert by_code["frozen_sensor"]["waste_cost_usd"] == 0.0
        assert by_code["sudden_power_surge"]["waste_cost_usd"] > 0.0
        assert len(data["series_by_asset"]["chiller_01"]) > 0

        # Same payload as multipart CSV upload
        csv_bytes = pd.DataFrame(records).to_csv(index=False).encode("utf-8")
        res_csv = client.post(
            "/audit/batch/csv",
            files={"file": ("telemetry.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert res_csv.status_code == 200
        csv_data = res_csv.json()
        assert csv_data["portfolio_summary"] == data["portfolio_summary"]


def test_demo_results_and_sample_endpoints() -> None:
    with TestClient(app) as client:
        res = client.get("/api/demo-results")
        assert res.status_code == 200
        body = res.json()
        assert "evaluation_metrics" in body
        assert "chiller_01" in body["available_test_samples"]

        sample_res = client.get("/api/demo-sample/chiller_01")
        assert sample_res.status_code == 200
        s_body = sample_res.json()
        assert s_body["portfolio_summary"]["total_incidents"] > 0
        assert s_body["portfolio_summary"]["total_waste_cost_usd"] > 0.0
