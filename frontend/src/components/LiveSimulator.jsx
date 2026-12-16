import React, { useState } from "react";

const ASSET_PRESETS = {
  chiller_01: {
    sensors: [
      { key: "chilled_water_flow_lps", label: "Chilled Water Flow (L/s)", min: 0, max: 70, step: 0.5 },
      { key: "inlet_temp_c", label: "Inlet Temp (°C)", min: 5, max: 35, step: 0.2 },
      { key: "outlet_temp_c", label: "Outlet Temp (°C)", min: 2, max: 30, step: 0.2 },
      { key: "power_kw", label: "Power Draw (kW)", min: 0, max: 380, step: 1 }
    ],
    normal: { state: "RUNNING", chilled_water_flow_lps: 42.0, inlet_temp_c: 13.2, outlet_temp_c: 7.2, power_kw: 199.0 },
    surge: { state: "RUNNING", chilled_water_flow_lps: 42.0, inlet_temp_c: 13.2, outlet_temp_c: 7.2, power_kw: 270.0 },
    frozen: { state: "RUNNING", chilled_water_flow_lps: 42.1234, inlet_temp_c: 13.2, outlet_temp_c: 7.2, power_kw: 199.0 },
    offLeak: { state: "OFF", chilled_water_flow_lps: 0.0, inlet_temp_c: 22.5, outlet_temp_c: 22.5, power_kw: 6.5 }
  },
  compressor_01: {
    sensors: [
      { key: "airflow_cfm", label: "Airflow (CFM)", min: 0, max: 1500, step: 10 },
      { key: "discharge_pressure_bar", label: "Discharge Pressure (bar)", min: 0, max: 12, step: 0.1 },
      { key: "motor_temp_c", label: "Motor Temp (°C)", min: 20, max: 120, step: 0.5 },
      { key: "power_kw", label: "Power Draw (kW)", min: 0, max: 320, step: 1 }
    ],
    normal: { state: "RUNNING", airflow_cfm: 800.0, discharge_pressure_bar: 8.0, motor_temp_c: 84.4, power_kw: 176.0 },
    surge: { state: "RUNNING", airflow_cfm: 800.0, discharge_pressure_bar: 8.0, motor_temp_c: 84.4, power_kw: 242.0 },
    frozen: { state: "RUNNING", airflow_cfm: 800.5678, discharge_pressure_bar: 8.0, motor_temp_c: 84.4, power_kw: 176.0 },
    offLeak: { state: "OFF", airflow_cfm: 0.0, discharge_pressure_bar: 0.0, motor_temp_c: 24.0, power_kw: 5.5 }
  },
  pump_01: {
    sensors: [
      { key: "flow_rate_lpm", label: "Flow Rate (LPM)", min: 0, max: 2000, step: 10 },
      { key: "diff_pressure_bar", label: "Diff Pressure (bar)", min: 0, max: 10, step: 0.1 },
      { key: "vibration_mms", label: "Vibration (mm/s)", min: 0, max: 10, step: 0.1 },
      { key: "power_kw", label: "Power Draw (kW)", min: 0, max: 120, step: 0.5 }
    ],
    normal: { state: "RUNNING", flow_rate_lpm: 1100.0, diff_pressure_bar: 4.5, vibration_mms: 3.05, power_kw: 46.5 },
    surge: { state: "RUNNING", flow_rate_lpm: 1100.0, diff_pressure_bar: 4.5, vibration_mms: 3.05, power_kw: 64.0 },
    frozen: { state: "RUNNING", flow_rate_lpm: 1100.4321, diff_pressure_bar: 4.5, vibration_mms: 3.05, power_kw: 46.5 },
    offLeak: { state: "OFF", flow_rate_lpm: 0.0, diff_pressure_bar: 0.0, vibration_mms: 0.02, power_kw: 2.2 }
  }
};

export default function LiveSimulator() {
  const [assetId, setAssetId] = useState("chiller_01");
  const [formState, setFormState] = useState(ASSET_PRESETS.chiller_01.normal);
  const [minuteCounter, setMinuteCounter] = useState(0);
  const [latest, setLatest] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const cfg = ASSET_PRESETS[assetId];

  function handleAssetChange(newAsset) {
    setAssetId(newAsset);
    setFormState(ASSET_PRESETS[newAsset].normal);
    setLatest(null);
  }

  function applyPreset(presetKey) {
    setFormState({ ...cfg[presetKey] });
  }

  async function sendReadings(count = 1, jitterNormal = false) {
    setLoading(true);
    setError("");
    let nextCounter = minuteCounter;
    let lastRes = latest;
    const newEntries = [];

    try {
      for (let i = 0; i < count; i += 1) {
        const ts = new Date(Date.UTC(2026, 0, 22, 12, nextCounter, 0)).toISOString();
        const payload = {
          asset_id: assetId,
          timestamp: ts,
          ...formState
        };
        if (jitterNormal) {
          cfg.sensors.forEach((s, idx) => {
            if (s.key !== "power_kw") {
              payload[s.key] = Number(
                (payload[s.key] + Math.sin((nextCounter + idx) * 0.7) * 0.12).toFixed(4)
              );
            }
          });
        }

        const res = await fetch("/predict/single", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(body.detail || `HTTP ${res.status}`);
        }
        lastRes = await res.json();
        newEntries.unshift(lastRes);
        nextCounter += 1;
      }

      setMinuteCounter(nextCounter);
      setLatest(lastRes);
      setHistory((prev) => [...newEntries, ...prev].slice(0, 12));
    } catch (err) {
      setError(`Prediction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function resetBuffer() {
    await fetch(`/predict/reset?asset_id=${assetId}`, { method: "POST" });
    setLatest(null);
    setHistory([]);
    setMinuteCounter(0);
  }

  const bufferPct = latest ? Math.min(100, (latest.buffered_points / 10) * 100) : 0;

  return (
    <div className="grid-2">
      <div className="card">
        <h2>Live Single-Reading Simulator</h2>
        <div className="controls-row">
          <select value={assetId} onChange={(e) => handleAssetChange(e.target.value)}>
            <option value="chiller_01">chiller_01</option>
            <option value="compressor_01">compressor_01</option>
            <option value="pump_01">pump_01</option>
          </select>
          <select
            value={formState.state}
            onChange={(e) => setFormState((prev) => ({ ...prev, state: e.target.value }))}
          >
            <option value="RUNNING">RUNNING</option>
            <option value="STANDBY">STANDBY</option>
            <option value="OFF">OFF</option>
          </select>
          <button className="btn btn-secondary" onClick={resetBuffer}>Reset Buffer</button>
        </div>

        <div className="controls-row">
          <button className="btn btn-secondary" onClick={() => applyPreset("normal")}>Normal Running</button>
          <button className="btn btn-warning" onClick={() => applyPreset("surge")}>Sudden Power Surge</button>
          <button className="btn btn-secondary" onClick={() => applyPreset("frozen")}>Frozen Probe</button>
          <button className="btn btn-secondary" onClick={() => applyPreset("offLeak")}>OFF-State Power Leak</button>
        </div>

        {cfg.sensors.map((s) => (
          <div className="slider-row" key={s.key}>
            <div className="slider-header">
              <span>{s.label}</span>
              <strong>{Number(formState[s.key]).toFixed(2)}</strong>
            </div>
            <input
              type="range"
              min={s.min}
              max={s.max}
              step={s.step}
              value={formState[s.key]}
              onChange={(e) =>
                setFormState((prev) => ({ ...prev, [s.key]: parseFloat(e.target.value) }))
              }
            />
          </div>
        ))}

        <div className="controls-row" style={{ marginTop: 14 }}>
          <button className="btn" onClick={() => sendReadings(1, false)} disabled={loading}>
            Send 1 Reading (Exact)
          </button>
          <button className="btn btn-secondary" onClick={() => sendReadings(5, false)} disabled={loading}>
            Send 5 Identical Readings (Trigger Frozen)
          </button>
          <button className="btn btn-secondary" onClick={() => sendReadings(10, true)} disabled={loading}>
            Warm Up Buffer (10 Healthy)
          </button>
        </div>

        {error && <div className="error-banner">{error}</div>}
      </div>

      <div className="card">
        <h2>Real-Time Diagnosis &amp; Train-Serve Parity Status</h2>

        {!latest ? (
          <p style={{ color: "var(--muted)" }}>
            Send a telemetry reading to inspect the sliding rolling-window buffer, Ridge baseline prediction, and real-time root-cause diagnosis.
          </p>
        ) : (
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <span>
                Rolling Buffer Warm-Up: <strong>{latest.buffered_points}</strong> pts (10+ for full 10m window)
              </span>
              <span className={`status-pill ${latest.rolling_window_ready ? "status-ok" : "status-warn"}`}>
                {latest.rolling_window_ready ? "ROLLING WINDOW READY" : "COLD-START WARM-UP"}
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${bufferPct}%` }} />
            </div>
            <div className="kpi-sub" style={{ marginBottom: 14 }}>{latest.parity_note}</div>

            <div className="grid-4" style={{ marginBottom: 12 }}>
              <div className="card" style={{ padding: 12 }}>
                <div className="kpi-label">Expected kW</div>
                <div className="kpi-value" style={{ fontSize: "1.25rem" }}>
                  {latest.expected_power_kw != null ? latest.expected_power_kw.toFixed(2) : "N/A"}
                </div>
              </div>
              <div className="card" style={{ padding: 12 }}>
                <div className="kpi-label">Residual Z</div>
                <div className="kpi-value" style={{ fontSize: "1.25rem" }}>
                  {latest.residual_z != null ? `${latest.residual_z.toFixed(2)}σ` : "N/A"}
                </div>
              </div>
              <div className="card" style={{ padding: 12 }}>
                <div className="kpi-label">Instant Excess</div>
                <div className="kpi-value" style={{ fontSize: "1.25rem" }}>
                  {latest.instant_excess_kw.toFixed(2)} kW
                </div>
              </div>
              <div className="card" style={{ padding: 12 }}>
                <div className="kpi-label">Root Cause</div>
                <div className="kpi-value" style={{ fontSize: "1.0rem" }}>
                  {latest.root_cause_code}
                </div>
              </div>
            </div>

            <div className={`alert-box ${latest.is_anomaly ? "alert-danger" : "alert-ok"}`}>
              <strong>{latest.is_anomaly ? "ANOMALY DETECTED" : "NORMAL"}:</strong>{" "}
              {latest.diagnostic_message}
            </div>
          </div>
        )}

        {history.length > 0 && (
          <div style={{ marginTop: 18 }}>
            <h3>Recent Buffer Calls</h3>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Pts</th>
                    <th>Expected kW</th>
                    <th>Z-Score</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((h, i) => (
                    <tr key={`${h.timestamp}-${i}`}>
                      <td>{h.timestamp.slice(11, 19)}</td>
                      <td>{h.buffered_points}</td>
                      <td>{h.expected_power_kw != null ? h.expected_power_kw.toFixed(1) : "N/A"}</td>
                      <td>{h.residual_z != null ? `${h.residual_z.toFixed(2)}σ` : "N/A"}</td>
                      <td>
                        <span className={`status-pill ${h.is_anomaly ? "status-danger" : "status-ok"}`}>
                          {h.root_cause_code}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
