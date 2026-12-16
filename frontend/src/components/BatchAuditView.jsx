import React, { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

export default function BatchAuditView() {
  const [selectedSample, setSelectedSample] = useState("chiller_01");
  const [auditResult, setAuditResult] = useState(null);
  const [activeAssetChart, setActiveAssetChart] = useState("chiller_01");
  const [causeFilter, setCauseFilter] = useState("ALL");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadDemoSample() {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`/api/demo-sample/${selectedSample}`);
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setAuditResult(data);
      const firstAsset = data.portfolio_summary.assets_audited[0] || selectedSample;
      setActiveAssetChart(firstAsset);
      setCauseFilter("ALL");
    } catch (err) {
      setError(`Demo load failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/audit/batch/csv", {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setAuditResult(data);
      setActiveAssetChart(data.portfolio_summary.assets_audited[0] || "");
      setCauseFilter("ALL");
    } catch (err) {
      setError(`CSV upload audit failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  const chartData = useMemo(() => {
    if (!auditResult || !activeAssetChart) return [];
    const pts = auditResult.series_by_asset[activeAssetChart] || [];
    return pts.map((p) => ({
      ...p,
      shortTime: p.timestamp.slice(5, 16).replace("T", " ")
    }));
  }, [auditResult, activeAssetChart]);

  const filteredIncidents = useMemo(() => {
    if (!auditResult) return [];
    return auditResult.incidents.filter((inc) => {
      if (causeFilter === "ALL") return true;
      if (causeFilter === "PHYSICAL") return inc.is_physical_fault;
      if (causeFilter === "GLITCH") return !inc.is_physical_fault;
      return inc.root_cause_code === causeFilter;
    });
  }, [auditResult, causeFilter]);

  const uniqueCauses = useMemo(() => {
    if (!auditResult) return [];
    return Array.from(new Set(auditResult.incidents.map((i) => i.root_cause_code)));
  }, [auditResult]);

  const ps = auditResult?.portfolio_summary;

  return (
    <div>
      <div className="card" style={{ marginBottom: 20 }}>
        <h2>Batch Energy &amp; Fault Audit</h2>
        <div className="controls-row">
          <label style={{ fontSize: "0.86rem", color: "var(--muted)" }}>
            Test Sample:
          </label>
          <select value={selectedSample} onChange={(e) => setSelectedSample(e.target.value)}>
            <option value="chiller_01">chiller_01 (Days 16–21)</option>
            <option value="compressor_01">compressor_01 (Days 16–21)</option>
            <option value="pump_01">pump_01 (Days 16–21)</option>
          </select>
          <button className="btn" onClick={loadDemoSample} disabled={loading}>
            {loading ? "Running Audit..." : "Load Held-Out Test Sample"}
          </button>

          <span style={{ color: "var(--muted)", fontSize: "0.86rem", marginLeft: 8 }}>
            or Upload Telemetry CSV:
          </span>
          <input type="file" accept=".csv" onChange={handleFileUpload} disabled={loading} />
        </div>
        {error && <div className="error-banner">{error}</div>}
      </div>

      {ps && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="kpi-label">Detected Incidents</div>
              <div className="kpi-value">{ps.total_incidents}</div>
              <div className="kpi-sub">
                {ps.physical_fault_count} physical · {ps.sensor_glitch_count} sensor/comms glitches
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">Preventable Energy Waste</div>
              <div className="kpi-value">{ps.total_excess_kwh.toFixed(2)} kWh</div>
              <div className="kpi-sub">Integrated inside confirmed physical faults only</div>
            </div>
            <div className="card">
              <div className="kpi-label">Estimated Waste Cost</div>
              <div className="kpi-value">${ps.total_waste_cost_usd.toFixed(2)}</div>
              <div className="kpi-sub">Tariff: ${ps.tariff_usd_per_kwh.toFixed(2)} / kWh</div>
            </div>
            <div className="card">
              <div className="kpi-label">Assets Audited</div>
              <div className="kpi-value">{ps.assets_audited.length}</div>
              <div className="kpi-sub">{ps.assets_audited.join(", ")}</div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: 20 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 12 }}>
              <h3 style={{ margin: 0 }}>Actual kW vs. Expected kW ({activeAssetChart})</h3>
              {ps.assets_audited.length > 1 && (
                <select value={activeAssetChart} onChange={(e) => setActiveAssetChart(e.target.value)}>
                  {ps.assets_audited.map((aid) => (
                    <option key={aid} value={aid}>{aid}</option>
                  ))}
                </select>
              )}
            </div>
            <div style={{ width: "100%", height: 320 }}>
              <ResponsiveContainer>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="shortTime" stroke="#94a3b8" minTickGap={40} fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", color: "#f1f5f9" }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="power_kw" name="Actual kW" stroke="#38bdf8" dot={false} strokeWidth={1.6} />
                  <Line type="monotone" dataKey="expected_power_kw" name="Expected kW" stroke="#f97316" dot={false} strokeDasharray="4 3" strokeWidth={1.6} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <h3 style={{ marginTop: 18 }}>Normalized Residual Z-Score ({activeAssetChart})</h3>
            <div style={{ width: "100%", height: 220 }}>
              <ResponsiveContainer>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="shortTime" stroke="#94a3b8" minTickGap={40} fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", color: "#f1f5f9" }}
                  />
                  <ReferenceLine y={0} stroke="#64748b" />
                  <Line type="monotone" dataKey="residual_z" name="Residual Z (σ)" stroke="#a78bfa" dot={false} strokeWidth={1.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 12 }}>
              <h3 style={{ margin: 0 }}>Incident &amp; Root-Cause Maintenance Table ({filteredIncidents.length})</h3>
              <select value={causeFilter} onChange={(e) => setCauseFilter(e.target.value)}>
                <option value="ALL">All Categories</option>
                <option value="PHYSICAL">Physical Faults Only</option>
                <option value="GLITCH">Sensor/Comms Glitches Only</option>
                {uniqueCauses.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Asset</th>
                    <th>Start (UTC)</th>
                    <th>Duration</th>
                    <th>Root Cause</th>
                    <th>Excess kWh</th>
                    <th>Waste Cost</th>
                    <th>Maintenance Recommendation</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredIncidents.map((inc, idx) => (
                    <tr key={`${inc.asset_id}-${inc.start_time}-${idx}`}>
                      <td><strong>{inc.asset_id}</strong></td>
                      <td>{inc.start_time.slice(0, 19).replace("T", " ")}</td>
                      <td>{inc.duration_minutes} min</td>
                      <td>
                        <span className={`status-pill ${inc.is_physical_fault ? "status-danger" : "status-warn"}`}>
                          {inc.root_cause_code}
                        </span>
                      </td>
                      <td>{inc.excess_kwh.toFixed(2)}</td>
                      <td>${inc.waste_cost_usd.toFixed(2)}</td>
                      <td>{inc.diagnostic_message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
