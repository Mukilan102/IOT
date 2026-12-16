import React, { useEffect, useState } from "react";

export default function PlantOverview({ health }) {
  const [demoData, setDemoData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/demo-results")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(setDemoData)
      .catch((err) => setError(`Unable to load evaluation metrics: ${err.message}`));
  }, []);

  const metrics = demoData?.evaluation_metrics;
  const sys = metrics?.system_summary;
  const energy = sys?.energy_audit;

  return (
    <div>
      {error && <div className="error-banner">{error}</div>}

      <div className="grid-4">
        <div className="card">
          <div className="kpi-label">System Hybrid Recall</div>
          <div className="kpi-value">{sys ? `${(sys.recall * 100).toFixed(1)}%` : "--"}</div>
          <div className="kpi-sub">
            {sys ? `${sys.tp} / ${sys.total_ground_truth_intervals} held-out faults caught` : "Loading..."}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Rule-Only Precision / F1</div>
          <div className="kpi-value">
            {sys?.by_mechanism?.rule_only
              ? `${(sys.by_mechanism.rule_only.precision * 100).toFixed(0)}% / ${sys.by_mechanism.rule_only.f1.toFixed(2)}`
              : "--"}
          </div>
          <div className="kpi-sub">
            {sys?.by_mechanism?.hybrid
              ? `Hybrid 1-to-1 Prec: ${(sys.precision * 100).toFixed(1)}% (F1: ${sys.f1.toFixed(3)})`
              : ""}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Mean Detection Latency</div>
          <div className="kpi-value">
            {sys?.mean_latency_from_onset_minutes != null
              ? `${sys.mean_latency_from_onset_minutes.toFixed(1)} min`
              : "--"}
          </div>
          <div className="kpi-sub">
            {sys?.mean_latency_from_detectable_minutes != null
              ? `From detectable onset: ${sys.mean_latency_from_detectable_minutes.toFixed(1)} min`
              : ""}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Preventable Test Waste ($0.12/kWh)</div>
          <div className="kpi-value">
            {energy ? `$${energy.predicted_waste_cost_usd.toFixed(2)}` : "--"}
          </div>
          <div className="kpi-sub">
            {energy
              ? `${energy.predicted_excess_kwh.toFixed(1)} kWh (GT: $${energy.ground_truth_waste_cost_usd.toFixed(2)}, Phantom: $${energy.healthy_phantom_waste_cost_usd.toFixed(2)})`
              : ""}
          </div>
        </div>
      </div>

      <div className="grid-3">
        {(health?.loaded_assets || ["chiller_01", "compressor_01", "pump_01"]).map((aid) => {
          const meta = health?.artifacts?.[aid];
          const assetM = metrics?.assets?.[aid];
          const ea = assetM?.energy_audit;
          return (
            <div className="card" key={aid}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                <h3 style={{ margin: 0 }}>{aid}</h3>
                <span className="status-pill status-ok">ONLINE · MODEL READY</span>
              </div>
              <div className="table-wrap">
                <table>
                  <tbody>
                    <tr>
                      <td>Calibrated Threshold (+z / -z)</td>
                      <td>
                        <strong>
                          {meta ? `${meta.high_power_threshold.toFixed(2)}σ / ${meta.low_power_threshold.toFixed(2)}σ` : "--"}
                        </strong>
                      </td>
                    </tr>
                    <tr>
                      <td>Train R² / Residual Std</td>
                      <td>
                        {meta ? `${meta.train_r2.toFixed(5)} / ${meta.train_residual_std.toFixed(2)} kW` : "--"}
                      </td>
                    </tr>
                    <tr>
                      <td>Test Hybrid Recall / Precision</td>
                      <td>
                        {assetM ? `${(assetM.recall * 100).toFixed(1)}% / ${(assetM.precision * 100).toFixed(1)}%` : "--"}
                      </td>
                    </tr>
                    <tr>
                      <td>Test Preventable Waste</td>
                      <td>
                        {ea ? `${ea.total_excess_kwh.toFixed(1)} kWh ($${ea.total_waste_cost_usd.toFixed(2)})` : "--"}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          );
        })}
      </div>

      {sys?.by_mechanism && (
        <div className="card" style={{ marginBottom: 20 }}>
          <h2>Detection Mechanism Comparison (Held-Out Test Split, Strict 1-to-1 Matching)</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Mechanism</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                  <th>TP / FP / FN</th>
                  <th>False Alerts/Day</th>
                  <th>Mean Onset Latency</th>
                  <th>Mean Detectable Latency</th>
                </tr>
              </thead>
              <tbody>
                {["ml_only", "rule_only", "hybrid"].map((mode) => {
                  const m = sys.by_mechanism[mode];
                  return (
                    <tr key={mode}>
                      <td><strong>{mode}</strong></td>
                      <td>{(m.precision * 100).toFixed(2)}%</td>
                      <td>{(m.recall * 100).toFixed(2)}%</td>
                      <td>{m.f1.toFixed(4)}</td>
                      <td>{`${m.tp} / ${m.fp} / ${m.fn}`}</td>
                      <td>{m.false_alarms_per_day_system.toFixed(2)}</td>
                      <td>{m.mean_latency_from_onset_minutes != null ? `${m.mean_latency_from_onset_minutes.toFixed(1)} min (${m.mean_latency_from_onset_hours.toFixed(2)} hr)` : "N/A"}</td>
                      <td>{m.mean_latency_from_detectable_minutes != null ? `${m.mean_latency_from_detectable_minutes.toFixed(1)} min` : "N/A"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {demoData?.figure_urls && Object.keys(demoData.figure_urls).length > 0 && (
        <div className="card">
          <h2>Held-Out Test Diagnostic Plots</h2>
          <div className="fig-grid">
            {Object.entries(demoData.figure_urls).map(([aid, url]) => (
              <div key={aid}>
                <div className="kpi-label" style={{ marginBottom: 6 }}>{aid}</div>
                <img className="fig-img" src={url} alt={`${aid} diagnostics`} />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
