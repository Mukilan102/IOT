import React, { useEffect, useState } from "react";
import BatchAuditView from "./components/BatchAuditView.jsx";
import LiveSimulator from "./components/LiveSimulator.jsx";
import PlantOverview from "./components/PlantOverview.jsx";

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [health, setHealth] = useState(null);
  const [apiError, setApiError] = useState("");

  useEffect(() => {
    fetch("/health")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(setHealth)
      .catch((err) => setApiError(`API /health unreachable: ${err.message}`));
  }, []);

  return (
    <div className="app-shell">
      <header className="header-bar">
        <div className="brand">
          <h1>Industrial IoT Anomaly &amp; Energy Intelligence</h1>
          <p>Hybrid Physics + Polynomial Ridge Detection · Train-Serve Parity · $0.12/kWh Audit</p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
          <span className={`status-pill ${health?.status === "ok" ? "status-ok" : "status-danger"}`}>
            {health?.status === "ok"
              ? `API ONLINE (${health.loaded_assets.length} assets)`
              : "API OFFLINE"}
          </span>

          <nav className="nav-tabs">
            <button
              className={`nav-btn ${activeTab === "overview" ? "active" : ""}`}
              onClick={() => setActiveTab("overview")}
            >
              Plant Overview
            </button>
            <button
              className={`nav-btn ${activeTab === "batch" ? "active" : ""}`}
              onClick={() => setActiveTab("batch")}
            >
              Batch Energy Audit
            </button>
            <button
              className={`nav-btn ${activeTab === "simulator" ? "active" : ""}`}
              onClick={() => setActiveTab("simulator")}
            >
              Live Simulator
            </button>
          </nav>
        </div>
      </header>

      {apiError && <div className="error-banner">{apiError}</div>}

      {activeTab === "overview" && <PlantOverview health={health} />}
      {activeTab === "batch" && <BatchAuditView />}
      {activeTab === "simulator" && <LiveSimulator />}
    </div>
  );
}
