# Industrial IoT Anomaly Detection & Energy Intelligence System

An end-to-end, leakage-free Industrial IoT anomaly detection, root-cause diagnostics, and preventable energy-waste auditing system across three heterogeneous plant assets (`chiller_01`, `compressor_01`, `pump_01`).

Built with **strict train-serve parity**: a single causal feature pipeline (`src/features.py`), hybrid physics + Polynomial Ridge detector (`src/models.py`), persistence/debouncing alarm engine (`src/alarms.py`), and `$0.12/kWh` energy audit (`src/energy.py`) power both offline evaluation and the real-time **FastAPI + React** operations platform.

---

## Quickstart

### 1. Native Python + React Setup

```bash
# 1. Create virtual environment and install pinned Python dependencies
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate 21 days of reproducible 1-minute telemetry (seed=42)
python scripts/generate_data.py

# 3. Train per-asset models (Days 1-10), calibrate thresholds (Days 11-15),
#    and evaluate on held-out Test (Days 16-21)
python scripts/train_and_evaluate.py

# 4. Run full automated test suite (data gen, parity, calibration, energy, API)
pytest -v

# 5. Build React Operations Dashboard and start FastAPI + UI on port 8000
cd frontend && npm install && npm run build && cd ..
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` for the Operations Dashboard (or `http://localhost:8000/docs` for interactive OpenAPI docs).

### 2. Single-Command Docker Deployment

```bash
docker build -t iot-energy-intelligence .
docker run --rm -p 8000:8000 iot-energy-intelligence
```

---

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status, loaded asset IDs (`chiller_01`, `compressor_01`, `pump_01`), model metadata, calibrated thresholds |
| `POST /predict/single` | Single-reading inference using an in-memory 60-minute sliding buffer (or caller-provided `recent_history`) with explicit `rolling_window_ready`, `buffered_points`, and `parity_note` |
| `POST /audit/batch` | JSON batch telemetry audit returning portfolio/asset summaries, enriched incidents, and downsampled chart series |
| `POST /audit/batch/csv` | Multipart CSV upload batch audit |
| `GET /api/demo-results` | Saved `reports/evaluation_metrics.json` and Test sample catalog |
| `GET /api/demo-sample/{asset_id}` | One-click audit on `data/test_sample_{asset_id}.csv` |

---

## Modeling & Domain Rationale

### Why Per-Asset Models Beat Pooled Models
`chiller_01` (`chilled_water_flow_lps`, `inlet_temp_c`, `outlet_temp_c`), `compressor_01` (`airflow_cfm`, `discharge_pressure_bar`, `motor_temp_c`), and `pump_01` (`flow_rate_lpm`, `diff_pressure_bar`, `vibration_mms`) have incompatible sensor schemas, operating envelopes, and thermodynamic/affinity laws. Training dedicated per-asset models keeps feature representations physically exact, isolates asset-specific noise scales (`train_residual_std`: `1.94 kW`, `1.73 kW`, `0.58 kW`), and prevents cross-asset regime leakage.

### Why Polynomial Ridge (`degree=2`) + Deterministic Rules Over Tree Models
- **Smooth Workload Extrapolation:** Industrial power laws contain quadratic and bilinear interaction terms (e.g., $Q^2$, $Q \cdot \Delta T$, $F \cdot P$, $V \cdot \Delta P$). Tree ensembles (`RandomForest` / `XGBoost`) produce piecewise-constant step approximations and cannot extrapolate smoothly at peak or unseen loads. A degree-2 `PolynomialFeatures -> StandardScaler -> Ridge(alpha=1.0)` pipeline fits the healthy `RUNNING` physics manifold with $R^2 \ge 0.997$ while providing an interpretable continuous `expected_power_kw` baseline.
- **Deterministic Regime & Sensor Guardrails:** `OFF` power leaks, `STANDBY` envelope violations, `frozen_sensor` probes (`>= 5` consecutive identical `RUNNING` minutes), and `comm_dropout` gaps (`>= 5` consecutive missing minutes) are caught deterministically with clear root-cause attribution instead of relying on statistical residual thresholding.

### Signed Residuals, Calibration & Alarm Hygiene
- **Signed & Absolute Z-Scores:** `power_residual_kw = power_kw - expected_power_kw` is decomposed into `positive_residual_z`, `negative_residual_z`, and `absolute_residual_z`. Primary energy-inefficiency alerts (`ml_power_residual`) calibrate `high_power_threshold` on `positive_residual_z` using only the Validation split (Days 11–15), while low-power anomalies (`negative_residual_z`) are tracked separately.
- **3-of-5 Persistence & Gap Merging:** Requiring `>= 3` anomalous minutes in a backward 5-minute window eliminates isolated 1-minute `harmless_flicker` spikes (`0` false alarms on healthy days), while `merge_incidents` merges gaps `<= 2` minutes strictly within the same `trigger_type` and `detection_source`.
- **Zero Phantom Energy Waste:** Energy waste (`excess_kwh`, `waste_cost_usd` at `$0.12/kWh`) is integrated strictly inside confirmed physical power faults (`sudden_power_surge`, `gradual_degradation`, `state_power_violation`). Sensor/telemetry glitches (`frozen_sensor`, `comm_dropout`) and healthy noise outside confirmed incidents are explicitly assigned `$0.00` waste.

---

## Held-Out Test Evaluation (Days 16–21, Strict 1-to-1 Matching)

All models are trained strictly on Days 1–10 (`0` true faults), calibrated on Days 11–15 (`Val Healthy P99(+z)` `2.06σ–2.18σ`, calibrated thresholds: `6.00σ` for `chiller_01`/`pump_01`, `3.50σ` for `compressor_01`), and evaluated on untouched Days 16–21 using strict **one-to-one maximum-cardinality bipartite incident matching**.

### Mechanism Comparison (`ml_only` vs `rule_only` vs `hybrid`)

| Scope | Mode | Precision | Recall | F1-Score | TP / FP / FN | False Alerts / Day | Mean Onset Latency | Mean Detectable Latency |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `chiller_01` | `ml_only` | 0.1667 | 0.4286 | 0.2400 | 3 / 15 / 4 | 2.5000 | 387.3m (6.46h) | 1.3m (0.02h) |
| `chiller_01` | `rule_only` | 1.0000 | 0.5714 | 0.7273 | 4 / 0 / 3 | 0.0000 | 4.5m (0.07h) | 1.0m (0.02h) |
| `chiller_01` | `hybrid` | 0.3182 | 1.0000 | 0.4828 | 7 / 15 / 0 | 2.5000 | 168.6m (2.81h) | 1.1m (0.02h) |
| `compressor_01` | `ml_only` | 0.1290 | 0.5714 | 0.2105 | 4 / 27 / 3 | 4.5000 | 191.0m (3.18h) | 20.8m (0.35h) |
| `compressor_01` | `rule_only` | 1.0000 | 0.5714 | 0.7273 | 4 / 0 / 3 | 0.0000 | 4.5m (0.07h) | 1.0m (0.02h) |
| `compressor_01` | `hybrid` | 0.2059 | 1.0000 | 0.3415 | 7 / 27 / 0 | 4.5000 | 100.0m (1.67h) | 1.1m (0.02h) |
| `pump_01` | `ml_only` | 0.1500 | 0.4286 | 0.2222 | 3 / 17 / 4 | 2.8333 | 504.3m (8.41h) | 1.7m (0.03h) |
| `pump_01` | `rule_only` | 1.0000 | 0.5714 | 0.7273 | 4 / 0 / 3 | 0.0000 | 4.5m (0.07h) | 1.0m (0.02h) |
| `pump_01` | `hybrid` | 0.2917 | 1.0000 | 0.4516 | 7 / 17 / 0 | 2.8333 | 218.7m (3.65h) | 1.3m (0.02h) |
| **System Total** | `ml_only` | **0.1449** | **0.4762** | **0.2222** | **10 / 59 / 11** | **9.8333** | **343.9m (5.73h)** | **9.2m (0.15h)** |
| **System Total** | `rule_only` | **1.0000** | **0.5714** | **0.7273** | **12 / 0 / 9** | **0.0000** | **4.5m (0.07h)** | **1.0m (0.02h)** |
| **System Total** | `hybrid` | **0.2625** | **1.0000** | **0.4158** | **21 / 59 / 0** | **9.8333** | **162.4m (2.71h)** | **1.2m (0.02h)** |

> **Why Hybrid Precision is 0.2625 under Strict 1-to-1 Matching:** With `merge_gap_minutes = 2`, a 3–4 day `gradual_degradation` episode is interrupted by scheduled daily `STANDBY`/`OFF` periods (`60–240 min`) and threshold-crossing oscillations, producing multiple `ml_power_residual` segments inside the single ground-truth degradation interval. Under strict 1-to-1 matching, 1 segment matches (`TP`) and the remaining repeated re-alerts inside the fault window count as `FP` (`59` total). **Zero false alerts (`0`) occurred on healthy periods or `harmless_flicker`s.**

### Latency & Preventable Energy Waste Audit (`$0.12/kWh`)

| Fault Type | Hybrid Detected | Mean Onset Latency | Mean Detectable Latency | Root-Cause Waste Cost |
|---|---:|---:|---:|---:|
| `power_surge` | 6 / 6 | 2.00 min (0.033 hr) | 2.00 min (0.033 hr) | \$19.63 (`163.61 kWh`) |
| `gradual_degradation` | 3 / 3 | 1,115.00 min (18.583 hr) | 0.33 min (0.006 hr) | \$408.22 (`3,401.82 kWh`) |
| `frozen_sensor` | 6 / 6 | 5.00 min (0.083 hr) | 2.00 min (0.033 hr) | \$0.00 (`0.00 kWh`) |
| `dropout` | 6 / 6 | 4.00 min (0.067 hr) | 0.00 min (0.000 hr) | \$0.00 (`0.00 kWh`) |
| **Portfolio Total** | **21 / 21** | **162.40 min (2.71 hr)** | **1.20 min (0.020 hr)** | **\$427.85** (GT: \$460.81, Healthy Phantom: **\$0.00**) |

### Diagnostic Plots

![Chiller 01 Diagnostics](reports/figures/chiller_01_diagnostics.png)
![Compressor 01 Diagnostics](reports/figures/compressor_01_diagnostics.png)
![Pump 01 Diagnostics](reports/figures/pump_01_diagnostics.png)

---

## Trade-offs & Production Scaling

### 48-Hour Scope Shortcuts & Honest Trade-offs
1. **In-Memory Sliding Buffers:** `app/main.py` stores per-asset `collections.deque(maxlen=60)` in process memory. This guarantees exact train-serve parity on a single FastAPI worker, but is non-persistent across restarts and not shared across multiple replicas.
2. **Synthetic Physics & Clean Regime Labels:** Telemetry assumes accurate PLC `state` tags (`RUNNING`/`STANDBY`/`OFF`) and stationary ambient conditions. Real plants often require regime inference from breaker/VFD feedback and explicit ambient weather normalization.
3. **Shift-Level Re-Alerting on Multi-Day Drift:** Strict `2`-minute gap merging closes an alert when equipment enters scheduled `STANDBY`/`OFF`, re-opening when it restarts—resulting in duplicate tickets on multi-day degradation unless an upstream alert-deduplication/cooldown layer groups alerts per active work order.

### Scaling to 500+ Industrial Assets
- **Model Strategy:** Move from 500 standalone hand-tuned pipelines to **asset-class hierarchical models** (one base model per equipment family—centrifugal chillers, rotary screw compressors, centrifugal pumps—augmented with asset capacity metadata / equipment embeddings or lightweight per-asset residual bias/scale fine-tuning).
- **Streaming Architecture:** Replace in-process `deque` state with **Kafka/MQTT ingestion -> stateful stream processor (Apache Flink / Faust) or Redis TimeSeries / Sorted Sets** storing the last 24h window per `asset_id`. Stateless FastAPI inference workers read the pre-windowed slice from Redis and remain horizontally scalable behind a load balancer.

### Handling Ambient Weather & Seasonal Shifts
- **Exogenous Weather Features:** Add outdoor dry-bulb/wet-bulb temperature, condenser water return temperature, and relative humidity into chiller/compressor baselines so seasonal heat-rejection shifts do not appear as false fouling drift.
- **Continuous Drift Monitoring & Retraining:** Track weekly Population Stability Index (PSI) on workload covariates and rolling healthy `residual_z` median/IQR; trigger scheduled sliding-window retraining (using the latest 30–60 days of verified fault-free operation) and shadow validation before promoting new thresholds.

### Production AI Safety, Gating & Security
- **Shadow-Mode & Human-in-the-Loop Gating:** Deploy newly calibrated thresholds in shadow mode (logging alerts without paging operators) for 1–2 weeks; require engineer sign-off before converting high-cost `gradual_degradation` recommendations into automated CMMS maintenance work orders, and apply cooldown/acknowledgment state per `asset_id + root_cause_code`.
- **Telemetry Sanitization & Auth:** Enforce strict Pydantic schema & physical bounds validation to reject spoofed/corrupted PLC packets (`NaN`/`Inf`/out-of-range injections), protect REST endpoints with API-key/OAuth2 JWT + RBAC (`viewer` vs `operator` vs `admin`), and run containers as a non-root user (`appuser`).
