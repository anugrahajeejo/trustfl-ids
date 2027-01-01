import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  BarComparisonChart,
  EpsilonCurveChart,
  PrivacyUtilityChart,
  TrustTrajectoryChart,
} from "./Charts.jsx";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "experiments", label: "FL & Trust Analytics" },
  { id: "alerts", label: "Real-Time Alerts" },
  { id: "scanner", label: "Multi-Threat Scanner" },
  { id: "security", label: "TLS, DP & Reports" },
];

const pct = (v) => (typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : "Not available");

export default function App() {
  const [tab, setTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState("");
  const [selectedExpDetail, setSelectedExpDetail] = useState(null);
  const [datasetFilter, setDatasetFilter] = useState("all");
  const [alerts, setAlerts] = useState([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [tlsInfo, setTlsInfo] = useState(null);
  const [dpSummary, setDpSummary] = useState(null);
  const [dpMetric, setDpMetric] = useState("f1_score");
  const [multiSummary, setMultiSummary] = useState(null);
  const [samples, setSamples] = useState([]);
  const [error, setError] = useState("");
  const [alertActionLoading, setAlertActionLoading] = useState("");
  const [alertActionMessage, setAlertActionMessage] = useState("");

  // Scanner state
  const [phishUrl, setPhishUrl] = useState("http://secure-paypal-login.verify-account.tk/login?otp=9812");
  const [phishResult, setPhishResult] = useState(null);
  const [malForm, setMalForm] = useState({
    file_size_kb: 145,
    shannon_entropy: 7.55,
    suspicious_api_calls: 16,
    is_packed: 1,
    is_signed: 0,
    outbound_connections: 9,
    registry_modifications: 8,
    process_injections: 2,
    unsigned_dll_imports: 5,
    embedded_urls_ips: 4,
    has_script_macro: 0,
    section_entropy_variance: 1.9,
  });
  const [malResult, setMalResult] = useState(null);
  const [idsSampleIdx, setIdsSampleIdx] = useState(0);
  const [idsResult, setIdsResult] = useState(null);

  const wsRef = useRef(null);

  const loadAll = async () => {
    setAlertActionLoading("refresh");

    try {
      const fetchJson = async (url) => {
        const response = await fetch(url);
        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.detail || `Request failed: ${url}`);
        }

        return data;
      };

      const [ov, ex, al, tls, mt, sm, dp] = await Promise.all([
        fetchJson("/api/overview"),
        fetchJson("/api/experiments"),
        fetchJson("/api/alerts?limit=150"),
        fetchJson("/api/security/tls"),
        fetchJson("/api/multi-threat/summary"),
        fetchJson("/api/multi-threat/samples"),
        fetchJson("/api/dp/summary"),
      ]);

      setOverview(ov);
      setExperiments(ex.experiments || []);
      setAlerts(al.alerts || []);
      setTlsInfo(tls);
      setMultiSummary(mt);
      setSamples(sm.samples || []);
      setDpSummary(dp);

      const firstV2 = (ex.experiments || []).find(
        (e) => e.group === "trustfl_v2"
      );

      if (firstV2 && !selectedExpId) {
        setSelectedExpId(firstV2.experiment);
      }

    setError("");
  } catch (err) {
    setError(`Dashboard refresh failed: ${err.message}`);
  } finally {
    setAlertActionLoading("");
  }
};


  useEffect(() => {
    loadAll();
    const isLocalHost =
      window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1";
    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl =
      import.meta.env.VITE_WS_URL ||
      (isLocalHost
        ? `${wsProto}//${window.location.host}/ws/alerts`
        : "wss://trustfl-ids.onrender.com/ws/alerts");
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "alert" && msg.data) {
          setAlerts((prev) => [msg.data, ...prev.filter((a) => a.alert_id !== msg.data.alert_id)]);
        }
      } catch {
        // ignore malformed frames
      }
    };
    return () => ws.close();
  }, []);

  useEffect(() => {
    if (!selectedExpId) return;
    fetch(`/api/experiments/${selectedExpId}`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setSelectedExpDetail)
      .catch(() => setSelectedExpDetail(null));
  }, [selectedExpId]);

  const v2Experiments = useMemo(
    () => experiments.filter((e) => e.group === "trustfl_v2"),
    [experiments]
  );

  const filteredExperiments = useMemo(() => {
    if (datasetFilter === "all") return experiments;
    return experiments.filter((e) => String(e.dataset).toLowerCase().includes(datasetFilter));
  }, [experiments, datasetFilter]);


  const unackCount = alerts.filter((a) => !a.acknowledged).length;

  const simulateAlert = async () => {
    setAlertActionLoading("simulate");
    setAlertActionMessage("");

    try {
      const res = await fetch("/api/alerts/simulate", {
        method: "POST",
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Could not generate alert.");
      }

      if (data.alert) {
        setAlerts((prev) => [
          data.alert,
          ...prev.filter((a) => a.alert_id !== data.alert.alert_id),
        ]);
      }

      setAlertActionMessage("Demo alert generated successfully.");
    } catch (err) {
      setAlertActionMessage(`Failed to generate alert: ${err.message}`);
    } finally {
      setAlertActionLoading("");
    }
  };

  const ackAlert = async (alertId) => {
    setAlertActionLoading(`ack-${alertId}`);
    setAlertActionMessage("");

    try {
      const res = await fetch(
        `/api/alerts/${encodeURIComponent(alertId)}/acknowledge`,
        { method: "POST" }
      );

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Could not acknowledge alert.");
      }

      setAlerts((prev) =>
        prev.map((a) =>
          a.alert_id === alertId
            ? (data.alert || { ...a, acknowledged: true })
            : a
        )
      );

      setAlertActionMessage("Alert acknowledged successfully.");
    } catch (err) {
      setAlertActionMessage(`Acknowledge failed: ${err.message}`);
    } finally {
      setAlertActionLoading("");
    }
  };

  const clearAlerts = async () => {
    if (!window.confirm("Are you sure you want to clear all alerts?")) {
      return;
    }

    setAlertActionLoading("clear");
    setAlertActionMessage("");

    try {
      const res = await fetch("/api/alerts/clear", {
        method: "DELETE",
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Could not clear alerts.");
      }

      setAlerts([]);
      setAlertActionMessage("All alerts cleared successfully.");
    } catch (err) {
      setAlertActionMessage(`Clear failed: ${err.message}`);
    } finally {
      setAlertActionLoading("");
    }
  };


  const runPhishing = async (e) => {
    e.preventDefault();
    const res = await fetch("/api/analyze/phishing", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: phishUrl }),
    });
    setPhishResult(await res.json());
  };

  const runMalware = async (e) => {
    e.preventDefault();
    const res = await fetch("/api/analyze/malware", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(malForm),
    });
    setMalResult(await res.json());
  };

  const runIntrusion = async () => {
    const sample = samples[idsSampleIdx];
    if (!sample) return;
    const res = await fetch("/api/analyze/intrusion", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset: sample.dataset, features: sample.features }),
    });
    setIdsResult({ ...(await res.json()), true_class: sample.true_class, raw_label: sample.raw_label });
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">T</div>
          <div>
            <div className="brand-title">TrustFL-IDS</div>
            <div className="brand-sub">Privacy-Preserving FL SOC</div>
          </div>
        </div>

        <nav className="nav">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={`nav-btn ${tab === t.id ? "active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              <span>{t.label}</span>
              {t.id === "alerts" && unackCount > 0 && (
  <span className="badge danger">{unackCount}</span>
)}
            </button>
          ))}
        </nav>

        <div className="sidebar-status">
          <div>
            <span className={`dot ${wsConnected ? "ok" : "warn"}`} />
            Live Feed: {wsConnected ? "Connected" : "Reconnecting"}
          </div>
          <div>
            <span className={`dot ${tlsInfo?.tls_cert_present ? "ok" : "danger"}`} />
            Flower gRPC: {tlsInfo?.tls_cert_present ? "TLS Active" : "No Cert"}
          </div>
          <div className="muted">
            Store: {overview?.storage?.engine === "mongodb" ? "MongoDB" : "Local JSON Fallback"}
          </div>
        </div>
      </aside>

      <main className="main">
        <div className="header">
          <div>
            <h1>{TABS.find((t) => t.id === tab)?.label}</h1>
            <p>AI-Based Privacy-Preserving Federated Intrusion Detection with Reputation-Based Trust Aggregation</p>
          </div>

<div className="actions">
  <button
    className="btn"
    onClick={loadAll}
    disabled={alertActionLoading !== ""}
  >
    Refresh
  </button>
   {alertActionLoading === "refresh" ? "Refreshing..." : "Refresh"}
  <button
    className="btn primary"
    onClick={simulateAlert}
    disabled={alertActionLoading !== ""}
  >
    {alertActionLoading === "simulate" ? "Generating..." : "Simulate Live Alert"}
  </button>

  <a
    className="btn"
    href="/api/reports/threat-intel?format=html"
    target="_blank"
    rel="noreferrer"
  >
    Export HTML Report
  </a>
</div>

        </div>

        {error && (
          <div className="card" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>
            {error}
          </div>
        )}

        {tab === "overview" && overview && (
          <>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Total Experiments</div>
                <div className="kpi-value accent">{overview.kpis.total_experiments}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">TLS-Encrypted FL Runs</div>
                <div className="kpi-value ok">{overview.kpis.tls_encrypted_runs}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">DP-Protected Runs</div>
                <div className="kpi-value">{overview.kpis.dp_protected_runs}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Quarantine Events</div>
                <div className="kpi-value danger">{overview.kpis.quarantined_events}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Multi-Class IDS Models</div>
                <div className="kpi-value accent">{overview.kpis.multiclass_models}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Active Alerts</div>
                <div className="kpi-value danger">{overview.kpis.active_alerts}</div>
              </div>
            </div>

            <div className="card">
              <h2>Proposal Module Implementation Matrix (CSD 415)</h2>
              <div className="grid-3">
                {overview.proposal_modules.map((m) => (
                  <div key={m.module} className="result-box" style={{ marginTop: 0 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                      <strong>{m.module}</strong>
                      <span className={`badge ${m.status === "Implemented" ? "ok" : "warn"}`}>
  {m.status}
</span>
                    </div>
                    <div style={{ fontWeight: 600, marginBottom: 4 }}>{m.name}</div>
                    <div className="muted">{m.detail}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3>F1-Score Across Federated Experiments</h3>
                <BarComparisonChart items={v2Experiments.length ? v2Experiments : experiments} metricKey="f1_score" />
                <p className="muted">Blue = TLS + TrustFL v2 | Purple = DP | Green = Legacy Baseline</p>
              </div>
              <div className="card">
                <h3>Multi-Threat Detection Coverage</h3>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr><th>Detector</th><th>Accuracy</th><th>Macro F1</th><th>Macro Recall</th><th>Macro FPR</th><th>Data Source</th></tr>
                    </thead>
                    <tbody>
                      {Object.values(multiSummary?.intrusion_multiclass || {}).map((m) => (
                        <tr key={m.dataset}>
                          <td>IDS: {m.dataset_display} ({m.num_classes}-class)</td>
                          <td>{pct(m.accuracy)}</td>
                          <td>{pct(m.macro_f1)}</td>
                          <td>{m.macro_recall == null ? "Not available" : pct(m.macro_recall)}</td>
                          <td>{m.macro_fpr == null ? "Not available" : pct(m.macro_fpr)}</td>
                          <td><span className="badge ok">Real Dataset</span></td>
                        </tr>
                      ))}
                      {multiSummary?.phishing && (
                        <tr>
                          <td>Phishing URL Detector</td>
                          <td>{pct(multiSummary.phishing.accuracy)}</td>
                          <td>{pct(multiSummary.phishing.f1_score)}</td>
                          <td>{pct(multiSummary.phishing.recall)}</td>
                          <td>{typeof multiSummary.phishing.fpr === "number" ? pct(multiSummary.phishing.fpr) : "Not available"}</td>
                          <td>
                            <span className={`badge ${multiSummary.phishing.source === "real_public_dataset" ? "ok" : "warn"}`}>
                              {multiSummary.phishing.source === "real_public_dataset" ? "Real Dataset" : "Demo model: synthetic data"}
                            </span>
                          </td>
                        </tr>
                      )}
                      {multiSummary?.malware && (
                        <tr>
                          <td>Malware Telemetry Detector</td>
                          <td>{pct(multiSummary.malware.accuracy)}</td>
                          <td>{pct(multiSummary.malware.f1_score)}</td>
                          <td>{pct(multiSummary.malware.recall)}</td>
                          <td>{typeof multiSummary.malware.fpr === "number" ? pct(multiSummary.malware.fpr) : "Not available"}</td>
                          <td>
                            <span className={`badge ${multiSummary.malware.source === "real_public_dataset" ? "ok" : "warn"}`}>
                              {multiSummary.malware.source === "real_public_dataset" ? "Real Dataset" : "Demo model: synthetic data"}
                            </span>
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        )}

        {tab === "experiments" && (
          <>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
                <h2>Reputation Trust Trajectory & Malicious Client Isolation</h2>
                <select
                  style={{ width: 320 }}
                  value={selectedExpId}
                  onChange={(e) => setSelectedExpId(e.target.value)}
                >
                  {v2Experiments.map((e) => (
                    <option key={e.experiment} value={e.experiment}>
                      {e.experiment}
                    </option>
                  ))}
                </select>
              </div>
              <TrustTrajectoryChart rounds={selectedExpDetail?.rounds || []} />
              <div style={{ display: "flex", gap: 18, fontSize: 12, marginTop: 8 }}>
                <span><span className="dot ok" />Client 0</span>
                <span><span className="dot" style={{ background: "#38bdf8" }} />Client 1</span>
                <span><span className="dot danger" />Client 2 (white ring = Isolated)</span>
              </div>
              {selectedExpDetail?.summary && (
                <div className="kpi-grid" style={{ marginTop: 14, marginBottom: 0 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">Test Accuracy</div>
                    <div className="kpi-value ok">{pct(selectedExpDetail.summary.test_metrics.accuracy)}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Test F1</div>
                    <div className="kpi-value accent">{pct(selectedExpDetail.summary.test_metrics.f1_score)}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">DP Budget (RDP ε)</div>
                    <div className="kpi-value">
                      {selectedExpDetail.summary.dp_enabled ? selectedExpDetail.summary.dp_epsilon_rdp.toFixed(2) : "Off"}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Quarantined Clients</div>
                    <div className="kpi-value danger">
                      {selectedExpDetail.summary.quarantined_clients.length
                        ? selectedExpDetail.summary.quarantined_clients.map((c) => `C${c}`).join(", ")
                        : "None"}
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                <h2>All Federated & Centralized Experiments ({filteredExperiments.length})</h2>
                <select style={{ width: 180 }} value={datasetFilter} onChange={(e) => setDatasetFilter(e.target.value)}>
                  <option value="all">All Datasets</option>
                  <option value="nsl">NSL-KDD</option>
                  <option value="cic">CIC-IDS2017</option>
                  <option value="unsw">UNSW-NB15</option>
                </select>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Experiment</th>
                      <th>Dataset</th>
                      <th>Partition</th>
                      <th>Defense</th>
                      <th>DP</th>
                      <th>TLS</th>
                      <th>Accuracy</th>
                      <th>F1</th>
                      <th>Isolated</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredExperiments.map((e) => (
                      <tr key={e.experiment}>
                        <td className="mono">{e.experiment}</td>
                        <td>{e.dataset_display}</td>
                        <td>{e.partition}</td>
                        <td>{e.defense}</td>
                        <td>{e.dp_enabled ? <span className="badge info">DP</span> : "-"}</td>
                        <td>{e.tls_enabled ? <span className="badge ok">TLS</span> : "-"}</td>
                        <td>{pct(e.test_metrics?.accuracy)}</td>
                        <td>{pct(e.test_metrics?.f1_score)}</td>
                        <td>
                          {e.quarantined_clients?.length
                            ? <span className="badge danger">{e.quarantined_clients.map((c) => `C${c}`).join(", ")}</span>
                            : "-"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {tab === "alerts" && (
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <h2>Real-Time Alert Stream ({alerts.length})</h2>

<div className="actions">
  <button
    className="btn primary"
    onClick={simulateAlert}
    disabled={alertActionLoading !== ""}
  >
    {alertActionLoading === "simulate" ? "Generating..." : "Trigger Demo Alert"}
  </button>

  <button
    className="btn danger"
    onClick={clearAlerts}
    disabled={alertActionLoading !== ""}
  >
    {alertActionLoading === "clear" ? "Clearing..." : "Clear All"}
  </button>
</div>

            </div>

{alertActionMessage && (
  <div
    className="result-box"
    style={{
      marginBottom: 12,
      borderColor: alertActionMessage.toLowerCase().includes("failed")
        ? "#ef4444"
        : "#22c55e",
    }}
  >
    {alertActionMessage}
  </div>
)}

            {alerts.length === 0 ? (
              <p className="muted">No alerts yet. Run a scan in Multi-Threat Scanner or click Trigger Demo Alert.</p>
            ) : (
              alerts.map((a) => (
                <div key={a.alert_id} className={`alert-item ${a.severity} ${a.acknowledged ? "ack" : ""}`}>
                  <div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 4 }}>
                      <span className={`badge ${a.severity}`}>{a.severity}</span>
                      <span className="badge info">{a.category}</span>
                      <strong>{a.title}</strong>
                    </div>
                    <div className="muted" style={{ color: "#cbd5e1" }}>{a.message}</div>
                    <div className="muted mono" style={{ marginTop: 4 }}>
                      {String(a.timestamp || "").slice(0, 19).replace("T", " ")} UTC | source={a.source}
                    </div>
                  </div>

{!a.acknowledged && (
  <button
    className="btn"
    onClick={() => ackAlert(a.alert_id)}
    disabled={alertActionLoading !== ""}
  >
    {alertActionLoading === `ack-${a.alert_id}`
      ? "Acknowledging..."
      : "Acknowledge"}
  </button>
)}

                </div>
              ))
            )}
          </div>
        )}

        {tab === "scanner" && (
          <div className="grid-2">
            <div className="card">
              <h3>Multi-Class Intrusion Scanner (Real Held-Out Flows)</h3>
              <p className="muted">Classifies real test traffic across NSL-KDD, CIC-IDS2017, and UNSW-NB15 attack families.</p>
              <div className="field">
                <label>Select Real Test Sample</label>
                <select value={idsSampleIdx} onChange={(e) => setIdsSampleIdx(Number(e.target.value))}>
                  {samples.map((s, idx) => (
                    <option key={`${s.dataset}-${s.true_class}-${idx}`} value={idx}>
                      [{s.dataset.toUpperCase()}] Ground Truth: {s.true_class} ({s.raw_label})
                    </option>
                  ))}
                </select>
              </div>
              <button className="btn primary" onClick={runIntrusion}>Analyze Network Flow</button>
              {idsResult && (
                <div className="result-box">
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <strong>Predicted: {idsResult.verdict}</strong>
                    <span className={`badge ${idsResult.is_threat ? "danger" : "ok"}`}>
                      {idsResult.is_threat ? "Threat" : "Benign"} ({pct(idsResult.confidence)})
                    </span>
                  </div>
                  <div className="muted" style={{ marginTop: 4 }}>
                    Ground truth: {idsResult.true_class} | Dataset: {idsResult.dataset.toUpperCase()}
                  </div>
                </div>
              )}
            </div>

            <div className="card">
              <h3>Phishing URL Scanner</h3>
              <form onSubmit={runPhishing}>
                <div className="field">
                  <label>Target URL</label>
                  <input className="input" value={phishUrl} onChange={(e) => setPhishUrl(e.target.value)} />
                </div>
                <button className="btn primary" type="submit">Scan URL</button>
              </form>
              {phishResult && (
                <div className="result-box">
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <strong>{phishResult.verdict}</strong>
                    <span className={`badge ${phishResult.is_threat ? "danger" : "ok"}`}>
                      Risk {pct(phishResult.risk_score)}
                    </span>
                  </div>
                  {phishResult.indicators?.length > 0 && (
                    <ul className="muted" style={{ margin: "8px 0 0", paddingLeft: 18 }}>
                      {phishResult.indicators.map((ind) => <li key={ind}>{ind}</li>)}
                    </ul>
                  )}
                  <div className="muted" style={{ marginTop: 6 }}>Model source: {phishResult.model_source}</div>
                </div>
              )}
            </div>

            <div className="card" style={{ gridColumn: "1 / -1" }}>
              <h3>Malware Static/Behavioral Telemetry Scanner</h3>
              <form onSubmit={runMalware}>
                <div className="grid-3">
                  {Object.entries(malForm).map(([k, v]) => (
                    <div className="field" key={k}>
                      <label>{k.replaceAll("_", " ")}</label>
                      <input
                        className="input"
                        type="number"
                        step="any"
                        value={v}
                        onChange={(e) => setMalForm((prev) => ({ ...prev, [k]: Number(e.target.value) }))}
                      />
                    </div>
                  ))}
                </div>
                <button className="btn primary" type="submit">Analyze Binary Telemetry</button>
              </form>
              {malResult && (
                <div className="result-box">
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <strong>{malResult.verdict} — {malResult.family}</strong>
                    <span className={`badge ${malResult.is_threat ? "danger" : "ok"}`}>
                      Risk {pct(malResult.risk_score)}
                    </span>
                  </div>
                  {malResult.indicators?.length > 0 && (
                    <ul className="muted" style={{ margin: "8px 0 0", paddingLeft: 18 }}>
                      {malResult.indicators.map((ind) => <li key={ind}>{ind}</li>)}
                    </ul>
                  )}
                  <div className="muted" style={{ marginTop: 6 }}>Model source: {malResult.model_source}</div>
                </div>
              )}
            </div>
          </div>
        )}

        {tab === "security" && (
          <>
            <div className="grid-2">
              <div className="card">
                <h3>TLS / SSL Channel Encryption (Flower gRPC)</h3>
                {tlsInfo?.tls_cert_present ? (
                  <div className="result-box" style={{ marginTop: 0 }}>
                    <p><span className="badge ok">Active</span> {tlsInfo.protocol}</p>
                    <p className="mono">Subject: {tlsInfo.subject}</p>
                    <p className="mono">Issuer: {tlsInfo.issuer}</p>
                    <p className="mono">Key Size: {tlsInfo.key_size_bits}-bit RSA</p>
                    <p className="mono">SANs: {(tlsInfo.subject_alt_names || []).join(", ")}</p>
                    <p className="muted">Valid until: {String(tlsInfo.valid_until || "").slice(0, 10)}</p>
                  </div>
                ) : (
                  <p className="muted">No TLS certificate found. Run <span className="mono">python src/generate_tls_certs.py</span>.</p>
                )}
              </div>

              <div className="card">
                <h3>Threat Intelligence Reports & Deployment</h3>
                <p className="muted">
                  Download live aggregated reports covering all federated experiments, differential privacy budgets,
                  malicious client quarantines, and multi-threat alerts.
                </p>
                <div className="actions" style={{ marginTop: 12 }}>
                  <a className="btn primary" href="/api/reports/threat-intel?format=json" target="_blank" rel="noreferrer">
                    Download JSON Report
                  </a>
                  <a className="btn" href="/api/reports/threat-intel?format=html" target="_blank" rel="noreferrer">
                    Download HTML Report
                  </a>
                </div>
                <div className="result-box">
                  <strong>Database & DP Runtime</strong>
                  <div className="muted" style={{ marginTop: 6 }}>
                    Active Storage: <span className="mono">{overview?.storage?.engine}</span><br />
                    Container Stack: <span className="mono">mongodb + fl-server (TLS) + 3 fl-clients + fastapi + react/nginx</span><br />
                    Isolated DP Env:{" "}
                    <span className={`badge ${dpSummary?.environment?.dp_venv_present === true ? "ok" : "warn"}`}>
                      {dpSummary?.environment?.dp_venv_present === true
                        ? "Available"
                        : dpSummary?.environment?.dp_venv_present === false
                        ? "Not Found"
                        : "Unverified"}
                    </span>{" "}
                    <span className="mono">{dpSummary?.environment?.dp_venv_path || "Not available"}</span>
                  </div>
                </div>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 8 }}>
                  <h3 style={{ margin: 0 }}>Privacy–Utility Trade-off (RDP ε vs. {dpMetric === "f1_score" ? "F1" : "Accuracy"})</h3>
                  <select style={{ width: 150 }} value={dpMetric} onChange={(e) => setDpMetric(e.target.value)}>
                    <option value="f1_score">Metric: F1</option>
                    <option value="accuracy">Metric: Accuracy</option>
                  </select>
                </div>
                <PrivacyUtilityChart
                  dpRuns={dpSummary?.dp_runs || []}
                  nonDpRuns={dpSummary?.non_dp_runs || []}
                  metricKey={dpMetric}
                />
                <p className="muted" style={{ marginBottom: 0 }}>
                  Blue = NSL-KDD | Green = CIC-IDS2017 | Purple = UNSW-NB15. Dashed lines show non-DP reference runs (not strictly matched).
                </p>
              </div>

              <div className="card">
                <h3>Cumulative Privacy Budget (ε) Over Rounds</h3>
                <EpsilonCurveChart dpRuns={dpSummary?.dp_runs || []} />
                <p className="muted" style={{ marginBottom: 0 }}>
                  Tracks <span className="mono">max_client_epsilon_rdp</span> across training rounds. Lower ε indicates stronger privacy protection.
                </p>
              </div>
            </div>

            <div className="card">
              <h2>Differential Privacy Experiments ({dpSummary?.counts?.dp_runs ?? 0})</h2>
              <p className="muted">
                All fields are loaded directly from saved result JSONs. Values not saved in older runs are shown as <strong>Not available</strong> rather than estimated or zeroed.
              </p>
              {(!dpSummary?.dp_runs || dpSummary.dp_runs.length === 0) ? (
                <p className="muted">No DP-enabled experiment JSONs found under <span className="mono">results/trustfl/</span>.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Experiment & Source</th>
                        <th>DP</th>
                        <th>ε (RDP)</th>
                        <th>δ</th>
                        <th>Noise / Clip</th>
                        <th>Accountant</th>
                        <th>Dataset / Split / Strategy</th>
                        <th>Rounds / Clients</th>
                        <th>Acc</th>
                        <th>Prec</th>
                        <th>Recall</th>
                        <th>F1</th>
                        <th>FPR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {dpSummary.dp_runs.map((r) => (
                        <tr key={r.experiment}>
                          <td>
                            <div className="mono">{r.experiment}</div>
                            <div className="muted mono" style={{ fontSize: 11 }}>{r.source_file}</div>
                          </td>
                          <td><span className="badge info">{r.dp_enabled ? "Enabled" : "Disabled"}</span></td>
                          <td className="mono">{typeof r.dp_epsilon_rdp === "number" ? r.dp_epsilon_rdp.toFixed(2) : "Not available"}</td>
                          <td className="mono">{typeof r.dp_delta === "number" ? r.dp_delta.toExponential(0) : "Not available"}</td>
                          <td className="muted">
                            Noise: {r.dp_noise_multiplier != null ? r.dp_noise_multiplier : "Not available"}<br />
                            Clip: {r.dp_max_grad_norm != null ? r.dp_max_grad_norm : "Not available"}
                          </td>
                          <td className="muted">{r.dp_accountant || r.dp_accountant_inferred || "Not available"}</td>
                          <td>
                            {r.dataset_display} ({r.partition})<br />
                            <span className="muted">{r.defense}</span>
                          </td>
                          <td className="mono">{r.rounds ?? "N/A"} / {r.num_clients ?? "N/A"}</td>
                          <td>{pct(r.test_metrics?.accuracy)}</td>
                          <td>{pct(r.test_metrics?.precision)}</td>
                          <td>{pct(r.test_metrics?.recall)}</td>
                          <td>{pct(r.test_metrics?.f1_score)}</td>
                          <td>{pct(r.test_metrics?.fpr)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {dpSummary?.schema_gaps?.length > 0 && (
                <div className="result-box" style={{ marginTop: 12 }}>
                  <strong>Fields missing from existing saved DP JSONs</strong>
                  <ul className="muted" style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                    {dpSummary.schema_gaps.map((g) => <li key={g}>{g}</li>)}
                  </ul>
                </div>
              )}
            </div>

            <div className="card">
              <h2>DP vs. Non-DP Comparison</h2>
              {dpSummary?.matched_pairs?.length > 0 && (
                <>
                  <h3>Strictly Matched Pairs ({dpSummary.matched_pairs.length})</h3>
                  <div className="table-wrap" style={{ marginBottom: 16 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>DP Run (ε)</th>
                          <th>Matched Non-DP Run</th>
                          <th>Δ Accuracy</th>
                          <th>Δ Precision</th>
                          <th>Δ Recall</th>
                          <th>Δ F1</th>
                          <th>Δ FPR</th>
                        </tr>
                      </thead>
                      <tbody>
                        {dpSummary.matched_pairs.map((p) => (
                          <tr key={`${p.dp_run.experiment}-${p.non_dp_run.experiment}`}>
                            <td className="mono">{p.dp_run.experiment} (ε={p.dp_run.dp_epsilon_rdp?.toFixed(2)})</td>
                            <td className="mono">{p.non_dp_run.experiment}</td>
                            <td className="mono">{(p.delta_metrics.accuracy * 100).toFixed(2)} pp</td>
                            <td className="mono">{(p.delta_metrics.precision * 100).toFixed(2)} pp</td>
                            <td className="mono">{(p.delta_metrics.recall * 100).toFixed(2)} pp</td>
                            <td className="mono">{(p.delta_metrics.f1_score * 100).toFixed(2)} pp</td>
                            <td className="mono">{p.delta_metrics.fpr != null ? `${(p.delta_metrics.fpr * 100).toFixed(2)} pp` : "Not available"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {(!dpSummary?.matched_pairs || dpSummary.matched_pairs.length === 0) && (
                <p className="muted">
                  <strong>No strictly matched DP vs. non-DP pair exists yet.</strong> Future DP runs that record matching dataset, partition, defense, rounds, client count, seed, and attack configuration will appear automatically above.
                </p>
              )}

              {dpSummary?.reference_pairs?.length > 0 && (
                <>
                  <h3 style={{ marginTop: 12 }}>Same-Dataset Reference Comparisons (Not Strictly Matched)</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>DP Run</th>
                          <th>Non-DP Reference</th>
                          <th>DP Acc / F1 / FPR</th>
                          <th>Non-DP Acc / F1 / FPR</th>
                          <th>Why Not Strictly Matched</th>
                        </tr>
                      </thead>
                      <tbody>
                        {dpSummary.reference_pairs.map((p) => (
                          <tr key={`${p.dp_run.experiment}-${p.non_dp_run.experiment}`}>
                            <td>
                              <div className="mono">{p.dp_run.experiment}</div>
                              <div className="muted mono" style={{ fontSize: 11 }}>
                                {p.dp_run.partition}, ε={p.dp_run.dp_epsilon_rdp?.toFixed(2)}, {p.dp_run.source_file}
                              </div>
                            </td>
                            <td>
                              <div className="mono">{p.non_dp_run.experiment}</div>
                              <div className="muted mono" style={{ fontSize: 11 }}>
                                {p.non_dp_run.partition}, {p.non_dp_run.source_file}
                              </div>
                            </td>
                            <td className="mono">
                              {pct(p.dp_run.test_metrics?.accuracy)} / {pct(p.dp_run.test_metrics?.f1_score)} / {pct(p.dp_run.test_metrics?.fpr)}
                            </td>
                            <td className="mono">
                              {pct(p.non_dp_run.test_metrics?.accuracy)} / {pct(p.non_dp_run.test_metrics?.f1_score)} / {pct(p.non_dp_run.test_metrics?.fpr)}
                            </td>
                            <td>
                              <span className="badge warn">Not matched</span>
                              <div className="muted" style={{ marginTop: 4 }}>
                                {p.mismatch_reasons.join("; ")}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          </>
        )}
      </main>
    </div>
  );
}
