import React, { useEffect, useMemo, useRef, useState } from "react";
import { ArchitectureDiagram } from "./ArchitectureDiagram.jsx";
import {
  BarComparisonChart,
  EpsilonCurveChart,
  PrivacyUtilityChart,
  TrustTrajectoryChart,
  formatExperimentName,
} from "./Charts.jsx";

const TABS = [
  { id: "overview", label: "Overview", section: "Presentation" },
  { id: "datasets", label: "Datasets & Coverage", section: "Presentation" },
  { id: "architecture", label: "Architecture", section: "Presentation" },
  { id: "experiments", label: "FL & Trust Analytics", section: "Evaluation & Live Demo" },
  { id: "scanner", label: "Multi-Threat Scanner", section: "Evaluation & Live Demo" },
  { id: "security", label: "TLS, DP & Reports", section: "Evaluation & Live Demo" },
  { id: "alerts", label: "Real-Time Alerts", section: "Evaluation & Live Demo" },
];

const pct = (v) =>
  typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : "Not available";
const fmtNum = (v, digits = 2) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "Not available";
const formatLabel = (key) =>
  String(key || "").replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());

const OBJECTIVES = [
  {
    title: "1. Privacy-Preserving FL",
    detail: "Train collaborative intrusion detectors across 3 simulated clients without sharing raw network traffic logs.",
  },
  {
    title: "2. Reputation-Based Trust",
    detail: "Score client updates via held-out validation F1 and recall with EMA smoothing, down-weighting or isolating Byzantine clients.",
  },
  {
    title: "3. Multi-Threat Coverage",
    detail: "Combine binary/multiclass IDS (NSL-KDD, CIC-IDS2017, UNSW-NB15) with real-dataset phishing detection and telemetry demo scanning.",
  },
  {
    title: "4. Secure Transport & SOC Visibility",
    detail: "Protect gRPC channels with TLS, track Opacus DP budgets (RDP ε, δ), and expose live alerts, reports, and metrics in dual dashboards.",
  },
];

export default function App() {
  const [tab, setTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState("");
  const [selectedExpDetail, setSelectedExpDetail] = useState(null);
  const [datasetFilter, setDatasetFilter] = useState("all");
  const [groupFilter, setGroupFilter] = useState("all");
  const [expTypeFilter, setExpTypeFilter] = useState("all");
  const [expSearch, setExpSearch] = useState("");
  const [chartScope, setChartScope] = useState("trustfl_v2");
  const [chartDatasetFilter, setChartDatasetFilter] = useState("all");
  const [chartTypeFilter, setChartTypeFilter] = useState("all");
  const [selectedMulticlassKey, setSelectedMulticlassKey] = useState("nslkdd");
  const [ccTranco, setCcTranco] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [tlsInfo, setTlsInfo] = useState(null);
  const [dpSummary, setDpSummary] = useState(null);
  const [dpMetric, setDpMetric] = useState("f1_score");
  const [multiSummary, setMultiSummary] = useState(null);
  const [samples, setSamples] = useState([]);
  const [error, setError] = useState("");
  const [initialLoading, setInitialLoading] = useState(true);
  const [alertActionLoading, setAlertActionLoading] = useState("");
  const [alertActionMessage, setAlertActionMessage] = useState("");

  // Scanner state
  const [phishUrl, setPhishUrl] = useState("http://secure-paypal-login.verify-account.tk/login?otp=9812");
  const [phishResult, setPhishResult] = useState(null);
  const [phishLoading, setPhishLoading] = useState(false);
  const [phishError, setPhishError] = useState("");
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
  const [malError, setMalError] = useState("");
  const [idsSampleIdx, setIdsSampleIdx] = useState(0);
  const [idsResult, setIdsResult] = useState(null);
  const [idsError, setIdsError] = useState("");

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

      const [ov, ex, al, tls, mt, sm, dp, cc] = await Promise.all([
        fetchJson("/api/overview"),
        fetchJson("/api/experiments"),
        fetchJson("/api/alerts?limit=150"),
        fetchJson("/api/security/tls"),
        fetchJson("/api/multi-threat/summary"),
        fetchJson("/api/multi-threat/samples"),
        fetchJson("/api/dp/summary"),
        fetch("/api/multi-threat/phishing/cc-tranco")
          .then((r) => (r.ok ? r.json() : null))
          .catch(() => null),
      ]);

      setOverview(ov);
      setExperiments(ex.experiments || []);
      setAlerts(al.alerts || []);
      setTlsInfo(tls);
      setMultiSummary(mt);
      setSamples(sm.samples || []);
      setDpSummary(dp);
      setCcTranco(cc);

      const firstV2 = (ex.experiments || []).find((e) => e.group === "trustfl_v2");
      if (firstV2 && !selectedExpId) {
        setSelectedExpId(firstV2.experiment);
      }
      setError("");
    } catch (err) {
      setError(`Dashboard refresh failed: ${err.message}`);
    } finally {
      setAlertActionLoading("");
      setInitialLoading(false);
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

  const v2Experiments = useMemo(() => experiments.filter((e) => e.group === "trustfl_v2"), [experiments]);
  const legacyExperiments = useMemo(() => experiments.filter((e) => e.group === "legacy"), [experiments]);
  const validationExperiments = useMemo(() => experiments.filter((e) => e.group === "validation"), [experiments]);

  const matchesTypeFilter = (e, typeKey) => {
    if (typeKey === "all") return true;
    const def = String(e.defense || "").toLowerCase();
    if (typeKey === "fedavg") return def.startsWith("fedavg");
    if (typeKey === "trust") return def.includes("trust");
    if (typeKey === "dp") return Boolean(e.dp_enabled);
    if (typeKey === "tls") return Boolean(e.tls_enabled);
    if (typeKey === "centralized") return def === "centralized";
    return true;
  };

  const chartExperiments = useMemo(() => {
    return experiments.filter((e) => {
      const scopeMatch = chartScope === "all" || e.group === chartScope;
      const dsMatch =
        chartDatasetFilter === "all" ||
        String(e.dataset || "").toLowerCase().includes(chartDatasetFilter);
      return scopeMatch && dsMatch && matchesTypeFilter(e, chartTypeFilter);
    });
  }, [experiments, chartScope, chartDatasetFilter, chartTypeFilter]);

  const idsDatasetCoverage = useMemo(() => {
    const specs = [
      { key: "nslkdd", match: "nsl", display: "NSL-KDD" },
      { key: "cicids2017", match: "cic", display: "CIC-IDS2017" },
      { key: "unsw_nb15", match: "unsw", display: "UNSW-NB15" },
    ];
    return specs.map((sp) => {
      const dsExps = experiments.filter((e) =>
        String(e.dataset || "").toLowerCase().includes(sp.match)
      );
      const mc = multiSummary?.intrusion_multiclass?.[sp.key];
      return {
        ...sp,
        total: dsExps.length,
        trustfl_v2: dsExps.filter((e) => e.group === "trustfl_v2").length,
        legacy: dsExps.filter((e) => e.group === "legacy").length,
        validation: dsExps.filter((e) => e.group === "validation").length,
        dp: dsExps.filter((e) => e.dp_enabled).length,
        tls: dsExps.filter((e) => e.tls_enabled).length,
        hasMulticlass: Boolean(mc),
        multiclass: mc || null,
        multiclassWarning: mc?.source_data_present === false,
      };
    });
  }, [experiments, multiSummary]);

  const filteredExperiments = useMemo(() => {
    const q = expSearch.trim().toLowerCase();
    return experiments.filter((e) => {
      const dsMatch =
        datasetFilter === "all" ||
        String(e.dataset).toLowerCase().includes(datasetFilter);
      const grpMatch = groupFilter === "all" || e.group === groupFilter;
      const typeMatch = matchesTypeFilter(e, expTypeFilter);
      if (!dsMatch || !grpMatch || !typeMatch) return false;
      if (!q) return true;
      const hay = `${e.experiment} ${formatExperimentName(e)} ${e.dataset_display} ${e.defense} ${e.partition} ${e.source_file || ""}`.toLowerCase();
      return hay.includes(q);
    });
  }, [experiments, datasetFilter, groupFilter, expTypeFilter, expSearch]);

  const progressCounts = useMemo(() => {
    const mods = overview?.functional_modules || overview?.proposal_modules || [];
    const counts = { total: mods.length, implemented: 0, partial: 0, notImplemented: 0 };
    for (const m of mods) {
      const s = String(m.status || "").toLowerCase();
      if (s === "implemented") counts.implemented += 1;
      else if (s.includes("partial")) counts.partial += 1;
      else counts.notImplemented += 1;
    }
    return counts;
  }, [overview]);

  const multiclassModels = useMemo(
    () => Object.values(multiSummary?.intrusion_multiclass || {}),
    [multiSummary]
  );
  const activeMulticlass =
    multiSummary?.intrusion_multiclass?.[selectedMulticlassKey] ||
    multiclassModels[0] ||
    null;

  const unackCount = alerts.filter((a) => !a.acknowledged).length;

  const phishingInfo = multiSummary?.phishing || null;
  const phishingIsFallback = phishingInfo
    ? Boolean(phishingInfo.is_fallback) || phishingInfo.source !== "real_public_dataset"
    : false;
  const phishingProvenance =
    phishingInfo?.dataset_provenance && typeof phishingInfo.dataset_provenance === "object"
      ? Object.entries(phishingInfo.dataset_provenance)
      : [];
  const phishResultIsFallback = phishResult
    ? Boolean(phishResult.is_fallback) || (Boolean(phishResult.model_source) && phishResult.model_source !== "real_public_dataset")
    : false;

  const ccPersistedExperiments = ccTranco?.persisted_training?.experiments || [];
  const tabIndex = TABS.findIndex((t) => t.id === tab);

  const simulateAlert = async () => {
    setAlertActionLoading("simulate");
    setAlertActionMessage("");
    try {
      const res = await fetch("/api/alerts/simulate", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not generate alert.");
      if (data.alert) {
        setAlerts((prev) => [data.alert, ...prev.filter((a) => a.alert_id !== data.alert.alert_id)]);
      }
      setAlertActionMessage("Simulated demo alert generated successfully.");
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
      const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/acknowledge`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not acknowledge alert.");
      setAlerts((prev) =>
        prev.map((a) => (a.alert_id === alertId ? data.alert || { ...a, acknowledged: true } : a))
      );
      setAlertActionMessage("Alert acknowledged successfully.");
    } catch (err) {
      setAlertActionMessage(`Acknowledge failed: ${err.message}`);
    } finally {
      setAlertActionLoading("");
    }
  };

  const clearAlerts = async () => {
    if (!window.confirm("Are you sure you want to clear all alerts?")) return;
    setAlertActionLoading("clear");
    setAlertActionMessage("");
    try {
      const res = await fetch("/api/alerts/clear", { method: "DELETE" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not clear alerts.");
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
    const trimmedUrl = phishUrl.trim();
    if (!trimmedUrl) {
      setPhishResult(null);
      setPhishError("Please enter a URL to scan.");
      return;
    }
    setPhishLoading(true);
    setPhishError("");
    try {
      const res = await fetch("/api/analyze/phishing", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: trimmedUrl }),
      });
      let data = null;
      try {
        data = await res.json();
      } catch {
        data = null;
      }
      if (!res.ok || !data) {
        throw new Error(data?.detail || `Phishing scan failed (HTTP ${res.status}).`);
      }
      setPhishResult(data);
    } catch (err) {
      setPhishResult(null);
      setPhishError(`Phishing scan failed: ${err.message}`);
    } finally {
      setPhishLoading(false);
    }
  };

  const runMalware = async (e) => {
    e.preventDefault();
    setMalError("");
    try {
      const res = await fetch("/api/analyze/malware", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(malForm),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);
      setMalResult(data);
    } catch (err) {
      setMalResult(null);
      setMalError(`Malware scan failed: ${err.message}`);
    }
  };

  const runIntrusion = async () => {
    const sample = samples[idsSampleIdx];
    if (!sample) return;
    setIdsError("");
    try {
      const res = await fetch("/api/analyze/intrusion", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset: sample.dataset, features: sample.features }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);
      setIdsResult({ ...data, true_class: sample.true_class, raw_label: sample.raw_label });
    } catch (err) {
      setIdsResult(null);
      setIdsError(`Intrusion scan failed: ${err.message}`);
    }
  };

  const renderPhishingAbExperiments = () => {
    if (!ccPersistedExperiments.length) {
      return (
        <p className="muted" style={{ marginBottom: 0 }}>
          0 persisted result JSONs matching <span className="mono">*tranco*.json</span> exist under <span className="mono">results/multi_threat/</span>.
        </p>
      );
    }
    return ccPersistedExperiments.map((exp) => {
      const edata = exp.data || {};
      const variants = edata.variants || {};
      const rows = [];
      for (const [vname, vdata] of Object.entries(variants)) {
        const specs = [
          { label: "Val (t=0.60, PK_val)", obj: vdata.validation_metrics_at_0_60?.pk_val, ccFpr: vdata.validation_metrics_at_0_60?.cc_val?.overall_fpr, thr: 0.6 },
          { label: "Test (t=0.50, Untouched)", obj: vdata.test_at_0_50?.pk_overall, ccFpr: vdata.test_at_0_50?.cc_tranco_legit_test?.overall_fpr, thr: vdata.test_at_0_50?.threshold },
          { label: "Test (t=0.60, Untouched)", obj: vdata.test_at_0_60?.pk_overall, ccFpr: vdata.test_at_0_60?.cc_tranco_legit_test?.overall_fpr, thr: vdata.test_at_0_60?.threshold },
          { label: "Test (Val Best F1, Untouched)", obj: vdata.test_at_val_best_f1?.pk_overall, ccFpr: vdata.test_at_val_best_f1?.cc_tranco_legit_test?.overall_fpr, thr: vdata.test_at_val_best_f1?.threshold },
          { label: "Test (Val FPR≤10%, Untouched)", obj: vdata.test_at_val_fpr_le_10?.pk_overall, ccFpr: vdata.test_at_val_fpr_le_10?.cc_tranco_legit_test?.overall_fpr, thr: vdata.test_at_val_fpr_le_10?.threshold },
        ];
        for (const sp of specs) {
          if (!sp.obj) continue;
          rows.push({ vname, label: sp.label, thr: sp.thr, m: sp.obj, ccFpr: sp.ccFpr });
        }
      }
      return (
        <div key={exp.path} style={{ marginTop: 12 }}>
          <div className="muted" style={{ marginBottom: 8 }}>
            Source: <span className="mono">{exp.path}</span> | Experiment: <span className="mono">{edata.experiment_id || "N/A"}</span> |{" "}
            Promoted to live scanner: <strong>{edata.promoted_to_live_scanner ? "Yes" : "No"}</strong> |{" "}
            Production model modified: <strong>{edata.active_production_model_modified ? "Yes" : "No"}</strong> |{" "}
            90%+ target all metrics met: <strong>{edata.target_90_plus_all_metrics_met ? "Yes" : "No"}</strong>
          </div>
          {rows.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Variant</th>
                    <th>Split / Operating Point</th>
                    <th>Thr</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>PK FPR</th>
                    <th>ROC-AUC</th>
                    <th>CC+Tranco FPR</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={`${r.vname}-${r.label}`}>
                      <td><strong>{r.vname}</strong></td>
                      <td>{r.label}</td>
                      <td className="mono">{fmtNum(r.thr, 2)}</td>
                      <td>{pct(r.m.accuracy)}</td>
                      <td>{pct(r.m.precision)}</td>
                      <td>{pct(r.m.recall)}</td>
                      <td>{pct(r.m.f1_score)}</td>
                      <td>{pct(r.m.fpr)}</td>
                      <td className="mono">{fmtNum(r.m.roc_auc, 4)}</td>
                      <td>{pct(r.ccFpr)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      );
    });
  };

  const renderCoverageSections = () => (
    <div className="card">
      <h2 style={{ marginBottom: 6 }}>Multi-Threat Detection Coverage (Separated by Task Type)</h2>
      <p className="muted" style={{ marginTop: 0 }}>
        Multiclass IDS models and binary phishing/malware detectors are displayed in separate tables so <strong>macro</strong> and <strong>binary</strong> metrics are never mixed.
      </p>

      {initialLoading && !multiSummary ? (
        <p className="muted">Loading multi-threat metrics from <span className="mono">/api/multi-threat/summary</span>...</p>
      ) : !multiSummary && error ? (
        <p style={{ color: "#fca5a5" }}>Unable to load multi-threat summary from the backend API.</p>
      ) : !multiSummary ? (
        <p className="muted">No multi-threat summary data is available.</p>
      ) : (
        <>
          <h3>1. Multiclass IDS Models (Centralized MLPs — Macro Averaging)</h3>
          {multiclassModels.length === 0 ? (
            <p className="muted">No multiclass IDS metrics available.</p>
          ) : (
            <>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Dataset / Model</th>
                      <th>Test N</th>
                      <th>Accuracy</th>
                      <th>Macro Prec</th>
                      <th>Macro Recall</th>
                      <th>Macro F1</th>
                      <th>Macro FPR (OvR)</th>
                      <th>Normal/Benign FPR (Binary)</th>
                      <th>Data & Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {multiclassModels.map((m) => (
                      <tr key={m.dataset}>
                        <td>
                          <strong>{m.dataset_display}</strong> ({m.num_classes}-class)
                          <div className="muted mono" style={{ fontSize: 11 }}>
                            {m.model_type || "centralized_mlp"} | {m.input_features} feat
                          </div>
                        </td>
                        <td className="mono">{typeof m.test_records === "number" ? m.test_records.toLocaleString() : "Not available"}</td>
                        <td>{pct(m.accuracy)}</td>
                        <td>{pct(m.macro_precision)}</td>
                        <td>{pct(m.macro_recall)}</td>
                        <td>{pct(m.macro_f1)}</td>
                        <td>{pct(m.macro_fpr)}</td>
                        <td className="mono">
                          {typeof m.binary_normal_fpr === "number" ? (
                            <span style={{ color: m.binary_normal_fpr > 0.15 ? "#fca5a5" : "inherit" }}>
                              {pct(m.binary_normal_fpr)}
                            </span>
                          ) : "Not available"}
                          <div className="muted" style={{ fontSize: 11 }}>{m.normal_class_name || "Normal"}</div>
                        </td>
                        <td>
                          <div style={{ display: "grid", gap: 4 }}>
                            <span className={`badge ${m.source === "real_public_dataset" ? "ok" : "warn"}`}>
                              {m.source === "real_public_dataset" ? "Real Dataset" : (m.source || "Unknown")}
                            </span>
                            {m.source_data_present === false && (
                              <span className="badge danger">Source CSV Missing / Leakage</span>
                            )}
                            {m.confusion_matrix_available === false && (
                              <span className="badge warn">No Full CM</span>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="result-box" style={{ marginTop: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 10 }}>
                  <strong>Per-Class Metrics & Reproducibility Warnings</strong>
                  <select
                    style={{ width: 220 }}
                    value={activeMulticlass?.dataset || ""}
                    onChange={(e) => setSelectedMulticlassKey(e.target.value)}
                  >
                    {multiclassModels.map((m) => (
                      <option key={m.dataset} value={m.dataset}>
                        {m.dataset_display} ({m.num_classes}-class)
                      </option>
                    ))}
                  </select>
                </div>

                {activeMulticlass && (
                  <>
                    <div className="muted" style={{ marginBottom: 10 }}>
                      Task: <span className="mono">{activeMulticlass.task_type || "multiclass"}</span> |{" "}
                      Avg: <span className="mono">{activeMulticlass.averaging || "macro"}</span> |{" "}
                      Model: <span className="mono">{activeMulticlass.model_type || "centralized_mlp"}</span> |{" "}
                      Eval: <span className="mono">{activeMulticlass.evaluation_method || activeMulticlass.metrics_source || "Not available"}</span> |{" "}
                      Source: <span className="mono">{activeMulticlass.source_file || "results/multi_threat/summary.json"}</span>
                      <br />
                      Train / Test: <span className="mono">{activeMulticlass.train_records?.toLocaleString?.() ?? "N/A"} / {activeMulticlass.test_records?.toLocaleString?.() ?? "N/A"}</span> |{" "}
                      Weighted F1: <span className="mono">{pct(activeMulticlass.weighted_f1)}</span> |{" "}
                      Binary Attack Recall: <span className="mono">{pct(activeMulticlass.binary_attack_recall)}</span> |{" "}
                      CM: <span className="mono">{activeMulticlass.confusion_matrix_available ? "Available" : "Unavailable (null)"}</span>
                    </div>

                    {activeMulticlass.per_class && Object.keys(activeMulticlass.per_class).length > 0 ? (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Class</th>
                              <th>Precision</th>
                              <th>Recall</th>
                              <th>F1</th>
                              <th>OvR FPR</th>
                              <th>Support</th>
                              <th>TP</th>
                              <th>FP</th>
                              <th>FN</th>
                              <th>TN</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(activeMulticlass.per_class).map(([clsName, pc]) => (
                              <tr key={clsName}>
                                <td><strong>{clsName}</strong></td>
                                <td>{pct(pc.precision)}</td>
                                <td>{pct(pc.recall)}</td>
                                <td>{pct(pc.f1_score)}</td>
                                <td>{pct(pc.fpr)}</td>
                                <td className="mono">{pc.support?.toLocaleString?.() ?? "N/A"}</td>
                                <td className="mono">{pc.tp?.toLocaleString?.() ?? "N/A"}</td>
                                <td className="mono">{pc.fp?.toLocaleString?.() ?? "N/A"}</td>
                                <td className="mono">{pc.fn?.toLocaleString?.() ?? "N/A"}</td>
                                <td className="mono">{pc.tn?.toLocaleString?.() ?? "N/A"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <p className="muted" style={{ margin: 0 }}>Per-class breakdown is not available.</p>
                    )}

                    {Array.isArray(activeMulticlass.evaluation_warnings) && activeMulticlass.evaluation_warnings.length > 0 && (
                      <div style={{ marginTop: 10, padding: 10, borderRadius: 8, border: "1px solid rgba(245, 158, 11, 0.45)", color: "#fcd34d", fontSize: 12.5 }}>
                        <strong>Reproducibility & Methodology Warnings ({activeMulticlass.dataset_display}):</strong>
                        <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                          {activeMulticlass.evaluation_warnings.map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </>
                )}
              </div>
            </>
          )}

          <h3 style={{ marginTop: 18 }}>2. Binary Multi-Threat Detectors (Binary Metrics — Not Macro)</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Detector</th>
                  <th>Test N</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                  <th>Binary FPR</th>
                  <th>Threshold</th>
                  <th>Data Source</th>
                </tr>
              </thead>
              <tbody>
                {multiSummary?.phishing && (
                  <tr>
                    <td>
                      <strong>Phishing URL Detector</strong>
                      <div className="muted mono" style={{ fontSize: 11 }}>
                        {multiSummary.phishing.model_type || "centralized_rf"} | binary (pos=Phishing)
                      </div>
                    </td>
                    <td className="mono">{typeof multiSummary.phishing.test_records === "number" ? multiSummary.phishing.test_records.toLocaleString() : "Not available"}</td>
                    <td>{pct(multiSummary.phishing.accuracy)}</td>
                    <td>{pct(multiSummary.phishing.precision)}</td>
                    <td>{pct(multiSummary.phishing.recall)}</td>
                    <td>{pct(multiSummary.phishing.f1_score)}</td>
                    <td>{typeof multiSummary.phishing.fpr === "number" ? pct(multiSummary.phishing.fpr) : "Not available"}</td>
                    <td className="mono">
                      {fmtNum(multiSummary.phishing.threshold, 2)}
                      {multiSummary.phishing.threshold_status && (
                        <div style={{ marginTop: 2 }}>
                          <span className={`badge ${multiSummary.phishing.threshold_status === "provisional" ? "warn" : "info"}`}>
                            {multiSummary.phishing.threshold_status}
                          </span>
                        </div>
                      )}
                    </td>
                    <td>
                      <span className={`badge ${phishingIsFallback ? "warn" : "ok"}`}>
                        {phishingIsFallback ? "Demo model: synthetic data (Fallback)" : "Real Public Dataset"}
                      </span>
                    </td>
                  </tr>
                )}
                {multiSummary?.malware && (
                  <tr>
                    <td>
                      <strong>Malware Telemetry Detector</strong>
                      <div className="muted mono" style={{ fontSize: 11 }}>
                        {multiSummary.malware.model_type || "centralized_rf"} | binary (pos=Malware)
                      </div>
                    </td>
                    <td className="mono">{typeof multiSummary.malware.test_records === "number" ? multiSummary.malware.test_records.toLocaleString() : "Not available"}</td>
                    <td>{pct(multiSummary.malware.accuracy)}</td>
                    <td>{pct(multiSummary.malware.precision)}</td>
                    <td>{pct(multiSummary.malware.recall)}</td>
                    <td>{pct(multiSummary.malware.f1_score)}</td>
                    <td>{typeof multiSummary.malware.fpr === "number" ? pct(multiSummary.malware.fpr) : "Not available"}</td>
                    <td className="mono">Not available</td>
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
          {multiSummary?.malware?.is_synthetic && (
            <p className="muted" style={{ marginBottom: 0, marginTop: 8 }}>
              <strong>Note:</strong> Malware Telemetry results come from a synthetic demo baseline ({multiSummary.malware.test_records ?? "N/A"} generated rows) and do <strong>not</strong> represent real-world detection accuracy.
            </p>
          )}
        </>
      )}
    </div>
  );

  const navSections = ["Presentation", "Evaluation & Live Demo"];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">T</div>
          <div>
            <div className="brand-title">TrustFL-IDS</div>
            <div className="brand-sub">B.Tech Final-Year Presentation</div>
          </div>
        </div>

        <nav className="nav">
          {navSections.map((sec) => (
            <React.Fragment key={sec}>
              <div className="nav-section-label">{sec}</div>
              {TABS.filter((t) => t.section === sec).map((t) => (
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
            </React.Fragment>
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
          <div className="muted">
            Experiments: {experiments.length} binary IDS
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
            <div className="presenter-nav">
              <button
                className="btn"
                disabled={tabIndex <= 0}
                onClick={() => setTab(TABS[Math.max(0, tabIndex - 1)].id)}
              >
                ← Prev
              </button>
              <span className="muted mono" style={{ padding: "0 4px" }}>{tabIndex + 1}/{TABS.length}</span>
              <button
                className="btn"
                disabled={tabIndex >= TABS.length - 1}
                onClick={() => setTab(TABS[Math.min(TABS.length - 1, tabIndex + 1)].id)}
              >
                Next →
              </button>
            </div>
            <button className="btn" onClick={loadAll} disabled={alertActionLoading !== ""}>
              {alertActionLoading === "refresh" ? "Refreshing..." : "Refresh"}
            </button>
            <a className="btn" href="/api/reports/threat-intel?format=html" target="_blank" rel="noreferrer">
              Export HTML Report
            </a>
          </div>
        </div>

        {error && (
          <div className="card" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>
            {error}
          </div>
        )}

        {/* ==================== OVERVIEW ==================== */}
        {tab === "overview" && initialLoading && !overview && (
          <div className="card">
            <p className="muted" style={{ margin: 0 }}>Loading verified project metrics, statuses, and experiment records...</p>
          </div>
        )}

        {tab === "overview" && !initialLoading && !overview && (
          <div className="card">
            <p className="muted" style={{ margin: 0 }}>
              {error ? "Dashboard data could not be loaded. Check that the backend API is running and click Refresh." : "No overview data available."}
            </p>
          </div>
        )}

        {tab === "overview" && overview && (
          <>
            <div className="hero-banner">
              <div>
                <div className="hero-kicker">Final-Year B.Tech CSE Project · Live Evidence Dashboard</div>
                <h2 className="hero-title">{overview.project_title}</h2>
                <p className="hero-desc">
                  Every count, status, and metric below is read directly from the FastAPI backend and saved project artifacts.
                  Completed, partially implemented, experimental, and synthetic demo components are explicitly separated.
                </p>
              </div>
              <div className="actions">
                <button className="btn primary" onClick={() => setTab("architecture")}>
                  View Architecture
                </button>
                <button className="btn" onClick={() => setTab("experiments")}>
                  Explore FL Results
                </button>
                <button className="btn" onClick={() => setTab("scanner")}>
                  Live Threat Scanner
                </button>
              </div>
            </div>

            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Binary IDS Experiments</div>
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
                <div className="kpi-label">Multiclass IDS Models</div>
                <div className="kpi-value accent">{overview.kpis.multiclass_models}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Active Alerts</div>
                <div className="kpi-value danger">{overview.kpis.active_alerts}</div>
              </div>
            </div>

            <div className="card">
              <h2 style={{ marginBottom: 10 }}>Project Objectives</h2>
              <div className="objective-grid">
                {OBJECTIVES.map((o) => (
                  <div key={o.title} className="objective-card">
                    <strong>{o.title}</strong>
                    <div className="muted">{o.detail}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                <h2 style={{ margin: 0 }}>Audited Functional Modules (Code, Tests & Saved Evidence)</h2>
                <span className="muted mono">{progressCounts.total} functional modules audited</span>
              </div>

              {progressCounts.total > 0 && (
                <div className="status-bar-track" aria-label="Functional module status breakdown">
                  {progressCounts.implemented > 0 && (
                    <div className="status-seg-ok" style={{ width: `${(progressCounts.implemented / progressCounts.total) * 100}%` }} title={`Implemented: ${progressCounts.implemented}`} />
                  )}
                  {progressCounts.partial > 0 && (
                    <div className="status-seg-warn" style={{ width: `${(progressCounts.partial / progressCounts.total) * 100}%` }} title={`Partially Implemented: ${progressCounts.partial}`} />
                  )}
                  {progressCounts.notImplemented > 0 && (
                    <div className="status-seg-muted" style={{ width: `${(progressCounts.notImplemented / progressCounts.total) * 100}%` }} title={`Not Implemented: ${progressCounts.notImplemented}`} />
                  )}
                </div>
              )}

              <div className="progress-strip">
                <div className="progress-pill">
                  <span className="muted">Implemented</span>
                  <span className="badge ok">{progressCounts.implemented} / {progressCounts.total}</span>
                </div>
                <div className="progress-pill">
                  <span className="muted">Partially Implemented</span>
                  <span className="badge warn">{progressCounts.partial} / {progressCounts.total}</span>
                </div>
                <div className="progress-pill">
                  <span className="muted">Not Implemented</span>
                  <span className="badge">{progressCounts.notImplemented} / {progressCounts.total}</span>
                </div>
              </div>

              <div className="grid-2">
                {(overview.functional_modules || []).map((fm) => (
                  <div key={fm.id} className="result-box" style={{ marginTop: 0, display: "flex", flexDirection: "column", gap: 8 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                      <div>
                        <span className="muted mono" style={{ fontSize: 11 }}>{fm.id}</span>
                        <div style={{ fontWeight: 700, fontSize: 14.5 }}>{fm.name}</div>
                      </div>
                      <span className={`badge ${fm.status === "Implemented" ? "ok" : fm.status === "Not Implemented" ? "danger" : "warn"}`} style={{ whiteSpace: "nowrap", flexShrink: 0 }}>
                        {fm.status}
                      </span>
                    </div>

                    <div className="muted" style={{ fontSize: 12 }}>
                      <strong style={{ color: "var(--text)" }}>Implemented:</strong>
                      <ul style={{ margin: "4px 0 0", paddingLeft: 16 }}>
                        {(fm.implemented_features || []).map((item, i) => <li key={i}>{item}</li>)}
                      </ul>
                    </div>

                    <div className="muted" style={{ fontSize: 12 }}>
                      <strong style={{ color: "var(--text)" }}>Tested Functionality:</strong>
                      <ul style={{ margin: "4px 0 0", paddingLeft: 16 }}>
                        {(fm.tested_functionality || []).map((item, i) => <li key={i}>{item}</li>)}
                      </ul>
                    </div>

                    <div className="muted" style={{ fontSize: 12 }}>
                      <strong style={{ color: "var(--text)" }}>Saved Evidence:</strong>
                      <ul style={{ margin: "4px 0 0", paddingLeft: 16 }}>
                        {(fm.saved_evidence || []).map((item, i) => <li key={i} className="mono" style={{ fontSize: 11 }}>{item}</li>)}
                      </ul>
                    </div>

                    {(fm.remaining_work || []).length > 0 && (
                      <div className="muted" style={{ fontSize: 12, color: "#fcd34d" }}>
                        <strong>Remaining Work / Limitations:</strong>
                        <ul style={{ margin: "4px 0 0", paddingLeft: 16 }}>
                          {fm.remaining_work.map((item, i) => <li key={i}>{item}</li>)}
                        </ul>
                      </div>
                    )}

                    <div className="muted mono" style={{ fontSize: 10.5, borderTop: "1px solid var(--border)", paddingTop: 6 }}>
                      Files: {(fm.source_files || []).join(", ")}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                <h2 style={{ margin: 0 }}>Proposal Alignment (Original Approved CSD 415 Module Names)</h2>
                <span className="muted">Mapped to audited functional modules FM1–FM6</span>
              </div>
              <div className="grid-2">
                {overview.proposal_modules.map((m) => (
                  <div key={m.module} className="result-box" style={{ marginTop: 0 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, gap: 8 }}>
                      <strong>{m.module}</strong>
                      <span className={`badge ${m.status === "Implemented" ? "ok" : "warn"}`} style={{ whiteSpace: "nowrap", flexShrink: 0 }}>{m.status}</span>
                    </div>
                    <div style={{ fontWeight: 600, marginBottom: 4 }}>{m.name}</div>
                    {Array.isArray(m.aligned_functional_modules) && (
                      <div className="muted mono" style={{ fontSize: 11, marginBottom: 4 }}>
                        Aligned: {m.aligned_functional_modules.join(", ")}
                      </div>
                    )}
                    <div className="muted">{m.detail}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="dataset-coverage-grid">
              {idsDatasetCoverage.map((d) => (
                <div key={d.key} className="dataset-tile">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <strong>{d.display}</strong>
                    <span className={`badge ${d.total > 0 ? "ok" : "warn"}`}>
                      {d.total > 0 ? `${d.total} Binary Runs` : "No Binary Runs"}
                    </span>
                  </div>
                  <div className="muted">
                    TrustFL v2: <strong style={{ color: "var(--text)" }}>{d.trustfl_v2}</strong>
                    {" · "}Legacy: <strong style={{ color: "var(--text)" }}>{d.legacy}</strong>
                    {d.validation > 0 && <>{" · "}Validation: <strong style={{ color: "var(--text)" }}>{d.validation}</strong></>}
                  </div>
                  <div className="muted">
                    TLS: {d.tls} · DP: {d.dp} · Multiclass: {d.hasMulticlass ? (d.multiclassWarning ? "Caveats (CSV missing)" : "Available") : "None"}
                  </div>
                </div>
              ))}
            </div>
            <p className="muted" style={{ marginTop: -10, marginBottom: 18 }}>
              Counts above cover the <strong>3 IDS datasets only</strong> (NSL-KDD, CIC-IDS2017, UNSW-NB15). Phishing (PhiUSIIL, Kaggle, Common Crawl + Tranco) and synthetic Malware detectors are tracked separately below.
            </p>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 12, marginBottom: 12 }}>
                <div>
                  <h2 style={{ margin: 0 }}>Federated & Centralized IDS F1-Score (Binary, Positive Class = Attack)</h2>
                  <p className="muted" style={{ margin: "4px 0 0" }}>
                    Grouped by dataset across all verified runs (showing <strong>{chartExperiments.length}</strong> matching runs; no runs truncated).
                    Near-zero bars (0.0%–0.2% marked <em>measured</em>) are genuine <strong>FedAvg collapses under scaling attacks</strong>, not missing metrics.
                  </p>
                </div>
                <div className="filter-bar">
                  <select value={chartScope} onChange={(e) => setChartScope(e.target.value)}>
                    <option value="trustfl_v2">Scope: TrustFL v2 ({v2Experiments.length})</option>
                    <option value="legacy">Scope: Legacy & Baselines ({legacyExperiments.length})</option>
                    <option value="validation">Scope: Validation Sweeps ({validationExperiments.length})</option>
                    <option value="all">Scope: All Binary IDS ({experiments.length})</option>
                  </select>
                  <select value={chartDatasetFilter} onChange={(e) => setChartDatasetFilter(e.target.value)}>
                    <option value="all">All 3 Datasets</option>
                    <option value="cic">CIC-IDS2017</option>
                    <option value="nsl">NSL-KDD</option>
                    <option value="unsw">UNSW-NB15</option>
                  </select>
                  <select value={chartTypeFilter} onChange={(e) => setChartTypeFilter(e.target.value)}>
                    <option value="all">All Experiment Types</option>
                    <option value="trust">TrustFL (Weight / Isolate)</option>
                    <option value="fedavg">FedAvg</option>
                    <option value="dp">DP-Enabled</option>
                    <option value="tls">TLS-Enabled</option>
                    <option value="centralized">Centralized Baseline</option>
                  </select>
                </div>
              </div>
              <BarComparisonChart items={chartExperiments} metricKey="f1_score" metricLabel="F1-Score (Attack)" />
            </div>

            {renderCoverageSections()}

            <div className="grid-2">
              <div className="card">
                <h2 style={{ marginBottom: 8 }}>Recent Experiment & Artifact Activity</h2>
                <div style={{ display: "grid" }}>
                  {ccPersistedExperiments.slice(0, 2).map((exp) => (
                    <div key={exp.path} className="activity-row">
                      <div>
                        <strong>Phishing A/B Experiment (CC + Tranco)</strong>
                        <div className="muted mono" style={{ fontSize: 11 }}>{exp.path}</div>
                      </div>
                      <span className="badge info">Experimental (Not Promoted)</span>
                    </div>
                  ))}
                  {v2Experiments.slice(0, 5).map((e) => (
                    <div key={e.source_file || e.experiment} className="activity-row">
                      <div>
                        <strong>{e.dataset_display}: {formatExperimentName(e)}</strong>
                        <div className="muted mono" style={{ fontSize: 11 }}>{e.source_file}</div>
                      </div>
                      <span className="mono">{pct(e.test_metrics?.f1_score)} F1</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="card">
                <h2 style={{ marginBottom: 8 }}>System Architecture Snapshot</h2>
                <ArchitectureDiagram compact onOpenFull={() => setTab("architecture")} />
              </div>
            </div>
          </>
        )}

        {/* ==================== DATASETS & COVERAGE ==================== */}
        {tab === "datasets" && (
          <>
            <div className="card">
              <h2 style={{ marginBottom: 4 }}>A. Network Intrusion Detection Datasets (3 Public IDS Benchmarks)</h2>
              <p className="muted" style={{ marginTop: 0 }}>
                All counts and preprocessing notes come from verified backend responses. Multiclass and binary pipelines are kept separate.
              </p>
              <div className="grid-3">
                {idsDatasetCoverage.map((d) => {
                  const mc = d.multiclass;
                  return (
                    <div key={d.key} className="result-box" style={{ marginTop: 0 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 8 }}>
                        <strong style={{ fontSize: 15 }}>{d.display}</strong>
                        <span className={`badge ${d.multiclassWarning ? "danger" : "ok"}`}>
                          {d.multiclassWarning ? "CSV Missing" : "Verified"}
                        </span>
                      </div>
                      <div className="muted" style={{ display: "grid", gap: 5 }}>
                        <div>Binary IDS Runs: <strong style={{ color: "var(--text)" }}>{d.total}</strong> ({d.trustfl_v2} TrustFL v2, {d.legacy} legacy{d.validation ? `, ${d.validation} validation` : ""})</div>
                        <div>Multiclass Classes: <strong style={{ color: "var(--text)" }}>{mc?.num_classes ?? "N/A"}</strong> {mc?.class_names ? `(${mc.class_names.join(", ")})` : ""}</div>
                        <div>Multiclass Features: <span className="mono">{mc?.input_features ?? "N/A"}</span></div>
                        <div>Multiclass Train / Test: <span className="mono">{mc?.train_records?.toLocaleString?.() ?? "N/A"} / {mc?.test_records?.toLocaleString?.() ?? "N/A"}</span></div>
                        <div>DP / TLS FL Runs: <span className="mono">{d.dp} / {d.tls}</span></div>
                        {mc?.source_data_path && <div>Source Path: <span className="mono">{mc.source_data_path}</span></div>}
                        {mc?.evaluation_warnings?.[0] && (
                          <div style={{ color: "#fcd34d", marginTop: 4 }}>{mc.evaluation_warnings[0]}</div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 10 }}>
                <h2 style={{ margin: 0 }}>B. Phishing URL Datasets (Separate From IDS Datasets)</h2>
                <span className={`badge ${phishingIsFallback ? "warn" : "ok"}`}>
                  {phishingIsFallback ? "Fallback Active" : "Active Real Model"}
                </span>
              </div>

              <div className="grid-2" style={{ marginBottom: 14 }}>
                <div className="result-box" style={{ marginTop: 0 }}>
                  <strong style={{ display: "block", marginBottom: 8 }}>PhiUSIIL + Kaggle Malicious URLs (Active Live Model)</strong>
                  {phishingProvenance.length === 0 ? (
                    <p className="muted" style={{ margin: 0 }}>Not available</p>
                  ) : (
                    <div style={{ display: "grid", gap: 8 }}>
                      {phishingProvenance.map(([name, info]) => (
                        <div key={name} className="muted">
                          <strong style={{ color: "var(--text)" }}>{formatLabel(name)}</strong>
                          <div>File: <span className="mono">{info?.file || "Not available"}</span></div>
                          <div>Labels: {info?.label_mapping || "Not available"}</div>
                          {Array.isArray(info?.columns_used) && <div>Columns: <span className="mono">{info.columns_used.join(", ")}</span></div>}
                        </div>
                      ))}
                    </div>
                  )}
                  {phishingInfo?.split_report && (
                    <div className="muted" style={{ marginTop: 8 }}>
                      Train (balanced): <span className="mono">{phishingInfo.split_report.balanced_train_records?.toLocaleString?.()}</span> |{" "}
                      Untouched test: <span className="mono">{phishingInfo.split_report.test_records?.toLocaleString?.()}</span> |{" "}
                      Domain overlap: <span className="mono">{phishingInfo.split_report.overlapping_domains_count}</span>
                    </div>
                  )}
                </div>

                <div className="result-box" style={{ marginTop: 0 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 8 }}>
                    <strong>Common Crawl + Tranco Legitimate URL Collection (Supplemental — Not an IDS Dataset)</strong>
                    <span className={`badge ${ccTranco?.dataset_present ? "info" : "warn"}`}>
                      {ccTranco?.dataset_present ? "Collected" : "Unavailable"}
                    </span>
                  </div>
                  {ccTranco?.dataset ? (
                    <div className="muted" style={{ display: "grid", gap: 5 }}>
                      <div>Legitimate URLs: <strong style={{ color: "var(--text)" }}>{ccTranco.dataset.legitimate_samples?.toLocaleString?.()}</strong> | Phishing URLs: <strong style={{ color: "var(--text)" }}>{ccTranco.dataset.phishing_samples ?? 0}</strong> (legit-only supplement)</div>
                      <div>Unique Domains: <span className="mono">{ccTranco.dataset.unique_domains?.toLocaleString?.()}</span> | WARC Shards: <span className="mono">{ccTranco.dataset.shards_queried}/{ccTranco.dataset.total_warc_shards_available}</span> (failed: {ccTranco.dataset.shards_failed})</div>
                      <div>Crawl: <span className="mono">{ccTranco.dataset.cc_crawl_id}</span> | Tranco List: <span className="mono">{ccTranco.dataset.tranco_list_id}</span></div>
                      <div>HTTPS Share: <span className="mono">{pct(ccTranco.dataset.https_share)}</span> | www. Share: <span className="mono">{pct(ccTranco.dataset.has_www_share)}</span></div>
                      <div>Persisted A/B Artifacts: <strong style={{ color: "var(--text)" }}>{ccTranco.persisted_training?.status === "persisted" ? `${ccTranco.persisted_training.metrics_files?.length || 0} JSON, ${ccTranco.persisted_training.model_files?.length || 0} model` : "None"}</strong></div>
                    </div>
                  ) : (
                    <p className="muted" style={{ margin: 0 }}>Common Crawl + Tranco manifest unavailable.</p>
                  )}
                </div>
              </div>

              {ccTranco?.dataset?.bucket_counts && (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>CC+Tranco URL Bucket</th>
                        <th>Count</th>
                        <th>Actual Share</th>
                        <th>Target Share</th>
                        <th>non-www</th>
                        <th>www.</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(ccTranco.dataset.bucket_counts).map(([bucket, count]) => (
                        <tr key={bucket}>
                          <td className="mono">{bucket}</td>
                          <td className="mono">{count.toLocaleString()}</td>
                          <td>{pct(ccTranco.dataset.actual_bucket_shares?.[bucket])}</td>
                          <td>{pct(ccTranco.dataset.target_bucket_shares?.[bucket])}</td>
                          <td className="mono">{ccTranco.dataset.bucket_by_has_www?.[bucket]?.["0"]?.toLocaleString?.() ?? "N/A"}</td>
                          <td className="mono">{ccTranco.dataset.bucket_by_has_www?.[bucket]?.["1"]?.toLocaleString?.() ?? "N/A"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="result-box" style={{ marginTop: 14 }}>
                <strong style={{ display: "block", marginBottom: 4 }}>C. Malware Telemetry Dataset (Synthetic Demo Only)</strong>
                <div className="muted">
                  <span className="badge warn">Demo model: synthetic data</span>{" "}
                  Train/test: <span className="mono">{multiSummary?.malware?.train_records ?? "N/A"} / {multiSummary?.malware?.test_records ?? "N/A"}</span> generated PE/behavioral rows.
                  Not trained on real malware captures; never compare against real public IDS benchmarks.
                </div>
              </div>
            </div>
          </>
        )}

        {/* ==================== ARCHITECTURE ==================== */}
        {tab === "architecture" && (
          <div className="card">
            <h2 style={{ marginBottom: 6 }}>Actual Implemented TrustFL-IDS Architecture</h2>
            <p className="muted" style={{ marginTop: 0 }}>
              Click any pipeline stage below to inspect its exact source files, implementation status, and documented limitations.
            </p>
            <ArchitectureDiagram />
          </div>
        )}

        {/* ==================== FL & TRUST ANALYTICS + EXPERIMENT HISTORY ==================== */}
        {tab === "experiments" && (
          <>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
                <h2 style={{ margin: 0 }}>Reputation Trust Trajectory & Malicious Client Isolation</h2>
                <select
                  style={{ width: 420, maxWidth: "100%" }}
                  value={selectedExpId}
                  onChange={(e) => setSelectedExpId(e.target.value)}
                >
                  {v2Experiments.map((e) => (
                    <option key={e.experiment} value={e.experiment}>
                      {e.dataset_display} — {formatExperimentName(e)}
                    </option>
                  ))}
                </select>
              </div>
              <TrustTrajectoryChart rounds={selectedExpDetail?.rounds || []} />
              <div className="legend-row" style={{ marginTop: 8 }}>
                <span className="legend-chip"><span className="dot ok" />Client 0</span>
                <span className="legend-chip"><span className="dot" style={{ background: "#38bdf8" }} />Client 1</span>
                <span className="legend-chip"><span className="dot danger" />Client 2 (white ring = Isolated)</span>
              </div>
              {selectedExpDetail?.summary && (
                <div className="kpi-grid" style={{ marginTop: 14, marginBottom: 0 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">Test Accuracy</div>
                    <div className="kpi-value ok">{pct(selectedExpDetail.summary.test_metrics.accuracy)}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Test F1 (Binary, Attack)</div>
                    <div className="kpi-value accent">{pct(selectedExpDetail.summary.test_metrics.f1_score)}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Binary FPR (Normal)</div>
                    <div className="kpi-value danger">{pct(selectedExpDetail.summary.test_metrics.fpr)}</div>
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
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 10, marginBottom: 12 }}>
                <div>
                  <h2 style={{ margin: 0 }}>Searchable Experiment History ({filteredExperiments.length} / {experiments.length})</h2>
                  <p className="muted" style={{ margin: "4px 0 0" }}>
                    All runs below use <strong>binary classification</strong> (0 = Normal/Benign, 1 = Attack, average=<span className="mono">binary</span>). Missing values show <strong>Not available</strong>, never zero.
                  </p>
                </div>
                <div className="filter-bar">
                  <input
                    className="input search-input"
                    value={expSearch}
                    onChange={(e) => setExpSearch(e.target.value)}
                    placeholder="Search experiment, dataset, method..."
                  />
                  <select value={groupFilter} onChange={(e) => setGroupFilter(e.target.value)}>
                    <option value="all">All Groups</option>
                    <option value="trustfl_v2">TrustFL v2</option>
                    <option value="validation">Validation Sweeps</option>
                    <option value="legacy">Legacy / Baseline</option>
                  </select>
                  <select value={datasetFilter} onChange={(e) => setDatasetFilter(e.target.value)}>
                    <option value="all">All 3 Datasets</option>
                    <option value="nsl">NSL-KDD</option>
                    <option value="cic">CIC-IDS2017</option>
                    <option value="unsw">UNSW-NB15</option>
                  </select>
                  <select value={expTypeFilter} onChange={(e) => setExpTypeFilter(e.target.value)}>
                    <option value="all">All Types</option>
                    <option value="trust">TrustFL</option>
                    <option value="fedavg">FedAvg</option>
                    <option value="dp">DP-Enabled</option>
                    <option value="tls">TLS-Enabled</option>
                    <option value="centralized">Centralized</option>
                  </select>
                </div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Experiment & Source</th>
                      <th>Method / Model</th>
                      <th>Config</th>
                      <th>Acc</th>
                      <th>Prec</th>
                      <th>Recall</th>
                      <th>F1 (Attack)</th>
                      <th>Binary FPR</th>
                      <th>Status / Isolated</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredExperiments.length === 0 ? (
                      <tr>
                        <td colSpan={10} className="muted">No experiments match the current search and filters.</td>
                      </tr>
                    ) : filteredExperiments.map((e) => (
                      <tr key={e.source_file || e.experiment}>
                        <td><strong>{e.dataset_display}</strong></td>
                        <td>
                          <div style={{ fontWeight: 600 }}>{formatExperimentName(e)}</div>
                          <div className="muted mono" style={{ fontSize: 10.5 }}>{e.experiment}</div>
                          {e.source_file && <div className="muted mono" style={{ fontSize: 10 }}>{e.source_file}</div>}
                        </td>
                        <td className="muted">
                          <span className={`badge ${String(e.model_type || "").startsWith("centralized") ? "warn" : "info"}`}>
                            {String(e.model_type || "").startsWith("centralized") ? "Centralized" : "Federated"}
                          </span>
                          <div className="mono" style={{ fontSize: 10.5, marginTop: 3 }}>{e.defense} · {e.model_type || "N/A"}</div>
                        </td>
                        <td className="muted mono" style={{ fontSize: 11 }}>
                          {e.partition} · {e.group}
                          <div style={{ marginTop: 3, display: "flex", gap: 4, flexWrap: "wrap" }}>
                            {e.dp_enabled && <span className="badge info">DP</span>}
                            {e.tls_enabled && <span className="badge ok">TLS</span>}
                            {e.rounds && <span>{e.rounds}r</span>}
                          </div>
                        </td>
                        <td>{pct(e.test_metrics?.accuracy)}</td>
                        <td>{pct(e.test_metrics?.precision)}</td>
                        <td>{pct(e.test_metrics?.recall)}</td>
                        <td>{pct(e.test_metrics?.f1_score)}</td>
                        <td>{pct(e.test_metrics?.fpr)}</td>
                        <td>
                          {e.quarantined_clients?.length ? (
                            <span className="badge danger">Isolated: {e.quarantined_clients.map((c) => `C${c}`).join(", ")}</span>
                          ) : (
                            <span className="badge ok">Completed</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {/* ==================== MULTI-THREAT SCANNER & DEEP DIVE ==================== */}
        {tab === "scanner" && (
          <>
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
                {idsError && <div className="result-box" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>{idsError}</div>}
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
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                  <h3 style={{ margin: 0 }}>Phishing URL Scanner</h3>
                  {phishingInfo && (
                    <span className={`badge ${phishingIsFallback ? "warn" : "ok"}`}>
                      {phishingIsFallback ? "Fallback: Synthetic" : "Real Model"}
                    </span>
                  )}
                </div>

                {initialLoading && !multiSummary ? (
                  <p className="muted" style={{ marginTop: 0 }}>Loading active phishing model metadata...</p>
                ) : !multiSummary && error ? (
                  <p style={{ color: "#fca5a5", marginTop: 0 }}>Could not load phishing model status from backend.</p>
                ) : phishingInfo && (
                  <>
                    {phishingIsFallback && (
                      <div className="result-box" style={{ marginTop: 0, marginBottom: 12, borderColor: "#f59e0b", color: "#fcd34d" }}>
                        <strong>Warning:</strong> Synthetic fallback model is active. Scan results reflect the demo baseline.
                      </div>
                    )}
                    <div className="muted" style={{ marginBottom: 12 }}>
                      Variant: <span className="mono">{phishingInfo.model_variant || "Not available"}</span> |{" "}
                      Threshold: <span className="mono">{fmtNum(phishingInfo.threshold, 2)}</span>{" "}
                      {phishingInfo.threshold_status && (
                        <span className={`badge ${phishingInfo.threshold_status === "provisional" ? "warn" : "info"}`}>
                          {phishingInfo.threshold_status}
                        </span>
                      )}
                    </div>
                  </>
                )}

                <form onSubmit={runPhishing}>
                  <div className="field">
                    <label>Target URL</label>
                    <input className="input" value={phishUrl} onChange={(e) => setPhishUrl(e.target.value)} placeholder="https://example.com" />
                  </div>
                  <button className="btn primary" type="submit" disabled={phishLoading}>
                    {phishLoading ? "Scanning..." : "Scan URL"}
                  </button>
                </form>

                {phishError && <div className="result-box" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>{phishError}</div>}
                {!phishLoading && !phishError && !phishResult && (
                  <p className="muted" style={{ marginTop: 12, marginBottom: 0 }}>
                    Enter a URL and click <strong>Scan URL</strong> to evaluate it via <span className="mono">/api/analyze/phishing</span>.
                  </p>
                )}

                {phishResult && (
                  <div className="result-box">
                    {phishResultIsFallback && (
                      <div style={{ color: "#fcd34d", marginBottom: 8, fontSize: 12.5 }}>
                        <strong>Fallback active:</strong> Prediction produced by the synthetic baseline fallback model.
                      </div>
                    )}
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <strong>{phishResult.verdict || "Unknown"}</strong>
                      <span className={`badge ${phishResult.is_threat ? "danger" : "ok"}`}>Risk {pct(phishResult.risk_score)}</span>
                    </div>
                    <div className="kpi-grid" style={{ marginTop: 12, marginBottom: 8, gridTemplateColumns: "repeat(auto-fit, minmax(110px, 1fr))", gap: 8 }}>
                      <div className="kpi-card" style={{ padding: 10 }}>
                        <div className="kpi-label">Risk Score</div>
                        <div className="kpi-value" style={{ fontSize: 18 }}>{pct(phishResult.risk_score)}</div>
                      </div>
                      <div className="kpi-card" style={{ padding: 10 }}>
                        <div className="kpi-label">Confidence</div>
                        <div className="kpi-value accent" style={{ fontSize: 18 }}>{pct(phishResult.confidence)}</div>
                      </div>
                      <div className="kpi-card" style={{ padding: 10 }}>
                        <div className="kpi-label">Threshold</div>
                        <div className="kpi-value" style={{ fontSize: 18 }}>{fmtNum(phishResult.threshold, 2)}</div>
                      </div>
                    </div>
                    {phishResult.indicators?.length > 0 && (
                      <ul className="muted" style={{ margin: "8px 0 0", paddingLeft: 18 }}>
                        {phishResult.indicators.map((ind) => <li key={ind}>{ind}</li>)}
                      </ul>
                    )}
                    <div className="muted" style={{ marginTop: 8 }}>
                      Model source: <span className="mono">{phishResult.model_source || "Not available"}</span> |{" "}
                      Variant: <span className="mono">{phishResult.model_variant || "Not available"}</span> |{" "}
                      Fallback: <span className="mono">{phishResultIsFallback ? "Yes (Synthetic)" : "No"}</span>
                    </div>
                  </div>
                )}
              </div>

              <div className="card" style={{ gridColumn: "1 / -1" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                  <h3 style={{ margin: 0 }}>Malware Static/Behavioral Telemetry Scanner</h3>
                  <span className="badge warn">Demo model: synthetic data</span>
                </div>
                <p className="muted" style={{ marginTop: 0 }}>
                  Uses a synthetic PE/behavioral telemetry baseline (not trained on real malware captures). Treat outputs as demonstration only.
                </p>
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
                {malError && <div className="result-box" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>{malError}</div>}
                {malResult && (
                  <div className="result-box">
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <strong>{malResult.verdict} — {malResult.family}</strong>
                      <span className={`badge ${malResult.is_threat ? "danger" : "ok"}`}>Risk {pct(malResult.risk_score)}</span>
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

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 12 }}>
                <h2 style={{ margin: 0 }}>Phishing Detection Model Details</h2>
                {phishingInfo && (
                  <span className={`badge ${phishingIsFallback ? "warn" : "ok"}`}>
                    {phishingIsFallback ? "Synthetic Fallback Active" : "Real Public Dataset"}
                  </span>
                )}
              </div>

              {!phishingInfo ? (
                <p className="muted" style={{ margin: 0 }}>No phishing model summary is available from the backend.</p>
              ) : (
                <>
                  {phishingIsFallback && (
                    <div className="result-box" style={{ marginTop: 0, marginBottom: 14, borderColor: "#f59e0b", color: "#fcd34d" }}>
                      <strong>Warning: Synthetic Fallback Model Active.</strong> Real-dataset phishing model is unavailable.
                    </div>
                  )}
                  <div className="kpi-grid" style={{ marginBottom: 14 }}>
                    <div className="kpi-card"><div className="kpi-label">Accuracy</div><div className="kpi-value ok">{pct(phishingInfo.accuracy)}</div></div>
                    <div className="kpi-card"><div className="kpi-label">Precision</div><div className="kpi-value">{pct(phishingInfo.precision)}</div></div>
                    <div className="kpi-card"><div className="kpi-label">Recall</div><div className="kpi-value accent">{pct(phishingInfo.recall)}</div></div>
                    <div className="kpi-card"><div className="kpi-label">F1-Score</div><div className="kpi-value accent">{pct(phishingInfo.f1_score)}</div></div>
                    <div className="kpi-card"><div className="kpi-label">False Positive Rate</div><div className="kpi-value danger">{pct(phishingInfo.fpr)}</div></div>
                    <div className="kpi-card"><div className="kpi-label">ROC-AUC</div><div className="kpi-value">{fmtNum(phishingInfo.roc_auc, 4)}</div></div>
                  </div>
                  <div className="grid-2">
                    <div className="result-box" style={{ marginTop: 0 }}>
                      <strong style={{ display: "block", marginBottom: 8 }}>Model Configuration & Status</strong>
                      <div className="muted" style={{ display: "grid", gap: 6 }}>
                        <div>Decision Threshold: <strong className="mono" style={{ color: "var(--text)" }}>{fmtNum(phishingInfo.threshold, 2)}</strong> {phishingInfo.threshold_status && <span className={`badge ${phishingInfo.threshold_status === "provisional" ? "warn" : "info"}`}>{phishingInfo.threshold_status}</span>}</div>
                        <div>Model Variant: <span className="mono" style={{ color: "var(--text)" }}>{phishingInfo.model_variant || "Not available"}</span></div>
                        <div>Extractor Version: <span className="mono" style={{ color: "var(--text)" }}>{phishingInfo.extractor_version || "Not available"}</span></div>
                        <div>Fallback Status: <span className={`badge ${phishingIsFallback ? "warn" : "ok"}`}>{phishingIsFallback ? "Fallback Active" : "Not Using Fallback"}</span></div>
                        <div>Model Path: <span className="mono">{phishingInfo.model_path || "Not available"}</span></div>
                        <div>Metrics Source: <span className="mono">{phishingInfo.metrics_path || "Not available"}</span></div>
                      </div>
                    </div>
                    <div className="result-box" style={{ marginTop: 0 }}>
                      <strong style={{ display: "block", marginBottom: 8 }}>Dataset Provenance</strong>
                      {phishingProvenance.length === 0 ? (
                        <p className="muted" style={{ margin: 0 }}>Not available</p>
                      ) : (
                        <div style={{ display: "grid", gap: 10 }}>
                          {phishingProvenance.map(([name, info]) => (
                            <div key={name} className="muted">
                              <strong style={{ color: "var(--text)" }}>{formatLabel(name)}</strong>
                              <div>File: <span className="mono">{info?.file || "Not available"}</span></div>
                              <div>Labels: {info?.label_mapping || "Not available"}</div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 8 }}>
                <h2 style={{ margin: 0 }}>Common Crawl + Tranco A/B Experiments (Experimental — Separate From Live Model)</h2>
                <span className={`badge ${ccTranco?.persisted_training?.status === "persisted" ? "info" : "warn"}`}>
                  {ccTranco?.persisted_training?.status === "persisted" ? "Persisted A/B Results" : "Not Persisted"}
                </span>
              </div>
              <p className="muted" style={{ marginTop: 0 }}>
                Controlled comparison adding the cleaned legitimate-only Common Crawl + Tranco supplement to PhiUSIIL + Kaggle with domain-grouped validation-only threshold calibration and untouched outer test sets.
              </p>
              {renderPhishingAbExperiments()}
            </div>
          </>
        )}

        {/* ==================== TLS, DP & REPORTS ==================== */}
        {tab === "security" && (
          <>
            <div className="card">
              <h2 style={{ marginBottom: 8 }}>Privacy & Security: Implementation vs. Experimental Effectiveness</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Control</th>
                      <th>Implementation Status</th>
                      <th>Experimentally Demonstrated</th>
                      <th>Honest Limitation</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Opacus Differential Privacy (RDP)</strong></td>
                      <td><span className="badge warn">Partially Implemented</span></td>
                      <td>{dpSummary?.counts?.dp_runs ?? 0} saved DP run(s) with recorded ε/δ</td>
                      <td className="muted">Older JSONs omit noise multiplier & clip norm; no strictly matched DP vs. non-DP pair yet.</td>
                    </tr>
                    <tr>
                      <td><strong>TLS 1.2/1.3 (Flower gRPC)</strong></td>
                      <td><span className={`badge ${tlsInfo?.tls_cert_present ? "ok" : "warn"}`}>{tlsInfo?.tls_cert_present ? "Implemented" : "Cert Missing"}</span></td>
                      <td>{overview?.kpis?.tls_encrypted_runs ?? 0} TLS-enabled FL runs</td>
                      <td className="muted">Uses self-signed local CA certificates for prototype/lab deployment.</td>
                    </tr>
                    <tr>
                      <td><strong>Reputation Trust Aggregation</strong></td>
                      <td><span className="badge ok">Implemented</span></td>
                      <td>{v2Experiments.length} TrustFL v2 runs + {validationExperiments.length} validation runs</td>
                      <td className="muted">Strongly defends scaling attacks; label-flipping gains vary across seeds and start rounds.</td>
                    </tr>
                    <tr>
                      <td><strong>Poisoning & Isolation Handling</strong></td>
                      <td><span className="badge warn">Partially Implemented</span></td>
                      <td>Label-flipping, noise, and scaling tested on simulated clients</td>
                      <td className="muted">Real-world adaptive/colluding Byzantine adversaries not yet evaluated.</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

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
                  Download live aggregated reports covering all federated experiments, differential privacy budgets, malicious client quarantines, and multi-threat alerts.
                </p>
                <div className="actions" style={{ marginTop: 12 }}>
                  <a className="btn primary" href="/api/reports/threat-intel?format=json" target="_blank" rel="noreferrer">Download JSON Report</a>
                  <a className="btn" href="/api/reports/threat-intel?format=html" target="_blank" rel="noreferrer">Download HTML Report</a>
                </div>
                <div className="result-box">
                  <strong>Database & DP Runtime</strong>
                  <div className="muted" style={{ marginTop: 6 }}>
                    Active Storage: <span className="mono">{overview?.storage?.engine}</span><br />
                    Container Stack: <span className="mono">mongodb + fl-server (TLS) + 3 fl-clients + fastapi + react/nginx</span><br />
                    Isolated DP Env:{" "}
                    <span className={`badge ${dpSummary?.environment?.dp_venv_present === true ? "ok" : "warn"}`}>
                      {dpSummary?.environment?.dp_venv_present === true ? "Available" : dpSummary?.environment?.dp_venv_present === false ? "Not Found" : "Unverified"}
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
                <PrivacyUtilityChart dpRuns={dpSummary?.dp_runs || []} nonDpRuns={dpSummary?.non_dp_runs || []} metricKey={dpMetric} />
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
                        <th>F1 (Attack)</th>
                        <th>Binary FPR</th>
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
                          <td>{r.dataset_display} ({r.partition})<br /><span className="muted">{r.defense}</span></td>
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
                        <tr><th>DP Run (ε)</th><th>Matched Non-DP Run</th><th>Δ Accuracy</th><th>Δ Precision</th><th>Δ Recall</th><th>Δ F1</th><th>Δ FPR</th></tr>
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
                <p className="muted"><strong>No strictly matched DP vs. non-DP pair exists yet.</strong> Future DP runs that record matching dataset, partition, defense, rounds, client count, seed, and attack configuration will appear automatically above.</p>
              )}
              {dpSummary?.reference_pairs?.length > 0 && (
                <>
                  <h3 style={{ marginTop: 12 }}>Same-Dataset Reference Comparisons (Not Strictly Matched)</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr><th>DP Run</th><th>Non-DP Reference</th><th>DP Acc / F1 / FPR</th><th>Non-DP Acc / F1 / FPR</th><th>Why Not Strictly Matched</th></tr>
                      </thead>
                      <tbody>
                        {dpSummary.reference_pairs.map((p) => (
                          <tr key={`${p.dp_run.experiment}-${p.non_dp_run.experiment}`}>
                            <td><div className="mono">{p.dp_run.experiment}</div><div className="muted mono" style={{ fontSize: 11 }}>{p.dp_run.partition}, ε={p.dp_run.dp_epsilon_rdp?.toFixed(2)}, {p.dp_run.source_file}</div></td>
                            <td><div className="mono">{p.non_dp_run.experiment}</div><div className="muted mono" style={{ fontSize: 11 }}>{p.non_dp_run.partition}, {p.non_dp_run.source_file}</div></td>
                            <td className="mono">{pct(p.dp_run.test_metrics?.accuracy)} / {pct(p.dp_run.test_metrics?.f1_score)} / {pct(p.dp_run.test_metrics?.fpr)}</td>
                            <td className="mono">{pct(p.non_dp_run.test_metrics?.accuracy)} / {pct(p.non_dp_run.test_metrics?.f1_score)} / {pct(p.non_dp_run.test_metrics?.fpr)}</td>
                            <td><span className="badge warn">Not matched</span><div className="muted" style={{ marginTop: 4 }}>{p.mismatch_reasons.join("; ")}</div></td>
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

        {/* ==================== REAL-TIME ALERTS ==================== */}
        {tab === "alerts" && (
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
              <h2 style={{ margin: 0 }}>Real-Time Alert Stream ({alerts.length})</h2>
              <div className="actions">
                <button className="btn primary" onClick={simulateAlert} disabled={alertActionLoading !== ""}>
                  {alertActionLoading === "simulate" ? "Generating..." : "Trigger Demo Alert"}
                </button>
                <button className="btn danger" onClick={clearAlerts} disabled={alertActionLoading !== ""}>
                  {alertActionLoading === "clear" ? "Clearing..." : "Clear All"}
                </button>
              </div>
            </div>

            {alertActionMessage && (
              <div className="result-box" style={{ marginBottom: 12, borderColor: alertActionMessage.toLowerCase().includes("failed") ? "#ef4444" : "#22c55e" }}>
                {alertActionMessage}
              </div>
            )}

            {alerts.length === 0 ? (
              <p className="muted">No alerts yet. Run a scan in Multi-Threat Scanner or click Trigger Demo Alert.</p>
            ) : (
              alerts.map((a) => {
                const isSim = String(a.source || "").toLowerCase().includes("sim") || String(a.title || "").toLowerCase().includes("demo");
                return (
                  <div key={a.alert_id} className={`alert-item ${a.severity} ${a.acknowledged ? "ack" : ""}`}>
                    <div>
                      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 4 }}>
                        <span className={`badge ${a.severity}`}>{a.severity}</span>
                        <span className="badge info">{a.category}</span>
                        {isSim && <span className="badge warn">Simulated</span>}
                        <strong>{a.title}</strong>
                      </div>
                      <div className="muted" style={{ color: "#cbd5e1" }}>{a.message}</div>
                      <div className="muted mono" style={{ marginTop: 4 }}>
                        {String(a.timestamp || "").slice(0, 19).replace("T", " ")} UTC | source={a.source}
                      </div>
                    </div>
                    {!a.acknowledged && (
                      <button className="btn" onClick={() => ackAlert(a.alert_id)} disabled={alertActionLoading !== ""}>
                        {alertActionLoading === `ack-${a.alert_id}` ? "Acknowledging..." : "Acknowledge"}
                      </button>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}
      </main>
    </div>
  );
}
