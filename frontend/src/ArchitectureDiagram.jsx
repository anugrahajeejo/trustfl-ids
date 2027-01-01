import React, { useState } from "react";

const STAGES = [
  {
    id: "sources",
    step: "01",
    title: "Data Sources",
    sub: "3 IDS + 3 Phishing",
    color: "#38bdf8",
    status: "Implemented",
    summary:
      "Public network intrusion benchmarks (NSL-KDD, CIC-IDS2017, UNSW-NB15) are processed separately from phishing URL datasets (PhiUSIIL, Kaggle, Common Crawl + Tranco) and the synthetic malware demo baseline.",
    artifacts: [
      "data/raw/KDDTrain+.txt, KDDTest+.txt",
      "data/cicids2017/processed/*.npz (69 feat)",
      "data/unsw_nb15/processed/*.npz (194 feat)",
      "data/phishing/PhiUSIIL, malicious_phish.csv, cc_tranco_legit.csv",
    ],
    limitation:
      "Multiclass CIC-IDS2017 source CSV (cicids2017_sampled_v1.csv, 78 features) is missing on disk; Common Crawl + Tranco is legitimate-only (0 phishing).",
  },
  {
    id: "prep",
    step: "02",
    title: "Preprocessing & Splits",
    sub: "OHE, Scaling, Partitions",
    color: "#0ea5e9",
    status: "Implemented",
    summary:
      "StandardScaler and OneHotEncoder fit on training data only for NSL-KDD and UNSW-NB15 binary pipelines; IID and Non-IID client partitions plus held-out server validation splits isolate trust scoring from final testing.",
    artifacts: [
      "src/data_preprocessing.py",
      "src/cicids2017_preprocessing.py",
      "src/unsw_preprocessing.py",
      "src/multi_threat/url_features.py (v2_scheme_free)",
    ],
    limitation:
      "UNSW-NB15 contains duplicate/overlapping feature vectors (10.37% test-vs-train overlap); legacy multiclass CIC-IDS2017 fit median imputation pre-split.",
  },
  {
    id: "clients",
    step: "03",
    title: "Simulated Clients",
    sub: "3 Flower Nodes · PyTorch",
    color: "#22c55e",
    status: "Implemented",
    summary:
      "Three simulated organizational clients train local PyTorch MLP models on their assigned IID or Non-IID partitions. Attack runs inject label-flipping, noise poisoning, or weight scaling into a designated malicious client.",
    artifacts: [
      "src/trustfl_client.py",
      "src/model.py",
      "src/run_trustfl_experiment.py",
    ],
    limitation:
      "Clients run locally/simulated in processes or Docker Compose rather than geographically distributed real networks.",
  },
  {
    id: "dp",
    step: "04",
    title: "Differential Privacy",
    sub: "Opacus · RDP (ε, δ)",
    color: "#a78bfa",
    status: "Partially Implemented",
    summary:
      "Optional Opacus gradient clipping and Gaussian noise with Rényi DP (RDP) accounting run in an isolated DP virtual environment (`trustfl-ids-dp-venv`) to preserve the main runtime.",
    artifacts: [
      "src/secure_fl_config.py",
      "results/trustfl/*_dp_*.json (3 saved DP runs)",
    ],
    limitation:
      "Older saved DP JSONs omit noise_multiplier, max_grad_norm, and explicit accountant string; no strictly matched DP vs. non-DP pair exists yet.",
  },
  {
    id: "tls",
    step: "05",
    title: "TLS Transport",
    sub: "gRPC · TLS 1.2 / 1.3",
    color: "#14b8a6",
    status: "Implemented",
    summary:
      "Flower server-client gRPC channels are encrypted using generated CA and server RSA certificates with subject alternative names (SANs), verified live via /api/security/tls.",
    artifacts: [
      "src/generate_tls_certs.py",
      "certs/ca.crt, certs/server.crt",
      "backend/main.py (/api/security/tls)",
    ],
    limitation:
      "Self-signed local CA certificates are suitable for prototype/lab demos, not production PKI.",
  },
  {
    id: "trust",
    step: "06",
    title: "Trust Aggregation",
    sub: "F1+Recall · EMA · Isolate",
    color: "#f59e0b",
    status: "Partially Implemented",
    summary:
      "The FL server evaluates each client update on a held-out server validation subset using F1 and recall, applies EMA smoothing, and aggregates via FedAvg, trust weighting, or trust isolation (threshold 0.55).",
    artifacts: [
      "src/trustfl_server.py",
      "results/trustfl/*.json (20 TrustFL v2 runs)",
      "results/trustfl/validation/ (46 validation runs)",
    ],
    limitation:
      "Trust isolation prevents catastrophic scaling-attack collapse, while label-flipping detection benefits vary across seeds and attack start rounds.",
  },
  {
    id: "detect",
    step: "07",
    title: "Threat Detection",
    sub: "IDS · Phishing · Malware",
    color: "#f43f5e",
    status: "Partially Implemented",
    summary:
      "Global federated binary IDS models run alongside centralized multiclass IDS MLPs (5/6/10 classes), a real-dataset source-balanced phishing Random Forest (t=0.60 provisional), and a synthetic malware telemetry demo RF.",
    artifacts: [
      "backend/inference.py",
      "src/multi_threat/train_multiclass_ids.py",
      "src/multi_threat/phishing_detector.py",
      "src/multi_threat/malware_detector.py",
    ],
    limitation:
      "Malware telemetry uses synthetic demo data (100% is not real-world performance). Phishing URL model still shows www./deep-path shortcut bias.",
  },
  {
    id: "dash",
    step: "08",
    title: "API & Dashboards",
    sub: "FastAPI · React · Streamlit",
    color: "#6366f1",
    status: "Partially Implemented",
    summary:
      "FastAPI serves unified experiment metrics, live multi-threat inference, WebSocket real-time alerts, TLS inspection, and JSON/HTML threat reports to both React and Streamlit dashboards from a single source of truth.",
    artifacts: [
      "backend/main.py, backend/storage.py, backend/reports.py",
      "frontend/src/App.jsx, frontend/src/Charts.jsx",
      "dashboard.py (Streamlit)",
    ],
    limitation:
      "Local JSON fallback store is active when MONGO_URI is unset; production Docker + MongoDB deployment verification remains.",
  },
];

const FLOW_ORDER = [
  ["sources", "prep", "clients", "dp"],
  ["tls", "trust", "detect", "dash"],
];

export function ArchitectureDiagram({ compact = false, onOpenFull }) {
  const [selectedId, setSelectedId] = useState("trust");
  const active = STAGES.find((s) => s.id === selectedId) || STAGES[0];

  const boxW = 195;
  const boxH = compact ? 64 : 74;
  const gapX = 36;
  const gapY = compact ? 28 : 44;
  const padX = 16;
  const padY = 14;
  const svgW = padX * 2 + boxW * 4 + gapX * 3;
  const svgH = padY * 2 + boxH * 2 + gapY;

  const posFor = (row, col) => ({
    x: padX + col * (boxW + gapX),
    y: padY + row * (boxH + gapY),
  });

  const stageById = Object.fromEntries(STAGES.map((s) => [s.id, s]));

  return (
    <div>
      <div style={{ overflowX: "auto" }}>
        <svg viewBox={`0 0 ${svgW} ${svgH}`} style={{ width: "100%", minWidth: 680, maxHeight: compact ? 210 : 260, height: "auto", display: "block" }}>
          <defs>
            <marker id="arch-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M0,1 L7,4 L0,7 Z" fill="#475569" />
            </marker>
          </defs>

          {/* Horizontal connectors row 0 */}
          {[0, 1, 2].map((c) => {
            const p1 = posFor(0, c);
            const p2 = posFor(0, c + 1);
            return (
              <line
                key={`r0-${c}`}
                x1={p1.x + boxW}
                y1={p1.y + boxH / 2}
                x2={p2.x - 2}
                y2={p2.y + boxH / 2}
                stroke="#475569"
                strokeWidth="2"
                markerEnd="url(#arch-arrow)"
              />
            );
          })}

          {/* Wrap connector row 0 col 3 -> row 1 col 0 */}
          {(() => {
            const from = posFor(0, 3);
            const to = posFor(1, 0);
            const midY = from.y + boxH + gapY / 2;
            return (
              <path
                d={`M ${from.x + boxW / 2} ${from.y + boxH} L ${from.x + boxW / 2} ${midY} L ${to.x + boxW / 2} ${midY} L ${to.x + boxW / 2} ${to.y - 2}`}
                fill="none"
                stroke="#475569"
                strokeWidth="2"
                strokeDasharray="5 4"
                markerEnd="url(#arch-arrow)"
              />
            );
          })()}

          {/* Horizontal connectors row 1 */}
          {[0, 1, 2].map((c) => {
            const p1 = posFor(1, c);
            const p2 = posFor(1, c + 1);
            return (
              <line
                key={`r1-${c}`}
                x1={p1.x + boxW}
                y1={p1.y + boxH / 2}
                x2={p2.x - 2}
                y2={p2.y + boxH / 2}
                stroke="#475569"
                strokeWidth="2"
                markerEnd="url(#arch-arrow)"
              />
            );
          })}

          {/* Stage boxes */}
          {FLOW_ORDER.map((rowIds, r) =>
            rowIds.map((id, c) => {
              const st = stageById[id];
              const { x, y } = posFor(r, c);
              const isSel = !compact && selectedId === id;
              return (
                <g
                  key={id}
                  style={{ cursor: compact ? "default" : "pointer" }}
                  onClick={() => !compact && setSelectedId(id)}
                >
                  <rect
                    x={x}
                    y={y}
                    width={boxW}
                    height={boxH}
                    rx="10"
                    fill={isSel ? "#172542" : "#0f192d"}
                    stroke={isSel ? st.color : "#233554"}
                    strokeWidth={isSel ? "2.4" : "1.2"}
                  />
                  <rect x={x} y={y} width="5" height={boxH} rx="2" fill={st.color} />
                  <text x={x + 14} y={y + 20} fontSize="10" fill={st.color} fontWeight="700">
                    {`STAGE ${st.step}`}
                  </text>
                  <text x={x + 14} y={y + 39} fontSize="12.5" fill="#f1f5f9" fontWeight="700">
                    {st.title}
                  </text>
                  <text x={x + 14} y={y + 56} fontSize="10.5" fill="#94a3b8">
                    {st.sub}
                  </text>
                </g>
              );
            })
          )}
        </svg>
      </div>

      {compact ? (
        onOpenFull && (
          <div style={{ marginTop: 10 }}>
            <button className="btn" onClick={onOpenFull}>
              Open Interactive Architecture View
            </button>
          </div>
        )
      ) : (
        <div className="result-box" style={{ marginTop: 14, borderLeft: `4px solid ${active.color}` }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
            <strong style={{ fontSize: 15 }}>
              Stage {active.step}: {active.title}
            </strong>
            <span className={`badge ${active.status === "Implemented" ? "ok" : "warn"}`}>
              {active.status}
            </span>
          </div>
          <p className="muted" style={{ color: "#cbd5e1", marginTop: 0 }}>{active.summary}</p>
          <div className="grid-2" style={{ marginTop: 10 }}>
            <div>
              <strong style={{ fontSize: 12, color: "var(--muted)", textTransform: "uppercase" }}>Actual Project Files</strong>
              <ul className="muted mono" style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                {active.artifacts.map((a) => (
                  <li key={a}>{a}</li>
                ))}
              </ul>
            </div>
            <div>
              <strong style={{ fontSize: 12, color: "var(--muted)", textTransform: "uppercase" }}>Known Limitation</strong>
              <p className="muted" style={{ margin: "6px 0 0", color: "#fcd34d" }}>{active.limitation}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
