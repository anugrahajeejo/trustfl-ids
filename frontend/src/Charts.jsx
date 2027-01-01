import React from "react";

export const EXPERIMENT_TYPE_STYLES = {
  trust_dp: { label: "TrustFL + TLS + DP", color: "#a78bfa" },
  trust_tls: { label: "TrustFL + TLS", color: "#38bdf8" },
  trust_plain: { label: "TrustFL (No TLS/DP)", color: "#14b8a6" },
  fedavg_attack: { label: "FedAvg (Under Attack)", color: "#f59e0b" },
  fedavg_collapse: { label: "FedAvg Collapse (≤5% F1)", color: "#ef4444" },
  fedavg_clean: { label: "FedAvg (Clean / Baseline)", color: "#22c55e" },
  centralized: { label: "Centralized Baseline", color: "#64748b" },
};

export function classifyExperimentType(item) {
  const def = String(item?.defense || "").toLowerCase();
  const id = String(item?.experiment || "").toLowerCase();
  const f1 = item?.test_metrics?.f1_score;
  const isAttack =
    Boolean(item?.attack) ||
    id.includes("scaling") ||
    id.includes("label_flip") ||
    id.includes("poison") ||
    id.includes("noise");

  if (def === "centralized") return "centralized";
  if (def.includes("trust")) {
    if (item?.dp_enabled) return "trust_dp";
    if (item?.tls_enabled) return "trust_tls";
    return "trust_plain";
  }
  if (isAttack) {
    if (typeof f1 === "number" && Number.isFinite(f1) && f1 <= 0.05) {
      return "fedavg_collapse";
    }
    return "fedavg_attack";
  }
  return "fedavg_clean";
}

export function formatExperimentName(item) {
  const id = String(item?.experiment || "Unnamed run");
  const ds = String(item?.dataset_display || item?.dataset || "").toUpperCase();
  const def = String(item?.defense || "").toLowerCase();
  const part = String(item?.partition || "").toLowerCase() === "non_iid" ? "Non-IID" : "IID";

  const tags = [];
  if (def === "centralized") tags.push(id.includes("rf") ? "Centralized RF" : "Centralized MLP");
  else if (def === "trust_isolate") tags.push("TrustFL Isolate");
  else if (def === "trust_weight") tags.push("TrustFL Weight");
  else if (def === "fedavg_poisoned") tags.push("FedAvg (Poisoned)");
  else if (def === "fedavg_threshold") tags.push("FedAvg (Threshold)");
  else if (def === "fedavg") tags.push("FedAvg");
  else if (def) tags.push(def.replaceAll("_", " "));

  if (id.includes("scaling")) tags.push("Scaling Attack");
  else if (id.includes("label_flip")) tags.push("Label Flip");
  else if (id.includes("noise")) tags.push("Noise Attack");
  else if (id.includes("poison")) tags.push("Poisoned");
  else if (id.includes("clean")) tags.push("Clean");

  const clientMatch = id.match(/client(\d+)/);
  if (clientMatch) tags.push(`C${clientMatch[1]}`);

  if (item?.dp_enabled) tags.push("DP");
  if (item?.tls_enabled) tags.push("TLS");

  const roundMatch = id.match(/(\d+)r\b/);
  if (roundMatch) tags.push(`${roundMatch[1]}r`);
  else if (item?.rounds) tags.push(`${item.rounds}r`);

  tags.push(part);
  return tags.length > 0 ? tags.join(" · ") : `${ds}: ${id}`;
}

export function BarComparisonChart({ items, metricKey = "f1_score", metricLabel = "F1-Score (Attack)" }) {
  if (!items || items.length === 0) {
    return <p className="muted">No experiments match the selected dataset and experiment-type filters.</p>;
  }

  // Group strictly by canonical dataset key so datasets are always visually separated
  const groupOrder = ["cicids2017", "nslkdd", "unsw_nb15"];
  const groupsMap = new Map();
  for (const item of items) {
    const key = String(item.dataset || "other").toLowerCase();
    const display = item.dataset_display || item.dataset || "Other";
    if (!groupsMap.has(key)) {
      groupsMap.set(key, { key, display, rows: [] });
    }
    groupsMap.get(key).rows.push(item);
  }
  const groups = Array.from(groupsMap.values()).sort((a, b) => {
    const ai = groupOrder.indexOf(a.key);
    const bi = groupOrder.indexOf(b.key);
    return (ai === -1 ? 99 : ai) - (bi === -1 ? 99 : bi);
  });

  // Sort inside each dataset: TrustFL -> FedAvg -> Centralized, then highest F1 first
  const presentTypes = new Set();
  for (const g of groups) {
    g.rows.sort((a, b) => {
      const av = typeof a.test_metrics?.[metricKey] === "number" ? a.test_metrics[metricKey] : -1;
      const bv = typeof b.test_metrics?.[metricKey] === "number" ? b.test_metrics[metricKey] : -1;
      return bv - av;
    });
    for (const r of g.rows) presentTypes.add(classifyExperimentType(r));
  }

  return (
    <div>
      <div className="legend-row" style={{ marginBottom: 12 }}>
        {Array.from(presentTypes).map((tk) => {
          const st = EXPERIMENT_TYPE_STYLES[tk];
          return (
            <span key={tk} className="legend-chip">
              <span className="legend-swatch" style={{ background: st.color }} />
              {st.label}
            </span>
          );
        })}
        <span className="legend-chip">
          <span className="legend-swatch missing" />
          Missing / N/A (not plotted as 0%)
        </span>
      </div>

      <div className="grouped-bars-scroll">
        {groups.map((group) => (
          <div key={group.key} className="bar-group">
            <div className="bar-group-header">
              <strong>{group.display}</strong>
              <span className="muted">
                {group.rows.length} {group.rows.length === 1 ? "experiment" : "experiments"} · Binary (pos=Attack) · {metricLabel}
              </span>
            </div>

            {group.rows.map((item) => {
              const raw = item.test_metrics?.[metricKey];
              const isValid = typeof raw === "number" && Number.isFinite(raw);
              const clamped = isValid ? Math.max(0, Math.min(1, raw)) : null;
              const typeKey = classifyExperimentType(item);
              const typeStyle = EXPERIMENT_TYPE_STYLES[typeKey];
              const label = formatExperimentName(item);
              const cm = item.test_metrics?.confusion_matrix;
              const cmStr = Array.isArray(cm) ? `CM=${JSON.stringify(cm)}` : "CM unavailable";
              const isMeasuredZero = isValid && clamped === 0;
              const isMeasuredNearZero = isValid && clamped > 0 && clamped <= 0.01;
              const tooltip = isValid
                ? `${item.experiment}\n${group.display} | ${typeStyle.label}\n${metricLabel}: ${(raw * 100).toFixed(2)}%${isMeasuredZero || isMeasuredNearZero ? " (genuinely measured collapse)" : ""}\n${cmStr}`
                : `${item.experiment}\n${group.display} | ${metricLabel}: Not available (missing metric)`;

              return (
                <div key={item.source_file || item.experiment} className="bar-row" title={tooltip}>
                  <div className="bar-row-label">
                    <span className="bar-row-title">{label}</span>
                    <span className="muted mono bar-row-id">{item.experiment}</span>
                  </div>

                  <div className="bar-track">
                    {isValid ? (
                      <>
                        <div
                          className="bar-fill"
                          style={{
                            width: isMeasuredZero ? "3px" : `${Math.max(clamped * 100, 0.8)}%`,
                            background: typeStyle.color,
                          }}
                        />
                      </>
                    ) : (
                      <div className="bar-missing-line" />
                    )}
                  </div>

                  <div className="bar-row-value mono">
                    {isValid ? (
                      <span style={{ color: isMeasuredZero || isMeasuredNearZero ? "#fca5a5" : "var(--text)" }}>
                        {(raw * 100).toFixed(1)}%
                        {(isMeasuredZero || isMeasuredNearZero) && (
                          <span className="bar-note"> measured</span>
                        )}
                      </span>
                    ) : (
                      <span className="muted">N/A</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

export function TrustTrajectoryChart({ rounds }) {
  if (!rounds || rounds.length === 0) {
    return <p className="muted">Select a TrustFL v2 experiment to inspect trust trajectories.</p>;
  }
  const w = 680;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 36, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;
  const colors = ["#22c55e", "#38bdf8", "#f87171"];

  const xFor = (idx) =>
    rounds.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / (rounds.length - 1)) * plotW;
  const yFor = (val) => pad.top + plotH * (1 - Math.max(0, Math.min(1, val)));

  const clientIds = [0, 1, 2];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", maxHeight: 280, height: "auto", display: "block" }}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = yFor(t);
        return (
          <g key={t}>
            <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#1e2f4a" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} fontSize="10" fill="#94a3b8" textAnchor="end">
              {t.toFixed(2)}
            </text>
          </g>
        );
      })}
      {/* Isolation threshold line */}
      <line x1={pad.left} x2={w - pad.right} y1={yFor(0.55)} y2={yFor(0.55)} stroke="#f59e0b" strokeDasharray="5 4" />
      <text x={w - pad.right} y={yFor(0.55) - 5} fontSize="9.5" fill="#fcd34d" textAnchor="end">
        isolation threshold (0.55)
      </text>

      {clientIds.map((cid) => {
        const pts = rounds
          .map((r, i) => {
            const c = (r.clients || []).find((x) => x.client_id === cid);
            return c && typeof c.raw_trust === "number" ? `${xFor(i)},${yFor(c.raw_trust)}` : null;
          })
          .filter(Boolean);
        return (
          <g key={cid}>
            <polyline fill="none" stroke={colors[cid]} strokeWidth="2.5" points={pts.join(" ")} />
            {rounds.map((r, i) => {
              const c = (r.clients || []).find((x) => x.client_id === cid);
              if (!c || typeof c.raw_trust !== "number") return null;
              return (
                <circle
                  key={`${cid}-${r.round}`}
                  cx={xFor(i)}
                  cy={yFor(c.raw_trust)}
                  r={c.isolated ? 5.5 : 3.5}
                  fill={c.isolated ? "#ef4444" : colors[cid]}
                  stroke={c.isolated ? "#fff" : "none"}
                  strokeWidth={c.isolated ? 1.5 : 0}
                >
                  <title>{`Round ${r.round} | Client ${cid} | trust=${c.raw_trust.toFixed(3)} | weight=${typeof c.weight === "number" ? c.weight.toFixed(2) : "N/A"}${c.isolated ? " [ISOLATED]" : ""}`}</title>
                </circle>
              );
            })}
          </g>
        );
      })}

      {rounds.map((r, i) => (
        <text key={r.round} x={xFor(i)} y={h - 12} fontSize="10" fill="#94a3b8" textAnchor="middle">
          R{r.round}
        </text>
      ))}
    </svg>
  );
}

export function PrivacyUtilityChart({ dpRuns = [], nonDpRuns = [], metricKey = "f1_score", height = 240 }) {
  const validDp = dpRuns.filter(
    (r) => typeof r.dp_epsilon_rdp === "number" && typeof r.test_metrics?.[metricKey] === "number"
  );
  if (validDp.length === 0) {
    return <p className="muted">No DP experiments with recorded epsilon (ε) and {metricKey} are available yet.</p>;
  }

  const w = 660;
  const pad = { top: 20, right: 24, bottom: 44, left: 50 };
  const plotW = w - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxEps = Math.max(1, ...validDp.map((r) => r.dp_epsilon_rdp)) * 1.15;
  const xFor = (eps) => pad.left + (Math.max(0, eps) / maxEps) * plotW;
  const yFor = (val) => pad.top + plotH * (1 - Math.max(0, Math.min(1, val)));

  const dsColor = (ds) => {
    const k = String(ds || "").toLowerCase();
    if (k.includes("nsl")) return "#38bdf8";
    if (k.includes("cic")) return "#22c55e";
    if (k.includes("unsw")) return "#a78bfa";
    return "#f59e0b";
  };

  const datasetsPresent = Array.from(new Set(validDp.map((r) => r.dataset)));
  const refs = datasetsPresent
    .map((ds) => {
      const candidates = nonDpRuns.filter(
        (n) => n.dataset === ds && typeof n.test_metrics?.[metricKey] === "number" && n.group === "trustfl_v2"
      );
      if (!candidates.length) return null;
      return { ds, label: candidates[0].dataset_display, val: candidates[0].test_metrics[metricKey], exp: candidates[0].experiment };
    })
    .filter(Boolean);

  return (
    <div>
      <div className="legend-row" style={{ marginBottom: 8 }}>
        <span className="legend-chip"><span className="legend-swatch" style={{ background: "#38bdf8" }} />NSL-KDD</span>
        <span className="legend-chip"><span className="legend-swatch" style={{ background: "#22c55e" }} />CIC-IDS2017</span>
        <span className="legend-chip"><span className="legend-swatch" style={{ background: "#a78bfa" }} />UNSW-NB15</span>
        <span className="legend-chip"><span className="legend-swatch missing" />Dashed: non-DP ref (not matched)</span>
      </div>
      <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", maxHeight: 280, height: "auto", display: "block" }}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = yFor(t);
        return (
          <g key={t}>
            <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#1e2f4a" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} fontSize="10" fill="#94a3b8" textAnchor="end">
              {Math.round(t * 100)}%
            </text>
          </g>
        );
      })}
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const eps = t * maxEps;
        const x = xFor(eps);
        return (
          <g key={`x-${t}`}>
            <line x1={x} x2={x} y1={pad.top} y2={pad.top + plotH} stroke="#1e2f4a" strokeDasharray="3 3" />
            <text x={x} y={pad.top + plotH + 16} fontSize="10" fill="#94a3b8" textAnchor="middle">
              ε={eps.toFixed(1)}
            </text>
          </g>
        );
      })}
      <text x={pad.left + plotW / 2} y={height - 6} fontSize="10.5" fill="#cbd5e1" textAnchor="middle">
        Privacy Budget (RDP ε) — left is stronger privacy
      </text>

      {refs.map((ref) => (
        <g key={`ref-${ref.ds}`}>
          <line
            x1={pad.left}
            x2={w - pad.right}
            y1={yFor(ref.val)}
            y2={yFor(ref.val)}
            stroke={dsColor(ref.ds)}
            strokeWidth="1"
            strokeDasharray="5 5"
            opacity="0.45"
          >
            <title>{`Non-DP reference (${ref.exp}): ${(ref.val * 100).toFixed(2)}% (not strictly matched)`}</title>
          </line>
        </g>
      ))}

      {validDp.map((r) => {
        const val = r.test_metrics[metricKey];
        const x = xFor(r.dp_epsilon_rdp);
        const y = yFor(val);
        const col = dsColor(r.dataset);
        const dsLow = String(r.dataset || "").toLowerCase();
        const labelDy = dsLow.includes("nsl") ? 19 : -11;
        return (
          <g key={r.experiment}>
            <circle cx={x} cy={y} r="7" fill={col} stroke="#0f172a" strokeWidth="1.5">
              <title>{`${r.experiment}\nDataset: ${r.dataset_display} (${r.partition})\nε=${r.dp_epsilon_rdp.toFixed(3)}, δ=${r.dp_delta ?? "N/A"}\n${metricKey}=${(val * 100).toFixed(2)}%`}</title>
            </circle>
            <text x={x} y={y + labelDy} fontSize="9.5" fill="#e2e8f0" textAnchor="middle">
              {`${r.dataset_display.split("-")[0]} (${(val * 100).toFixed(1)}%)`}
            </text>
          </g>
        );
      })}
      </svg>
    </div>
  );
}

export function EpsilonCurveChart({ dpRuns = [], height = 220 }) {
  const withCurves = dpRuns.filter(
    (r) => Array.isArray(r.epsilon_curve) && r.epsilon_curve.some((p) => typeof p.epsilon === "number")
  );
  if (withCurves.length === 0) {
    return <p className="muted">No per-round epsilon curves recorded yet.</p>;
  }

  const w = 660;
  const pad = { top: 18, right: 24, bottom: 38, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxRounds = Math.max(1, ...withCurves.map((r) => r.epsilon_curve.length));
  const maxEps = Math.max(1, ...withCurves.flatMap((r) => r.epsilon_curve.map((p) => p.epsilon || 0))) * 1.12;
  const colors = ["#38bdf8", "#22c55e", "#a78bfa", "#f59e0b", "#f87171"];

  const xFor = (idx) => (maxRounds === 1 ? pad.left + plotW / 2 : pad.left + (idx / (maxRounds - 1)) * plotW);
  const yFor = (eps) => pad.top + plotH * (1 - Math.max(0, eps) / maxEps);

  return (
    <div>
      <div className="legend-row" style={{ marginBottom: 8 }}>
        {withCurves.map((r, ri) => (
          <span key={r.experiment} className="legend-chip">
            <span className="legend-swatch" style={{ background: colors[ri % colors.length] }} />
            {r.dataset_display} ({r.partition})
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", maxHeight: 260, height: "auto", display: "block" }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const eps = t * maxEps;
          const y = yFor(eps);
          return (
            <g key={t}>
              <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#1e2f4a" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} fontSize="10" fill="#94a3b8" textAnchor="end">
                {eps.toFixed(1)}
              </text>
            </g>
          );
        })}
        {withCurves.map((r, ri) => {
          const col = colors[ri % colors.length];
          const pts = r.epsilon_curve
            .filter((p) => typeof p.epsilon === "number")
            .map((p, idx) => `${xFor(idx)},${yFor(p.epsilon)}`)
            .join(" ");
          return (
            <g key={r.experiment}>
              <polyline fill="none" stroke={col} strokeWidth="2.5" points={pts} />
              {r.epsilon_curve.map((p, idx) =>
                typeof p.epsilon === "number" ? (
                  <circle key={`${r.experiment}-${p.round}`} cx={xFor(idx)} cy={yFor(p.epsilon)} r="3.5" fill={col}>
                    <title>{`${r.experiment} | R${p.round} | ε=${p.epsilon.toFixed(3)}`}</title>
                  </circle>
                ) : null
              )}
            </g>
          );
        })}
        {Array.from({ length: maxRounds }, (_, idx) => (
          <text key={idx} x={xFor(idx)} y={height - 12} fontSize="10" fill="#94a3b8" textAnchor="middle">
            R{idx + 1}
          </text>
        ))}
      </svg>
    </div>
  );
}
