import React from "react";

export function BarComparisonChart({ items, metricKey = "f1_score", height = 220 }) {
  if (!items || items.length === 0) {
    return <p className="muted">No experiment data available.</p>;
  }
  const shown = items.slice(0, 12);
  const w = 680;
  const pad = { top: 18, right: 16, bottom: 72, left: 44 };
  const plotW = w - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const barW = Math.max(14, plotW / shown.length - 10);

  return (
    <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", height: "auto" }}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = pad.top + plotH * (1 - t);
        return (
          <g key={t}>
            <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#1e2f4a" strokeDasharray="3 3" />
            <text x={pad.left - 6} y={y + 4} fontSize="10" fill="#94a3b8" textAnchor="end">
              {Math.round(t * 100)}%
            </text>
          </g>
        );
      })}
      {shown.map((item, i) => {
        const val = Math.max(0, Math.min(1, item.test_metrics?.[metricKey] ?? 0));
        const x = pad.left + i * (plotW / shown.length) + 5;
        const bh = val * plotH;
        const y = pad.top + plotH - bh;
        const fill = item.tls_enabled ? "#38bdf8" : item.dp_enabled ? "#a78bfa" : "#22c55e";
        const shortLabel = item.experiment.replace(/_tls|_trust_isolate|_dp/g, "").slice(0, 16);
        return (
          <g key={item.experiment}>
            <rect x={x} y={y} width={barW} height={bh} rx="4" fill={fill} opacity="0.9">
              <title>{`${item.experiment}: ${(val * 100).toFixed(2)}%`}</title>
            </rect>
            <text x={x + barW / 2} y={y - 4} fontSize="9.5" fill="#e2e8f0" textAnchor="middle">
              {(val * 100).toFixed(0)}
            </text>
            <text
              x={x + barW / 2}
              y={pad.top + plotH + 12}
              fontSize="9"
              fill="#94a3b8"
              textAnchor="end"
              transform={`rotate(-32 ${x + barW / 2} ${pad.top + plotH + 12})`}
            >
              {shortLabel}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function TrustTrajectoryChart({ rounds }) {
  if (!rounds || rounds.length === 0) {
    return <p className="muted">Select a TrustFL v2 experiment to inspect trust trajectories.</p>;
  }
  const w = 640;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 36, left: 44 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;
  const colors = ["#22c55e", "#38bdf8", "#f87171"];

  const xFor = (idx) =>
    rounds.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / (rounds.length - 1)) * plotW;
  const yFor = (val) => pad.top + plotH * (1 - Math.max(0, Math.min(1, val)));

  const clientIds = [0, 1, 2];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = yFor(t);
        return (
          <g key={t}>
            <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#1e2f4a" strokeDasharray="3 3" />
            <text x={pad.left - 6} y={y + 4} fontSize="10" fill="#94a3b8" textAnchor="end">
              {t.toFixed(2)}
            </text>
          </g>
        );
      })}
      {/* Isolation threshold line */}
      <line x1={pad.left} x2={w - pad.right} y1={yFor(0.55)} y2={yFor(0.55)} stroke="#f59e0b" strokeDasharray="5 4" />
      <text x={w - pad.right} y={yFor(0.55) - 4} fontSize="9.5" fill="#fcd34d" textAnchor="end">
        isolation threshold (0.55)
      </text>

      {clientIds.map((cid) => {
        const pts = rounds.map((r, i) => {
          const c = (r.clients || []).find((x) => x.client_id === cid);
          return c ? `${xFor(i)},${yFor(c.raw_trust)}` : null;
        }).filter(Boolean);
        return (
          <g key={cid}>
            <polyline fill="none" stroke={colors[cid]} strokeWidth="2.5" points={pts.join(" ")} />
            {rounds.map((r, i) => {
              const c = (r.clients || []).find((x) => x.client_id === cid);
              if (!c) return null;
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
                  <title>{`Round ${r.round} | Client ${cid} | trust=${c.raw_trust.toFixed(3)} | weight=${c.weight.toFixed(2)}${c.isolated ? " [ISOLATED]" : ""}`}</title>
                </circle>
              );
            })}
          </g>
        );
      })}

      {rounds.map((r, i) => (
        <text key={r.round} x={xFor(i)} y={h - 14} fontSize="10" fill="#94a3b8" textAnchor="middle">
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

  // Optional non-DP reference horizontal dashed lines by dataset (only same-dataset runs)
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
    <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", height: "auto" }}>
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
        return (
          <g key={r.experiment}>
            <circle cx={x} cy={y} r="7" fill={col} stroke="#0f172a" strokeWidth="1.5">
              <title>{`${r.experiment}\nDataset: ${r.dataset_display} (${r.partition})\nε=${r.dp_epsilon_rdp.toFixed(3)}, δ=${r.dp_delta ?? "N/A"}\n${metricKey}=${(val * 100).toFixed(2)}%`}</title>
            </circle>
            <text x={x} y={y - 11} fontSize="9.5" fill="#e2e8f0" textAnchor="middle">
              {`${r.dataset_display.split("-")[0]} (${(val * 100).toFixed(1)}%)`}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function EpsilonCurveChart({ dpRuns = [], height = 220 }) {
  const withCurves = dpRuns.filter((r) => Array.isArray(r.epsilon_curve) && r.epsilon_curve.some((p) => typeof p.epsilon === "number"));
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
    <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", height: "auto" }}>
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
  );
}
