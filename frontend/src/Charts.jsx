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
