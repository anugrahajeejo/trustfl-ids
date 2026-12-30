"""Threat Intelligence Report generator (JSON and self-contained HTML)."""

from datetime import datetime, timezone
import html


def build_json_report(overview: dict, experiments: list[dict], multi_threat: dict, alerts: list[dict]) -> dict:
    isolated_events = [a for a in alerts if a.get("category") == "malicious_client"]
    live_threats = [a for a in alerts if a.get("category") in ("intrusion", "phishing", "malware")]
    return {
        "report_title": "TrustFL-IDS Threat Intelligence & Security Posture Report",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": overview.get("project_title"),
        "security_posture": overview.get("security_posture"),
        "storage_backend": overview.get("storage"),
        "summary_counts": {
            "total_experiments": len(experiments),
            "trustfl_tls_experiments": sum(1 for e in experiments if e.get("tls_enabled")),
            "dp_experiments": sum(1 for e in experiments if e.get("dp_enabled")),
            "total_alerts": len(alerts),
            "malicious_client_isolations": len(isolated_events),
            "live_threat_detections": len(live_threats),
        },
        "experiments": experiments,
        "multi_threat_detection": multi_threat,
        "recent_alerts": alerts[:30],
    }


def build_html_report(report: dict) -> str:
    sp = report.get("security_posture", {})
    counts = report.get("summary_counts", {})
    exp_rows = ""
    for e in report.get("experiments", []):
        m = e.get("test_metrics", {})
        exp_rows += f"""
        <tr>
          <td>{html.escape(str(e.get('experiment', '')))}</td>
          <td>{html.escape(str(e.get('dataset_display', e.get('dataset', ''))))}</td>
          <td>{html.escape(str(e.get('partition', '-')))}</td>
          <td>{html.escape(str(e.get('defense', '-')))}</td>
          <td>{'Yes' if e.get('dp_enabled') else 'No'}</td>
          <td>{'Yes' if e.get('tls_enabled') else 'No'}</td>
          <td>{(m.get('accuracy', 0)*100):.2f}%</td>
          <td>{(m.get('f1_score', 0)*100):.2f}%</td>
          <td>{html.escape(str(e.get('quarantined_clients', [])))}</td>
        </tr>"""

    alert_rows = ""
    for a in report.get("recent_alerts", [])[:20]:
        alert_rows += f"""
        <tr>
          <td>{html.escape(str(a.get('timestamp', ''))[:19])}</td>
          <td><strong>{html.escape(str(a.get('severity', '')).upper())}</strong></td>
          <td>{html.escape(str(a.get('category', '')))}</td>
          <td>{html.escape(str(a.get('title', '')))}</td>
          <td>{html.escape(str(a.get('message', '')))}</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(report.get('report_title', 'TrustFL-IDS Report'))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 32px; color: #0f172a; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .meta {{ color: #475569; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .card {{ background: white; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; }}
  .card .num {{ font-size: 24px; font-weight: 700; color: #0284c7; }}
  table {{ width: 100%; border-collapse: collapse; background: white; margin-top: 10px; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: white; }}
</style>
</head>
<body>
  <h1>{html.escape(report.get('report_title', ''))}</h1>
  <div class="meta">Generated: {html.escape(report.get('generated_at', ''))} | TLS Enabled: {'Yes' if sp.get('tls_cert_present') else 'No'} | DP Framework: Opacus (RDP) | Storage: {html.escape(str(report.get('storage_backend', {}).get('engine', 'local')))}</div>
  <div class="grid">
    <div class="card"><div>Total Experiments</div><div class="num">{counts.get('total_experiments', 0)}</div></div>
    <div class="card"><div>TLS-Encrypted Runs</div><div class="num">{counts.get('trustfl_tls_experiments', 0)}</div></div>
    <div class="card"><div>DP-Protected Runs</div><div class="num">{counts.get('dp_experiments', 0)}</div></div>
    <div class="card"><div>Total Security Alerts</div><div class="num">{counts.get('total_alerts', 0)}</div></div>
  </div>
  <h2>Federated Experiments & Security Validation</h2>
  <table>
    <thead><tr><th>Experiment</th><th>Dataset</th><th>Partition</th><th>Defense</th><th>DP</th><th>TLS</th><th>Accuracy</th><th>F1</th><th>Quarantined</th></tr></thead>
    <tbody>{exp_rows}</tbody>
  </table>
  <h2>Recent Security & Isolation Alerts</h2>
  <table>
    <thead><tr><th>Time (UTC)</th><th>Severity</th><th>Category</th><th>Title</th><th>Details</th></tr></thead>
    <tbody>{alert_rows or '<tr><td colspan="5">No alerts recorded yet.</td></tr>'}</tbody>
  </table>
</body>
</html>"""
