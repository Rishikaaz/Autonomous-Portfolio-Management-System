"""Self-contained interactive HTML dashboard generator (zero external dependencies)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import numpy as np

from src.models.domain import RiskTier
from src.simulation.engine import SimulationResult


_TIER_COLORS = {
    RiskTier.CONSERVATIVE: "#2563eb",
    RiskTier.MODERATE: "#16a34a",
    RiskTier.GROWTH: "#d97706",
    RiskTier.AGGRESSIVE: "#dc2626",
}


def _build_tier_svg(result: SimulationResult) -> str:
    """Build an inline SVG chart of normalized NAV (base=100) per risk tier."""
    width, height = 860, 260
    pad_l, pad_r, pad_t, pad_b = 54, 20, 20, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    tier_series: Dict[RiskTier, np.ndarray] = {}
    for tier in RiskTier:
        accs = [s for s in result.account_summaries if s.risk_tier == tier]
        if not accs:
            continue
        normed = [np.array(s.nav_history) / s.initial_aum * 100.0 for s in accs]
        tier_series[tier] = np.mean(normed, axis=0)

    all_vals = np.concatenate(list(tier_series.values()))
    y_min = float(np.floor(np.min(all_vals) / 5.0) * 5.0)
    y_max = float(np.ceil(np.max(all_vals) / 5.0) * 5.0)
    if y_max <= y_min:
        y_max = y_min + 10.0

    n_pts = len(next(iter(tier_series.values())))

    def sx(idx: int) -> float:
        return pad_l + (idx / max(n_pts - 1, 1)) * plot_w

    def sy(val: float) -> float:
        return pad_t + (1.0 - (val - y_min) / (y_max - y_min)) * plot_h

    lines: List[str] = []
    # Grid lines
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        val = y_min + frac * (y_max - y_min)
        y = sy(val)
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{val:.0f}</text>'
        )

    # Polylines (sample every 2nd day for compact SVG)
    for tier, arr in tier_series.items():
        pts = " ".join(f"{sx(i):.1f},{sy(float(arr[i])):.1f}" for i in range(0, n_pts, 2))
        color = _TIER_COLORS[tier]
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts}"/>'
        )

    # X-axis labels
    for d in [0, 126, 252, 378, 504]:
        if d < n_pts:
            lines.append(
                f'<text x="{sx(d):.1f}" y="{height - 8}" text-anchor="middle" '
                f'font-size="11" fill="#64748b">Day {d}</text>'
            )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'style="background:#fff;border-radius:8px;border:1px solid #e2e8f0;">'
        + "".join(lines)
        + "</svg>"
    )


def generate_html_dashboard(result: SimulationResult, output_path: Path) -> Path:
    """Write a self-contained HTML report for the simulation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    svg_chart = _build_tier_svg(result)

    tier_rows = []
    for tier in RiskTier:
        accs = [s for s in result.account_summaries if s.risk_tier == tier]
        if not accs:
            continue
        color = _TIER_COLORS[tier]
        tier_rows.append(
            f"<tr>"
            f"<td><span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{color};margin-right:6px;'></span>{tier.value}</td>"
            f"<td>{len(accs)}</td>"
            f"<td>{np.mean([s.annualized_return for s in accs])*100:.2f}%</td>"
            f"<td>{np.mean([s.annualized_vol for s in accs])*100:.2f}%</td>"
            f"<td>{np.mean([s.sharpe_ratio for s in accs]):.2f}</td>"
            f"<td>{np.mean([s.max_drawdown for s in accs])*100:.2f}%</td>"
            f"<td>{sum(s.invariant_breaches for s in accs)}</td>"
            f"</tr>"
        )

    client_rows = []
    for s in result.account_summaries:
        client_rows.append(
            f"<tr>"
            f"<td>{s.client_id}</td>"
            f"<td>{s.risk_tier.value}</td>"
            f"<td>${s.initial_aum:,.0f}</td>"
            f"<td>${s.final_nav:,.0f}</td>"
            f"<td>{s.annualized_return*100:.2f}%</td>"
            f"<td>{s.sharpe_ratio:.2f}</td>"
            f"<td>{s.max_drawdown*100:.2f}%</td>"
            f"<td>{s.trades_executed}</td>"
            f"<td>{s.orders_clipped}</td>"
            f"<td>{s.orders_rejected}</td>"
            f"<td style='color:#16a34a;font-weight:600;'>{s.invariant_breaches}</td>"
            f"</tr>"
        )

    audit_rows = []
    for ev in result.audit_sample[:25]:
        audit_rows.append(
            f"<tr><td>{ev.day}</td><td>{ev.client_id}</td><td>{ev.ticker or '-'}</td>"
            f"<td>{ev.action.value}</td><td><code>{ev.rule_code}</code></td><td>{ev.details}</td></tr>"
        )

    breach_badge = (
        "<span style='color:#16a34a;'>0 BREACHES (PASS)</span>"
        if result.total_invariant_breaches == 0
        else f"<span style='color:#dc2626;'>{result.total_invariant_breaches} BREACHES</span>"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Autonomous Portfolio Management System — Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .sub {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .card .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
</style>
</head>
<body>
<div class="container">
  <h1>Autonomous Portfolio Management System</h1>
  <div class="sub">Multi-Agent Simulation: {result.n_clients} Client Accounts &times; {result.n_days} Trading Days ({result.total_account_days:,} Account-Days)</div>

  <div class="grid">
    <div class="card"><div class="lbl">Compliance Invariants</div><div class="val">{breach_badge}</div></div>
    <div class="card"><div class="lbl">Mean Sharpe / Sortino</div><div class="val">{result.mean_sharpe:.2f} / {result.mean_sortino:.2f}</div></div>
    <div class="card"><div class="lbl">Mean Max Drawdown</div><div class="val">{result.mean_max_drawdown*100:.2f}%</div></div>
    <div class="card"><div class="lbl">Throughput / p95 Latency</div><div class="val">{result.account_days_per_sec:,.0f}/s ({result.cycle_latency_p95_ms:.1f}ms)</div></div>
  </div>

  <div class="panel">
    <h3 style="margin-top:0;">Normalized NAV Trajectory by Risk Tier (Base = 100)</h3>
    {svg_chart}
  </div>

  <div class="panel">
    <h3 style="margin-top:0;">Risk-Tier Performance &amp; Compliance Summary</h3>
    <table>
      <thead><tr><th>Risk Tier</th><th>Accounts</th><th>Mean Ann. Return</th><th>Mean Ann. Vol</th><th>Mean Sharpe</th><th>Mean Max DD</th><th>Breaches</th></tr></thead>
      <tbody>{"".join(tier_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h3 style="margin-top:0;">Sample Compliance Guardian Audit Log (Clipped / Rejected / Idempotent)</h3>
    <table>
      <thead><tr><th>Day</th><th>Client</th><th>Ticker</th><th>Action</th><th>Rule</th><th>Details</th></tr></thead>
      <tbody>{"".join(audit_rows) if audit_rows else "<tr><td colspan='6'>No non-pass events logged.</td></tr>"}</tbody>
    </table>
  </div>

  <div class="panel">
    <h3 style="margin-top:0;">All {result.n_clients} Client Accounts</h3>
    <table>
      <thead><tr><th>ID</th><th>Tier</th><th>Initial AUM</th><th>Final NAV</th><th>Ann. Return</th><th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Clipped</th><th>Rejected</th><th>Breaches</th></tr></thead>
      <tbody>{"".join(client_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
