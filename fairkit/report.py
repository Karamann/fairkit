"""Automated Model Card (Markdown) and standalone HTML dashboard generation."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path

from fairkit.embeddings import EmbeddingAuditResult
from fairkit.tabular import TabularAuditResult


def _validate_inputs(
    tabular: TabularAuditResult | None,
    embedding: EmbeddingAuditResult | None,
) -> None:
    if tabular is None and embedding is None:
        raise ValueError("At least one of 'tabular' or 'embedding' results must be provided.")


def _overall_passed(
    tabular: TabularAuditResult | None,
    embedding: EmbeddingAuditResult | None,
) -> bool:
    checks = []
    if tabular is not None:
        checks.append(tabular.passed)
    if embedding is not None:
        checks.append(embedding.passed)
    return all(checks)


def render_markdown(
    tabular: TabularAuditResult | None = None,
    embedding: EmbeddingAuditResult | None = None,
    *,
    title: str = "Fairkit Model Card & Fairness Audit Report",
) -> str:
    """Render a Model Card markdown document from tabular and/or embedding audit results."""
    _validate_inputs(tabular, embedding)
    overall = _overall_passed(tabular, embedding)
    status_label = "PASSED" if overall else "FAILED"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        f"# {title}",
        "",
        f"- **Overall Audit Status:** `{status_label}`",
        f"- **Generated:** {timestamp} (local-first, zero-telemetry)",
        "",
    ]

    if tabular is not None:
        tab_status = "PASSED" if tabular.passed else "FAILED"
        dp_ok = "PASS" if tabular.demographic_parity_diff <= tabular.max_dp_diff + 1e-12 else "FAIL"
        di_ok = "PASS" if tabular.disparate_impact_ratio + 1e-12 >= tabular.min_di_ratio else "FAIL"
        eo_ok = "PASS" if tabular.equal_opportunity_diff <= tabular.max_eo_diff + 1e-12 else "FAIL"

        priv_display = tabular.privileged_group or "Auto (max positive rate)"
        lines.extend(
            [
                "## Tabular Fairness Audit",
                "",
                f"- **Model:** `{tabular.model_name}`",
                f"- **Sensitive Attribute:** `{tabular.attribute_name}`",
                f"- **Privileged Reference Group:** `{priv_display}`",
                f"- **Overall Accuracy:** `{tabular.overall_accuracy:.4f}`",
                f"- **Section Status:** `{tab_status}`",
                "",
                "### Fairness Metrics Summary",
                "",
                "| Metric | Value | Threshold | Status |",
                "| --- | ---: | ---: | :---: |",
                (
                    f"| Demographic Parity Difference | {tabular.demographic_parity_diff:.4f} "
                    f"| <= {tabular.max_dp_diff:.4f} | {dp_ok} |"
                ),
                (
                    f"| Disparate Impact Ratio | {tabular.disparate_impact_ratio:.4f} "
                    f"| >= {tabular.min_di_ratio:.4f} | {di_ok} |"
                ),
                (
                    f"| Equal Opportunity Difference | {tabular.equal_opportunity_diff:.4f} "
                    f"| <= {tabular.max_eo_diff:.4f} | {eo_ok} |"
                ),
                (
                    f"| Average Odds Difference | {tabular.average_odds_diff:.4f} "
                    "| Informational | INFO |"
                ),
                "",
                "### Subgroup Breakdown",
                "",
                "| Subgroup | Count | Positive Rate | TPR | FPR | Precision |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        for sg in tabular.subgroups:
            lines.append(
                f"| {sg.group} | {sg.count} | {sg.positive_rate:.4f} "
                f"| {sg.tpr:.4f} | {sg.fpr:.4f} | {sg.precision:.4f} |"
            )
        lines.append("")

    if embedding is not None:
        emb_status = "PASSED" if embedding.passed else "FAILED"
        lines.extend(
            [
                "## Embedding Bias Audit (WEAT)",
                "",
                f"- **Test Name:** `{embedding.test_name}`",
                f"- **Section Status:** `{emb_status}`",
                "",
                "| Metric | Value | Threshold | Status |",
                "| --- | ---: | ---: | :---: |",
                (
                    f"| Effect Size (Cohen's d) | {embedding.effect_size_d:.4f} "
                    f"| |d| <= {embedding.max_abs_effect_size:.4f} | {emb_status} |"
                ),
                (
                    f"| Two-Sided Permutation p-value | {embedding.p_value:.4f} "
                    f"| {embedding.n_permutations} permutations | INFO |"
                ),
                (
                    f"| Raw Test Statistic | {embedding.raw_test_statistic:.4f} "
                    "| Informational | INFO |"
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Governance & Intended Use Notes",
            "",
            "- Generated offline by `fairkit` without external API calls or telemetry.",
            "- Threshold compliance indicates alignment with configured policy bounds; "
            "domain experts should review subgroup base rates and error asymmetries "
            "before release.",
            "",
        ]
    )

    return "\n".join(lines)


def export_markdown(
    output_path: str | Path,
    tabular: TabularAuditResult | None = None,
    embedding: EmbeddingAuditResult | None = None,
    *,
    title: str = "Fairkit Model Card & Fairness Audit Report",
) -> Path:
    """Write a Model Card markdown file to ``output_path`` and return its ``Path``."""
    content = render_markdown(tabular=tabular, embedding=embedding, title=title)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def _badge_html(passed: bool, pass_text: str = "PASSED", fail_text: str = "FAILED") -> str:
    cls = "badge-pass" if passed else "badge-fail"
    label = escape(pass_text if passed else fail_text)
    return f'<span class="badge {cls}">{label}</span>'


def _render_tabular_html(tabular: TabularAuditResult) -> str:
    dp_pass = tabular.demographic_parity_diff <= tabular.max_dp_diff + 1e-12
    di_pass = tabular.disparate_impact_ratio + 1e-12 >= tabular.min_di_ratio
    eo_pass = tabular.equal_opportunity_diff <= tabular.max_eo_diff + 1e-12
    priv = (
        escape(tabular.privileged_group) if tabular.privileged_group else "Auto (max positive rate)"
    )

    subgroup_rows: list[str] = []
    for sg in tabular.subgroups:
        pct = max(0.0, min(100.0, sg.positive_rate * 100.0))
        subgroup_rows.append(
            f"""
            <tr>
              <td class="mono">{escape(sg.group)}</td>
              <td class="num">{sg.count}</td>
              <td class="bar-cell">
                <div class="bar-wrap">
                  <div class="bar-track">
                    <div class="bar-fill" style="width: {pct:.2f}%"></div>
                  </div>
                  <span class="bar-val">{pct:.1f}%</span>
                </div>
              </td>
              <td class="num">{sg.tpr:.4f}</td>
              <td class="num">{sg.fpr:.4f}</td>
              <td class="num">{sg.precision:.4f}</td>
            </tr>
            """
        )

    return f"""
    <section class="panel">
      <div class="panel-head">
        <div>
          <h2>Tabular Fairness Audit</h2>
          <p class="meta">
            Model: <span class="mono">{escape(tabular.model_name)}</span> &middot;
            Attribute: <span class="mono">{escape(tabular.attribute_name)}</span> &middot;
            Privileged Ref: <span class="mono">{priv}</span>
          </p>
        </div>
        {_badge_html(tabular.passed)}
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Overall Accuracy</div>
          <div class="kpi-value">{tabular.overall_accuracy * 100:.2f}%</div>
          <div class="kpi-sub">Total samples: {sum(sg.count for sg in tabular.subgroups)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Demographic Parity Diff</div>
          <div class="kpi-value">{tabular.demographic_parity_diff:.4f}</div>
          <div class="kpi-sub">
            Threshold &le; {tabular.max_dp_diff:.2f} {_badge_html(dp_pass, "PASS", "FAIL")}
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Disparate Impact Ratio</div>
          <div class="kpi-value">{tabular.disparate_impact_ratio:.4f}</div>
          <div class="kpi-sub">
            Threshold &ge; {tabular.min_di_ratio:.2f} {_badge_html(di_pass, "PASS", "FAIL")}
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Equal Opportunity Diff</div>
          <div class="kpi-value">{tabular.equal_opportunity_diff:.4f}</div>
          <div class="kpi-sub">
            Threshold &le; {tabular.max_eo_diff:.2f} {_badge_html(eo_pass, "PASS", "FAIL")}
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Average Odds Diff</div>
          <div class="kpi-value">{tabular.average_odds_diff:.4f}</div>
          <div class="kpi-sub">0.5 &times; (EO Diff + FPR Diff)</div>
        </div>
      </div>

      <h3>Subgroup Metrics &amp; Positive Prediction Rates</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Subgroup</th>
              <th class="num">Count</th>
              <th>Positive Rate</th>
              <th class="num">TPR</th>
              <th class="num">FPR</th>
              <th class="num">Precision</th>
            </tr>
          </thead>
          <tbody>
            {"".join(subgroup_rows)}
          </tbody>
        </table>
      </div>
    </section>
    """


def _render_embedding_html(embedding: EmbeddingAuditResult) -> str:
    return f"""
    <section class="panel">
      <div class="panel-head">
        <div>
          <h2>Embedding Bias Audit (WEAT)</h2>
          <p class="meta">Test: <span class="mono">{escape(embedding.test_name)}</span></p>
        </div>
        {_badge_html(embedding.passed)}
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Effect Size (Cohen's d)</div>
          <div class="kpi-value">{embedding.effect_size_d:.4f}</div>
          <div class="kpi-sub">
            |d| &le; {embedding.max_abs_effect_size:.2f}
            {_badge_html(embedding.passed, "PASS", "FAIL")}
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Two-Sided p-value</div>
          <div class="kpi-value">{embedding.p_value:.4f}</div>
          <div class="kpi-sub">{embedding.n_permutations} permutations</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Raw Test Statistic</div>
          <div class="kpi-value">{embedding.raw_test_statistic:.4f}</div>
          <div class="kpi-sub">Differential cosine sum</div>
        </div>
      </div>
    </section>
    """


def export_html(
    output_path: str | Path,
    tabular: TabularAuditResult | None = None,
    embedding: EmbeddingAuditResult | None = None,
    *,
    title: str = "Fairkit Model Card & Fairness Audit Report",
) -> Path:
    """Generate a zero-dependency, dark-themed standalone HTML audit dashboard."""
    _validate_inputs(tabular, embedding)
    overall = _overall_passed(tabular, embedding)
    timestamp = escape(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))

    sections: list[str] = []
    if tabular is not None:
        sections.append(_render_tabular_html(tabular))
    if embedding is not None:
        sections.append(_render_embedding_html(embedding))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    :root {{
      --bg: #0b1120;
      --surface: #111827;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass-bg: rgba(16, 185, 129, 0.16);
      --pass-fg: #34d399;
      --pass-bd: rgba(52, 211, 153, 0.4);
      --fail-bg: rgba(244, 63, 94, 0.16);
      --fail-fg: #fb7185;
      --fail-bd: rgba(251, 113, 133, 0.4);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 2rem 1.25rem 3rem;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 52%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      line-height: 1.5;
    }}
    .container {{
      max-width: 1080px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      margin-bottom: 1.75rem;
      padding-bottom: 1.25rem;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0 0 0.35rem;
      font-size: 1.65rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    h2 {{
      margin: 0 0 0.25rem;
      font-size: 1.2rem;
      font-weight: 600;
    }}
    h3 {{
      margin: 1.5rem 0 0.75rem;
      font-size: 0.95rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    .meta {{
      margin: 0;
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    .panel {{
      background: rgba(17, 24, 39, 0.88);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.5rem;
      margin-bottom: 1.5rem;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }}
    .panel-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 0.2rem 0.65rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      border: 1px solid transparent;
    }}
    .badge-pass {{
      background: var(--pass-bg);
      color: var(--pass-fg);
      border-color: var(--pass-bd);
    }}
    .badge-fail {{
      background: var(--fail-bg);
      color: var(--fail-fg);
      border-color: var(--fail-bd);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 0.9rem;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem;
    }}
    .kpi-label {{
      font-size: 0.8rem;
      color: var(--muted);
      margin-bottom: 0.35rem;
    }}
    .kpi-value {{
      font-size: 1.45rem;
      font-weight: 700;
      margin-bottom: 0.35rem;
    }}
    .kpi-sub {{
      font-size: 0.78rem;
      color: var(--muted);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.4rem;
    }}
    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 0.75rem 0.9rem;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{
      background: var(--card);
      color: var(--muted);
      font-weight: 600;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    tr:last-child td {{
      border-bottom: none;
    }}
    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}
    .bar-cell {{
      min-width: 180px;
    }}
    .bar-wrap {{
      display: flex;
      align-items: center;
      gap: 0.6rem;
    }}
    .bar-track {{
      flex: 1;
      height: 10px;
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      background: linear-gradient(90deg, #0ea5e9, #38bdf8);
      border-radius: 999px;
    }}
    .bar-val {{
      width: 3.4rem;
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-size: 0.85rem;
      color: var(--text);
    }}
    footer {{
      margin-top: 1.5rem;
      text-align: center;
      font-size: 0.8rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{escape(title)}</h1>
        <p class="meta">Generated {timestamp} &middot; Local-first, zero-telemetry audit</p>
      </div>
      {_badge_html(overall, "OVERALL PASSED", "OVERALL FAILED")}
    </header>
    {"".join(sections)}
    <footer>Generated by <strong>fairkit</strong> &mdash; standalone zero-dependency report</footer>
  </div>
</body>
</html>
"""

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html_doc, encoding="utf-8")
    return dest
