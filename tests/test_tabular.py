"""Comprehensive unit tests for tabular fairness auditing, reporting, and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from fairkit.cli import main as cli_main
from fairkit.report import export_html, export_markdown, render_markdown
from fairkit.tabular import SubgroupMetrics, TabularAuditResult, audit_classifier


def test_audit_classifier_exact_metrics_and_passing() -> None:
    """Verify exact confusion-matrix subgroup metrics and aggregate fairness metrics."""
    # Group A (4 samples):
    # y_true = [1, 1, 0, 0], y_pred = [1, 0, 0, 0] -> TP=1, FN=1, FP=0, TN=2
    # pos_rate = 0.25, tpr = 0.50, fpr = 0.00, precision = 1.00
    # Group B (4 samples):
    # y_true = [1, 1, 0, 0], y_pred = [1, 0, 0, 0] -> identical
    y_true = [1, 1, 0, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 0, 0, 1, 0, 0, 0]
    groups = ["A", "A", "A", "A", "B", "B", "B", "B"]

    result = audit_classifier(
        y_true,
        y_pred,
        groups,
        model_name="CreditScorer",
        attribute_name="region",
    )

    assert isinstance(result, TabularAuditResult)
    assert result.passed is True
    assert result.overall_accuracy == pytest.approx(0.75)
    assert result.demographic_parity_diff == pytest.approx(0.0)
    assert result.disparate_impact_ratio == pytest.approx(1.0)
    assert result.equal_opportunity_diff == pytest.approx(0.0)
    assert result.average_odds_diff == pytest.approx(0.0)
    assert len(result.subgroups) == 2

    sg_a = result.subgroups[0]
    assert isinstance(sg_a, SubgroupMetrics)
    assert sg_a.group == "A"
    assert sg_a.count == 4
    assert sg_a.positive_rate == pytest.approx(0.25)
    assert sg_a.tpr == pytest.approx(0.50)
    assert sg_a.fpr == pytest.approx(0.00)
    assert sg_a.precision == pytest.approx(1.00)


def test_audit_classifier_disparity_and_privileged_group() -> None:
    """Verify fairness metric calculations under disparity and explicit privileged_group."""
    # Group Priv (5 samples):
    # y_true = [1, 1, 1, 0, 0], y_pred = [1, 1, 1, 1, 0] -> TP=3, FN=0, FP=1, TN=1
    # pos_rate = 0.80, tpr = 1.00, fpr = 0.50, precision = 0.75
    # Group Unpriv (5 samples):
    # y_true = [1, 1, 0, 0, 0], y_pred = [1, 0, 0, 0, 0] -> TP=1, FN=1, FP=0, TN=3
    # pos_rate = 0.20, tpr = 0.50, fpr = 0.00, precision = 1.00
    y_true = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    groups = ["Priv"] * 5 + ["Unpriv"] * 5

    result = audit_classifier(
        y_true,
        y_pred,
        groups,
        privileged_group="Priv",
    )

    assert result.passed is False
    assert result.privileged_group == "Priv"
    assert result.overall_accuracy == pytest.approx(0.80)
    assert result.demographic_parity_diff == pytest.approx(0.60)
    assert result.disparate_impact_ratio == pytest.approx(0.25)
    assert result.equal_opportunity_diff == pytest.approx(0.50)
    # 0.5 * (eo_diff=0.50 + fpr_diff=0.50) = 0.50
    assert result.average_odds_diff == pytest.approx(0.50)

    payload = result.summary_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["passed"] is False
    assert decoded["privileged_group"] == "Priv"
    assert len(decoded["subgroups"]) == 2


def test_threshold_failure_modes() -> None:
    """Each threshold independently triggers failure when violated."""
    # Group A: pos_rate=0.5, tpr=1.0; Group B: pos_rate=0.35, tpr=0.8
    # Construct cleanly:
    # A (10): 5 pos (all TP), 5 neg (all TN) -> pos_rate=0.5, tpr=1.0, fpr=0.0
    # B (10): 5 pos (4 TP, 1 FN), 5 neg (all TN) -> pos_rate=0.4, tpr=0.8, fpr=0.0
    y_true = [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5
    y_pred = [1] * 5 + [0] * 5 + [1] * 4 + [0] * 6
    groups = ["A"] * 10 + ["B"] * 10

    # dp_diff = 0.10, di_ratio = 0.80, eo_diff = 0.20
    res_eo_fail = audit_classifier(
        y_true, y_pred, groups, max_dp_diff=0.10, min_di_ratio=0.80, max_eo_diff=0.10
    )
    assert res_eo_fail.demographic_parity_diff == pytest.approx(0.10)
    assert res_eo_fail.disparate_impact_ratio == pytest.approx(0.80)
    assert res_eo_fail.equal_opportunity_diff == pytest.approx(0.20)
    assert res_eo_fail.passed is False

    res_pass = audit_classifier(
        y_true, y_pred, groups, max_dp_diff=0.10, min_di_ratio=0.80, max_eo_diff=0.25
    )
    assert res_pass.passed is True

    res_dp_fail = audit_classifier(
        y_true, y_pred, groups, max_dp_diff=0.05, min_di_ratio=0.50, max_eo_diff=0.50
    )
    assert res_dp_fail.passed is False

    res_di_fail = audit_classifier(
        y_true, y_pred, groups, max_dp_diff=0.50, min_di_ratio=0.90, max_eo_diff=0.50
    )
    assert res_di_fail.passed is False


def test_zero_division_and_multiple_subgroups() -> None:
    """Handle subgroups with zero positives/negatives/predictions and 3+ groups."""
    y_true = [0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 1, 1, 0, 0]
    groups = [0, 0, 1, 1, 2, 2]

    result = audit_classifier(y_true, y_pred, groups)
    assert [sg.group for sg in result.subgroups] == ["0", "1", "2"]
    # Group "0" has no positives & no predictions -> tpr=0, precision=0
    assert result.subgroups[0].tpr == 0.0
    assert result.subgroups[0].precision == 0.0
    # Group "1" has no negatives -> fpr=0
    assert result.subgroups[1].fpr == 0.0
    assert result.disparate_impact_ratio == 0.0


def test_boolean_labels_and_validation_errors() -> None:
    """Validate error handling on invalid inputs and support boolean arrays."""
    res = audit_classifier(
        [True, False, True, False],
        [True, False, False, False],
        ["X", "X", "Y", "Y"],
    )
    assert res.overall_accuracy == pytest.approx(0.75)

    with pytest.raises(ValueError, match="same length"):
        audit_classifier([0, 1], [0], ["A", "B"])

    with pytest.raises(ValueError, match="At least 2 distinct subgroups"):
        audit_classifier([0, 1], [0, 1], ["A", "A"])

    with pytest.raises(ValueError, match="binary"):
        audit_classifier([0, 2], [0, 1], ["A", "B"])

    with pytest.raises(ValueError, match="privileged_group"):
        audit_classifier([0, 1], [0, 1], ["A", "B"], privileged_group="C")


def test_markdown_and_html_report_generation_and_escaping(tmp_path: Path) -> None:
    """Generate Markdown Model Card and escaped standalone HTML dashboard."""
    res = audit_classifier(
        [1, 0, 1, 0],
        [1, 0, 0, 0],
        ["<script>alert(1)</script>", "<script>alert(1)</script>", "GroupB", "GroupB"],
        model_name="Model<X>",
        attribute_name="attr&name",
    )

    md = render_markdown(tabular=res)
    assert "Model<X>" in md
    assert "Demographic Parity Difference" in md
    assert "Subgroup Breakdown" in md

    md_file = export_markdown(tmp_path / "MODEL_CARD.md", tabular=res)
    html_file = export_html(tmp_path / "audit_report.html", tabular=res)

    assert md_file.is_file()
    assert html_file.is_file()

    html_text = html_file.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "Model&lt;X&gt;" in html_text
    assert "attr&amp;name" in html_text
    assert "bar-fill" in html_text
    assert "https://" not in html_text and "http://" not in html_text

    with pytest.raises(ValueError, match="At least one"):
        render_markdown()


def test_cli_audit_pass_fail_json_and_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise CLI audit with CSV input, JSON output, reports, and --strict mode."""
    csv_path = tmp_path / "preds.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "prediction", "group"])
        for row in [
            (1, 1, "A"),
            (0, 0, "A"),
            (1, 1, "A"),
            (0, 1, "A"),
            (1, 0, "B"),
            (0, 0, "B"),
            (1, 0, "B"),
            (0, 0, "B"),
        ]:
            writer.writerow(row)

    md_out = tmp_path / "out" / "MODEL_CARD.md"
    html_out = tmp_path / "out" / "audit_report.html"

    # Strict mode should fail (exit 1) due to disparity, while still writing reports & JSON
    exit_code = cli_main(
        [
            "audit",
            str(csv_path),
            "--y-true",
            "label",
            "--y-pred",
            "prediction",
            "--group",
            "group",
            "--model-name",
            "LoanClassifier",
            "--md-out",
            str(md_out),
            "--html-out",
            str(html_out),
            "--json",
            "--strict",
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["model_name"] == "LoanClassifier"
    assert parsed["passed"] is False
    assert md_out.is_file()
    assert html_out.is_file()

    # Non-strict mode returns 0
    exit_non_strict = cli_main(
        [
            "audit",
            str(csv_path),
            "--y-true",
            "label",
            "--y-pred",
            "prediction",
            "--group",
            "group",
        ]
    )
    assert exit_non_strict == 0

    # Relaxed thresholds pass under --strict
    exit_relaxed = cli_main(
        [
            "audit",
            str(csv_path),
            "--y-true",
            "label",
            "--y-pred",
            "prediction",
            "--group",
            "group",
            "--max-dp-diff",
            "1.0",
            "--min-di-ratio",
            "0.0",
            "--max-eo-diff",
            "1.0",
            "--strict",
        ]
    )
    assert exit_relaxed == 0

    # Missing column returns exit code 2
    bad_col_code = cli_main(
        [
            "audit",
            str(csv_path),
            "--y-true",
            "nonexistent",
            "--y-pred",
            "prediction",
            "--group",
            "group",
        ]
    )
    assert bad_col_code == 2
