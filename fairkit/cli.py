"""CI/CD command-line interface for fairkit."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from fairkit import __version__
from fairkit.report import export_html, export_markdown
from fairkit.tabular import TabularAuditResult, audit_classifier


def _parse_binary_cell(raw: str, column: str, row_num: int) -> int:
    """Parse a CSV string cell into a binary integer (0 or 1)."""
    cleaned = raw.strip()
    if cleaned in {"0", "0.0"}:
        return 0
    if cleaned in {"1", "1.0"}:
        return 1
    raise ValueError(
        f"Invalid binary value {raw!r} in column {column!r} at row {row_num}; expected 0 or 1."
    )


def _load_csv_columns(
    csv_path: Path,
    y_true_col: str,
    y_pred_col: str,
    group_col: str,
) -> tuple[list[int], list[int], list[str]]:
    """Read ground-truth, predicted labels, and sensitive group labels from a CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {csv_path} is empty or missing a header row.")

        missing = [c for c in (y_true_col, y_pred_col, group_col) if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"Missing required column(s) {missing} in {csv_path}. "
                f"Available columns: {reader.fieldnames}"
            )

        y_true: list[int] = []
        y_pred: list[int] = []
        groups: list[str] = []

        for idx, row in enumerate(reader, start=2):
            y_true.append(_parse_binary_cell(row[y_true_col], y_true_col, idx))
            y_pred.append(_parse_binary_cell(row[y_pred_col], y_pred_col, idx))
            group_val = row[group_col].strip()
            if not group_val:
                raise ValueError(f"Empty group value in column {group_col!r} at row {idx}.")
            groups.append(group_val)

    if not y_true:
        raise ValueError(f"CSV file {csv_path} contains no data rows.")

    return y_true, y_pred, groups


def _print_human_summary(
    result: TabularAuditResult,
    md_out: Path | None,
    html_out: Path | None,
) -> None:
    """Print a concise tabular audit summary to stdout."""
    status = "PASSED" if result.passed else "FAILED"
    print(f"fairkit Audit [{status}] - Model: {result.model_name}")
    print(f"  Sensitive attribute : {result.attribute_name}")
    print(f"  Overall accuracy    : {result.overall_accuracy:.4f}")
    print(
        f"  Demographic parity  : {result.demographic_parity_diff:.4f} "
        f"(max {result.max_dp_diff:.4f})"
    )
    print(
        f"  Disparate impact    : {result.disparate_impact_ratio:.4f} "
        f"(min {result.min_di_ratio:.4f})"
    )
    print(
        f"  Equal opportunity   : {result.equal_opportunity_diff:.4f} "
        f"(max {result.max_eo_diff:.4f})"
    )
    print(f"  Average odds diff   : {result.average_odds_diff:.4f}")
    if md_out is not None:
        print(f"  Markdown report     : {md_out}")
    if html_out is not None:
        print(f"  HTML dashboard      : {html_out}")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ArgumentParser for the fairkit CLI."""
    parser = argparse.ArgumentParser(
        prog="fairkit",
        description="Local-first ML fairness auditing and Model Card generation CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)
    audit_parser = subparsers.add_parser(
        "audit",
        help="Audit binary classifier predictions stored in a CSV file.",
    )
    audit_parser.add_argument("csv_file", type=Path, help="Path to input CSV predictions file.")
    audit_parser.add_argument(
        "--y-true",
        required=True,
        help="Column name for ground-truth labels.",
    )
    audit_parser.add_argument("--y-pred", required=True, help="Column name for predicted labels.")
    audit_parser.add_argument(
        "--group",
        required=True,
        help="Column name for the sensitive attribute subgroup.",
    )
    audit_parser.add_argument("--model-name", default="Classifier", help="Model name for reports.")
    audit_parser.add_argument(
        "--attribute-name",
        default=None,
        help="Display name for the sensitive attribute (defaults to --group column name).",
    )
    audit_parser.add_argument(
        "--privileged-group",
        default=None,
        help="Optional privileged subgroup label for Disparate Impact Ratio.",
    )
    audit_parser.add_argument(
        "--max-dp-diff",
        type=float,
        default=0.10,
        help="Maximum allowed Demographic Parity Difference (default: 0.10).",
    )
    audit_parser.add_argument(
        "--min-di-ratio",
        type=float,
        default=0.80,
        help="Minimum allowed Disparate Impact Ratio (default: 0.80).",
    )
    audit_parser.add_argument(
        "--max-eo-diff",
        type=float,
        default=0.10,
        help="Maximum allowed Equal Opportunity Difference (default: 0.10).",
    )
    audit_parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown path.")
    audit_parser.add_argument("--html-out", type=Path, default=None, help="Output HTML path.")
    audit_parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit audit summary as JSON to stdout.",
    )
    audit_parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status code 1 if fairness thresholds are not met.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fairkit CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        try:
            y_true, y_pred, groups = _load_csv_columns(
                args.csv_file,
                y_true_col=args.y_true,
                y_pred_col=args.y_pred,
                group_col=args.group,
            )
            result = audit_classifier(
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=groups,
                model_name=args.model_name,
                attribute_name=args.attribute_name or args.group,
                max_dp_diff=args.max_dp_diff,
                min_di_ratio=args.min_di_ratio,
                max_eo_diff=args.max_eo_diff,
                privileged_group=args.privileged_group,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        md_path = export_markdown(args.md_out, tabular=result) if args.md_out else None
        html_path = export_html(args.html_out, tabular=result) if args.html_out else None

        if args.json_output:
            print(json.dumps(result.summary_dict(), indent=2))
        else:
            _print_human_summary(result, md_path, html_path)

        if args.strict and not result.passed:
            return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
