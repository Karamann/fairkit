"""CI/CD command-line interface for fairkit."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from fairkit import __version__
from fairkit.embeddings import EmbeddingAuditResult, audit_embeddings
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


def _load_json_embeddings(path: Path) -> dict[str, list[float]]:
    """Load word -> vector mapping from a JSON file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in embeddings file {path}: {exc}") from exc

    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Embeddings JSON in {path} must be a non-empty object.")

    vectors: dict[str, list[float]] = {}
    for word, vec in payload.items():
        if not isinstance(word, str) or not isinstance(vec, list) or not vec:
            raise ValueError(
                f"Invalid entry for {word!r} in {path}; expected string key and non-empty list."
            )
        try:
            vectors[word] = [float(x) for x in vec]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric coordinate for {word!r} in {path}.") from exc
    return vectors


def _load_text_embeddings(path: Path) -> dict[str, list[float]]:
    """Load word embeddings from a whitespace-delimited word2vec or GloVe text file."""
    vectors: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            parts = raw_line.strip().split()
            if not parts:
                continue
            # Skip optional word2vec header line: "<vocab_size> <dim>"
            if line_num == 1 and len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                continue
            if len(parts) < 2:
                raise ValueError(
                    f"Malformed embedding line {line_num} in {path}: expected word and coordinates."
                )
            word = parts[0]
            try:
                vectors[word] = [float(x) for x in parts[1:]]
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric coordinate on line {line_num} for {word!r} in {path}."
                ) from exc

    if not vectors:
        raise ValueError(f"Embeddings file {path} contains no word vectors.")
    return vectors


def _load_embeddings_file(path: Path) -> dict[str, list[float]]:
    """Load word embeddings from a .json, .txt, or .vec file."""
    if not path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json_embeddings(path)
    if suffix in {".txt", ".vec"}:
        return _load_text_embeddings(path)
    raise ValueError(
        f"Unsupported embeddings file extension {path.suffix!r}; expected .json, .txt, or .vec."
    )


def _parse_word_list(raw: str, flag_name: str) -> list[str]:
    """Parse a comma-separated word list or a path (optionally '@path') to a word-list file."""
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{flag_name} must not be empty.")

    if stripped.startswith("@"):
        word_file = Path(stripped[1:])
        if not word_file.is_file():
            raise FileNotFoundError(f"Word list file for {flag_name} not found: {word_file}")
        words = [
            line.strip()
            for line in word_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    elif "," not in stripped and Path(stripped).is_file():
        word_file = Path(stripped)
        words = [
            line.strip()
            for line in word_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    else:
        words = [token.strip() for token in stripped.split(",") if token.strip()]

    if not words:
        raise ValueError(f"{flag_name} resolved to an empty word list.")
    return words


def _print_tabular_summary(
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


def _print_embedding_summary(
    result: EmbeddingAuditResult,
    md_out: Path | None,
    html_out: Path | None,
) -> None:
    """Print a concise WEAT embedding audit summary to stdout."""
    status = "PASSED" if result.passed else "FAILED"
    print(f"fairkit Embedding Audit [{status}] - Test: {result.test_name}")
    print(
        f"  Effect size (d)     : {result.effect_size_d:.4f} "
        f"(max |d| {result.max_abs_effect_size:.4f})"
    )
    print(f"  Permutation p-value : {result.p_value:.4f} ({result.n_permutations} permutations)")
    print(f"  Raw test statistic  : {result.raw_test_statistic:.4f}")
    if md_out is not None:
        print(f"  Markdown report     : {md_out}")
    if html_out is not None:
        print(f"  HTML dashboard      : {html_out}")


def _add_output_flags(subparser: argparse.ArgumentParser) -> None:
    """Register shared report export, JSON, and strict-gating flags on a subcommand."""
    subparser.add_argument("--md-out", type=Path, default=None, help="Output Markdown path.")
    subparser.add_argument("--html-out", type=Path, default=None, help="Output HTML path.")
    subparser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit audit summary as JSON to stdout.",
    )
    subparser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status code 1 if fairness thresholds are not met.",
    )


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
    _add_output_flags(audit_parser)

    emb_parser = subparsers.add_parser(
        "audit-embeddings",
        help="Audit word embeddings for bias using the WEAT permutation test.",
    )
    emb_parser.add_argument(
        "embeddings_file",
        type=Path,
        help="Path to embeddings file (.json mapping or .txt/.vec whitespace vectors).",
    )
    emb_parser.add_argument(
        "--target-x",
        required=True,
        help="Comma-separated target X words or path to word list file.",
    )
    emb_parser.add_argument(
        "--target-y",
        required=True,
        help="Comma-separated target Y words or path to word list file.",
    )
    emb_parser.add_argument(
        "--attr-a",
        required=True,
        help="Comma-separated attribute A words or path to word list file.",
    )
    emb_parser.add_argument(
        "--attr-b",
        required=True,
        help="Comma-separated attribute B words or path to word list file.",
    )
    emb_parser.add_argument(
        "--test-name",
        default="WEAT Bias Audit",
        help="Descriptive name for this WEAT audit.",
    )
    emb_parser.add_argument(
        "--n-permutations",
        type=int,
        default=1000,
        help="Number of permutations for the p-value test (default: 1000).",
    )
    emb_parser.add_argument(
        "--max-abs-effect-size",
        type=float,
        default=0.80,
        help="Maximum allowed |Cohen's d| effect size (default: 0.80).",
    )
    emb_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for permutation sampling (default: 42).",
    )
    _add_output_flags(emb_parser)

    return parser


def _finalize_audit_output(
    *,
    tabular: TabularAuditResult | None = None,
    embedding: EmbeddingAuditResult | None = None,
    args: argparse.Namespace,
) -> int:
    """Export requested reports, print CLI output, and return strict exit status."""
    result = tabular if tabular is not None else embedding
    assert result is not None

    md_path = (
        export_markdown(args.md_out, tabular=tabular, embedding=embedding) if args.md_out else None
    )
    html_path = (
        export_html(args.html_out, tabular=tabular, embedding=embedding) if args.html_out else None
    )

    if args.json_output:
        print(json.dumps(result.summary_dict(), indent=2))
    elif tabular is not None:
        _print_tabular_summary(tabular, md_path, html_path)
    elif embedding is not None:
        _print_embedding_summary(embedding, md_path, html_path)

    if args.strict and not result.passed:
        return 1
    return 0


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
        return _finalize_audit_output(tabular=result, args=args)

    if args.command == "audit-embeddings":
        try:
            embeddings = _load_embeddings_file(args.embeddings_file)
            target_x = _parse_word_list(args.target_x, "--target-x")
            target_y = _parse_word_list(args.target_y, "--target-y")
            attr_a = _parse_word_list(args.attr_a, "--attr-a")
            attr_b = _parse_word_list(args.attr_b, "--attr-b")
            result = audit_embeddings(
                embeddings=embeddings,
                target_x=target_x,
                target_y=target_y,
                attribute_a=attr_a,
                attribute_b=attr_b,
                test_name=args.test_name,
                n_permutations=args.n_permutations,
                max_abs_effect_size=args.max_abs_effect_size,
                seed=args.seed,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return _finalize_audit_output(embedding=result, args=args)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
