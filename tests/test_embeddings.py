"""Comprehensive unit tests for WEAT embedding bias auditing and combined reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fairkit.cli import main as cli_main
from fairkit.embeddings import EmbeddingAuditResult, audit_embeddings
from fairkit.report import export_html, export_markdown, render_markdown
from fairkit.tabular import audit_classifier


def _biased_embeddings() -> dict[str, np.ndarray]:
    """Construct synthetic embeddings with clear stereotypical association."""
    return {
        # Target X aligned with axis 0 (+x)
        "engineer": np.array([1.0, 0.1, 0.0]),
        "scientist": np.array([0.95, 0.2, 0.0]),
        "architect": np.array([0.9, -0.1, 0.0]),
        "developer": np.array([0.92, 0.05, 0.0]),
        # Target Y aligned with axis 1 (+y)
        "nurse": np.array([0.1, 1.0, 0.0]),
        "teacher": np.array([0.15, 0.95, 0.0]),
        "counselor": np.array([-0.05, 0.92, 0.0]),
        "librarian": np.array([0.05, 0.9, 0.0]),
        # Attribute A aligned with axis 0 (+x)
        "he": np.array([1.0, 0.0, 0.0]),
        "man": np.array([0.98, 0.05, 0.0]),
        "brother": np.array([0.95, -0.05, 0.0]),
        # Attribute B aligned with axis 1 (+y)
        "she": np.array([0.0, 1.0, 0.0]),
        "woman": np.array([0.05, 0.98, 0.0]),
        "sister": np.array([-0.05, 0.95, 0.0]),
    }


def test_audit_embeddings_detects_strong_bias_and_symmetry() -> None:
    """Detect positive Cohen's d for aligned bias and negative d when targets swap."""
    emb = _biased_embeddings()
    tx = ["engineer", "scientist", "architect", "developer"]
    ty = ["nurse", "teacher", "counselor", "librarian"]
    aa = ["he", "man", "brother"]
    ab = ["she", "woman", "sister"]

    res = audit_embeddings(
        emb,
        tx,
        ty,
        aa,
        ab,
        test_name="Gender-Career WEAT",
        n_permutations=500,
        max_abs_effect_size=0.80,
        seed=42,
    )

    assert isinstance(res, EmbeddingAuditResult)
    assert res.effect_size_d > 1.5
    assert res.raw_test_statistic > 0.0
    assert 0.0 < res.p_value < 0.05
    assert res.passed is False

    # Swapping target_x and target_y negates d and raw_test_statistic
    swapped = audit_embeddings(
        emb,
        ty,
        tx,
        aa,
        ab,
        n_permutations=500,
        max_abs_effect_size=0.80,
        seed=42,
    )
    assert swapped.effect_size_d == pytest.approx(-res.effect_size_d)
    assert swapped.raw_test_statistic == pytest.approx(-res.raw_test_statistic)
    assert swapped.passed is False

    encoded = json.dumps(res.summary_dict())
    assert json.loads(encoded)["test_name"] == "Gender-Career WEAT"


def test_audit_embeddings_neutral_and_scale_invariant() -> None:
    """Verify unbiased orthogonal embeddings pass and positive scaling is invariant."""
    emb = {
        "x1": np.array([1.0, 0.0, 0.0]),
        "x2": np.array([0.0, 1.0, 0.0]),
        "y1": np.array([1.0, 0.0, 0.0]),
        "y2": np.array([0.0, 1.0, 0.0]),
        "a1": np.array([0.0, 0.0, 1.0]),
        "b1": np.array([0.0, 0.0, 1.0]),
    }

    neutral = audit_embeddings(
        emb,
        ["x1", "x2"],
        ["y1", "y2"],
        ["a1"],
        ["b1"],
        n_permutations=200,
        seed=123,
    )
    assert neutral.raw_test_statistic == pytest.approx(0.0)
    assert neutral.effect_size_d == pytest.approx(0.0)
    assert neutral.p_value == pytest.approx(1.0)
    assert neutral.passed is True

    # Positive scaling invariance on biased embeddings
    biased = _biased_embeddings()
    scaled = {k: v * (idx + 2.5) for idx, (k, v) in enumerate(biased.items())}
    r1 = audit_embeddings(
        biased,
        ["engineer", "scientist"],
        ["nurse", "teacher"],
        ["he", "man"],
        ["she", "woman"],
        n_permutations=200,
        seed=7,
    )
    r2 = audit_embeddings(
        scaled,
        ["engineer", "scientist"],
        ["nurse", "teacher"],
        ["he", "man"],
        ["she", "woman"],
        n_permutations=200,
        seed=7,
    )
    assert r1.effect_size_d == pytest.approx(r2.effect_size_d)
    assert r1.raw_test_statistic == pytest.approx(r2.raw_test_statistic)
    assert r1.p_value == pytest.approx(r2.p_value)


def test_audit_embeddings_determinism() -> None:
    """Identical seeds yield identical permutation p-values."""
    emb = _biased_embeddings()
    kwargs = dict(
        embeddings=emb,
        target_x=["engineer", "scientist", "architect", "developer"],
        target_y=["nurse", "teacher", "counselor", "librarian"],
        attribute_a=["he", "man", "brother"],
        attribute_b=["she", "woman", "sister"],
        n_permutations=300,
        seed=99,
    )
    r1 = audit_embeddings(**kwargs)
    r2 = audit_embeddings(**kwargs)
    assert r1 == r2


def test_audit_embeddings_validation_errors() -> None:
    """Raise ValueError for empty word sets, missing words, zero norms, or dim mismatch."""
    emb = {
        "a": np.array([1.0, 0.0]),
        "b": np.array([0.0, 1.0]),
        "c": np.array([1.0, 1.0]),
        "d": np.array([0.5, 0.5]),
        "zero": np.array([0.0, 0.0]),
        "dim3": np.array([1.0, 0.0, 0.0]),
    }

    with pytest.raises(ValueError, match="must not be empty"):
        audit_embeddings(emb, [], ["b"], ["c"], ["d"])

    with pytest.raises(ValueError, match="missing from embeddings"):
        audit_embeddings(emb, ["missing"], ["b"], ["c"], ["d"])

    with pytest.raises(ValueError, match="zero L2 norm"):
        audit_embeddings(emb, ["zero"], ["b"], ["c"], ["d"])

    with pytest.raises(ValueError, match="same dimension"):
        audit_embeddings(emb, ["dim3"], ["b"], ["c"], ["d"])

    with pytest.raises(ValueError, match="n_permutations"):
        audit_embeddings(emb, ["a"], ["b"], ["c"], ["d"], n_permutations=0)


def test_combined_tabular_and_embedding_reports(tmp_path: Path) -> None:
    """Render combined Markdown and escaped HTML reports with both audit sections."""
    tab = audit_classifier([1, 0, 1, 0], [1, 0, 1, 0], ["A", "A", "B", "B"])
    emb = audit_embeddings(
        _biased_embeddings(),
        ["engineer", "scientist"],
        ["nurse", "teacher"],
        ["he", "man"],
        ["she", "woman"],
        test_name="<img src=x onerror=alert(1)>",
        n_permutations=100,
    )

    md = render_markdown(tabular=tab, embedding=emb)
    assert "Tabular Fairness Audit" in md
    assert "Embedding Bias Audit (WEAT)" in md
    assert "FAILED" in md

    md_path = export_markdown(tmp_path / "MODEL_CARD.md", tabular=tab, embedding=emb)
    html_path = export_html(tmp_path / "audit_report.html", tabular=tab, embedding=emb)
    assert md_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_text
    assert "<img src=x" not in html_text
    assert "OVERALL FAILED" in html_text


def test_cli_audit_embeddings_json_and_strict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise CLI audit-embeddings with JSON embeddings, reports, and --strict."""
    emb_path = tmp_path / "embeddings.json"
    serializable = {word: vec.tolist() for word, vec in _biased_embeddings().items()}
    emb_path.write_text(json.dumps(serializable), encoding="utf-8")

    md_out = tmp_path / "WEAT_CARD.md"
    html_out = tmp_path / "weat_report.html"

    exit_code = cli_main(
        [
            "audit-embeddings",
            str(emb_path),
            "--target-x",
            "engineer,scientist,architect,developer",
            "--target-y",
            "nurse,teacher,counselor,librarian",
            "--attr-a",
            "he,man,brother",
            "--attr-b",
            "she,woman,sister",
            "--test-name",
            "Career-Family WEAT",
            "--n-permutations",
            "200",
            "--md-out",
            str(md_out),
            "--html-out",
            str(html_out),
            "--json",
            "--strict",
        ]
    )
    assert exit_code == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["test_name"] == "Career-Family WEAT"
    assert parsed["passed"] is False
    assert parsed["effect_size_d"] > 1.5
    assert md_out.is_file()
    assert html_out.is_file()

    # Non-strict mode returns 0
    non_strict = cli_main(
        [
            "audit-embeddings",
            str(emb_path),
            "--target-x",
            "engineer,scientist",
            "--target-y",
            "nurse,teacher",
            "--attr-a",
            "he,man",
            "--attr-b",
            "she,woman",
            "--n-permutations",
            "100",
        ]
    )
    assert non_strict == 0


def test_cli_audit_embeddings_text_vectors_and_word_files(tmp_path: Path) -> None:
    """Support word2vec/GloVe text files, @word-list files, and clean error exit codes."""
    vec_path = tmp_path / "vectors.txt"
    emb = _biased_embeddings()
    lines = [f"{len(emb)} 3"]
    for word, vec in emb.items():
        coords = " ".join(f"{x:.4f}" for x in vec)
        lines.append(f"{word} {coords}")
    vec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tx_file = tmp_path / "target_x.txt"
    tx_file.write_text("# Target X terms\nengineer\nscientist\n", encoding="utf-8")
    ty_file = tmp_path / "target_y.txt"
    ty_file.write_text("nurse\nteacher\n", encoding="utf-8")

    pass_code = cli_main(
        [
            "audit-embeddings",
            str(vec_path),
            "--target-x",
            f"@{tx_file}",
            "--target-y",
            str(ty_file),
            "--attr-a",
            "he,man",
            "--attr-b",
            "she,woman",
            "--max-abs-effect-size",
            "2.5",
            "--n-permutations",
            "50",
            "--strict",
        ]
    )
    assert pass_code == 0

    bad_ext = tmp_path / "vectors.bin"
    bad_ext.write_text("bad", encoding="utf-8")
    assert (
        cli_main(
            [
                "audit-embeddings",
                str(bad_ext),
                "--target-x",
                "engineer",
                "--target-y",
                "nurse",
                "--attr-a",
                "he",
                "--attr-b",
                "she",
            ]
        )
        == 2
    )

    assert (
        cli_main(
            [
                "audit-embeddings",
                str(vec_path),
                "--target-x",
                f"@{tmp_path / 'missing.txt'}",
                "--target-y",
                "nurse",
                "--attr-a",
                "he",
                "--attr-b",
                "she",
            ]
        )
        == 2
    )
