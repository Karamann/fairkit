"""Embedding bias auditing using the Word Embedding Association Test (WEAT)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_FLOAT_TOL = 1e-12


@dataclass(frozen=True)
class EmbeddingAuditResult:
    """Results from a Word Embedding Association Test (WEAT) permutation audit."""

    test_name: str
    effect_size_d: float
    p_value: float
    raw_test_statistic: float
    n_permutations: int
    max_abs_effect_size: float = 0.80

    @property
    def passed(self) -> bool:
        """Return True if the absolute Cohen's d effect size is within threshold."""
        return abs(self.effect_size_d) <= self.max_abs_effect_size + _FLOAT_TOL

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the embedding bias audit."""
        return {
            "test_name": self.test_name,
            "passed": bool(self.passed),
            "effect_size_d": float(self.effect_size_d),
            "p_value": float(self.p_value),
            "raw_test_statistic": float(self.raw_test_statistic),
            "n_permutations": int(self.n_permutations),
            "max_abs_effect_size": float(self.max_abs_effect_size),
        }


def _extract_normalized_matrix(
    embeddings: Mapping[str, ArrayLike],
    words: Sequence[str],
    set_name: str,
) -> np.ndarray:
    """Validate words exist in embeddings and return L2-normalized row vectors."""
    if not words:
        raise ValueError(f"{set_name} must not be empty.")

    missing = [w for w in words if w not in embeddings]
    if missing:
        raise ValueError(f"{set_name} contains words missing from embeddings: {missing}")

    vectors = []
    for word in words:
        vec = np.asarray(embeddings[word], dtype=np.float64)
        if vec.ndim != 1 or vec.size == 0:
            raise ValueError(
                f"Embedding for {word!r} must be a non-empty 1D vector, got shape {vec.shape}."
            )
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise ValueError(f"Embedding for {word!r} has zero L2 norm.")
        vectors.append(vec / norm)

    dims = {v.shape[0] for v in vectors}
    if len(dims) != 1:
        raise ValueError(f"Inconsistent embedding dimensions in {set_name}: {sorted(dims)}")

    return np.vstack(vectors)


def audit_embeddings(
    embeddings: Mapping[str, ArrayLike],
    target_x: Sequence[str],
    target_y: Sequence[str],
    attribute_a: Sequence[str],
    attribute_b: Sequence[str],
    *,
    test_name: str = "WEAT Bias Audit",
    n_permutations: int = 1000,
    max_abs_effect_size: float = 0.80,
    seed: int = 42,
) -> EmbeddingAuditResult:
    """Run a Word Embedding Association Test (WEAT) to measure differential bias.

    Computes differential cosine similarity between target word sets (``target_x``,
    ``target_y``) and attribute word sets (``attribute_a``, ``attribute_b``), reports
    Cohen's ``d`` effect size, and estimates a deterministic two-sided permutation
    ``p_value``.

    Args:
        embeddings: Mapping from word tokens to 1D embedding vectors.
        target_x: First target concept word list (e.g., career terms).
        target_y: Second target concept word list (e.g., family terms).
        attribute_a: First attribute word list (e.g., male terms).
        attribute_b: Second attribute word list (e.g., female terms).
        test_name: Descriptive label for this WEAT audit.
        n_permutations: Number of random partitions for the permutation p-value.
        max_abs_effect_size: Maximum acceptable ``|effect_size_d|`` for passing.
        seed: Random seed for reproducible permutation sampling.

    Returns:
        An ``EmbeddingAuditResult`` instance with Cohen's d, p-value, and test statistic.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1.")
    if max_abs_effect_size < 0:
        raise ValueError("max_abs_effect_size must be non-negative.")

    mat_x = _extract_normalized_matrix(embeddings, target_x, "target_x")
    mat_y = _extract_normalized_matrix(embeddings, target_y, "target_y")
    mat_a = _extract_normalized_matrix(embeddings, attribute_a, "attribute_a")
    mat_b = _extract_normalized_matrix(embeddings, attribute_b, "attribute_b")

    dims = {mat_x.shape[1], mat_y.shape[1], mat_a.shape[1], mat_b.shape[1]}
    if len(dims) != 1:
        raise ValueError(
            "All target and attribute embeddings must share the same dimension "
            f"(got {sorted(dims)})."
        )

    # Cosine similarities (vectors are already L2-normalized)
    s_x = (mat_x @ mat_a.T).mean(axis=1) - (mat_x @ mat_b.T).mean(axis=1)
    s_y = (mat_y @ mat_a.T).mean(axis=1) - (mat_y @ mat_b.T).mean(axis=1)

    raw_stat = float(s_x.sum() - s_y.sum())
    combined_s = np.concatenate([s_x, s_y])
    std_all = float(np.std(combined_s, ddof=0))
    effect_size_d = float((s_x.mean() - s_y.mean()) / std_all) if std_all > 0.0 else 0.0

    # Deterministic two-sided permutation test over partitions of X U Y
    rng = np.random.default_rng(seed)
    nx = len(s_x)
    n_total = combined_s.size
    abs_raw = abs(raw_stat)

    extreme_count = 0
    for _ in range(n_permutations):
        perm_idx = rng.permutation(n_total)
        perm_stat = float(combined_s[perm_idx[:nx]].sum() - combined_s[perm_idx[nx:]].sum())
        if abs(perm_stat) >= abs_raw - _FLOAT_TOL:
            extreme_count += 1

    p_value = float((extreme_count + 1) / (n_permutations + 1))

    return EmbeddingAuditResult(
        test_name=test_name,
        effect_size_d=effect_size_d,
        p_value=p_value,
        raw_test_statistic=raw_stat,
        n_permutations=int(n_permutations),
        max_abs_effect_size=float(max_abs_effect_size),
    )
