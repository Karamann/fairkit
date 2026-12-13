"""Tabular classification fairness auditing metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score, confusion_matrix

_FLOAT_TOL = 1e-12


@dataclass(frozen=True)
class SubgroupMetrics:
    """Classification performance and selection metrics for a single subgroup."""

    group: str
    count: int
    positive_rate: float
    tpr: float
    fpr: float
    precision: float

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of subgroup metrics."""
        return {
            "group": self.group,
            "count": int(self.count),
            "positive_rate": float(self.positive_rate),
            "tpr": float(self.tpr),
            "fpr": float(self.fpr),
            "precision": float(self.precision),
        }


@dataclass(frozen=True)
class TabularAuditResult:
    """Aggregated fairness audit results for a binary tabular classifier."""

    model_name: str
    attribute_name: str
    overall_accuracy: float
    demographic_parity_diff: float
    disparate_impact_ratio: float
    equal_opportunity_diff: float
    average_odds_diff: float
    subgroups: tuple[SubgroupMetrics, ...]
    max_dp_diff: float = 0.10
    min_di_ratio: float = 0.80
    max_eo_diff: float = 0.10
    privileged_group: str | None = None

    @property
    def passed(self) -> bool:
        """Return True if all configured fairness thresholds are satisfied."""
        return (
            self.demographic_parity_diff <= self.max_dp_diff + _FLOAT_TOL
            and self.disparate_impact_ratio + _FLOAT_TOL >= self.min_di_ratio
            and self.equal_opportunity_diff <= self.max_eo_diff + _FLOAT_TOL
        )

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the tabular fairness audit."""
        return {
            "model_name": self.model_name,
            "attribute_name": self.attribute_name,
            "privileged_group": self.privileged_group,
            "passed": bool(self.passed),
            "overall_accuracy": float(self.overall_accuracy),
            "demographic_parity_diff": float(self.demographic_parity_diff),
            "disparate_impact_ratio": float(self.disparate_impact_ratio),
            "equal_opportunity_diff": float(self.equal_opportunity_diff),
            "average_odds_diff": float(self.average_odds_diff),
            "thresholds": {
                "max_dp_diff": float(self.max_dp_diff),
                "min_di_ratio": float(self.min_di_ratio),
                "max_eo_diff": float(self.max_eo_diff),
            },
            "subgroups": [sg.summary_dict() for sg in self.subgroups],
        }


def _to_binary_int_array(values: ArrayLike, name: str) -> np.ndarray:
    """Convert a 1D array-like to a binary int64 numpy array containing only {0, 1}."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array-like, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if arr.dtype == np.bool_:
        return arr.astype(np.int64)

    try:
        numeric = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain binary values (0 or 1).") from exc

    if np.isnan(numeric).any() or not np.isin(numeric, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only binary values (0 or 1).")

    return numeric.astype(np.int64)


def _compute_subgroup_metrics(
    group_label: str,
    yt_group: np.ndarray,
    yp_group: np.ndarray,
) -> SubgroupMetrics:
    """Compute confusion-matrix-derived fairness metrics for one subgroup."""
    tn, fp, fn, tp = confusion_matrix(yt_group, yp_group, labels=[0, 1]).ravel()
    count = int(yt_group.size)
    positive_rate = float(np.mean(yp_group == 1))
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    return SubgroupMetrics(
        group=group_label,
        count=count,
        positive_rate=positive_rate,
        tpr=tpr,
        fpr=fpr,
        precision=precision,
    )


def audit_classifier(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_features: ArrayLike,
    *,
    model_name: str = "Classifier",
    attribute_name: str = "sensitive_attribute",
    max_dp_diff: float = 0.10,
    min_di_ratio: float = 0.80,
    max_eo_diff: float = 0.10,
    privileged_group: Any | None = None,
) -> TabularAuditResult:
    """Audit a binary classifier's predictions across sensitive attribute subgroups.

    Args:
        y_true: Ground-truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).
        sensitive_features: Group membership labels aligned with ``y_true`` and ``y_pred``.
        model_name: Human-readable model identifier for reporting.
        attribute_name: Name of the audited sensitive attribute.
        max_dp_diff: Maximum allowed demographic parity difference.
        min_di_ratio: Minimum allowed disparate impact ratio.
        max_eo_diff: Maximum allowed equal opportunity difference.
        privileged_group: Optional reference subgroup for disparate impact ratio. If omitted,
            the subgroup with the highest positive prediction rate is used as reference.

    Returns:
        A ``TabularAuditResult`` containing overall accuracy, fairness metrics, and subgroup stats.
    """
    if max_dp_diff < 0:
        raise ValueError("max_dp_diff must be non-negative.")
    if min_di_ratio < 0 or min_di_ratio > 1:
        raise ValueError("min_di_ratio must be in [0.0, 1.0].")
    if max_eo_diff < 0:
        raise ValueError("max_eo_diff must be non-negative.")

    yt = _to_binary_int_array(y_true, "y_true")
    yp = _to_binary_int_array(y_pred, "y_pred")
    groups_raw = np.asarray(sensitive_features, dtype=object)

    if groups_raw.ndim != 1:
        raise ValueError(
            f"sensitive_features must be a 1D array-like, got shape {groups_raw.shape}."
        )
    if not (yt.size == yp.size == groups_raw.size):
        raise ValueError(
            "y_true, y_pred, and sensitive_features must have the same length "
            f"(got {yt.size}, {yp.size}, {groups_raw.size})."
        )

    groups = np.array([str(g) for g in groups_raw], dtype=object)
    unique_groups = sorted(set(groups.tolist()))
    if len(unique_groups) < 2:
        raise ValueError(
            f"At least 2 distinct subgroups are required for auditing, found {len(unique_groups)}."
        )

    subgroups = tuple(
        _compute_subgroup_metrics(
            group_label=grp,
            yt_group=yt[groups == grp],
            yp_group=yp[groups == grp],
        )
        for grp in unique_groups
    )

    subgroup_by_name = {sg.group: sg for sg in subgroups}
    priv_label: str | None = None
    if privileged_group is not None:
        priv_label = str(privileged_group)
        if priv_label not in subgroup_by_name:
            raise ValueError(
                f"privileged_group {privileged_group!r} not found in sensitive_features "
                f"(available: {unique_groups})."
            )

    pos_rates = [sg.positive_rate for sg in subgroups]
    tprs = [sg.tpr for sg in subgroups]
    fprs = [sg.fpr for sg in subgroups]

    min_rate = min(pos_rates)
    max_rate = max(pos_rates)
    ref_rate = subgroup_by_name[priv_label].positive_rate if priv_label is not None else max_rate

    dp_diff = float(max_rate - min_rate)
    di_ratio = (1.0 if max_rate == 0.0 else 0.0) if ref_rate == 0.0 else float(min_rate / ref_rate)

    eo_diff = float(max(tprs) - min(tprs))
    fpr_diff = float(max(fprs) - min(fprs))
    ao_diff = float(0.5 * (eo_diff + fpr_diff))
    overall_acc = float(accuracy_score(yt, yp))

    return TabularAuditResult(
        model_name=model_name,
        attribute_name=attribute_name,
        overall_accuracy=overall_acc,
        demographic_parity_diff=dp_diff,
        disparate_impact_ratio=di_ratio,
        equal_opportunity_diff=eo_diff,
        average_odds_diff=ao_diff,
        subgroups=subgroups,
        max_dp_diff=float(max_dp_diff),
        min_di_ratio=float(min_di_ratio),
        max_eo_diff=float(max_eo_diff),
        privileged_group=priv_label,
    )
