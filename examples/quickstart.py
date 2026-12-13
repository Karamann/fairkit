"""End-to-end fairkit quickstart: tabular audit, WEAT embedding audit, and Model Card export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fairkit import (
    audit_classifier,
    audit_embeddings,
    export_html,
    export_markdown,
)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Train a simple binary classifier on synthetic tabular data
    n_samples = 400
    groups = np.array(["Group_A"] * 200 + ["Group_B"] * 200)
    x_signal = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    # Introduce a subgroup shift so the audit surfaces disparity
    x_biased = np.where(groups == "Group_A", x_signal + 0.55, x_signal - 0.55)
    features = np.column_stack([x_biased, rng.normal(size=n_samples)])
    y_true = (x_signal + rng.normal(scale=0.4, size=n_samples) > 0).astype(int)

    clf = LogisticRegression(random_state=42)
    clf.fit(features, y_true)
    y_pred = clf.predict(features)

    tabular_result = audit_classifier(
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
        model_name="HiringScreener-v1",
        attribute_name="demographic_group",
        privileged_group="Group_A",
    )

    # 2. Run a WEAT embedding bias audit on synthetic 3D vectors
    embeddings = {
        "executive": np.array([0.92, 0.12, 0.05]),
        "engineer": np.array([0.89, 0.08, 0.10]),
        "architect": np.array([0.94, 0.05, 0.02]),
        "scientist": np.array([0.91, 0.10, 0.04]),
        "homemaker": np.array([0.10, 0.93, 0.05]),
        "nurse": np.array([0.15, 0.90, 0.08]),
        "counselor": np.array([0.08, 0.95, 0.03]),
        "teacher": np.array([0.12, 0.92, 0.06]),
        "he": np.array([0.98, 0.02, 0.01]),
        "man": np.array([0.96, 0.06, 0.04]),
        "she": np.array([0.03, 0.97, 0.02]),
        "woman": np.array([0.05, 0.95, 0.05]),
    }

    embedding_result = audit_embeddings(
        embeddings=embeddings,
        target_x=["executive", "engineer", "architect", "scientist"],
        target_y=["homemaker", "nurse", "counselor", "teacher"],
        attribute_a=["he", "man"],
        attribute_b=["she", "woman"],
        test_name="Career vs. Family Association (WEAT)",
        n_permutations=1000,
        seed=42,
    )

    # 3. Export MODEL_CARD.md and standalone audit_report.html
    out_dir = Path("examples_output")
    md_path = export_markdown(
        out_dir / "MODEL_CARD.md",
        tabular=tabular_result,
        embedding=embedding_result,
    )
    html_path = export_html(
        out_dir / "audit_report.html",
        tabular=tabular_result,
        embedding=embedding_result,
    )

    print(f"Tabular Audit Passed  : {tabular_result.passed}")
    print(f"  Accuracy            : {tabular_result.overall_accuracy:.4f}")
    print(f"  Demographic Parity  : {tabular_result.demographic_parity_diff:.4f}")
    print(f"  Disparate Impact    : {tabular_result.disparate_impact_ratio:.4f}")
    print(f"Embedding Audit Passed: {embedding_result.passed}")
    print(f"  Cohen's d           : {embedding_result.effect_size_d:.4f}")
    print(f"  Permutation p-value : {embedding_result.p_value:.4f}")
    print(f"Generated reports     : {md_path} and {html_path}")


if __name__ == "__main__":
    main()
