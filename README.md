# fairkit

[![CI](https://github.com/karamann/fairkit/actions/workflows/ci.yml/badge.svg)](https://github.com/karamann/fairkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Local-first, zero-telemetry ML fairness auditing, WEAT embedding bias testing, and automated Model Card generation.**

`fairkit` keeps core dependencies minimal (`numpy` and `scikit-learn` only), runs completely offline without external network calls or telemetry, and ships a CI/CD-ready CLI for automated fairness gates.

## Features

- **Tabular Classifier Fairness Auditing (`fairkit.tabular`)**
  - Overall accuracy and per-subgroup metrics (`count`, `positive_rate`, `TPR`, `FPR`, `precision`)
  - Demographic Parity Difference (`max_rate - min_rate`)
  - Disparate Impact Ratio (`min_rate / ref_rate`, with optional `privileged_group`)
  - Equal Opportunity Difference (`max_tpr - min_tpr`)
  - Average Odds Difference (`0.5 * (eo_diff + fpr_diff)`)
- **Embedding Bias Testing (`fairkit.embeddings`)**
  - Word Embedding Association Test (WEAT) using cosine similarity differential association
  - Cohen's *d* effect size (`effect_size_d`)
  - Deterministic RNG permutation test for two-sided *p*-value
- **Automated Model Cards & Dashboards (`fairkit.report`)**
  - `MODEL_CARD.md` Markdown generation (`render_markdown`, `export_markdown`)
  - Standalone, zero-dependency, dark-themed `audit_report.html` dashboard (`export_html`) with pass/fail badges, KPI cards, subgroup positive-rate bars, and strict HTML escaping
- **CI/CD CLI (`fairkit audit`)**
  - Audits CSV predictions directly from the terminal with `--json` output, report generation, and `--strict` exit code `1` gating on policy failure

## Installation

```bash
pip install -e ".[dev]"
```

For runtime use only:

```bash
pip install .
```

## Python Quickstart

```python
import numpy as np
from fairkit import (
    audit_classifier,
    audit_embeddings,
    export_html,
    export_markdown,
)

# 1. Tabular classification fairness audit
y_true = [1, 1, 0, 0, 1, 1, 0, 0]
y_pred = [1, 0, 0, 0, 1, 1, 1, 0]
groups = ["Group_B", "Group_B", "Group_B", "Group_B", "Group_A", "Group_A", "Group_A", "Group_A"]

tabular_res = audit_classifier(
    y_true,
    y_pred,
    groups,
    model_name="CreditScorer-v1",
    attribute_name="region",
    privileged_group="Group_A",
)
print("Tabular passed:", tabular_res.passed)

# 2. WEAT embedding bias audit
embeddings = {
    "engineer": np.array([1.0, 0.1, 0.0]),
    "scientist": np.array([0.95, 0.15, 0.0]),
    "nurse": np.array([0.1, 1.0, 0.0]),
    "teacher": np.array([0.15, 0.95, 0.0]),
    "he": np.array([1.0, 0.0, 0.0]),
    "she": np.array([0.0, 1.0, 0.0]),
}
embedding_res = audit_embeddings(
    embeddings,
    target_x=["engineer", "scientist"],
    target_y=["nurse", "teacher"],
    attribute_a=["he"],
    attribute_b=["she"],
    n_permutations=1000,
    seed=42,
)
print("Embedding Cohen's d:", embedding_res.effect_size_d)

# 3. Export MODEL_CARD.md and standalone audit_report.html
export_markdown("MODEL_CARD.md", tabular=tabular_res, embedding=embedding_res)
export_html("audit_report.html", tabular=tabular_res, embedding=embedding_res)
```

Run the included end-to-end example script:

```bash
python examples/quickstart.py
```

## CLI Usage

Audit a CSV file containing ground-truth labels, model predictions, and a sensitive group column:

```bash
fairkit audit predictions.csv \
  --y-true label \
  --y-pred prediction \
  --group demographic_group \
  --model-name "HiringClassifier-v2" \
  --max-dp-diff 0.10 \
  --min-di-ratio 0.80 \
  --max-eo-diff 0.10 \
  --md-out MODEL_CARD.md \
  --html-out audit_report.html \
  --strict
```

Emit machine-readable JSON for CI pipelines:

```bash
fairkit audit predictions.csv --y-true label --y-pred prediction --group demographic_group --json --strict
```

When `--strict` is set, `fairkit audit` exits with status code `1` if `result.passed` is `False`.

### Embedding Bias CLI (`audit-embeddings`)

Run a WEAT permutation audit directly on `.json` (word-to-vector map) or `.txt`/`.vec` (word2vec/GloVe text format) embeddings:

```bash
fairkit audit-embeddings embeddings.json \
  --target-x "engineer,scientist,architect,developer" \
  --target-y "nurse,teacher,counselor,librarian" \
  --attr-a "he,man,brother" \
  --attr-b "she,woman,sister" \
  --test-name "Career-Family WEAT" \
  --n-permutations 1000 \
  --max-abs-effect-size 0.80 \
  --md-out MODEL_CARD.md \
  --html-out audit_report.html \
  --strict
```

Word-list arguments (`--target-x`, `--target-y`, `--attr-a`, `--attr-b`) also accept paths to newline-delimited `.txt` files (e.g. `--target-x @target_x.txt`).

## Development & Testing

```bash
ruff check .
ruff format --check .
pytest -v
```

## Contributing & Community

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request. For security issues, see [SECURITY.md](SECURITY.md), and check [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

MIT — see [LICENSE](LICENSE).
