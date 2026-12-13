"""fairkit: Local-first, zero-telemetry ML fairness and embedding bias auditing."""

from fairkit.embeddings import EmbeddingAuditResult, audit_embeddings
from fairkit.report import export_html, export_markdown, render_markdown
from fairkit.tabular import SubgroupMetrics, TabularAuditResult, audit_classifier

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SubgroupMetrics",
    "TabularAuditResult",
    "audit_classifier",
    "EmbeddingAuditResult",
    "audit_embeddings",
    "render_markdown",
    "export_markdown",
    "export_html",
]
