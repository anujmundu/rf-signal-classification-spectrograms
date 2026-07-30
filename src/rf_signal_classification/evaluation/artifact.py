"""Evaluation report artifact container.

Defines the strongly-typed, immutable EvaluationReport container representing model evaluation outputs,
aggregated metrics, per-class accuracies, confusion matrices, and execution metadata.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class EvaluationReport:
    """Strongly-typed container for model evaluation results.

    Attributes:
        model_name: Identifier string of the evaluated model.
        dataset_name: Name identifier of the evaluation dataset.
        total_samples: Total number of evaluated feature samples.
        metrics: Dictionary mapping metric names to computed scalar scores.
        confusion_matrix: Optional 2D confusion matrix array.
        per_class_accuracy: Optional dictionary of per-class accuracy rates.
        metadata: Evaluation session metadata dictionary.
    """

    model_name: str
    dataset_name: str
    total_samples: int
    metrics: Dict[str, float] = field(default_factory=dict)
    confusion_matrix: Optional[Any] = None
    per_class_accuracy: Optional[Dict[str, float]] = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize evaluation report to dictionary."""
        d = asdict(self)
        if self.confusion_matrix is not None:
            if hasattr(self.confusion_matrix, "tolist"):
                d["confusion_matrix"] = self.confusion_matrix.tolist()
            else:
                d["confusion_matrix"] = list(self.confusion_matrix)
        return d

    def format_summary(self) -> str:
        """Generate human-readable evaluation summary text string."""
        lines = [
            "=" * 60,
            f" EVALUATION REPORT: {self.model_name} on {self.dataset_name}",
            "=" * 60,
            f" Total Evaluated Samples: {self.total_samples:,}",
            "-" * 60,
            " SUMMARY METRICS:",
        ]
        for m_name, val in self.metrics.items():
            lines.append(f"   {m_name.upper():<22}: {val:.6f}")

        if self.per_class_accuracy:
            lines.append("-" * 60)
            lines.append(" PER-CLASS ACCURACIES:")
            for cls_key, acc in self.per_class_accuracy.items():
                lines.append(f"   {cls_key:<22}: {acc:.6f}")

        lines.append("=" * 60)
        return "\n".join(lines)


__all__ = ["EvaluationReport"]
