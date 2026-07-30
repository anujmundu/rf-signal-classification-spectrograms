"""Metrics artifact data container.

Defines the strongly-typed MetricsArtifact container representing consolidated evaluation metric
results, per-class accuracies, confusion matrices, and metadata.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class MetricsArtifact:
    """Strongly-typed container for computed metric results.

    Attributes:
        metrics: Dictionary mapping metric names to scalar values (e.g. {'accuracy': 0.85, 'f1_score': 0.84}).
        confusion_matrix: Optional confusion matrix 2D array.
        per_class_accuracy: Optional dictionary mapping class names/indices to per-class accuracy values.
        metadata: Metadata dictionary preserved from PredictionArtifact.
    """

    metrics: Dict[str, float] = field(default_factory=dict)
    confusion_matrix: Optional[Any] = None
    per_class_accuracy: Optional[Dict[str, float]] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metrics artifact metadata and scalar metrics to dictionary."""
        d = asdict(self)
        if self.confusion_matrix is not None:
            if hasattr(self.confusion_matrix, "tolist"):
                d["confusion_matrix"] = self.confusion_matrix.tolist()
            else:
                d["confusion_matrix"] = list(self.confusion_matrix)
        return d


__all__ = ["MetricsArtifact"]
