"""Metrics Engine orchestrator for evaluation metric calculation.

Invokes stateless metric implementations, collects individual metric outputs,
and assembles consolidated MetricsArtifact objects.
"""

import logging
from typing import Any, Dict, Optional

from rf_signal_classification.core import TransformationError
from rf_signal_classification.metrics.artifact import MetricsArtifact
from rf_signal_classification.metrics.config import MetricsConfig
from rf_signal_classification.metrics.factory import MetricFactory
from rf_signal_classification.models import PredictionArtifact

logger = logging.getLogger(__name__)


class MetricsEngine:
    """Orchestrator responsible solely for computing and assembling evaluation metrics."""

    def __init__(self, config: Optional[MetricsConfig] = None) -> None:
        """Initialize MetricsEngine.

        Args:
            config: Optional MetricsConfig instance.
        """
        self.config = config if config is not None else MetricsConfig()

    def compute(self, artifact: PredictionArtifact) -> MetricsArtifact:
        """Compute all configured metrics for input PredictionArtifact.

        Args:
            artifact: Input PredictionArtifact instance.

        Returns:
            Consolidated MetricsArtifact containing all computed scalar and array metrics.

        Raises:
            TransformationError: If PredictionArtifact is invalid or computation fails.
        """
        if not isinstance(artifact, PredictionArtifact):
            raise TransformationError(f"MetricsEngine expects PredictionArtifact, got {type(artifact)}")

        try:
            scalar_metrics: Dict[str, float] = {}
            confusion_mat: Optional[Any] = None
            per_class_acc: Optional[Dict[str, float]] = None

            for m_name in self.config.metrics_list:
                metric_inst = MetricFactory.create(m_name, self.config)
                val = metric_inst.compute(artifact)

                if m_name == "confusion_matrix":
                    confusion_mat = val
                elif m_name == "per_class_accuracy":
                    per_class_acc = val
                else:
                    scalar_metrics[m_name] = float(val)

            return MetricsArtifact(
                metrics=scalar_metrics,
                confusion_matrix=confusion_mat,
                per_class_accuracy=per_class_acc,
                metadata=dict(artifact.metadata),
            )
        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"MetricsEngine calculation failed: {str(e)}") from e


__all__ = ["MetricsEngine"]
