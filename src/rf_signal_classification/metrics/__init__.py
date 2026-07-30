"""Metrics Engine Subsystem.

Provides stateless evaluation metric implementations (Accuracy, Precision, Recall,
F1Score, ConfusionMatrix, PerClassAccuracy), configuration, metric registry, factory,
and MetricsEngine for producing MetricsArtifact objects.
"""

from rf_signal_classification.metrics.artifact import MetricsArtifact
from rf_signal_classification.metrics.base_metric import BaseMetric
from rf_signal_classification.metrics.config import MetricsConfig
from rf_signal_classification.metrics.engine import MetricsEngine
from rf_signal_classification.metrics.factory import MetricFactory
from rf_signal_classification.metrics.metrics import (
    AccuracyMetric,
    ConfusionMatrixMetric,
    F1ScoreMetric,
    PerClassAccuracyMetric,
    PrecisionMetric,
    RecallMetric,
)
from rf_signal_classification.metrics.registry import MetricRegistry

__all__ = [
    "MetricsArtifact",
    "MetricsConfig",
    "BaseMetric",
    "MetricRegistry",
    "MetricFactory",
    "MetricsEngine",
    "AccuracyMetric",
    "PrecisionMetric",
    "RecallMetric",
    "F1ScoreMetric",
    "ConfusionMatrixMetric",
    "PerClassAccuracyMetric",
]
