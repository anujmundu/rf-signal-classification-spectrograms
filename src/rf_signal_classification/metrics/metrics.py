"""Stateless metric implementations.

Provides independent, stateless metric classes:
- AccuracyMetric
- PrecisionMetric
- RecallMetric
- F1ScoreMetric
- ConfusionMatrixMetric
- PerClassAccuracyMetric
"""

import logging
from typing import Any, Dict, Tuple

numpy_installed = True
import numpy as np

try:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from rf_signal_classification.core import TransformationError
from rf_signal_classification.metrics.base_metric import BaseMetric
from rf_signal_classification.metrics.registry import MetricRegistry
from rf_signal_classification.models import PredictionArtifact

logger = logging.getLogger(__name__)


def _extract_preds_and_targets(artifact: PredictionArtifact) -> Tuple[np.ndarray, np.ndarray]:
    """Helper to extract and validate numpy arrays for predictions and targets."""
    if artifact.targets is None:
        raise TransformationError("PredictionArtifact does not contain target labels.")

    preds = np.asarray(artifact.predicted_classes)
    targets = np.asarray(artifact.targets)

    # Flatten if 0D scalar or 1D array
    preds = np.atleast_1d(preds).reshape(-1)
    targets = np.atleast_1d(targets).reshape(-1)

    if len(preds) != len(targets):
        raise TransformationError(f"Predictions length ({len(preds)}) mismatches targets length ({len(targets)}).")

    return preds, targets


@MetricRegistry.register_metric("accuracy")
class AccuracyMetric(BaseMetric):
    """Stateless accuracy classification metric."""

    @property
    def name(self) -> str:
        return "accuracy"

    def compute(self, artifact: PredictionArtifact) -> float:
        preds, targets = _extract_preds_and_targets(artifact)
        if len(targets) == 0:
            return 0.0
        if HAS_SKLEARN:
            return float(accuracy_score(targets, preds))
        return float(np.mean(preds == targets))


@MetricRegistry.register_metric("precision")
class PrecisionMetric(BaseMetric):
    """Stateless precision classification metric."""

    def __init__(self, average: str = "macro", zero_division: float = 0.0) -> None:
        self.average = average
        self.zero_division = zero_division

    @property
    def name(self) -> str:
        return "precision"

    def compute(self, artifact: PredictionArtifact) -> float:
        preds, targets = _extract_preds_and_targets(artifact)
        if len(targets) == 0:
            return 0.0

        if HAS_SKLEARN:
            return float(precision_score(targets, preds, average=self.average, zero_division=self.zero_division))
        
        classes = np.unique(np.concatenate([preds, targets]))
        precisions = []
        for c in classes:
            tp = np.sum((preds == c) & (targets == c))
            fp = np.sum((preds == c) & (targets != c))
            denom = tp + fp
            p = tp / denom if denom > 0 else self.zero_division
            precisions.append(p)
        return float(np.mean(precisions)) if precisions else 0.0


@MetricRegistry.register_metric("recall")
class RecallMetric(BaseMetric):
    """Stateless recall classification metric."""

    def __init__(self, average: str = "macro", zero_division: float = 0.0) -> None:
        self.average = average
        self.zero_division = zero_division

    @property
    def name(self) -> str:
        return "recall"

    def compute(self, artifact: PredictionArtifact) -> float:
        preds, targets = _extract_preds_and_targets(artifact)
        if len(targets) == 0:
            return 0.0

        if HAS_SKLEARN:
            return float(recall_score(targets, preds, average=self.average, zero_division=self.zero_division))

        classes = np.unique(np.concatenate([preds, targets]))
        recalls = []
        for c in classes:
            tp = np.sum((preds == c) & (targets == c))
            fn = np.sum((preds != c) & (targets == c))
            denom = tp + fn
            r = tp / denom if denom > 0 else self.zero_division
            recalls.append(r)
        return float(np.mean(recalls)) if recalls else 0.0


@MetricRegistry.register_metric("f1_score")
class F1ScoreMetric(BaseMetric):
    """Stateless F1 Score classification metric."""

    def __init__(self, average: str = "macro", zero_division: float = 0.0) -> None:
        self.average = average
        self.zero_division = zero_division

    @property
    def name(self) -> str:
        return "f1_score"

    def compute(self, artifact: PredictionArtifact) -> float:
        preds, targets = _extract_preds_and_targets(artifact)
        if len(targets) == 0:
            return 0.0

        if HAS_SKLEARN:
            return float(f1_score(targets, preds, average=self.average, zero_division=self.zero_division))

        p_metric = PrecisionMetric(average=self.average, zero_division=self.zero_division)
        r_metric = RecallMetric(average=self.average, zero_division=self.zero_division)
        p = p_metric.compute(artifact)
        r = r_metric.compute(artifact)
        denom = p + r
        return float(2.0 * p * r / denom) if denom > 0 else self.zero_division


@MetricRegistry.register_metric("confusion_matrix")
class ConfusionMatrixMetric(BaseMetric):
    """Stateless confusion matrix computation metric."""

    @property
    def name(self) -> str:
        return "confusion_matrix"

    def compute(self, artifact: PredictionArtifact) -> np.ndarray:
        preds, targets = _extract_preds_and_targets(artifact)
        if len(targets) == 0:
            return np.zeros((0, 0), dtype=np.int64)

        if HAS_SKLEARN:
            return confusion_matrix(targets, preds)

        classes = np.unique(np.concatenate([preds, targets]))
        n_classes = len(classes)
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)

        class_map = {c: i for i, c in enumerate(classes)}
        for t, p in zip(targets, preds):
            cm[class_map[t], class_map[p]] += 1
        return cm


@MetricRegistry.register_metric("per_class_accuracy")
class PerClassAccuracyMetric(BaseMetric):
    """Stateless per-class accuracy rate calculation metric."""

    @property
    def name(self) -> str:
        return "per_class_accuracy"

    def compute(self, artifact: PredictionArtifact) -> Dict[str, float]:
        preds, targets = _extract_preds_and_targets(artifact)
        if len(targets) == 0:
            return {}

        classes = np.unique(targets)
        per_class: Dict[str, float] = {}

        for c in classes:
            mask = targets == c
            c_targets = targets[mask]
            c_preds = preds[mask]
            acc = float(np.mean(c_preds == c_targets)) if len(c_targets) > 0 else 0.0
            
            # Use modulation name if available in metadata
            class_key = f"class_{c}"
            per_class[class_key] = acc

        return per_class


__all__ = [
    "AccuracyMetric",
    "PrecisionMetric",
    "RecallMetric",
    "F1ScoreMetric",
    "ConfusionMatrixMetric",
    "PerClassAccuracyMetric",
]
