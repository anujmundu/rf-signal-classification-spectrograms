"""Base evaluator abstract class.

Defines the evaluation interface consuming trained BaseModel instances and FeatureArtifact
collections to produce EvaluationReport containers.
"""

from abc import ABC, abstractmethod
from typing import Sequence

from rf_signal_classification.evaluation.artifact import EvaluationReport
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models import BaseModel


class BaseEvaluator(ABC):
    """Abstract base class for all model evaluators."""

    @abstractmethod
    def evaluate(self, model: BaseModel, artifacts: Sequence[FeatureArtifact]) -> EvaluationReport:
        """Evaluate trained model on feature artifacts and produce EvaluationReport.

        Args:
            model: Trained BaseModel instance.
            artifacts: Sequence of FeatureArtifact objects.

        Returns:
            EvaluationReport containing computed metric scores and metadata.

        Raises:
            TransformationError: If evaluation fails.
        """
        pass


__all__ = ["BaseEvaluator"]
