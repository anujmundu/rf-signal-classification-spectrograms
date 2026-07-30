"""Base metric abstract class.

Defines the stateless evaluation metric calculation interface consuming PredictionArtifact objects.
"""

from abc import ABC, abstractmethod
from typing import Any

from rf_signal_classification.models import PredictionArtifact


class BaseMetric(ABC):
    """Abstract base class for all stateless evaluation metric implementations."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return metric identifier name."""
        pass

    @abstractmethod
    def compute(self, artifact: PredictionArtifact) -> Any:
        """Statelessly compute metric result solely from PredictionArtifact.

        Args:
            artifact: PredictionArtifact object containing predictions and targets.

        Returns:
            Computed metric scalar value or array/dict result.

        Raises:
            TransformationError: If metric calculation fails or targets missing.
        """
        pass


__all__ = ["BaseMetric"]
