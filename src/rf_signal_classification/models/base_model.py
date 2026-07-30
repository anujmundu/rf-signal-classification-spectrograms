"""Base model abstract class.

Defines the abstract model interface consuming FeatureArtifact objects and producing
PredictionArtifact objects while computing softmax probabilities and predicted class indices.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import numpy as np

from rf_signal_classification.core import TransformationError
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models.artifact import PredictionArtifact
from rf_signal_classification.models.config import ModelConfig


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute numerically stable softmax along specified axis."""
    e_x = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


class BaseModel(ABC):
    """Abstract base class for all signal classification models."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize BaseModel with ModelConfig.

        Args:
            config: ModelConfig instance.
        """
        self.config = config

    def forward(self, artifact: Any) -> PredictionArtifact:
        """Execute model forward pass consuming FeatureArtifact and producing PredictionArtifact.

        Args:
            artifact: Input FeatureArtifact instance.

        Returns:
            PredictionArtifact containing raw logits, softmax probabilities, and class indices.

        Raises:
            TransformationError: If forward pass fails.
        """
        if not isinstance(artifact, FeatureArtifact):
            raise TransformationError(f"BaseModel forward expects FeatureArtifact, got {type(artifact)}")

        tensor = artifact.tensor
        metadata_copy = dict(artifact.metadata)
        metadata_copy["model_name"] = self.config.model_name

        raw_logits = self._forward_tensor(tensor)

        # Convert to numpy array if tensor/PyTorch output
        if hasattr(raw_logits, "detach"):
            logits_arr = raw_logits.detach().cpu().numpy()
        else:
            logits_arr = np.asarray(raw_logits)

        # Ensure floating dtype
        logits_arr = logits_arr.astype(np.float32)

        # Compute softmax probabilities and predicted classes
        probabilities = _softmax(logits_arr, axis=-1)
        predicted_classes = np.argmax(logits_arr, axis=-1)

        return PredictionArtifact(
            logits=logits_arr,
            probabilities=probabilities,
            predicted_classes=predicted_classes,
            targets=artifact.labels,
            snrs=artifact.snrs,
            metadata=metadata_copy,
        )

    def __call__(self, artifact: Any) -> PredictionArtifact:
        """Callable shorthand delegating to forward(artifact)."""
        return self.forward(artifact)

    @abstractmethod
    def _forward_tensor(self, tensor: Any) -> Any:
        """Subclasses implement specific model forward pass given feature tensor.

        Args:
            tensor: Extracted feature tensor from FeatureArtifact.

        Returns:
            Raw unnormalized model logits tensor/array of shape (batch_size, num_classes) or (num_classes,).
        """
        pass


__all__ = ["BaseModel"]
