"""Predictor high-level inference interface.

Provides a clean, encapsulated inference interface accepting FeatureArtifact objects
and producing PredictionArtifact objects while automatically enforcing eval mode and disabling gradients.
"""

import logging
from typing import Optional

import torch

from rf_signal_classification.core import TransformationError
from rf_signal_classification.deployment.artifact import DeploymentArtifact
from rf_signal_classification.deployment.loader import DeploymentLoader
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models import BaseModel, PredictionArtifact

logger = logging.getLogger(__name__)


class Predictor:
    """High-level inference predictor encapsulating model loading, eval mode, and gradient disabling."""

    def __init__(
        self,
        model: BaseModel,
        artifact: DeploymentArtifact,
        device: str = "cpu",
    ) -> None:
        """Initialize Predictor with a restored model instance.

        Args:
            model: Restored BaseModel instance.
            artifact: DeploymentArtifact container.
            device: Hardware device string.
        """
        self.model = model
        self.artifact = artifact
        self.device = device

        # Automatically enforce evaluation mode
        if hasattr(self.model, "net") and hasattr(self.model.net, "eval"):
            self.model.net.eval()

    @classmethod
    def from_package(cls, package_path: str, device: str = "cpu") -> "Predictor":
        """Factory constructor loading model package from disk and instantiating Predictor.

        Args:
            package_path: Package directory or manifest path string.
            device: Hardware device string ('cpu', 'cuda').

        Returns:
            Instantiated Predictor instance.
        """
        model, artifact = DeploymentLoader.load_package(package_path, device=device)
        return cls(model=model, artifact=artifact, device=device)

    def predict(self, sample: FeatureArtifact) -> PredictionArtifact:
        """Run read-only inference on FeatureArtifact sample.

        Args:
            sample: FeatureArtifact instance.

        Returns:
            PredictionArtifact containing logits, probabilities, predicted_classes, and targets.

        Raises:
            TransformationError: If sample is invalid or inference fails.
        """
        if not isinstance(sample, FeatureArtifact):
            raise TransformationError(f"Predictor expects FeatureArtifact, got {type(sample)}")

        try:
            # Automatically enforce eval mode
            if hasattr(self.model, "net") and hasattr(self.model.net, "eval"):
                self.model.net.eval()

            # Automatically disable gradient computation
            with torch.no_grad():
                pred = self.model.forward(sample)

            # Preserve predictor and deployment metadata
            merged_metadata = dict(pred.metadata)
            merged_metadata["predictor_device"] = self.device
            merged_metadata["deployment_package_version"] = self.artifact.package_version
            merged_metadata["deployment_format"] = self.artifact.deployment_format

            return PredictionArtifact(
                logits=pred.logits,
                probabilities=pred.probabilities,
                predicted_classes=pred.predicted_classes,
                targets=pred.targets,
                snrs=pred.snrs,
                metadata=merged_metadata,
            )
        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"Predictor inference failed: {str(e)}") from e


__all__ = ["Predictor"]
