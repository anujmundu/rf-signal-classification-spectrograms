"""Deployment Manager public entry point orchestrator.

Orchestrates model export, deployment package validation, model reloading,
and Predictor instantiation across deployment lifecycles.
"""

import logging
from typing import Tuple

from rf_signal_classification.deployment.artifact import DeploymentArtifact
from rf_signal_classification.deployment.config import DeploymentConfig
from rf_signal_classification.deployment.exporter import ExporterFactory
from rf_signal_classification.deployment.loader import DeploymentLoader
from rf_signal_classification.deployment.predictor import Predictor
from rf_signal_classification.models import BaseModel

logger = logging.getLogger(__name__)


class DeploymentManager:
    """Public orchestration entry point for the Deployment Subsystem."""

    @staticmethod
    def export_model(model: BaseModel, config: DeploymentConfig) -> DeploymentArtifact:
        """Export a trained model into a self-describing deployment package.

        Args:
            model: Trained BaseModel instance.
            config: DeploymentConfig instance.

        Returns:
            DeploymentArtifact container.
        """
        exporter = ExporterFactory.create(config.deployment_format)
        return exporter.export(model, config)

    @staticmethod
    def load_model(package_path: str, device: str = "cpu") -> Tuple[BaseModel, DeploymentArtifact]:
        """Load and validate an exported deployment model package.

        Args:
            package_path: Package directory or manifest path string.
            device: Hardware device string ('cpu', 'cuda').

        Returns:
            Tuple of (restored BaseModel in eval mode, DeploymentArtifact).
        """
        return DeploymentLoader.load_package(package_path, device=device)

    @staticmethod
    def create_predictor(package_path: str, device: str = "cpu") -> Predictor:
        """Instantiate a Predictor for an exported deployment package.

        Args:
            package_path: Package directory or manifest path string.
            device: Hardware device string ('cpu', 'cuda').

        Returns:
            Predictor instance.
        """
        return Predictor.from_package(package_path, device=device)

    @staticmethod
    def validate_package(package_path: str) -> bool:
        """Validate deployment package integrity and SHA256 checksum without raising exceptions.

        Args:
            package_path: Package directory or manifest path string.

        Returns:
            True if valid, False if corrupted or invalid.
        """
        try:
            DeploymentLoader.load_package(package_path, device="cpu")
            return True
        except Exception as e:
            logger.warning(f"Deployment package validation failed for '{package_path}': {str(e)}")
            return False


__all__ = ["DeploymentManager"]
