"""Deployment Loader for validating and restoring exported model packages.

Loads deployment package manifests, validates SHA256 file checksums, verifies package metadata,
restores BaseModel instances, and configures evaluation mode.
"""

import json
import logging
from pathlib import Path
from typing import Tuple

import torch

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.deployment.artifact import DeploymentArtifact
from rf_signal_classification.deployment.exporter import compute_file_sha256
from rf_signal_classification.models import BaseModel, ModelConfig, ModelFactory

logger = logging.getLogger(__name__)


class DeploymentLoader:
    """Loader restoring and validating exported model deployment packages."""

    @staticmethod
    def load_package(package_path: str, device: str = "cpu") -> Tuple[BaseModel, DeploymentArtifact]:
        """Load, validate, and restore model package from disk directory or manifest path.

        Args:
            package_path: Directory path or 'deployment_artifact.json' path string.
            device: Hardware device string ('cpu', 'cuda').

        Returns:
            Tuple of (restored BaseModel in eval mode, DeploymentArtifact manifest).

        Raises:
            ConfigurationError: If package manifest or files are missing/invalid.
            TransformationError: If SHA256 checksum verification fails (corrupted package) or loading fails.
        """
        path = Path(package_path)
        if path.is_dir():
            manifest_file = path / "deployment_artifact.json"
        elif path.name == "deployment_artifact.json":
            manifest_file = path
        else:
            manifest_file = path.parent / "deployment_artifact.json"

        if not manifest_file.exists():
            raise ConfigurationError(f"Deployment manifest '{manifest_file}' does not exist.")

        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            artifact = DeploymentArtifact(
                exported_model_path=str(data["exported_model_path"]),
                deployment_format=str(data["deployment_format"]),
                export_timestamp=str(data["export_timestamp"]),
                checksum=str(data["checksum"]),
                package_version=str(data["package_version"]),
                framework_version=str(data["framework_version"]),
                model_architecture=str(data["model_architecture"]),
                config_snapshot=dict(data.get("config_snapshot", {})),
                metadata=dict(data.get("metadata", {})),
            )
        except Exception as e:
            if isinstance(e, ConfigurationError):
                raise
            raise ConfigurationError(f"Failed to parse deployment manifest '{manifest_file}': {str(e)}") from e

        # 1. Validate weights file existence
        weights_path = Path(artifact.exported_model_path)
        if not weights_path.exists():
            raise TransformationError(f"Exported model weights file '{weights_path}' is missing.")

        # 2. Validate SHA256 Checksum
        computed_checksum = compute_file_sha256(str(weights_path))
        if computed_checksum != artifact.checksum:
            raise TransformationError(
                f"Deployment package checksum mismatch (corrupted artifact)! "
                f"Expected '{artifact.checksum}', calculated '{computed_checksum}'."
            )

        # 3. Restore BaseModel instance
        try:
            m_config_dict = artifact.config_snapshot.get("model_config")
            if not m_config_dict:
                raise TransformationError("Missing 'model_config' in deployment artifact config snapshot.")

            model_config = ModelConfig.from_dict(m_config_dict)
            model = ModelFactory.create(model_config)

            # Load PyTorch state dict payload
            payload = torch.load(weights_path, map_location=device, weights_only=True)
            if isinstance(payload, dict) and "state_dict" in payload:
                model.net.load_state_dict(payload["state_dict"])
            elif isinstance(payload, dict):
                model.net.load_state_dict(payload)

            # Move to target device and set read-only eval mode
            model.net.to(device)
            model.net.eval()

            logger.info(f"Successfully loaded and validated deployment package '{artifact.model_architecture}' on '{device}'")
            return model, artifact

        except Exception as e:
            if isinstance(e, (ConfigurationError, TransformationError)):
                raise
            raise TransformationError(f"Failed to restore model from '{weights_path}': {str(e)}") from e


__all__ = ["DeploymentLoader"]
