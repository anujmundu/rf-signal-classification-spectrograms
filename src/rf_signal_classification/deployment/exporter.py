"""Exporter subsystem for generating self-describing model deployment packages.

Implements a pluggable exporter framework (BaseModelExporter, ExporterFactory, PyTorchCheckpointExporter)
to allow future extension to TorchScript, ONNX, and TensorRT formats without modifying core deployment logic.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Type

import torch

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.deployment.artifact import DeploymentArtifact
from rf_signal_classification.deployment.config import DeploymentConfig
from rf_signal_classification.models import BaseModel

logger = logging.getLogger(__name__)


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA256 hexadecimal checksum of a file on disk."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


class BaseModelExporter(ABC):
    """Abstract base class for pluggable model exporters."""

    @property
    @abstractmethod
    def format_name(self) -> str:
        """Name string of the deployment format supported by this exporter."""
        pass

    @abstractmethod
    def export(self, model: BaseModel, config: DeploymentConfig) -> DeploymentArtifact:
        """Export trained model and write self-describing deployment package artifacts.

        Args:
            model: Trained BaseModel instance.
            config: DeploymentConfig instance.

        Returns:
            DeploymentArtifact container summarizing the exported deployment package.

        Raises:
            TransformationError: If export fails.
        """
        pass


class PyTorchCheckpointExporter(BaseModelExporter):
    """Native PyTorch checkpoint model exporter."""

    @property
    def format_name(self) -> str:
        return "pytorch"

    def export(self, model: BaseModel, config: DeploymentConfig) -> DeploymentArtifact:
        """Export native PyTorch state dict and write deployment package metadata.

        Args:
            model: Trained BaseModel instance.
            config: DeploymentConfig instance.

        Returns:
            DeploymentArtifact container.
        """
        if not isinstance(model, BaseModel):
            raise TransformationError(f"PyTorchCheckpointExporter expects BaseModel, got {type(model)}")

        try:
            timestamp_str = datetime.now(timezone.utc).isoformat()
            pkg_name = f"{model.config.model_name}_{config.package_version}_{config.deployment_format}"
            pkg_dir = Path(config.export_dir) / pkg_name
            pkg_dir.mkdir(parents=True, exist_ok=True)

            weights_path = pkg_dir / "model_weights.pt"

            # Save state dict and model config
            payload = {
                "state_dict": model.net.state_dict() if hasattr(model, "net") else {},
                "model_config": model.config.to_dict(),
            }
            torch.save(payload, weights_path)

            # Compute SHA256 checksum of weights file
            checksum = compute_file_sha256(str(weights_path))

            # Assemble configuration snapshot
            config_snapshot = {
                "model_config": model.config.to_dict(),
                "deployment_config": config.to_dict(),
            }

            artifact = DeploymentArtifact(
                exported_model_path=str(weights_path.resolve()),
                deployment_format=self.format_name,
                export_timestamp=timestamp_str,
                checksum=checksum,
                package_version=config.package_version,
                framework_version=torch.__version__,
                model_architecture=model.config.model_name,
                config_snapshot=config_snapshot,
                metadata=dict(config.metadata),
            )

            # Save deployment_artifact.json manifest in package directory
            manifest_path = pkg_dir / "deployment_artifact.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(artifact.to_dict(), f, indent=2)

            logger.info(f"Exported PyTorch model package to '{pkg_dir}' (checksum: {checksum[:8]}...)")
            return artifact

        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"PyTorch model export failed: {str(e)}") from e


class ExporterFactory:
    """Factory registry for creating pluggable BaseModelExporter instances."""

    _exporters: Dict[str, Type[BaseModelExporter]] = {
        "pytorch": PyTorchCheckpointExporter,
    }

    @classmethod
    def register(cls, format_name: str, exporter_cls: Type[BaseModelExporter]) -> None:
        """Register a new model exporter implementation."""
        fmt = format_name.lower()
        if fmt in cls._exporters:
            raise ConfigurationError(f"Exporter for format '{fmt}' is already registered.")
        cls._exporters[fmt] = exporter_cls

    @classmethod
    def create(cls, format_name: str) -> BaseModelExporter:
        """Instantiate exporter for requested format name."""
        fmt = format_name.lower()
        exporter_cls = cls._exporters.get(fmt)
        if exporter_cls is None:
            raise ConfigurationError(
                f"Unsupported export format '{format_name}'. Available: {list(cls._exporters.keys())}"
            )
        return exporter_cls()


__all__ = ["BaseModelExporter", "PyTorchCheckpointExporter", "ExporterFactory", "compute_file_sha256"]
