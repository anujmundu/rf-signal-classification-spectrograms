"""Deployment artifact data container.

Defines the strongly-typed, immutable DeploymentArtifact representing self-describing, versioned
deployment packages containing exported model paths, checksums, framework versions, and model configuration snapshots.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class DeploymentArtifact:
    """Strongly-typed, immutable record of an exported deployment artifact package.

    Attributes:
        exported_model_path: File path string to the exported model weights/binary.
        deployment_format: Deployment format string ('pytorch', 'torchscript', 'onnx', 'tensorrt').
        export_timestamp: ISO 8601 string of export completion time.
        checksum: SHA256 hexadecimal checksum of the exported model file.
        package_version: Version string of the deployment package (e.g. '1.0.0').
        framework_version: Version string of the underlying framework (e.g. PyTorch version).
        model_architecture: Model architecture identifier (e.g. 'cnn', 'mlp').
        config_snapshot: Full snapshot dictionary of model and feature configurations.
        metadata: Optional deployment session metadata dictionary.
    """

    exported_model_path: str
    deployment_format: str
    export_timestamp: str
    checksum: str
    package_version: str
    framework_version: str
    model_architecture: str
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize deployment artifact metadata to dictionary."""
        return asdict(self)

    def format_summary(self) -> str:
        """Generate human-readable deployment artifact summary text."""
        lines = [
            "=" * 60,
            f" DEPLOYMENT ARTIFACT SUMMARY ({self.model_architecture.upper()})",
            "=" * 60,
            f" Package Version  : {self.package_version}",
            f" Deployment Format: {self.deployment_format.upper()}",
            f" Framework Version: {self.framework_version}",
            f" Export Timestamp : {self.export_timestamp}",
            f" SHA256 Checksum  : {self.checksum}",
            f" Model Path       : {self.exported_model_path}",
            "=" * 60,
        ]
        return "\n".join(lines)


__all__ = ["DeploymentArtifact"]
