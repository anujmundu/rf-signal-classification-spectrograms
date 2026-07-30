"""Deployment configuration dataclass.

Defines a strongly typed configuration container for model deployment export,
target format, execution device, batch size, and version settings.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from rf_signal_classification.core import ConfigurationError

SUPPORTED_EXPORT_FORMATS: Tuple[str, ...] = ("pytorch", "torchscript", "onnx", "tensorrt")


@dataclass(frozen=True)
class DeploymentConfig:
    """Strongly-typed configuration container for model export and deployment.

    Attributes:
        export_dir: Target directory path for saving deployment artifact packages.
        deployment_format: Target format ('pytorch', 'torchscript', 'onnx', 'tensorrt').
        target_device: Hardware device string ('cpu', 'cuda').
        package_version: Version identifier string (e.g. '1.0.0').
        batch_size: Default batch size for predictor inference (> 0).
        metadata: Optional deployment configuration metadata dictionary.
    """

    export_dir: str = "outputs/deployments"
    deployment_format: str = "pytorch"
    target_device: str = "cpu"
    package_version: str = "1.0.0"
    batch_size: int = 32
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration parameters upon instantiation."""
        fmt = self.deployment_format.lower()
        if fmt not in SUPPORTED_EXPORT_FORMATS:
            raise ConfigurationError(
                f"Unsupported deployment_format '{self.deployment_format}'. "
                f"Must be one of {SUPPORTED_EXPORT_FORMATS}"
            )

        if not self.export_dir or not isinstance(self.export_dir, str):
            raise ConfigurationError("export_dir must be a non-empty string.")

        if self.batch_size <= 0:
            raise ConfigurationError(f"batch_size must be > 0, got {self.batch_size}")

        if not self.target_device or not isinstance(self.target_device, str):
            raise ConfigurationError("target_device must be a non-empty string.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeploymentConfig":
        """Construct DeploymentConfig from dictionary."""
        return cls(
            export_dir=str(data.get("export_dir", "outputs/deployments")),
            deployment_format=str(data.get("deployment_format", "pytorch")),
            target_device=str(data.get("target_device", "cpu")),
            package_version=str(data.get("package_version", "1.0.0")),
            batch_size=int(data.get("batch_size", 32)),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["DeploymentConfig", "SUPPORTED_EXPORT_FORMATS"]
