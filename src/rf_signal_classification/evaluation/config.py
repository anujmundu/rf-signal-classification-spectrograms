"""Evaluation configuration dataclass.

Defines a strongly typed configuration container for model evaluation setup,
dataset naming, batch sizes, and embedded MetricsConfig.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.metrics import MetricsConfig


@dataclass(frozen=True)
class EvaluationConfig:
    """Strongly-typed configuration container for model evaluation sessions.

    Attributes:
        eval_dataset_name: Identifier string for the dataset under evaluation.
        batch_size: Batch size for read-only inference (> 0).
        metrics_config: MetricsConfig instance specifying metrics to compute.
        metadata: Optional dictionary metadata.
    """

    eval_dataset_name: str = "evaluation_dataset"
    batch_size: int = 32
    metrics_config: MetricsConfig = field(default_factory=MetricsConfig)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration parameters upon instantiation."""
        if not self.eval_dataset_name or not isinstance(self.eval_dataset_name, str):
            raise ConfigurationError("eval_dataset_name must be a non-empty string.")

        if self.batch_size <= 0:
            raise ConfigurationError(f"batch_size must be > 0, got {self.batch_size}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        d = asdict(self)
        d["metrics_config"] = self.metrics_config.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationConfig":
        """Construct EvaluationConfig from dictionary."""
        m_cfg_dict = data.get("metrics_config", {})
        m_cfg = MetricsConfig.from_dict(m_cfg_dict) if isinstance(m_cfg_dict, dict) else MetricsConfig()

        return cls(
            eval_dataset_name=str(data.get("eval_dataset_name", "evaluation_dataset")),
            batch_size=int(data.get("batch_size", 32)),
            metrics_config=m_cfg,
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["EvaluationConfig"]
