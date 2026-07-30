"""Metrics configuration dataclass.

Defines a strongly typed configuration container for MetricsEngine setup, metric selection,
averaging methods, and zero-division handling.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from rf_signal_classification.core import ConfigurationError


@dataclass(frozen=True)
class MetricsConfig:
    """Strongly-typed configuration container for metric computation setup.

    Attributes:
        metrics_list: Tuple of metric identifiers to compute.
        average_method: Averaging method for multi-class metrics ('macro', 'micro', 'weighted').
        zero_division: Value to return when division by zero occurs (0.0 or 1.0).
        metadata: Optional metadata dictionary.
    """

    metrics_list: Tuple[str, ...] = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "confusion_matrix",
        "per_class_accuracy",
    )
    average_method: str = "macro"
    zero_division: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration parameters upon instantiation."""
        if not self.metrics_list or len(self.metrics_list) == 0:
            raise ConfigurationError("metrics_list must be a non-empty tuple of metric names.")

        valid_averages = {"macro", "micro", "weighted"}
        if self.average_method.lower() not in valid_averages:
            raise ConfigurationError(
                f"Unknown average_method '{self.average_method}'. Must be one of {sorted(list(valid_averages))}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetricsConfig":
        """Construct MetricsConfig from dictionary."""
        return cls(
            metrics_list=tuple(data.get("metrics_list", ("accuracy", "precision", "recall", "f1_score"))),
            average_method=str(data.get("average_method", "macro")),
            zero_division=float(data.get("zero_division", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["MetricsConfig"]
