"""Model configuration dataclass.

Defines a strongly typed configuration container for model setup, layer dimensions,
activations, dropout rates, and target class counts.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from rf_signal_classification.core import ConfigurationError


@dataclass(frozen=True)
class ModelConfig:
    """Strongly-typed configuration container for model construction.

    Attributes:
        model_name: Registered model identifier ('mlp', 'cnn', etc.).
        num_classes: Number of output classification categories (> 0).
        input_shape: Expected input feature tensor shape tuple.
        hidden_dims: Layer dimension tuple for hidden layers.
        dropout_rate: Dropout probability (0.0 <= dropout_rate < 1.0).
        activation: Activation function name ('relu', 'gelu', 'tanh', 'leaky_relu').
        extra_params: Optional dictionary of architecture-specific parameters.
        metadata: Optional dictionary metadata.
    """

    model_name: str
    num_classes: int
    input_shape: Tuple[int, ...]
    hidden_dims: Tuple[int, ...] = (256, 128)
    dropout_rate: float = 0.2
    activation: str = "relu"
    extra_params: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration values upon instantiation."""
        if not self.model_name or not isinstance(self.model_name, str):
            raise ConfigurationError("model_name must be a non-empty string.")

        if self.num_classes <= 0:
            raise ConfigurationError(f"num_classes must be > 0, got {self.num_classes}")

        if not self.input_shape or len(self.input_shape) == 0:
            raise ConfigurationError("input_shape must be a non-empty tuple of integers.")

        if self.dropout_rate < 0.0 or self.dropout_rate >= 1.0:
            raise ConfigurationError(f"dropout_rate must be in [0.0, 1.0), got {self.dropout_rate}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        """Construct ModelConfig from dictionary."""
        return cls(
            model_name=str(data["model_name"]),
            num_classes=int(data["num_classes"]),
            input_shape=tuple(data["input_shape"]),
            hidden_dims=tuple(data.get("hidden_dims", (256, 128))),
            dropout_rate=float(data.get("dropout_rate", 0.2)),
            activation=str(data.get("activation", "relu")),
            extra_params=dict(data.get("extra_params", {})),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["ModelConfig"]
