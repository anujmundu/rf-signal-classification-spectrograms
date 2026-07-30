"""Training configuration dataclass.

Defines a strongly typed configuration container for training setup, optimizers,
schedulers, loss functions, and checkpointing options.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from rf_signal_classification.core import ConfigurationError


@dataclass(frozen=True)
class TrainingConfig:
    """Strongly-typed configuration container for model training sessions.

    Attributes:
        epochs: Number of training epochs (> 0).
        batch_size: Training mini-batch size (> 0).
        learning_rate: Base optimizer learning rate (> 0.0).
        optimizer: Optimizer name ('sgd', 'adam', 'adamw').
        optimizer_params: Additional optimizer parameters (weight_decay, momentum, etc.).
        scheduler: Optional learning rate scheduler name (None, 'none', 'steplr', 'cosine').
        scheduler_params: Additional scheduler parameters.
        loss_function: Loss function name ('cross_entropy', 'bce').
        checkpoint_dir: Directory path for saving model checkpoints.
        save_top_k: Number of best checkpoints to retain (> 0).
        use_mixed_precision: Whether to use automatic mixed precision (AMP).
        metadata: Optional dictionary metadata.
    """

    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    optimizer: str = "adam"
    optimizer_params: Dict[str, Any] = field(default_factory=dict)
    scheduler: Optional[str] = None
    scheduler_params: Dict[str, Any] = field(default_factory=dict)
    loss_function: str = "cross_entropy"
    checkpoint_dir: str = "outputs/checkpoints"
    save_top_k: int = 1
    use_mixed_precision: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration values upon instantiation."""
        if self.epochs <= 0:
            raise ConfigurationError(f"epochs must be > 0, got {self.epochs}")

        if self.batch_size <= 0:
            raise ConfigurationError(f"batch_size must be > 0, got {self.batch_size}")

        if self.learning_rate <= 0.0:
            raise ConfigurationError(f"learning_rate must be > 0.0, got {self.learning_rate}")

        valid_optimizers = {"sgd", "adam", "adamw"}
        if self.optimizer.lower() not in valid_optimizers:
            raise ConfigurationError(
                f"Unknown optimizer '{self.optimizer}'. Must be one of {sorted(list(valid_optimizers))}"
            )

        if self.scheduler is not None and self.scheduler.lower() not in {"none", "steplr", "cosine"}:
            raise ConfigurationError(
                f"Unknown scheduler '{self.scheduler}'. Must be one of ['none', 'steplr', 'cosine']"
            )

        valid_losses = {"cross_entropy", "bce"}
        if self.loss_function.lower() not in valid_losses:
            raise ConfigurationError(
                f"Unknown loss_function '{self.loss_function}'. Must be one of {sorted(list(valid_losses))}"
            )

        if self.save_top_k < 0:
            raise ConfigurationError(f"save_top_k must be >= 0, got {self.save_top_k}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """Construct TrainingConfig from dictionary."""
        return cls(
            epochs=int(data.get("epochs", 10)),
            batch_size=int(data.get("batch_size", 32)),
            learning_rate=float(data.get("learning_rate", 1e-3)),
            optimizer=str(data.get("optimizer", "adam")),
            optimizer_params=dict(data.get("optimizer_params", {})),
            scheduler=data.get("scheduler"),
            scheduler_params=dict(data.get("scheduler_params", {})),
            loss_function=str(data.get("loss_function", "cross_entropy")),
            checkpoint_dir=str(data.get("checkpoint_dir", "outputs/checkpoints")),
            save_top_k=int(data.get("save_top_k", 1)),
            use_mixed_precision=bool(data.get("use_mixed_precision", False)),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["TrainingConfig"]
