"""Training history tracking data container.

Tracks step-level and epoch-level optimization losses and learning rates throughout training.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class TrainingHistory:
    """Container for step-level and epoch-level training metrics."""

    epoch_losses: List[float] = field(default_factory=list)
    epoch_lrs: List[float] = field(default_factory=list)
    step_losses: List[float] = field(default_factory=list)

    def add_step_loss(self, loss: float) -> None:
        """Record step-level loss."""
        self.step_losses.append(float(loss))

    def add_epoch_loss(self, loss: float, lr: float) -> None:
        """Record epoch-level average loss and learning rate."""
        self.epoch_losses.append(float(loss))
        self.epoch_lrs.append(float(lr))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize history to dictionary."""
        return asdict(self)


__all__ = ["TrainingHistory"]
