"""Callback infrastructure for model training events.

Provides extensible callback hooks for training lifecycle events:
- BaseCallback
- CheckpointCallback
- EarlyStoppingCallback
"""

from abc import ABC
import logging
from typing import Any, Optional

from rf_signal_classification.training.checkpoint import CheckpointManager

logger = logging.getLogger(__name__)


class BaseCallback(ABC):
    """Abstract base class for training callbacks."""

    def on_train_begin(self, trainer: Any) -> None:
        """Fired at the start of training."""
        pass

    def on_train_end(self, trainer: Any) -> None:
        """Fired at the end of training."""
        pass

    def on_epoch_begin(self, trainer: Any, epoch: int) -> None:
        """Fired at the start of each epoch."""
        pass

    def on_epoch_end(self, trainer: Any, epoch: int, loss: float) -> None:
        """Fired at the end of each epoch."""
        pass

    def on_step_begin(self, trainer: Any, step: int) -> None:
        """Fired at the start of each mini-batch step."""
        pass

    def on_step_end(self, trainer: Any, step: int, loss: float) -> None:
        """Fired at the end of each mini-batch step."""
        pass


class CheckpointCallback(BaseCallback):
    """Callback saving model checkpoints at epoch end using CheckpointManager."""

    def __init__(self, checkpoint_manager: CheckpointManager) -> None:
        """Initialize CheckpointCallback.

        Args:
            checkpoint_manager: CheckpointManager instance.
        """
        self.checkpoint_manager = checkpoint_manager

    def on_epoch_end(self, trainer: Any, epoch: int, loss: float) -> None:
        path = self.checkpoint_manager.save_checkpoint(
            model=trainer.model,
            optimizer=trainer.optimizer,
            scheduler=trainer.scheduler,
            epoch=epoch,
            loss=loss,
        )
        trainer.checkpoint_paths.append(path)


class EarlyStoppingCallback(BaseCallback):
    """Callback terminating training early if loss fails to improve."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        """Initialize EarlyStoppingCallback.

        Args:
            patience: Number of epochs to wait without improvement before stopping.
            min_delta: Minimum reduction in loss to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.wait_count = 0

    def on_epoch_end(self, trainer: Any, epoch: int, loss: float) -> None:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.wait_count = 0
        else:
            self.wait_count += 1
            if self.wait_count >= self.patience:
                logger.info(f"Early stopping triggered at epoch {epoch}. No loss improvement for {self.patience} epochs.")
                trainer.stop_training = True


__all__ = [
    "BaseCallback",
    "CheckpointCallback",
    "EarlyStoppingCallback",
]
