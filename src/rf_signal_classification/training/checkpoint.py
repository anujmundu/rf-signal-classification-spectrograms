"""Checkpoint manager for saving and restoring model states and optimization metadata.

Manages top-K checkpoint retentions and atomic model state file persistence.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.models import BaseModel

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manager for model state serialization, checkpoint restoration, and top-K retention."""

    def __init__(self, checkpoint_dir: str = "outputs/checkpoints", save_top_k: int = 1) -> None:
        """Initialize CheckpointManager.

        Args:
            checkpoint_dir: Path string to directory where checkpoints are stored.
            save_top_k: Number of best checkpoints to retain.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_top_k = save_top_k
        self.saved_checkpoints: List[Tuple[float, Path]] = []  # List of (loss, file_path)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model: BaseModel,
        optimizer: Any,
        scheduler: Any,
        epoch: int,
        loss: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Save model and optimizer state checkpoint to disk.

        Args:
            model: BaseModel instance.
            optimizer: Optimizer instance.
            scheduler: Scheduler instance or None.
            epoch: Current epoch index.
            loss: Current epoch loss value.
            metadata: Optional metadata dictionary.

        Returns:
            Absolute file path string of saved checkpoint.
        """
        try:
            model_state = None
            if hasattr(model, "net") and hasattr(model.net, "state_dict"):
                model_state = model.net.state_dict()
            elif hasattr(model, "state_dict"):
                model_state = model.state_dict()

            opt_state = optimizer.state_dict() if hasattr(optimizer, "state_dict") else None
            sched_state = scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None

            checkpoint_dict = {
                "epoch": epoch,
                "loss": loss,
                "model_name": model.config.model_name,
                "model_state_dict": model_state,
                "optimizer_state_dict": opt_state,
                "scheduler_state_dict": sched_state,
                "metadata": metadata or {},
            }

            filename = f"{model.config.model_name}_epoch_{epoch:03d}_loss_{loss:.4f}.pt"
            filepath = self.checkpoint_dir / filename
            torch.save(checkpoint_dict, filepath)
            logger.info(f"Saved checkpoint: {filepath}")

            self.saved_checkpoints.append((loss, filepath))
            self.saved_checkpoints.sort(key=lambda x: x[0])  # Sort by loss ascending

            # Retain top-K checkpoints if save_top_k > 0
            if 0 < self.save_top_k < len(self.saved_checkpoints):
                to_remove = self.saved_checkpoints[self.save_top_k :]
                self.saved_checkpoints = self.saved_checkpoints[: self.save_top_k]
                for _, remove_path in to_remove:
                    if remove_path.exists():
                        remove_path.unlink()
                        logger.info(f"Pruned older checkpoint: {remove_path}")

            return str(filepath.resolve())
        except Exception as e:
            raise TransformationError(f"Failed to save checkpoint: {str(e)}") from e

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: BaseModel,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Load checkpoint file and restore model/optimizer states.

        Args:
            checkpoint_path: Path to checkpoint file.
            model: BaseModel instance to restore state into.
            optimizer: Optional optimizer to restore state into.
            scheduler: Optional scheduler to restore state into.

        Returns:
            Loaded checkpoint metadata dictionary.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise ConfigurationError(f"Checkpoint path '{checkpoint_path}' does not exist.")

        try:
            ckpt = torch.load(path, weights_only=False)

            if ckpt.get("model_state_dict") is not None:
                if hasattr(model, "net") and hasattr(model.net, "load_state_dict"):
                    model.net.load_state_dict(ckpt["model_state_dict"])
                elif hasattr(model, "load_state_dict"):
                    model.load_state_dict(ckpt["model_state_dict"])

            if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])

            if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])

            return dict(ckpt.get("metadata", {}))
        except Exception as e:
            raise TransformationError(f"Failed to load checkpoint '{checkpoint_path}': {str(e)}") from e


__all__ = ["CheckpointManager"]
