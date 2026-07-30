"""Trainer orchestrator for model optimization.

Executes PyTorch optimization loops (forward, loss computation, backward pass,
optimizer step, scheduler step, checkpointing, and callbacks) without metric calculation.
"""

import logging
from typing import Any, List, Optional, Sequence

import numpy as np
import torch

from rf_signal_classification.core import TransformationError
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models import BaseModel
from rf_signal_classification.training.artifact import TrainingArtifact
from rf_signal_classification.training.callbacks import BaseCallback, CheckpointCallback
from rf_signal_classification.training.checkpoint import CheckpointManager
from rf_signal_classification.training.config import TrainingConfig
from rf_signal_classification.training.factories import LossFactory, OptimizerFactory, SchedulerFactory
from rf_signal_classification.training.history import TrainingHistory

logger = logging.getLogger(__name__)


class Trainer:
    """Orchestrator for model optimization and training lifecycle execution."""

    def __init__(
        self,
        model: BaseModel,
        config: TrainingConfig,
        callbacks: Optional[List[BaseCallback]] = None,
    ) -> None:
        """Initialize Trainer.

        Args:
            model: BaseModel instance to optimize.
            config: TrainingConfig instance.
            callbacks: Optional list of BaseCallback objects.
        """
        self.model = model
        self.config = config
        self.history = TrainingHistory()
        self.stop_training = False
        self.checkpoint_paths: List[str] = []

        # Build factories
        self.optimizer = OptimizerFactory.create(model, config)
        self.scheduler = SchedulerFactory.create(self.optimizer, config)
        self.loss_fn = LossFactory.create(config)

        # Setup callbacks
        self.callbacks: List[BaseCallback] = callbacks if callbacks is not None else []
        
        # Add default CheckpointCallback if not already present
        if not any(isinstance(c, CheckpointCallback) for c in self.callbacks):
            ckpt_mgr = CheckpointManager(
                checkpoint_dir=config.checkpoint_dir,
                save_top_k=config.save_top_k,
            )
            self.callbacks.append(CheckpointCallback(ckpt_mgr))

    def _trigger_callbacks(self, hook_name: str, *args: Any, **kwargs: Any) -> None:
        """Trigger named hook across all registered callbacks."""
        for cb in self.callbacks:
            hook = getattr(cb, hook_name, None)
            if callable(hook):
                hook(self, *args, **kwargs)

    def fit(self, artifacts: Sequence[FeatureArtifact]) -> TrainingArtifact:
        """Run training optimization loop over input FeatureArtifact items.

        Args:
            artifacts: Sequence of FeatureArtifact objects.

        Returns:
            TrainingArtifact summary object.

        Raises:
            TransformationError: If training fails.
        """
        if not artifacts:
            raise TransformationError("No FeatureArtifact items provided to Trainer.fit().")

        try:
            self._trigger_callbacks("on_train_begin")

            # Set model to train mode if PyTorch module
            if hasattr(self.model, "net") and hasattr(self.model.net, "train"):
                self.model.net.train()

            n_samples = len(artifacts)
            batch_size = min(self.config.batch_size, n_samples)

            for epoch in range(1, self.config.epochs + 1):
                if self.stop_training:
                    logger.info(f"Training stopped prematurely at epoch {epoch}.")
                    break

                self._trigger_callbacks("on_epoch_begin", epoch=epoch)
                epoch_step_losses: List[float] = []

                # Batch generator over FeatureArtifact sequence
                for step_start in range(0, n_samples, batch_size):
                    step = step_start // batch_size + 1
                    self._trigger_callbacks("on_step_begin", step=step)

                    batch_items = artifacts[step_start : step_start + batch_size]
                    
                    # Prepare batch tensors
                    x_list = [np.asarray(item.tensor, dtype=np.float32) for item in batch_items]
                    y_list = [item.labels if item.labels is not None else 0 for item in batch_items]

                    x_batch = torch.from_numpy(np.array(x_list))
                    y_batch = torch.tensor(y_list, dtype=torch.long)

                    self.optimizer.zero_grad()

                    # Forward pass
                    if hasattr(self.model, "net"):
                        logits = self.model.net(x_batch)
                    else:
                        logits_np = self.model._forward_tensor(x_batch.numpy())
                        logits = torch.from_numpy(logits_np)

                    # Ensure logits batch dimension matches y_batch
                    if logits.ndim == 1:
                        logits = logits.unsqueeze(0)

                    # Compute Loss
                    loss = self.loss_fn(logits, y_batch)

                    # Backward pass & optimizer step
                    loss.backward()
                    self.optimizer.step()

                    loss_val = float(loss.item())
                    epoch_step_losses.append(loss_val)
                    self.history.add_step_loss(loss_val)

                    self._trigger_callbacks("on_step_end", step=step, loss=loss_val)

                # Compute average epoch loss
                avg_epoch_loss = float(np.mean(epoch_step_losses)) if epoch_step_losses else 0.0
                current_lr = float(self.optimizer.param_groups[0]["lr"])

                self.history.add_epoch_loss(loss=avg_epoch_loss, lr=current_lr)

                if self.scheduler is not None:
                    self.scheduler.step()

                self._trigger_callbacks("on_epoch_end", epoch=epoch, loss=avg_epoch_loss)

            self._trigger_callbacks("on_train_end")

            best_loss = min(self.history.epoch_losses) if self.history.epoch_losses else 0.0
            final_loss = self.history.epoch_losses[-1] if self.history.epoch_losses else 0.0

            return TrainingArtifact(
                model_name=self.model.config.model_name,
                total_epochs=len(self.history.epoch_losses),
                best_loss=best_loss,
                final_loss=final_loss,
                history=self.history,
                checkpoint_paths=list(self.checkpoint_paths),
                metadata=dict(self.config.metadata),
            )

        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"Trainer.fit() execution failed: {str(e)}") from e


__all__ = ["Trainer"]
