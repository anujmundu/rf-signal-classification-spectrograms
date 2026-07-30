"""Factory classes for constructing PyTorch optimizers, learning rate schedulers, and loss functions.

Decouples framework-specific optimization components from trainer orchestrators.
"""

import logging
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.models import BaseModel
from rf_signal_classification.training.config import TrainingConfig

logger = logging.getLogger(__name__)


def _extract_parameters(model: BaseModel) -> Any:
    """Helper to extract trainable parameters from PyTorch model."""
    if hasattr(model, "net") and hasattr(model.net, "parameters"):
        return model.net.parameters()
    elif hasattr(model, "parameters"):
        return model.parameters()
    else:
        raise ConfigurationError("Model does not expose trainable PyTorch parameters.")


class OptimizerFactory:
    """Factory for constructing PyTorch optimizer instances."""

    @staticmethod
    def create(model: BaseModel, config: TrainingConfig) -> optim.Optimizer:
        """Construct optimizer instance based on TrainingConfig.

        Args:
            model: BaseModel instance containing trainable parameters.
            config: TrainingConfig instance.

        Returns:
            torch.optim.Optimizer instance.

        Raises:
            ConfigurationError: If optimizer type is unknown.
        """
        params = _extract_parameters(model)
        opt_name = config.optimizer.lower()
        lr = config.learning_rate
        opt_params = config.optimizer_params

        if opt_name == "sgd":
            momentum = opt_params.get("momentum", 0.9)
            weight_decay = opt_params.get("weight_decay", 0.0)
            return optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        elif opt_name == "adam":
            weight_decay = opt_params.get("weight_decay", 0.0)
            return optim.Adam(params, lr=lr, weight_decay=weight_decay)
        elif opt_name == "adamw":
            weight_decay = opt_params.get("weight_decay", 1e-2)
            return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        else:
            raise ConfigurationError(f"Unknown optimizer '{config.optimizer}'")


class SchedulerFactory:
    """Factory for constructing learning rate scheduler instances."""

    @staticmethod
    def create(optimizer: optim.Optimizer, config: TrainingConfig) -> Optional[Any]:
        """Construct learning rate scheduler instance based on TrainingConfig.

        Args:
            optimizer: torch.optim.Optimizer instance.
            config: TrainingConfig instance.

        Returns:
            Learning rate scheduler instance or None.

        Raises:
            ConfigurationError: If scheduler type is unknown.
        """
        if config.scheduler is None:
            return None

        sched_name = config.scheduler.lower()
        sched_params = config.scheduler_params

        if sched_name == "none":
            return None
        elif sched_name == "steplr":
            step_size = int(sched_params.get("step_size", 5))
            gamma = float(sched_params.get("gamma", 0.5))
            return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif sched_name == "cosine":
            t_max = int(sched_params.get("t_max", config.epochs))
            eta_min = float(sched_params.get("eta_min", 1e-6))
            return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
        else:
            raise ConfigurationError(f"Unknown learning rate scheduler '{config.scheduler}'")


class LossFactory:
    """Factory for constructing PyTorch loss functions."""

    @staticmethod
    def create(config: TrainingConfig) -> nn.Module:
        """Construct loss function criterion based on TrainingConfig.

        Args:
            config: TrainingConfig instance.

        Returns:
            torch.nn.Module loss criterion.

        Raises:
            ConfigurationError: If loss function type is unknown.
        """
        loss_name = config.loss_function.lower()

        if loss_name == "cross_entropy":
            return nn.CrossEntropyLoss()
        elif loss_name == "bce":
            return nn.BCELoss()
        else:
            raise ConfigurationError(f"Unknown loss_function '{config.loss_function}'")


__all__ = ["OptimizerFactory", "SchedulerFactory", "LossFactory"]
