"""Training Engine Subsystem.

Provides modular model optimization orchestration, PyTorch optimizer/scheduler/loss factories,
checkpoint management, callback hooks, and TrainingArtifact generation without metric calculation.
"""

from rf_signal_classification.training.artifact import TrainingArtifact
from rf_signal_classification.training.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EarlyStoppingCallback,
)
from rf_signal_classification.training.checkpoint import CheckpointManager
from rf_signal_classification.training.config import TrainingConfig
from rf_signal_classification.training.factories import LossFactory, OptimizerFactory, SchedulerFactory
from rf_signal_classification.training.history import TrainingHistory
from rf_signal_classification.training.trainer import Trainer

__all__ = [
    "TrainingArtifact",
    "TrainingConfig",
    "TrainingHistory",
    "OptimizerFactory",
    "SchedulerFactory",
    "LossFactory",
    "CheckpointManager",
    "BaseCallback",
    "CheckpointCallback",
    "EarlyStoppingCallback",
    "Trainer",
]
