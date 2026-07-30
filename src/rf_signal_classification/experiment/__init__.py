"""Experiment Subsystem.

Provides immutable experiment run tracking (ExperimentRun), configuration snapshots,
lightweight artifact reference tracking (checkpoints, evaluation reports, logs),
JSON serialization, historical querying, and side-by-side experiment comparisons.
"""

from rf_signal_classification.experiment.artifact import ExperimentRun
from rf_signal_classification.experiment.config import ExperimentConfig
from rf_signal_classification.experiment.history import ExperimentHistory
from rf_signal_classification.experiment.manager import ExperimentManager
from rf_signal_classification.experiment.serializer import ExperimentSerializer

__all__ = [
    "ExperimentRun",
    "ExperimentConfig",
    "ExperimentHistory",
    "ExperimentSerializer",
    "ExperimentManager",
]
