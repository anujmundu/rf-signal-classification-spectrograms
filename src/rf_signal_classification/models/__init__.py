"""Model Registry Subsystem.

Provides modular model interfaces, configuration, registry, factory, and reference
architectures (MLPModel, CNNModel) producing PredictionArtifact objects from FeatureArtifact inputs.
"""

from rf_signal_classification.models.architectures import CNNModel, MLPModel
from rf_signal_classification.models.artifact import PredictionArtifact
from rf_signal_classification.models.base_model import BaseModel
from rf_signal_classification.models.config import ModelConfig
from rf_signal_classification.models.factory import ModelFactory
from rf_signal_classification.models.registry import ModelRegistry

__all__ = [
    "PredictionArtifact",
    "ModelConfig",
    "BaseModel",
    "ModelRegistry",
    "ModelFactory",
    "MLPModel",
    "CNNModel",
]
