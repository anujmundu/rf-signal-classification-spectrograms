"""Reference Model Architectures.

Provides reference implementations for MLPModel and CNNModel registered in ModelRegistry.
"""

from rf_signal_classification.models.architectures.cnn import CNNModel
from rf_signal_classification.models.architectures.mlp import MLPModel

__all__ = ["MLPModel", "CNNModel"]
