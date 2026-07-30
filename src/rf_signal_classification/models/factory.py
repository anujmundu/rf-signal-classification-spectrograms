"""Model factory for constructing model instances from ModelConfig.

Decouples model instantiation from concrete architecture implementations using ModelRegistry.
"""

import logging

from rf_signal_classification.models.base_model import BaseModel
from rf_signal_classification.models.config import ModelConfig
from rf_signal_classification.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


class ModelFactory:
    """Factory creating BaseModel instances from ModelConfig."""

    @staticmethod
    def create(config: ModelConfig) -> BaseModel:
        """Instantiate a BaseModel subclass using ModelRegistry.

        Args:
            config: ModelConfig instance.

        Returns:
            Instantiated BaseModel instance.

        Raises:
            ConfigurationError: If model_name is not registered.
        """
        model_cls = ModelRegistry.get(config.model_name)
        return model_cls(config)


__all__ = ["ModelFactory"]
