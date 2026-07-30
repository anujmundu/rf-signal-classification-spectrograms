"""Model registry for managing and looking up model classes.

Provides a thread-safe central registry supporting dynamic registration of future
model architectures without modifying existing codebase components.
"""

import logging
from typing import Callable, Dict, List, Type

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.models.base_model import BaseModel

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Central registry for registering and retrieving model classes."""

    _registry: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str, model_cls: Type[BaseModel]) -> None:
        """Register a model class under a specific name identifier.

        Args:
            name: Model name identifier string.
            model_cls: Class inheriting from BaseModel.

        Raises:
            ConfigurationError: If model name is already registered or model_cls invalid.
        """
        key = name.lower()
        if key in cls._registry:
            raise ConfigurationError(f"Model '{name}' is already registered in ModelRegistry.")

        if not issubclass(model_cls, BaseModel):
            raise ConfigurationError(f"Model class must derive from BaseModel, got {model_cls}")

        cls._registry[key] = model_cls
        logger.info(f"Registered model architecture '{key}' -> {model_cls.__name__}")

    @classmethod
    def get(cls, name: str) -> Type[BaseModel]:
        """Retrieve model class by name identifier.

        Args:
            name: Model name identifier string.

        Returns:
            Type[BaseModel] class.

        Raises:
            ConfigurationError: If name is not registered.
        """
        key = name.lower()
        if key not in cls._registry:
            raise ConfigurationError(
                f"Model architecture '{name}' not found in ModelRegistry. "
                f"Available models: {cls.list_models()}"
            )
        return cls._registry[key]

    @classmethod
    def list_models(cls) -> List[str]:
        """Return sorted list of registered model names."""
        return sorted(list(cls._registry.keys()))

    @classmethod
    def register_model(cls, name: str) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
        """Decorator for registering model classes directly.

        Args:
            name: Model identifier string.
        """

        def decorator(model_cls: Type[BaseModel]) -> Type[BaseModel]:
            cls.register(name, model_cls)
            return model_cls

        return decorator


__all__ = ["ModelRegistry"]
