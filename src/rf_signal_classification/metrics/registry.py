"""Metric registry for managing and looking up metric classes.

Provides a thread-safe central registry supporting dynamic registration of future
stateless metric implementations without modifying existing engine logic.
"""

import logging
from typing import Callable, Dict, List, Type

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.metrics.base_metric import BaseMetric

logger = logging.getLogger(__name__)


class MetricRegistry:
    """Central registry for registering and retrieving stateless metric classes."""

    _registry: Dict[str, Type[BaseMetric]] = {}

    @classmethod
    def register(cls, name: str, metric_cls: Type[BaseMetric]) -> None:
        """Register a metric class under a specific identifier string.

        Args:
            name: Metric identifier string.
            metric_cls: Class inheriting from BaseMetric.

        Raises:
            ConfigurationError: If metric name is already registered or class invalid.
        """
        key = name.lower()
        if key in cls._registry:
            raise ConfigurationError(f"Metric '{name}' is already registered in MetricRegistry.")

        if not issubclass(metric_cls, BaseMetric):
            raise ConfigurationError(f"Metric class must derive from BaseMetric, got {metric_cls}")

        cls._registry[key] = metric_cls
        logger.info(f"Registered metric implementation '{key}' -> {metric_cls.__name__}")

    @classmethod
    def get(cls, name: str) -> Type[BaseMetric]:
        """Retrieve metric class by identifier string.

        Args:
            name: Metric identifier string.

        Returns:
            Type[BaseMetric] class.

        Raises:
            ConfigurationError: If name is not registered.
        """
        key = name.lower()
        if key not in cls._registry:
            raise ConfigurationError(
                f"Metric '{name}' not found in MetricRegistry. "
                f"Available metrics: {cls.list_metrics()}"
            )
        return cls._registry[key]

    @classmethod
    def list_metrics(cls) -> List[str]:
        """Return sorted list of registered metric names."""
        return sorted(list(cls._registry.keys()))

    @classmethod
    def register_metric(cls, name: str) -> Callable[[Type[BaseMetric]], Type[BaseMetric]]:
        """Decorator for registering metric classes directly.

        Args:
            name: Metric identifier string.
        """

        def decorator(metric_cls: Type[BaseMetric]) -> Type[BaseMetric]:
            cls.register(name, metric_cls)
            return metric_cls

        return decorator


__all__ = ["MetricRegistry"]
