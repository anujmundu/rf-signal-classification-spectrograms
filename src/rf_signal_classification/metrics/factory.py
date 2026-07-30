"""Metric factory for constructing stateless metric instances.

Decouples metric instantiation from concrete implementation classes using MetricRegistry.
"""

import inspect
import logging

from rf_signal_classification.metrics.base_metric import BaseMetric
from rf_signal_classification.metrics.config import MetricsConfig
from rf_signal_classification.metrics.registry import MetricRegistry

logger = logging.getLogger(__name__)


class MetricFactory:
    """Factory creating BaseMetric instances from MetricsConfig."""

    @staticmethod
    def create(name: str, config: MetricsConfig) -> BaseMetric:
        """Instantiate a stateless BaseMetric subclass using MetricRegistry.

        Args:
            name: Metric identifier string.
            config: MetricsConfig instance.

        Returns:
            Instantiated BaseMetric instance.

        Raises:
            ConfigurationError: If metric name is not registered.
        """
        metric_cls = MetricRegistry.get(name)
        sig = inspect.signature(metric_cls.__init__)

        # Pass config parameters if accepted by constructor
        kwargs = {}
        if "average" in sig.parameters:
            kwargs["average"] = config.average_method
        if "zero_division" in sig.parameters:
            kwargs["zero_division"] = config.zero_division

        return metric_cls(**kwargs)


__all__ = ["MetricFactory"]
