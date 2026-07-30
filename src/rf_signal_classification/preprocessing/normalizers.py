"""Signal normalization preprocessor strategies.

Provides independent, composable normalizer classes:
- IdentityNormalizer
- MinMaxNormalizer
- ZScoreNormalizer
- UnitPowerNormalizer
"""

from abc import ABC
import logging
from typing import Any, Dict, Tuple

import numpy as np

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.preprocessing.base_preprocessor import BasePreprocessor

logger = logging.getLogger(__name__)


class IdentityNormalizer(BasePreprocessor):
    """Identity normalizer that returns signals unmodified."""

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        metadata["normalization"] = "identity"
        return signals, metadata


class MinMaxNormalizer(BasePreprocessor):
    """Min-Max normalizer scaling signals to [0, 1] or [-1, 1]."""

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0), eps: float = 1e-8) -> None:
        """Initialize MinMaxNormalizer.

        Args:
            feature_range: Target range tuple (min, max).
            eps: Epsilon to prevent division by zero.
        """
        self.feature_min, self.feature_max = feature_range
        self.eps = eps

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            sig_min = float(np.min(arr))
            sig_max = float(np.max(arr))
            denom = (sig_max - sig_min) + self.eps

            std_arr = (arr - sig_min) / denom
            scaled_arr = std_arr * (self.feature_max - self.feature_min) + self.feature_min

            metadata["normalization"] = "minmax"
            metadata["norm_min"] = sig_min
            metadata["norm_max"] = sig_max
            return scaled_arr, metadata
        except Exception as e:
            raise TransformationError(f"MinMax normalization failed: {str(e)}") from e


class ZScoreNormalizer(BasePreprocessor):
    """Z-Score normalizer applying zero-mean unit-variance scaling."""

    def __init__(self, eps: float = 1e-8) -> None:
        """Initialize ZScoreNormalizer.

        Args:
            eps: Epsilon to prevent division by zero.
        """
        self.eps = eps

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))

            norm_arr = (arr - mean_val) / (std_val + self.eps)

            metadata["normalization"] = "zscore"
            metadata["norm_mean"] = mean_val
            metadata["norm_std"] = std_val
            return norm_arr, metadata
        except Exception as e:
            raise TransformationError(f"Z-Score normalization failed: {str(e)}") from e


class UnitPowerNormalizer(BasePreprocessor):
    """Unit power normalizer scaling average signal power to 1.0."""

    def __init__(self, eps: float = 1e-8) -> None:
        """Initialize UnitPowerNormalizer.

        Args:
            eps: Epsilon to prevent division by zero.
        """
        self.eps = eps

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            power = float(np.sqrt(np.mean(np.abs(arr) ** 2) + self.eps))

            norm_arr = arr / power

            metadata["normalization"] = "unit_power"
            metadata["norm_power"] = power
            return norm_arr, metadata
        except Exception as e:
            raise TransformationError(f"Unit power normalization failed: {str(e)}") from e


class NormalizerFactory:
    """Factory for creating normalizer instances by strategy name."""

    @staticmethod
    def create(strategy: str, **kwargs: Any) -> BasePreprocessor:
        """Instantiate a normalizer based on strategy name.

        Args:
            strategy: Strategy identifier ('identity', 'minmax', 'zscore', 'unit_power').
            kwargs: Subclass keyword arguments.

        Returns:
            BasePreprocessor normalizer instance.

        Raises:
            ConfigurationError: If strategy is unknown.
        """
        strat_lower = strategy.lower()
        if strat_lower == "identity":
            return IdentityNormalizer()
        elif strat_lower == "minmax":
            return MinMaxNormalizer(**kwargs)
        elif strat_lower == "zscore":
            return ZScoreNormalizer(**kwargs)
        elif strat_lower == "unit_power":
            return UnitPowerNormalizer(**kwargs)
        else:
            raise ConfigurationError(f"Unknown normalization strategy '{strategy}'")


__all__ = [
    "IdentityNormalizer",
    "MinMaxNormalizer",
    "ZScoreNormalizer",
    "UnitPowerNormalizer",
    "NormalizerFactory",
]
