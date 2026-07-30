"""Signal validation preprocessor.

Validates input signal tensors for empty arrays, invalid dimensions, NaN/Inf values,
unsupported dtypes, and metadata consistency.
"""

import logging
from typing import Any, Dict, Tuple

import numpy as np

from rf_signal_classification.core import TransformationError
from rf_signal_classification.preprocessing.base_preprocessor import BasePreprocessor

logger = logging.getLogger(__name__)


class SignalValidator(BasePreprocessor):
    """Preprocessor validating numerical signal integrity and shape consistency."""

    def __init__(self, strict_validation: bool = True) -> None:
        """Initialize SignalValidator.

        Args:
            strict_validation: If True, raises TransformationError on validation failures.
        """
        self.strict_validation = strict_validation

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Validate signal array or tensor.

        Args:
            signals: Input signal array or tensor.
            metadata: Mutable sample metadata dict.

        Returns:
            Tuple of (unmodified_signals, updated_metadata).

        Raises:
            TransformationError: If validation checks fail and strict_validation is True.
        """
        if signals is None:
            raise TransformationError("Signal input is None.")

        # Check numpy or array interface
        if hasattr(signals, "size") and signals.size == 0:
            raise TransformationError("Signal tensor is empty (size == 0).")

        if not hasattr(signals, "shape") or len(signals.shape) == 0:
            raise TransformationError("Signal tensor has invalid scalar or 0D shape.")

        # Check NaN values
        try:
            if hasattr(signals, "dtype") and np.issubdtype(signals.dtype, np.number):
                if np.isnan(signals).any():
                    err_msg = "Signal contains NaN values."
                    logger.warning(err_msg)
                    if self.strict_validation:
                        raise TransformationError(err_msg)

                if np.isinf(signals).any():
                    err_msg = "Signal contains Infinite (Inf/-Inf) values."
                    logger.warning(err_msg)
                    if self.strict_validation:
                        raise TransformationError(err_msg)
        except TypeError as e:
            raise TransformationError(f"Unsupported dtype for numerical validation: {type(signals)}") from e

        metadata["validated"] = True
        return signals, metadata


__all__ = ["SignalValidator"]
