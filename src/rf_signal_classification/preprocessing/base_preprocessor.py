"""Base preprocessor abstract class.

Defines the processing contract for preprocessors operating on SampleBatch objects,
preserving metadata and enforcing Clean Architecture.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import numpy as np

from rf_signal_classification.core import ITransform, SampleBatch, TransformationError


class BasePreprocessor(ITransform, ABC):
    """Abstract base class for all signal preprocessing components."""

    def __call__(self, sample: Any) -> SampleBatch:
        """Process input SampleBatch or raw tensor and return a new SampleBatch.

        Args:
            sample: Input SampleBatch instance or signal array/tensor.

        Returns:
            Processed SampleBatch object.

        Raises:
            TransformationError: If processing fails.
        """
        if isinstance(sample, SampleBatch):
            input_batch = sample
        elif hasattr(sample, "shape"):
            input_batch = SampleBatch(signals=sample)
        else:
            raise TransformationError(f"Unsupported sample input type for preprocessor: {type(sample)}")

        metadata_copy = dict(input_batch.metadata)
        processed_signals, updated_metadata = self._process(input_batch.signals, metadata_copy)

        return SampleBatch(
            signals=processed_signals,
            labels=input_batch.labels,
            snrs=input_batch.snrs,
            metadata=updated_metadata,
        )

    @abstractmethod
    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Subclasses implement specific signal transformation logic.

        Args:
            signals: Input signal array or tensor.
            metadata: Mutable copy of sample metadata dictionary.

        Returns:
            Tuple of (processed_signals, updated_metadata).

        Raises:
            TransformationError: If processing fails.
        """
        pass


__all__ = ["BasePreprocessor"]
