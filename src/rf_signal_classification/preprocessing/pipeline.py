"""Preprocessing pipeline composition manager.

Executes an ordered sequence of preprocessor components on SampleBatch objects,
preserving metadata and supporting configuration-driven construction.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from rf_signal_classification.core import SampleBatch, TransformationError
from rf_signal_classification.preprocessing.base_preprocessor import BasePreprocessor
from rf_signal_classification.preprocessing.config import PreprocessingConfig
from rf_signal_classification.preprocessing.normalizers import NormalizerFactory
from rf_signal_classification.preprocessing.transforms import (
    CropTransform,
    DTypeTransform,
    PadTransform,
    TransposeTransform,
)
from rf_signal_classification.preprocessing.validator import SignalValidator

logger = logging.getLogger(__name__)


class PreprocessingPipeline(BasePreprocessor):
    """Pipeline orchestrating an ordered list of preprocessing transforms."""

    def __init__(self, processors: Optional[List[BasePreprocessor]] = None) -> None:
        """Initialize PreprocessingPipeline.

        Args:
            processors: Optional list of BasePreprocessor instances.
        """
        self._processors: List[BasePreprocessor] = processors if processors is not None else []

    def add_processor(self, processor: BasePreprocessor) -> None:
        """Append a preprocessor to the execution pipeline.

        Args:
            processor: BasePreprocessor instance.
        """
        if not isinstance(processor, BasePreprocessor):
            raise TransformationError(f"Processor must be an instance of BasePreprocessor, got {type(processor)}")
        self._processors.append(processor)

    @property
    def processors(self) -> List[BasePreprocessor]:
        """Return list of registered preprocessors."""
        return list(self._processors)

    @classmethod
    def from_config(cls, config: PreprocessingConfig) -> "PreprocessingPipeline":
        """Construct a PreprocessingPipeline from a PreprocessingConfig object.

        Args:
            config: PreprocessingConfig instance.

        Returns:
            PreprocessingPipeline configured according to parameters.
        """
        processors: List[BasePreprocessor] = []

        # 1. Signal Validation
        processors.append(SignalValidator(strict_validation=config.strict_validation))

        # 2. Signal Normalization
        normalizer = NormalizerFactory.create(config.normalization_strategy)
        processors.append(normalizer)

        # 3. Data Type Transform
        if config.target_dtype is not None:
            processors.append(DTypeTransform(target_dtype=config.target_dtype))

        # 4. Transpose Transform
        if config.transpose_axes is not None:
            processors.append(TransposeTransform(axes=config.transpose_axes))

        # 5. Pad Transform
        if config.pad_width is not None:
            processors.append(PadTransform(pad_width=config.pad_width))

        # 6. Crop Transform
        if config.crop_slices is not None:
            processors.append(CropTransform(crop_slices=config.crop_slices))

        return cls(processors=processors)

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Execute preprocessors sequentially.

        Args:
            signals: Input signal array or tensor.
            metadata: Mutable sample metadata dict.

        Returns:
            Tuple of (processed_signals, updated_metadata).
        """
        current_batch = SampleBatch(signals=signals, metadata=metadata)
        history: List[str] = list(current_batch.metadata.get("preprocessing_history", []))

        for proc in self._processors:
            current_batch = proc(current_batch)
            history.append(proc.__class__.__name__)

        updated_metadata = dict(current_batch.metadata)
        updated_metadata["preprocessing_history"] = history
        return current_batch.signals, updated_metadata


__all__ = ["PreprocessingPipeline"]
