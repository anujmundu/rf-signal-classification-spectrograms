"""Structural preprocessor transformations.

Provides shape and datatype structural transforms operating exclusively on tensor/array structure:
- DTypeTransform
- TransposeTransform
- PadTransform
- CropTransform
"""

import logging
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from rf_signal_classification.core import TransformationError
from rf_signal_classification.preprocessing.base_preprocessor import BasePreprocessor

logger = logging.getLogger(__name__)


class DTypeTransform(BasePreprocessor):
    """Converts signal array to target numeric data type."""

    def __init__(self, target_dtype: str = "float32") -> None:
        """Initialize DTypeTransform.

        Args:
            target_dtype: Target data type string (e.g., 'float32', 'float64').
        """
        self.target_dtype = target_dtype

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            converted = arr.astype(self.target_dtype)
            metadata["dtype_converted"] = self.target_dtype
            return converted, metadata
        except Exception as e:
            raise TransformationError(f"DType conversion to {self.target_dtype} failed: {str(e)}") from e


class TransposeTransform(BasePreprocessor):
    """Transposes tensor axes according to specified axis permutation tuple."""

    def __init__(self, axes: Tuple[int, ...]) -> None:
        """Initialize TransposeTransform.

        Args:
            axes: Permutation tuple of axis indices.
        """
        self.axes = axes

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            if len(self.axes) != len(arr.shape):
                raise TransformationError(
                    f"Transpose axes length ({len(self.axes)}) does not match array rank ({len(arr.shape)})."
                )
            transposed = np.transpose(arr, self.axes)
            metadata["transposed_axes"] = self.axes
            return transposed, metadata
        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"Transpose transform with axes {self.axes} failed: {str(e)}") from e


class PadTransform(BasePreprocessor):
    """Applies zero-padding to signal array dimensions."""

    def __init__(
        self,
        pad_width: Sequence[Tuple[int, int]],
        mode: str = "constant",
        constant_values: float = 0.0,
    ) -> None:
        """Initialize PadTransform.

        Args:
            pad_width: Sequence of (before, after) padding pairs per dimension.
            mode: Padding mode ('constant', 'reflect', 'edge').
            constant_values: Value to fill when mode is 'constant'.
        """
        self.pad_width = pad_width
        self.mode = mode
        self.constant_values = constant_values

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            if len(self.pad_width) != len(arr.shape):
                raise TransformationError(
                    f"Pad width dimension count ({len(self.pad_width)}) does not match array rank ({len(arr.shape)})."
                )
            padded = np.pad(arr, pad_width=self.pad_width, mode=self.mode, constant_values=self.constant_values)
            metadata["padded"] = True
            return padded, metadata
        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"Pad transform failed: {str(e)}") from e


class CropTransform(BasePreprocessor):
    """Crops signal array dimensions along specified slice bounds."""

    def __init__(self, crop_slices: Sequence[Tuple[Optional[int], Optional[int]]]) -> None:
        """Initialize CropTransform.

        Args:
            crop_slices: Sequence of (start, end) index pairs for each dimension.
        """
        self.crop_slices = crop_slices

    def _process(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            arr = np.asarray(signals)
            if len(self.crop_slices) > len(arr.shape):
                raise TransformationError(
                    f"Crop slices dimension count ({len(self.crop_slices)}) exceeds array rank ({len(arr.shape)})."
                )

            slices = tuple(slice(start, end) for start, end in self.crop_slices)
            cropped = arr[slices]
            metadata["cropped"] = True
            return cropped, metadata
        except Exception as e:
            if isinstance(e, TransformationError):
                raise
            raise TransformationError(f"Crop transform failed: {str(e)}") from e


__all__ = [
    "DTypeTransform",
    "TransposeTransform",
    "PadTransform",
    "CropTransform",
]
