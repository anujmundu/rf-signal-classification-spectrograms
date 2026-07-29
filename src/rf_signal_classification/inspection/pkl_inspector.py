"""Pickle dataset inspector for RadioML 2016 format datasets (.pkl / .pickle).

Inspects raw pickle dataset files without loading full samples into memory for training,
extracting metadata, modulation classes, SNR vectors, sample counts, and tensor shapes.
"""

import logging
import os

from pathlib import Path
import pickle
from typing import Any, Dict, List, Set, Tuple

from rf_signal_classification.core import DatasetCorruptError, FormatUnsupportedError, InspectionReport, PathLike
from rf_signal_classification.inspection.base_inspector import BaseFileInspector

logger = logging.getLogger(__name__)


class PKLDatasetInspector(BaseFileInspector):
    """Inspector for RadioML 2016 style Pickle dataset files."""

    def can_inspect(self, file_path: Path) -> bool:
        """Check if file extension indicates a pickle dataset."""
        return file_path.suffix.lower() in ('.pkl', '.pickle')

    def inspect(self, file_path: PathLike) -> InspectionReport:
        """Inspect pickle dataset file and produce an InspectionReport.

        Args:
            file_path: Path to .pkl dataset file.

        Returns:
            InspectionReport containing dynamic dataset metadata.

        Raises:
            DatasetCorruptError: If file is missing, unpicklable, or corrupted.
            FormatUnsupportedError: If dictionary schema is invalid.
        """
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise DatasetCorruptError(f"Dataset file does not exist or is not a file: {path}")

        try:
            with open(path, "rb") as f:
                data = pickle.load(f, encoding="latin1")
        except Exception as e:
            logger.error("Failed to unpickle dataset file %s: %s", path, str(e))
            raise DatasetCorruptError(f"Failed to parse pickle file {path}: {str(e)}") from e

        if not isinstance(data, dict) or len(data) == 0:
            raise FormatUnsupportedError(f"Expected non-empty dictionary in pickle file {path}")

        classes_set: Set[str] = set()
        snrs_set: Set[float] = set()
        total_samples = 0
        sample_shape: Tuple[int, ...] = ()
        dtype_str = "unknown"

        for key, val in data.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise FormatUnsupportedError(
                    f"Invalid key structure in pickle dataset {path}. Expected (mod_name, snr) tuple."
                )

            mod_name, snr_val = key
            classes_set.add(str(mod_name))
            try:
                snrs_set.add(float(snr_val))
            except (ValueError, TypeError) as e:
                raise FormatUnsupportedError(f"Invalid SNR value in key {key}: {e}") from e

            if hasattr(val, "shape") and len(val.shape) >= 2:
                total_samples += val.shape[0]
                if not sample_shape:
                    sample_shape = tuple(val.shape[1:])
                    dtype_str = str(val.dtype)
            else:
                raise FormatUnsupportedError(f"Invalid array structure for key {key} in {path}")

        class_labels = sorted(list(classes_set))
        snr_range = sorted(list(snrs_set))
        memory_footprint_mb = round(path.stat().st_size / (1024 * 1024), 2)

        return InspectionReport(
            dataset_name=path.stem,
            file_format=path.suffix,
            total_samples=total_samples,
            class_labels=class_labels,
            snr_range=snr_range,
            tensor_shape=sample_shape,
            data_type=dtype_str,
            memory_footprint_mb=memory_footprint_mb,
            metadata={
                "inspector_type": self.__class__.__name__,
                "total_keys": len(data),
            },
        )


__all__ = ["PKLDatasetInspector"]
