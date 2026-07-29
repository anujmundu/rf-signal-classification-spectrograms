"""Dataset Adapter for RadioML 2018 style HDF5 dataset (.hdf5 / .h5).

Provides deterministic, zero-memory-bloat lazy HDF5 sample access driven by InspectionReport.
Does NOT load 20GB datasets into memory.
"""

import logging
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from rf_signal_classification.core import DatasetCorruptError, InspectionReport, PathLike, SampleBatch
from rf_signal_classification.dataset.base_adapter import BaseDatasetAdapter

logger = logging.getLogger(__name__)


class RadioML2018Adapter(BaseDatasetAdapter):
    """Dataset adapter for RadioML 2018 HDF5 datasets using lazy disk slicing."""

    def __init__(self, dataset_path: PathLike, inspection_report: InspectionReport) -> None:
        """Initialize RadioML 2018 adapter and open HDF5 file handle lazily."""
        super().__init__(dataset_path, inspection_report)
        self._h5_file: Optional[h5py.File] = None
        self._num_samples: int = 0
        self._x_key: str = "X"
        self._y_key: str = "Y"
        self._z_key: str = "Z"
        self.load_dataset(self.dataset_path)

    def load_dataset(self, dataset_path: PathLike) -> None:
        """Open HDF5 dataset file handle lazily and discover dataset keys.

        Args:
            dataset_path: Path to .hdf5 dataset file.

        Raises:
            DatasetCorruptError: If dataset file cannot be opened.
        """
        path = Path(dataset_path)
        try:
            self._h5_file = h5py.File(path, "r")
            self._x_key = self.inspection_report.metadata.get("signal_key", "X")
            if self._x_key not in self._h5_file:
                raise KeyError(f"Signal dataset key '{self._x_key}' not found in {path}")
            
            x_ds = self._h5_file[self._x_key]
            self._num_samples = int(x_ds.shape[0])
        except Exception as e:
            logger.error("Failed to open RadioML 2018 HDF5 dataset %s: %s", path, str(e))
            raise DatasetCorruptError(f"Failed to open HDF5 dataset {path}: {str(e)}") from e

    def get_num_samples(self) -> int:
        """Return total sample count in HDF5 dataset."""
        return self._num_samples

    def get_sample(self, index: int) -> SampleBatch:
        """Retrieve SampleBatch for specified index by performing lazy disk slice.

        Args:
            index: Integer sample index.

        Returns:
            SampleBatch containing signal slice, label index, SNR, and metadata.

        Raises:
            IndexError: If index is out of bounds.
            DatasetCorruptError: If HDF5 file handle is closed.
        """
        if self._h5_file is None:
            raise DatasetCorruptError("HDF5 file handle is closed.")

        if index < 0 or index >= self._num_samples:
            raise IndexError(f"Sample index {index} out of bounds for dataset length {self._num_samples}")

        # Lazy slice signal tensor X[index]
        signals = self._h5_file[self._x_key][index]

        # Extract label index from Y
        label_idx = 0
        if self._y_key in self._h5_file:
            y_val = self._h5_file[self._y_key][index]
            if isinstance(y_val, (np.ndarray, list)) and len(y_val) > 1:
                label_idx = int(np.argmax(y_val))
            else:
                label_idx = int(y_val)

        mod_name = (
            self.class_labels[label_idx]
            if 0 <= label_idx < len(self.class_labels)
            else f"Class_{label_idx}"
        )

        # Extract SNR value from Z
        snr_val = 0.0
        if self._z_key in self._h5_file:
            z_val = self._h5_file[self._z_key][index]
            if isinstance(z_val, (np.ndarray, list)):
                snr_val = float(z_val[0])
            else:
                snr_val = float(z_val)

        return SampleBatch(
            signals=signals,
            labels=label_idx,
            snrs=snr_val,
            metadata={
                "sample_index": index,
                "modulation_name": mod_name,
                "snr_db": snr_val,
                "adapter": self.__class__.__name__,
            },
        )

    def close(self) -> None:
        """Close open HDF5 file handle cleanly."""
        if self._h5_file is not None:
            try:
                self._h5_file.close()
            except Exception:
                pass
            self._h5_file = None

    def __del__(self) -> None:
        """Ensure file handle is closed upon garbage collection."""
        self.close()


__all__ = ["RadioML2018Adapter"]
