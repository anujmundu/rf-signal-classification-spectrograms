"""Base dataset adapter abstract class.

Establishes the common contract for dataset adapters, consuming InspectionReport
entities to provide deterministic sample access and PyTorch-compatible indexing.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional, Tuple

from rf_signal_classification.core import (
    IDatasetAdapter,
    InspectionReport,
    PathLike,
    SampleBatch,
    ShapeTuple,
)


class BaseDatasetAdapter(IDatasetAdapter, ABC):
    """Abstract base class for dataset adapters."""

    def __init__(self, dataset_path: PathLike, inspection_report: InspectionReport) -> None:
        """Initialize Dataset Adapter with file path and InspectionReport.

        Args:
            dataset_path: Path to dataset file (.pkl, .hdf5).
            inspection_report: InspectionReport emitted by Inspection subsystem.
        """
        self._dataset_path = Path(dataset_path)
        self._inspection_report = inspection_report
        self._validate_inspection_report()

    def _validate_inspection_report(self) -> None:
        """Validate consistency of provided InspectionReport."""
        if not isinstance(self._inspection_report, InspectionReport):
            raise TypeError("inspection_report must be an instance of InspectionReport")
        if self._inspection_report.total_samples <= 0:
            raise ValueError("InspectionReport must contain total_samples > 0")

    @property
    def dataset_path(self) -> Path:
        """Return dataset file path."""
        return self._dataset_path

    @property
    def inspection_report(self) -> InspectionReport:
        """Return underlying InspectionReport."""
        return self._inspection_report

    @property
    def class_labels(self) -> List[str]:
        """Return list of discovered modulation class labels."""
        return self._inspection_report.class_labels

    @property
    def snr_range(self) -> List[float]:
        """Return list of discovered SNR values (in dB)."""
        return self._inspection_report.snr_range

    @property
    def tensor_shape(self) -> ShapeTuple:
        """Return single sample tensor shape."""
        return self._inspection_report.tensor_shape

    def __len__(self) -> int:
        """Return total number of samples in dataset."""
        return self.get_num_samples()

    def __getitem__(self, index: int) -> SampleBatch:
        """PyTorch-compatible sample indexing wrapper around get_sample."""
        return self.get_sample(index)

    @abstractmethod
    def close(self) -> None:
        """Close any open file handles or resources."""
        pass


__all__ = ["BaseDatasetAdapter"]
