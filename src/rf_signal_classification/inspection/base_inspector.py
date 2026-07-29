"""Base inspector abstract class for file-level dataset inspection.

Defines the interface contract that concrete file inspectors (PKL, HDF5) must implement.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from rf_signal_classification.core import IDatasetInspector, InspectionReport, PathLike


class BaseFileInspector(IDatasetInspector, ABC):
    """Abstract base class for format-specific dataset inspectors."""

    @abstractmethod
    def can_inspect(self, file_path: Path) -> bool:
        """Determine whether this inspector supports the specified file format/extension.

        Args:
            file_path: Path object pointing to target dataset file.

        Returns:
            True if file can be inspected by this inspector, False otherwise.
        """
        pass

    @abstractmethod
    def inspect(self, file_path: PathLike) -> InspectionReport:
        """Inspect dataset metadata and return an immutable InspectionReport.

        Args:
            file_path: Path to dataset file.

        Returns:
            InspectionReport containing metadata.

        Raises:
            DatasetCorruptError: If dataset file is corrupted or unreadable.
            FormatUnsupportedError: If file structure does not match expected format.
        """
        pass


__all__ = ["BaseFileInspector"]
