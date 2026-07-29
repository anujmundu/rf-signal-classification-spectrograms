"""High-level Dataset Inspector orchestrator and text summary formatting.

Coordinates format-specific inspectors (PKL, HDF5) to automatically inspect raw datasets
and generate structured InspectionReport artifacts and human-readable summaries.
"""

import logging
from pathlib import Path
from typing import List, Optional

from rf_signal_classification.core import (
    FormatUnsupportedError,
    IDatasetInspector,
    InspectionReport,
    PathLike,
)
from rf_signal_classification.inspection.base_inspector import BaseFileInspector
from rf_signal_classification.inspection.hdf5_inspector import HDF5DatasetInspector
from rf_signal_classification.inspection.pkl_inspector import PKLDatasetInspector

logger = logging.getLogger(__name__)


class DatasetInspector(IDatasetInspector):
    """High-level orchestrating dataset inspector."""

    def __init__(self, inspectors: Optional[List[BaseFileInspector]] = None) -> None:
        """Initialize DatasetInspector with registered file inspectors.

        Args:
            inspectors: Optional list of format-specific inspectors.
        """
        if inspectors is None:
            self._inspectors: List[BaseFileInspector] = [
                PKLDatasetInspector(),
                HDF5DatasetInspector(),
            ]
        else:
            self._inspectors = inspectors

    def register_inspector(self, inspector: BaseFileInspector) -> None:
        """Register a new format-specific inspector.

        Args:
            inspector: BaseFileInspector instance.
        """
        self._inspectors.append(inspector)

    def inspect(self, file_path: PathLike) -> InspectionReport:
        """Automatically detect file format and inspect dataset metadata.

        Args:
            file_path: Path to dataset file (.pkl, .hdf5).

        Returns:
            InspectionReport containing metadata.

        Raises:
            FormatUnsupportedError: If no registered inspector supports the file format.
            DatasetCorruptError: If dataset file is corrupted or unreadable.
        """
        path = Path(file_path)

        for inspector in self._inspectors:
            if inspector.can_inspect(path):
                logger.info("Inspecting %s using %s", path.name, inspector.__class__.__name__)
                return inspector.inspect(path)

        raise FormatUnsupportedError(
            f"No dataset inspector registered for file extension '{path.suffix}' of {path}"
        )


def format_summary(report: InspectionReport) -> str:
    """Produce a human-readable text summary of an InspectionReport.

    Args:
        report: InspectionReport entity instance.

    Returns:
        Formatted ASCII text summary string.
    """
    classes_str = ", ".join(report.class_labels) if report.class_labels else "None discovered"
    if len(classes_str) > 80:
        classes_str = classes_str[:77] + "..."

    snr_str = (
        f"{min(report.snr_range):.1f} dB to {max(report.snr_range):.1f} dB ({len(report.snr_range)} levels)"
        if report.snr_range
        else "None discovered"
    )

    lines = [
        "================================================================================",
        f" DATASET INSPECTION SUMMARY REPORT: {report.dataset_name}",
        "================================================================================",
        f"  Dataset Name         : {report.dataset_name}",
        f"  File Format          : {report.file_format}",
        f"  Total Samples        : {report.total_samples:,}",
        f"  Single Sample Shape  : {report.tensor_shape}",
        f"  Data Type            : {report.data_type}",
        f"  Memory Footprint     : {report.memory_footprint_mb:.2f} MB",
        f"  Modulation Classes   : {len(report.class_labels)} [{classes_str}]",
        f"  SNR Range            : {snr_str}",
        "================================================================================",
    ]
    return "\n".join(lines)


__all__ = ["DatasetInspector", "format_summary"]
