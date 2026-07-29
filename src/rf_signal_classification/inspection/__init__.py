"""Dataset Inspection Subsystem.

Provides format-agnostic and format-specific inspectors (PKL, HDF5) to discover
metadata, dynamic classes, SNR distributions, and tensor shapes from raw datasets.
"""

from rf_signal_classification.inspection.base_inspector import BaseFileInspector
from rf_signal_classification.inspection.hdf5_inspector import HDF5DatasetInspector
from rf_signal_classification.inspection.inspector import DatasetInspector, format_summary
from rf_signal_classification.inspection.pkl_inspector import PKLDatasetInspector

__all__ = [
    "BaseFileInspector",
    "DatasetInspector",
    "PKLDatasetInspector",
    "HDF5DatasetInspector",
    "format_summary",
]
