"""HDF5 dataset inspector for RadioML 2018 format datasets (.hdf5 / .h5).

Inspects raw HDF5 dataset files lazily using h5py metadata without loading full datasets
into memory, discovering sample counts, modulation classes, SNR range, and tensor shapes.
"""

import logging
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np

from rf_signal_classification.core import DatasetCorruptError, FormatUnsupportedError, InspectionReport, PathLike
from rf_signal_classification.inspection.base_inspector import BaseFileInspector

logger = logging.getLogger(__name__)


class HDF5DatasetInspector(BaseFileInspector):
    """Inspector for RadioML 2018 style HDF5 dataset files."""

    def can_inspect(self, file_path: Path) -> bool:
        """Check if file extension indicates an HDF5 dataset."""
        return file_path.suffix.lower() in ('.hdf5', '.h5')

    def inspect(self, file_path: PathLike) -> InspectionReport:
        """Inspect HDF5 dataset file metadata and produce an InspectionReport.

        Args:
            file_path: Path to .hdf5 dataset file.

        Returns:
            InspectionReport containing dynamic dataset metadata.

        Raises:
            DatasetCorruptError: If file is missing, unreadable, or corrupted HDF5.
            FormatUnsupportedError: If required dataset keys are absent.
        """
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise DatasetCorruptError(f"Dataset file does not exist or is not a file: {path}")

        try:
            if not h5py.is_hdf5(path):
                raise FormatUnsupportedError(f"File {path} is not a valid HDF5 container.")
        except Exception as e:
            if isinstance(e, FormatUnsupportedError):
                raise
            raise DatasetCorruptError(f"Failed to check HDF5 format for {path}: {str(e)}") from e

        try:
            with h5py.File(path, "r") as f:
                # Find signal dataset (typically 'X' or 'signals')
                x_key = next((k for k in ("X", "signals", "data") if k in f), None)
                if x_key is None:
                    raise FormatUnsupportedError(
                        f"Could not find signal dataset (X/signals/data) in {path}. Available keys: {list(f.keys())}"
                    )

                x_ds = f[x_key]
                if len(x_ds.shape) < 2:
                    raise FormatUnsupportedError(f"Signal dataset '{x_key}' in {path} must be at least 2D.")

                total_samples = int(x_ds.shape[0])
                sample_shape: Tuple[int, ...] = tuple(x_ds.shape[1:])
                dtype_str = str(x_ds.dtype)

                # Class labels discovery
                class_labels: List[str] = []
                if "mods" in f:
                    raw_mods = f["mods"][:]
                    class_labels = [
                        m.decode("utf-8") if isinstance(m, (bytes, np.bytes_)) else str(m) for m in raw_mods
                    ]
                elif "classes" in f:
                    raw_classes = f["classes"][:]
                    class_labels = [
                        c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in raw_classes
                    ]
                elif (path.parent / "classes-fixed.json").exists():
                    import json
                    try:
                        with open(path.parent / "classes-fixed.json", "r") as json_file:
                            class_labels = json.load(json_file)
                    except Exception:
                        class_labels = []
                elif (path.parent / "classes.json").exists():
                    import json
                    try:
                        with open(path.parent / "classes.json", "r") as json_file:
                            class_labels = json.load(json_file)
                    except Exception:
                        class_labels = []
                
                if not class_labels and "Y" in f:
                    y_ds = f["Y"]
                    if len(y_ds.shape) >= 2:
                        num_classes = int(y_ds.shape[1])
                        class_labels = [f"Class_{i}" for i in range(num_classes)]
                    else:
                        num_classes = int(len(np.unique(y_ds[:10000])))
                        class_labels = [f"Class_{i}" for i in range(num_classes)]
                elif not class_labels:
                    class_labels = ["Unknown_Class"]

                # SNR range discovery
                snr_range: List[float] = []
                if "Z" in f:
                    # Read 1D/2D Z dataset efficiently (Z dataset is ~10MB total in RAM)
                    z_array = f["Z"][:]
                    unique_snrs = np.unique(z_array)
                    snr_range = sorted([float(s) for s in unique_snrs])
                elif "snr" in f or "snrs" in f:
                    snr_key = "snr" if "snr" in f else "snrs"
                    unique_snrs = np.unique(f[snr_key][:])
                    snr_range = sorted([float(s) for s in unique_snrs])
                elif "snr_range" in f.attrs:
                    snr_range = sorted([float(s) for s in f.attrs["snr_range"]])
                else:
                    snr_range = []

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
                        "signal_key": x_key,
                        "hdf5_keys": list(f.keys()),
                    },
                )

        except Exception as e:
            if isinstance(e, (DatasetCorruptError, FormatUnsupportedError)):
                raise
            logger.error("Failed to inspect HDF5 dataset file %s: %s", path, str(e))
            raise DatasetCorruptError(f"Corrupted or unreadable HDF5 dataset file {path}: {str(e)}") from e


__all__ = ["HDF5DatasetInspector"]
