"""Unit tests for the Dataset Inspection Subsystem."""

import os
from pathlib import Path
import pickle

import h5py
import numpy as np
import pytest

from rf_signal_classification.core import DatasetCorruptError, FormatUnsupportedError, InspectionReport
from rf_signal_classification.inspection import (
    DatasetInspector,
    HDF5DatasetInspector,
    PKLDatasetInspector,
    format_summary,
)


@pytest.fixture
def mock_pkl_dataset(tmp_path: Path) -> Path:
    """Create a temporary mock RadioML 2016 style pickle dataset."""
    pkl_file = tmp_path / "mock_radioml2016.pkl"
    mock_data = {
        ("BPSK", 10.0): np.zeros((50, 2, 128), dtype=np.float32),
        ("BPSK", -5.0): np.zeros((50, 2, 128), dtype=np.float32),
        ("QPSK", 10.0): np.zeros((50, 2, 128), dtype=np.float32),
        ("QPSK", -5.0): np.zeros((50, 2, 128), dtype=np.float32),
    }

    with open(pkl_file, "wb") as f:
        pickle.dump(mock_data, f)

    return pkl_file


@pytest.fixture
def mock_hdf5_dataset(tmp_path: Path) -> Path:
    """Create a temporary mock RadioML 2018 style HDF5 dataset."""
    hdf5_file = tmp_path / "mock_radioml2018.hdf5"
    with h5py.File(hdf5_file, "w") as f:
        f.create_dataset("X", data=np.zeros((120, 1024, 2), dtype=np.float32))
        f.create_dataset("Y", data=np.zeros((120, 3), dtype=np.int32))
        f.create_dataset("Z", data=np.array([[-10.0], [0.0], [10.0]] * 40, dtype=np.float32))
        f.create_dataset("mods", data=np.array(["BPSK", "QPSK", "8PSK"], dtype="S"))

    return hdf5_file


class TestPKLDatasetInspector:
    """Test suite for PKLDatasetInspector."""

    def test_can_inspect(self) -> None:
        inspector = PKLDatasetInspector()
        assert inspector.can_inspect(Path("data.pkl")) is True
        assert inspector.can_inspect(Path("data.pickle")) is True
        assert inspector.can_inspect(Path("data.hdf5")) is False

    def test_inspect_success(self, mock_pkl_dataset: Path) -> None:
        inspector = PKLDatasetInspector()
        report = inspector.inspect(mock_pkl_dataset)

        assert isinstance(report, InspectionReport)
        assert report.total_samples == 200
        assert report.class_labels == ["BPSK", "QPSK"]
        assert report.snr_range == [-5.0, 10.0]
        assert report.tensor_shape == (2, 128)
        assert report.file_format == ".pkl"
        assert report.memory_footprint_mb > 0.0

    def test_inspect_nonexistent_file(self, tmp_path: Path) -> None:
        inspector = PKLDatasetInspector()
        with pytest.raises(DatasetCorruptError):
            inspector.inspect(tmp_path / "nonexistent.pkl")

    def test_inspect_invalid_pickle(self, tmp_path: Path) -> None:
        corrupt_file = tmp_path / "corrupt.pkl"
        with open(corrupt_file, "w") as f:
            f.write("not a binary pickle file")

        inspector = PKLDatasetInspector()
        with pytest.raises(DatasetCorruptError):
            inspector.inspect(corrupt_file)

    def test_inspect_invalid_dict_structure(self, tmp_path: Path) -> None:
        invalid_file = tmp_path / "invalid_struct.pkl"
        with open(invalid_file, "wb") as f:
            pickle.dump(["not", "a", "dict"], f)

        inspector = PKLDatasetInspector()
        with pytest.raises(FormatUnsupportedError):
            inspector.inspect(invalid_file)


class TestHDF5DatasetInspector:
    """Test suite for HDF5DatasetInspector."""

    def test_can_inspect(self) -> None:
        inspector = HDF5DatasetInspector()
        assert inspector.can_inspect(Path("data.hdf5")) is True
        assert inspector.can_inspect(Path("data.h5")) is True
        assert inspector.can_inspect(Path("data.pkl")) is False

    def test_inspect_success(self, mock_hdf5_dataset: Path) -> None:
        inspector = HDF5DatasetInspector()
        report = inspector.inspect(mock_hdf5_dataset)

        assert isinstance(report, InspectionReport)
        assert report.total_samples == 120
        assert report.class_labels == ["BPSK", "QPSK", "8PSK"]
        assert report.snr_range == [-10.0, 0.0, 10.0]
        assert report.tensor_shape == (1024, 2)
        assert report.file_format == ".hdf5"
        assert report.memory_footprint_mb > 0.0

    def test_inspect_corrupt_hdf5(self, tmp_path: Path) -> None:
        corrupt_file = tmp_path / "corrupt.hdf5"
        with open(corrupt_file, "w") as f:
            f.write("not an hdf5 file")

        inspector = HDF5DatasetInspector()
        with pytest.raises((DatasetCorruptError, FormatUnsupportedError)):
            inspector.inspect(corrupt_file)

    def test_inspect_missing_x_key(self, tmp_path: Path) -> None:
        missing_key_file = tmp_path / "missing_x.hdf5"
        with h5py.File(missing_key_file, "w") as f:
            f.create_dataset("unrelated", data=np.ones((10, 10)))

        inspector = HDF5DatasetInspector()
        with pytest.raises(FormatUnsupportedError):
            inspector.inspect(missing_key_file)


class TestDatasetInspectorOrchestrator:
    """Test suite for high-level DatasetInspector and summary formatter."""

    def test_inspect_auto_detect_pkl(self, mock_pkl_dataset: Path) -> None:
        inspector = DatasetInspector()
        report = inspector.inspect(mock_pkl_dataset)
        assert report.total_samples == 200

    def test_inspect_auto_detect_hdf5(self, mock_hdf5_dataset: Path) -> None:
        inspector = DatasetInspector()
        report = inspector.inspect(mock_hdf5_dataset)
        assert report.total_samples == 120

    def test_inspect_unsupported_format(self, tmp_path: Path) -> None:
        unsupported_file = tmp_path / "data.txt"
        unsupported_file.write_text("sample data")

        inspector = DatasetInspector()
        with pytest.raises(FormatUnsupportedError):
            inspector.inspect(unsupported_file)

    def test_format_summary_output(self, mock_pkl_dataset: Path) -> None:
        inspector = DatasetInspector()
        report = inspector.inspect(mock_pkl_dataset)
        summary = format_summary(report)

        assert "DATASET INSPECTION SUMMARY REPORT" in summary
        assert "Total Samples" in summary
        assert "200" in summary
        assert "BPSK" in summary
        assert "QPSK" in summary
