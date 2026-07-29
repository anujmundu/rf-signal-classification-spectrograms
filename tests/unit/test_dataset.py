"""Unit tests for the Dataset Ingestion & Adapters Subsystem."""

from pathlib import Path
import pickle

import h5py
import numpy as np
import pytest

from rf_signal_classification.core import ConfigurationError, DatasetCorruptError, InspectionReport, SampleBatch
from rf_signal_classification.dataset import (
    DataSplitter,
    DatasetIndex,
    RadioML2016Adapter,
    RadioML2018Adapter,
)
from rf_signal_classification.inspection import HDF5DatasetInspector, PKLDatasetInspector


@pytest.fixture
def mock_pkl_dataset_and_report(tmp_path: Path):
    """Create a temporary mock RadioML 2016 pickle file and InspectionReport."""
    pkl_file = tmp_path / "mock_radioml2016.pkl"
    mock_data = {
        ("BPSK", 10.0): np.zeros((50, 2, 128), dtype=np.float32),
        ("BPSK", -5.0): np.zeros((50, 2, 128), dtype=np.float32),
        ("QPSK", 10.0): np.zeros((50, 2, 128), dtype=np.float32),
        ("QPSK", -5.0): np.zeros((50, 2, 128), dtype=np.float32),
    }
    with open(pkl_file, "wb") as f:
        pickle.dump(mock_data, f)

    inspector = PKLDatasetInspector()
    report = inspector.inspect(pkl_file)
    return pkl_file, report


@pytest.fixture
def mock_hdf5_dataset_and_report(tmp_path: Path):
    """Create a temporary mock RadioML 2018 HDF5 file and InspectionReport."""
    hdf5_file = tmp_path / "mock_radioml2018.hdf5"
    with h5py.File(hdf5_file, "w") as f:
        f.create_dataset("X", data=np.zeros((120, 1024, 2), dtype=np.float32))
        f.create_dataset("Y", data=np.zeros((120, 3), dtype=np.int32))
        f.create_dataset("Z", data=np.array([[-10.0], [0.0], [10.0]] * 40, dtype=np.float32))
        f.create_dataset("mods", data=np.array(["BPSK", "QPSK", "8PSK"], dtype="S"))

    inspector = HDF5DatasetInspector()
    report = inspector.inspect(hdf5_file)
    return hdf5_file, report


class TestRadioML2016Adapter:
    """Test suite for RadioML2016Adapter."""

    def test_adapter_initialization_and_indexing(self, mock_pkl_dataset_and_report) -> None:
        pkl_path, report = mock_pkl_dataset_and_report
        adapter = RadioML2016Adapter(pkl_path, report)

        assert len(adapter) == 200
        assert adapter.class_labels == ["BPSK", "QPSK"]
        assert adapter.snr_range == [-5.0, 10.0]
        assert adapter.tensor_shape == (2, 128)

        sample = adapter[0]
        assert isinstance(sample, SampleBatch)
        assert sample.signals.shape == (2, 128)
        assert 0 <= sample.labels < len(report.class_labels)
        assert sample.snrs in [-5.0, 10.0]
        assert "modulation_name" in sample.metadata

        adapter.close()

    def test_out_of_bounds_index(self, mock_pkl_dataset_and_report) -> None:
        pkl_path, report = mock_pkl_dataset_and_report
        adapter = RadioML2016Adapter(pkl_path, report)

        with pytest.raises(IndexError):
            _ = adapter[999]

        with pytest.raises(IndexError):
            _ = adapter[-1]

        adapter.close()


class TestRadioML2018Adapter:
    """Test suite for RadioML2018Adapter."""

    def test_adapter_lazy_indexing(self, mock_hdf5_dataset_and_report) -> None:
        hdf5_path, report = mock_hdf5_dataset_and_report
        adapter = RadioML2018Adapter(hdf5_path, report)

        assert len(adapter) == 120
        assert adapter.class_labels == ["BPSK", "QPSK", "8PSK"]
        assert adapter.tensor_shape == (1024, 2)

        sample = adapter[0]
        assert isinstance(sample, SampleBatch)
        assert sample.signals.shape == (1024, 2)
        assert isinstance(sample.labels, int)
        assert isinstance(sample.snrs, float)
        assert "modulation_name" in sample.metadata

        adapter.close()

    def test_out_of_bounds_index(self, mock_hdf5_dataset_and_report) -> None:
        hdf5_path, report = mock_hdf5_dataset_and_report
        adapter = RadioML2018Adapter(hdf5_path, report)

        with pytest.raises(IndexError):
            _ = adapter[500]

        adapter.close()


class TestDataSplitter:
    """Test suite for DataSplitter."""

    def test_deterministic_split(self) -> None:
        train1, val1, test1 = DataSplitter.split(total_samples=1000, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        train2, val2, test2 = DataSplitter.split(total_samples=1000, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)

        assert len(train1) == 800
        assert len(val1) == 100
        assert len(test1) == 100
        assert train1 == train2
        assert val1 == val2
        assert test1 == test2

        # Check no overlap between sets
        all_indices = set(train1) | set(val1) | set(test1)
        assert len(all_indices) == 1000

    def test_different_seed_different_split(self) -> None:
        train1, _, _ = DataSplitter.split(total_samples=1000, seed=42)
        train2, _, _ = DataSplitter.split(total_samples=1000, seed=999)
        assert train1 != train2

    def test_invalid_ratios_raise_error(self) -> None:
        with pytest.raises(ConfigurationError):
            DataSplitter.split(total_samples=100, train_ratio=0.7, val_ratio=0.1, test_ratio=0.1)

    def test_invalid_total_samples_raise_error(self) -> None:
        with pytest.raises(ValueError):
            DataSplitter.split(total_samples=0)


class TestDatasetIndex:
    """Test suite for DatasetIndex serialization."""

    def test_save_and_load(self, tmp_path: Path) -> None:
        index_file = tmp_path / "dataset_index.json"
        train, val, test = DataSplitter.split(total_samples=100, seed=42)
        
        index_obj = DatasetIndex(
            dataset_name="RadioML 2016",
            total_samples=100,
            seed=42,
            train_indices=train,
            val_indices=val,
            test_indices=test,
        )

        saved_path = index_obj.save(index_file)
        assert saved_path.exists()

        loaded_obj = DatasetIndex.load(saved_path)
        assert loaded_obj == index_obj
