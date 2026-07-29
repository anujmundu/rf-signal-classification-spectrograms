"""Dataset Adapter for RadioML 2016 style pickle dataset (.pkl).

Provides deterministic indexing and SampleBatch extraction based on metadata
from InspectionReport.
"""

import logging
from pathlib import Path
import pickle
from typing import Dict, List, Tuple

from rf_signal_classification.core import DatasetCorruptError, InspectionReport, PathLike, SampleBatch
from rf_signal_classification.dataset.base_adapter import BaseDatasetAdapter

logger = logging.getLogger(__name__)


class RadioML2016Adapter(BaseDatasetAdapter):
    """Dataset adapter for RadioML 2016 pickle datasets."""

    def __init__(self, dataset_path: PathLike, inspection_report: InspectionReport) -> None:
        """Initialize RadioML 2016 adapter and build index map."""
        super().__init__(dataset_path, inspection_report)
        self._data: Dict[Tuple[str, float], Any] = {}
        self._index_map: List[Tuple[Tuple[str, float], int, int, float]] = []
        self._class_to_idx: Dict[str, int] = {
            label: idx for idx, label in enumerate(self.class_labels)
        }
        self.load_dataset(self.dataset_path)

    def load_dataset(self, dataset_path: PathLike) -> None:
        """Load pickle dataset and construct flat index map.

        Args:
            dataset_path: Path to .pkl dataset file.

        Raises:
            DatasetCorruptError: If dataset file cannot be loaded.
        """
        path = Path(dataset_path)
        try:
            with open(path, "rb") as f:
                self._data = pickle.load(f, encoding="latin1")
        except Exception as e:
            logger.error("Failed to load RadioML 2016 pickle dataset from %s: %s", path, str(e))
            raise DatasetCorruptError(f"Failed to load pickle dataset {path}: {str(e)}") from e

        self._index_map = []
        # Construct deterministic sample index map
        for key, arr in sorted(self._data.items(), key=lambda x: (str(x[0][0]), float(x[0][1]))):
            mod_name, snr_val = str(key[0]), float(key[1])
            label_idx = self._class_to_idx.get(mod_name, -1)
            num_samples = arr.shape[0]

            for i in range(num_samples):
                self._index_map.append((key, i, label_idx, snr_val))

        if len(self._index_map) != self.inspection_report.total_samples:
            logger.warning(
                "Indexed sample count (%d) differs from InspectionReport count (%d)",
                len(self._index_map),
                self.inspection_report.total_samples,
            )

    def get_num_samples(self) -> int:
        """Return total sample count in dataset."""
        return len(self._index_map)

    def get_sample(self, index: int) -> SampleBatch:
        """Retrieve SampleBatch for specified global sample index.

        Args:
            index: Integer sample index.

        Returns:
            SampleBatch containing signal tensor, label index, SNR, and metadata.

        Raises:
            IndexError: If index is out of bounds.
        """
        if index < 0 or index >= len(self._index_map):
            raise IndexError(f"Sample index {index} out of bounds for dataset length {len(self._index_map)}")

        key, local_idx, label_idx, snr_val = self._index_map[index]
        iq_sample = self._data[key][local_idx]

        return SampleBatch(
            signals=iq_sample,
            labels=label_idx,
            snrs=snr_val,
            metadata={
                "sample_index": index,
                "modulation_name": str(key[0]),
                "snr_db": snr_val,
                "adapter": self.__class__.__name__,
            },
        )

    def close(self) -> None:
        """Clear loaded pickle data reference."""
        self._data.clear()
        self._index_map.clear()


__all__ = ["RadioML2016Adapter"]
