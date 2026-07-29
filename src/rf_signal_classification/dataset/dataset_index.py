"""Dataset split index container and serialization manager.

Stores, saves, and loads reproducible train/val/test index maps as JSON artifacts.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List

from rf_signal_classification.core import DatasetCorruptError, PathLike


@dataclass(frozen=True)
class DatasetIndex:
    """Artifact holding reproducible dataset split indices.

    Attributes:
        dataset_name: Identifier of underlying dataset.
        total_samples: Total sample count.
        seed: Random seed used to generate splits.
        train_indices: List of integer indices allocated for training.
        val_indices: List of integer indices allocated for validation.
        test_indices: List of integer indices allocated for testing.
        metadata: Optional dictionary metadata.
    """

    dataset_name: str
    total_samples: int
    seed: int
    train_indices: List[int]
    val_indices: List[int]
    test_indices: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize dataset index to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetIndex":
        """Construct DatasetIndex from dictionary."""
        return cls(
            dataset_name=str(data["dataset_name"]),
            total_samples=int(data["total_samples"]),
            seed=int(data["seed"]),
            train_indices=[int(x) for x in data["train_indices"]],
            val_indices=[int(x) for x in data["val_indices"]],
            test_indices=[int(x) for x in data["test_indices"]],
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, file_path: PathLike) -> Path:
        """Save dataset index to a JSON file.

        Args:
            file_path: Path to target output JSON file.

        Returns:
            Path object pointing to saved JSON file.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load(cls, file_path: PathLike) -> "DatasetIndex":
        """Load DatasetIndex from a JSON file.

        Args:
            file_path: Path to dataset index JSON file.

        Returns:
            DatasetIndex instance.

        Raises:
            DatasetCorruptError: If file cannot be read or is invalid.
        """
        path = Path(file_path)
        if not path.exists():
            raise DatasetCorruptError(f"Dataset index file does not exist: {path}")

        try:
            with open(path, "r") as f:
                data = json.load(f)
            return cls.from_dict(data)
        except Exception as e:
            raise DatasetCorruptError(f"Failed to load dataset index from {path}: {str(e)}") from e


__all__ = ["DatasetIndex"]
