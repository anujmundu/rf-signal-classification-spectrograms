"""Deterministic dataset train/validation/test split index generator.

Generates reproducible split index lists based on configurable ratios and random seeds.
"""

from typing import List, Tuple

import numpy as np

from rf_signal_classification.core import ConfigurationError


class DataSplitter:
    """Generator for reproducible train/validation/test dataset split indices."""

    @staticmethod
    def split(
        total_samples: int,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> Tuple[List[int], List[int], List[int]]:
        """Generate deterministic train, validation, and test split indices.

        Args:
            total_samples: Total number of samples in dataset (> 0).
            train_ratio: Fraction of samples for training.
            val_ratio: Fraction of samples for validation.
            test_ratio: Fraction of samples for testing.
            seed: Random seed integer for reproducible permutation.

        Returns:
            Tuple of (train_indices, val_indices, test_indices).

        Raises:
            ValueError: If total_samples <= 0 or ratios are non-positive.
            ConfigurationError: If sum of split ratios does not equal 1.0.
        """
        if total_samples <= 0:
            raise ValueError(f"total_samples must be > 0, got {total_samples}")

        if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
            raise ValueError("All split ratios must be positive numbers")

        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-4:
            raise ConfigurationError(
                f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.4f}"
            )

        rng = np.random.RandomState(seed)
        shuffled_indices = rng.permutation(total_samples)

        n_train = int(total_samples * train_ratio)
        n_val = int(total_samples * val_ratio)

        train_idx = shuffled_indices[:n_train].tolist()
        val_idx = shuffled_indices[n_train : n_train + n_val].tolist()
        test_idx = shuffled_indices[n_train + n_val :].tolist()

        return train_idx, val_idx, test_idx


__all__ = ["DataSplitter"]
