"""Preprocessing configuration dataclass.

Defines a strongly typed configuration container for preprocessing pipeline setup,
normalization strategy selection, structural transforms, and validation rules.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple, List

from rf_signal_classification.core import ConfigurationError


@dataclass(frozen=True)
class PreprocessingConfig:
    """Strongly-typed configuration container for the preprocessing subsystem.

    Attributes:
        normalization_strategy: Strategy name ('identity', 'minmax', 'zscore', 'unit_power').
        target_dtype: Optional target data type string (e.g., 'float32', 'float64').
        transpose_axes: Optional tuple of axis indices for transposition.
        pad_width: Optional sequence of (pad_before, pad_after) pairs per dimension.
        crop_slices: Optional sequence of (start, end) index pairs per dimension.
        strict_validation: Whether to raise TransformationError on non-fatal validation warnings.
        metadata: Optional dictionary metadata.
    """

    normalization_strategy: str = "identity"
    target_dtype: Optional[str] = "float32"
    transpose_axes: Optional[Tuple[int, ...]] = None
    pad_width: Optional[Tuple[Tuple[int, int], ...]] = None
    crop_slices: Optional[Tuple[Tuple[int, int], ...]] = None
    strict_validation: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration values upon instantiation."""
        valid_strategies = {"identity", "minmax", "zscore", "unit_power"}
        if self.normalization_strategy.lower() not in valid_strategies:
            raise ConfigurationError(
                f"Unknown normalization strategy '{self.normalization_strategy}'. "
                f"Must be one of {sorted(list(valid_strategies))}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessingConfig":
        """Construct PreprocessingConfig from dictionary.

        Args:
            data: Dictionary containing configuration values.

        Returns:
            PreprocessingConfig instance.
        """
        transpose_axes = tuple(data["transpose_axes"]) if data.get("transpose_axes") is not None else None
        pad_width = (
            tuple(tuple(p) for p in data["pad_width"])  # type: ignore[misc]
            if data.get("pad_width") is not None
            else None
        )
        crop_slices = (
            tuple(tuple(c) for c in data["crop_slices"])  # type: ignore[misc]
            if data.get("crop_slices") is not None
            else None
        )

        return cls(
            normalization_strategy=str(data.get("normalization_strategy", "identity")),
            target_dtype=data.get("target_dtype"),
            transpose_axes=transpose_axes,
            pad_width=pad_width,
            crop_slices=crop_slices,
            strict_validation=bool(data.get("strict_validation", True)),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["PreprocessingConfig"]
