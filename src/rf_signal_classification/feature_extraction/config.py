"""Feature extraction configuration dataclass.

Defines a strongly typed configuration container for feature extraction setup,
FFT/STFT parameters, window functions, and normalization options.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict

from rf_signal_classification.core import ConfigurationError


@dataclass(frozen=True)
class FeatureExtractionConfig:
    """Strongly-typed configuration container for the Feature Extraction subsystem.

    Attributes:
        feature_type: Extraction type ('raw_iq', 'fft', 'stft', 'spectrogram').
        fft_length: Number of FFT points (> 0).
        window_size: Window size for STFT (> 0).
        hop_length: Hop length / step size between frames (> 0).
        window_function: Windowing function name ('hann', 'hamming', 'blackman', 'boxcar').
        center: Whether to pad signal on both sides for centered frames.
        normalize_output: Whether to normalize output feature tensors.
        metadata: Optional dictionary metadata.
    """

    feature_type: str = "spectrogram"
    fft_length: int = 128
    window_size: int = 128
    hop_length: int = 32
    window_function: str = "hann"
    center: bool = True
    normalize_output: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration parameters upon instantiation."""
        valid_types = {"raw_iq", "fft", "stft", "spectrogram"}
        if self.feature_type.lower() not in valid_types:
            raise ConfigurationError(
                f"Unknown feature_type '{self.feature_type}'. Must be one of {sorted(list(valid_types))}"
            )

        if self.fft_length <= 0:
            raise ConfigurationError(f"fft_length must be > 0, got {self.fft_length}")

        if self.window_size <= 0:
            raise ConfigurationError(f"window_size must be > 0, got {self.window_size}")

        if self.hop_length <= 0:
            raise ConfigurationError(f"hop_length must be > 0, got {self.hop_length}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureExtractionConfig":
        """Construct FeatureExtractionConfig from dictionary."""
        return cls(
            feature_type=str(data.get("feature_type", "spectrogram")),
            fft_length=int(data.get("fft_length", 128)),
            window_size=int(data.get("window_size", 128)),
            hop_length=int(data.get("hop_length", 32)),
            window_function=str(data.get("window_function", "hann")),
            center=bool(data.get("center", True)),
            normalize_output=bool(data.get("normalize_output", True)),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["FeatureExtractionConfig"]
