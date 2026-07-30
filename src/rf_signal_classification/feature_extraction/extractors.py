"""Independent Feature Extractor implementations and Factory.

Provides:
- RawIQExtractor
- FFTExtractor
- STFTExtractor
- SpectrogramExtractor
- FeatureExtractorFactory
"""

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.feature_extraction.base_extractor import BaseFeatureExtractor
from rf_signal_classification.feature_extraction.config import FeatureExtractionConfig

logger = logging.getLogger(__name__)


def _to_complex_iq(signals: np.ndarray) -> np.ndarray:
    """Helper to convert 2-channel IQ array (2, N) or (N, 2) to 1D complex array (N,)."""
    arr = np.asarray(signals)
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return arr[0] + 1j * arr[1]
        elif arr.shape[1] == 2:
            return arr[:, 0] + 1j * arr[:, 1]
    elif arr.ndim == 1:
        return arr.astype(np.complex64)
    elif arr.ndim == 3:
        if arr.shape[1] == 2:
            return arr[:, 0, :] + 1j * arr[:, 1, :]
        elif arr.shape[2] == 2:
            return arr[:, :, 0] + 1j * arr[:, :, 1]
            
    return arr.astype(np.complex64)


class RawIQExtractor(BaseFeatureExtractor):
    """Extractor returning unmodified IQ signal arrays as FeatureArtifact."""

    @property
    def feature_type(self) -> str:
        return "raw_iq"

    def _extract_features(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        arr = np.asarray(signals)
        return arr, metadata


class FFTExtractor(BaseFeatureExtractor):
    """Fast Fourier Transform (FFT) magnitude and phase feature extractor."""

    def __init__(self, n_fft: Optional[int] = None, normalize: bool = True) -> None:
        """Initialize FFTExtractor.

        Args:
            n_fft: Optional FFT length override.
            normalize: Whether to normalize magnitude spectrum.
        """
        self.n_fft = n_fft
        self.normalize = normalize

    @property
    def feature_type(self) -> str:
        return "fft"

    def _extract_features(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            iq_complex = _to_complex_iq(np.asarray(signals))
            n_points = self.n_fft if self.n_fft is not None else iq_complex.shape[-1]
            
            fft_complex = np.fft.fft(iq_complex, n=n_points, axis=-1)
            fft_shift = np.fft.fftshift(fft_complex, axes=-1)
            
            magnitude = np.abs(fft_shift)
            phase = np.angle(fft_shift)

            if self.normalize:
                max_val = np.max(magnitude, axis=-1, keepdims=True)
                magnitude = magnitude / (max_val + 1e-8)

            # Stack magnitude and phase into 2-channel feature array (2, N_fft)
            if magnitude.ndim == 1:
                features = np.stack([magnitude, phase], axis=0).astype(np.float32)
            else:
                features = np.stack([magnitude, phase], axis=1).astype(np.float32)

            metadata["fft_length"] = n_points
            return features, metadata
        except Exception as e:
            raise TransformationError(f"FFT extraction failed: {str(e)}") from e


class STFTExtractor(BaseFeatureExtractor):
    """Short-Time Fourier Transform (STFT) complex matrix feature extractor."""

    def __init__(
        self,
        n_fft: int = 128,
        window_size: int = 128,
        hop_length: int = 32,
        window_function: str = "hann",
    ) -> None:
        """Initialize STFTExtractor."""
        self.n_fft = n_fft
        self.window_size = window_size
        self.hop_length = hop_length
        self.window_function = window_function

    @property
    def feature_type(self) -> str:
        return "stft"

    def _extract_features(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            iq_complex = _to_complex_iq(np.asarray(signals))
            noverlap = max(0, self.window_size - self.hop_length)

            _, _, stft_complex = scipy_signal.stft(
                iq_complex,
                nperseg=self.window_size,
                noverlap=noverlap,
                nfft=self.n_fft,
                window=self.window_function,
                return_onesided=False,
                axis=-1,
            )
            stft_shifted = np.fft.fftshift(stft_complex, axes=-2)
            
            metadata["stft_n_fft"] = self.n_fft
            metadata["stft_window_size"] = self.window_size
            metadata["stft_hop_length"] = self.hop_length

            return stft_shifted, metadata
        except Exception as e:
            raise TransformationError(f"STFT extraction failed: {str(e)}") from e


class SpectrogramExtractor(BaseFeatureExtractor):
    """2D Magnitude / Power Spectrogram feature extractor."""

    def __init__(
        self,
        n_fft: int = 128,
        window_size: int = 128,
        hop_length: int = 32,
        window_function: str = "hann",
        log_scale: bool = True,
        normalize: bool = True,
    ) -> None:
        """Initialize SpectrogramExtractor."""
        self.stft_extractor = STFTExtractor(
            n_fft=n_fft,
            window_size=window_size,
            hop_length=hop_length,
            window_function=window_function,
        )
        self.log_scale = log_scale
        self.normalize = normalize

    @property
    def feature_type(self) -> str:
        return "spectrogram"

    def _extract_features(self, signals: Any, metadata: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        try:
            stft_complex, metadata = self.stft_extractor._extract_features(signals, metadata)
            
            # Compute magnitude / power spectrogram
            spectrogram = np.abs(stft_complex) ** 2

            if self.log_scale:
                spectrogram = np.log1p(spectrogram)

            if self.normalize:
                max_val = np.max(spectrogram)
                min_val = np.min(spectrogram)
                denom = (max_val - min_val) + 1e-8
                spectrogram = (spectrogram - min_val) / denom

            spectrogram = spectrogram.astype(np.float32)
            metadata["spectrogram_log_scale"] = self.log_scale
            metadata["spectrogram_normalized"] = self.normalize

            return spectrogram, metadata
        except Exception as e:
            raise TransformationError(f"Spectrogram extraction failed: {str(e)}") from e


class FeatureExtractorFactory:
    """Factory for creating BaseFeatureExtractor instances from FeatureExtractionConfig."""

    @staticmethod
    def create(config: FeatureExtractionConfig) -> BaseFeatureExtractor:
        """Create feature extractor derived from configuration object.

        Args:
            config: FeatureExtractionConfig instance.

        Returns:
            BaseFeatureExtractor instance.

        Raises:
            ConfigurationError: If feature_type is unrecognised.
        """
        f_type = config.feature_type.lower()
        if f_type == "raw_iq":
            return RawIQExtractor()
        elif f_type == "fft":
            return FFTExtractor(n_fft=config.fft_length, normalize=config.normalize_output)
        elif f_type == "stft":
            return STFTExtractor(
                n_fft=config.fft_length,
                window_size=config.window_size,
                hop_length=config.hop_length,
                window_function=config.window_function,
            )
        elif f_type == "spectrogram":
            return SpectrogramExtractor(
                n_fft=config.fft_length,
                window_size=config.window_size,
                hop_length=config.hop_length,
                window_function=config.window_function,
                log_scale=True,
                normalize=config.normalize_output,
            )
        else:
            raise ConfigurationError(f"Unknown feature_type '{config.feature_type}'")


__all__ = [
    "RawIQExtractor",
    "FFTExtractor",
    "STFTExtractor",
    "SpectrogramExtractor",
    "FeatureExtractorFactory",
]
