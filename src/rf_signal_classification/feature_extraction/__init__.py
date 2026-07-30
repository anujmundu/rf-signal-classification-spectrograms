"""Feature Extraction Subsystem.

Provides model-agnostic feature extractors converting preprocessed IQ signals into
strongly-typed FeatureArtifact containers (Raw IQ, FFT, STFT, Spectrogram).
"""

from rf_signal_classification.feature_extraction.artifact import FeatureArtifact
from rf_signal_classification.feature_extraction.base_extractor import BaseFeatureExtractor
from rf_signal_classification.feature_extraction.config import FeatureExtractionConfig
from rf_signal_classification.feature_extraction.extractors import (
    FFTExtractor,
    FeatureExtractorFactory,
    RawIQExtractor,
    SpectrogramExtractor,
    STFTExtractor,
)

__all__ = [
    "FeatureArtifact",
    "FeatureExtractionConfig",
    "BaseFeatureExtractor",
    "RawIQExtractor",
    "FFTExtractor",
    "STFTExtractor",
    "SpectrogramExtractor",
    "FeatureExtractorFactory",
]
