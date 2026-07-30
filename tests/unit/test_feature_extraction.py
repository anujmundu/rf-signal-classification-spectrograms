"""Unit tests for the Feature Extraction Subsystem."""

from dataclasses import FrozenInstanceError
import numpy as np
import pytest

from rf_signal_classification.core import ConfigurationError, SampleBatch, TransformationError
from rf_signal_classification.feature_extraction import (
    BaseFeatureExtractor,
    FFTExtractor,
    FeatureArtifact,
    FeatureExtractionConfig,
    FeatureExtractorFactory,
    RawIQExtractor,
    SpectrogramExtractor,
    STFTExtractor,
)


class TestFeatureArtifact:
    """Test suite for FeatureArtifact entity."""

    def test_artifact_creation_and_immutability(self) -> None:
        tensor = np.zeros((2, 128), dtype=np.float32)
        artifact = FeatureArtifact(
            feature_type="raw_iq",
            tensor=tensor,
            tensor_shape=(2, 128),
            dtype="float32",
            labels=0,
            snrs=10.0,
            metadata={"source": "test"},
            extraction_history=["RawIQExtractor"],
        )

        assert artifact.feature_type == "raw_iq"
        assert artifact.tensor_shape == (2, 128)
        assert artifact.labels == 0
        assert artifact.snrs == 10.0
        assert artifact.extraction_history == ["RawIQExtractor"]

        with pytest.raises(FrozenInstanceError):
            artifact.feature_type = "fft"  # type: ignore[misc]

    def test_artifact_to_dict_serialization(self) -> None:
        tensor = np.zeros((2, 128), dtype=np.float32)
        artifact = FeatureArtifact(
            feature_type="fft",
            tensor=tensor,
            tensor_shape=(2, 128),
            dtype="float32",
            metadata={"test_key": "test_val"},
        )
        d = artifact.to_dict()
        assert d["feature_type"] == "fft"
        assert d["tensor_shape"] == [2, 128]
        assert "tensor" not in d


class TestFeatureExtractionConfig:
    """Test suite for FeatureExtractionConfig dataclass and validation."""

    def test_valid_config(self) -> None:
        config = FeatureExtractionConfig(
            feature_type="spectrogram",
            fft_length=128,
            window_size=128,
            hop_length=32,
        )
        assert config.feature_type == "spectrogram"
        assert config.fft_length == 128

    def test_invalid_feature_type_raises_error(self) -> None:
        with pytest.raises(ConfigurationError):
            FeatureExtractionConfig(feature_type="unknown_feature")

    def test_invalid_numerical_params_raise_error(self) -> None:
        with pytest.raises(ConfigurationError):
            FeatureExtractionConfig(fft_length=0)
        with pytest.raises(ConfigurationError):
            FeatureExtractionConfig(window_size=-1)
        with pytest.raises(ConfigurationError):
            FeatureExtractionConfig(hop_length=0)

    def test_config_serialization(self) -> None:
        config = FeatureExtractionConfig(feature_type="stft", fft_length=256)
        d = config.to_dict()
        reconstructed = FeatureExtractionConfig.from_dict(d)
        assert reconstructed == config


class TestFeatureExtractors:
    """Test suite for concrete FeatureExtractors."""

    @pytest.fixture
    def mock_sample_batch(self) -> SampleBatch:
        # Create mock 2-channel IQ signal (2, 128)
        signals = np.random.randn(2, 128).astype(np.float32)
        return SampleBatch(signals=signals, labels=1, snrs=12.0, metadata={"origin": "unit_test"})

    def test_raw_iq_extractor(self, mock_sample_batch: SampleBatch) -> None:
        extractor = RawIQExtractor()
        artifact = extractor.extract(mock_sample_batch)

        assert isinstance(artifact, FeatureArtifact)
        assert artifact.feature_type == "raw_iq"
        assert artifact.tensor_shape == (2, 128)
        assert artifact.labels == 1
        assert artifact.snrs == 12.0
        assert not np.isnan(artifact.tensor).any()
        assert not np.isinf(artifact.tensor).any()
        assert "RawIQExtractor" in artifact.extraction_history

    def test_fft_extractor(self, mock_sample_batch: SampleBatch) -> None:
        extractor = FFTExtractor(n_fft=128, normalize=True)
        artifact = extractor.extract(mock_sample_batch)

        assert isinstance(artifact, FeatureArtifact)
        assert artifact.feature_type == "fft"
        assert artifact.tensor_shape == (2, 128)
        assert not np.isnan(artifact.tensor).any()
        assert not np.isinf(artifact.tensor).any()
        assert "FFTExtractor" in artifact.extraction_history

    def test_stft_extractor(self, mock_sample_batch: SampleBatch) -> None:
        extractor = STFTExtractor(n_fft=128, window_size=64, hop_length=16)
        artifact = extractor.extract(mock_sample_batch)

        assert isinstance(artifact, FeatureArtifact)
        assert artifact.feature_type == "stft"
        assert len(artifact.tensor_shape) == 2
        assert not np.isnan(artifact.tensor).any()
        assert not np.isinf(artifact.tensor).any()
        assert "STFTExtractor" in artifact.extraction_history

    def test_spectrogram_extractor(self, mock_sample_batch: SampleBatch) -> None:
        extractor = SpectrogramExtractor(n_fft=128, window_size=64, hop_length=16, log_scale=True, normalize=True)
        artifact = extractor.extract(mock_sample_batch)

        assert isinstance(artifact, FeatureArtifact)
        assert artifact.feature_type == "spectrogram"
        assert len(artifact.tensor_shape) == 2
        assert not np.isnan(artifact.tensor).any()
        assert not np.isinf(artifact.tensor).any()
        assert np.max(artifact.tensor) <= 1.0 + 1e-5
        assert np.min(artifact.tensor) >= 0.0 - 1e-5
        assert "SpectrogramExtractor" in artifact.extraction_history


class TestFeatureExtractorFactory:
    """Test suite for FeatureExtractorFactory."""

    def test_factory_creation(self) -> None:
        raw_config = FeatureExtractionConfig(feature_type="raw_iq")
        raw_ext = FeatureExtractorFactory.create(raw_config)
        assert isinstance(raw_ext, RawIQExtractor)

        fft_config = FeatureExtractionConfig(feature_type="fft")
        fft_ext = FeatureExtractorFactory.create(fft_config)
        assert isinstance(fft_ext, FFTExtractor)

        stft_config = FeatureExtractionConfig(feature_type="stft")
        stft_ext = FeatureExtractorFactory.create(stft_config)
        assert isinstance(stft_ext, STFTExtractor)

        spec_config = FeatureExtractionConfig(feature_type="spectrogram")
        spec_ext = FeatureExtractorFactory.create(spec_config)
        assert isinstance(spec_ext, SpectrogramExtractor)

    def test_unsupported_input_type_raises_error(self) -> None:
        extractor = RawIQExtractor()
        with pytest.raises(TransformationError):
            extractor.extract("invalid_string_input")  # type: ignore[arg-type]
