"""Unit tests for the Preprocessing Subsystem."""

import numpy as np
import pytest

from rf_signal_classification.core import ConfigurationError, SampleBatch, TransformationError
from rf_signal_classification.preprocessing import (
    CropTransform,
    DTypeTransform,
    IdentityNormalizer,
    MinMaxNormalizer,
    NormalizerFactory,
    PadTransform,
    PreprocessingConfig,
    PreprocessingPipeline,
    SignalValidator,
    TransposeTransform,
    UnitPowerNormalizer,
    ZScoreNormalizer,
)


class TestSignalValidator:
    """Test suite for SignalValidator."""

    def test_valid_signal(self) -> None:
        validator = SignalValidator()
        batch = SampleBatch(signals=np.zeros((2, 128), dtype=np.float32))
        res = validator(batch)
        assert res.metadata.get("validated") is True

    def test_empty_tensor_raises_error(self) -> None:
        validator = SignalValidator()
        batch = SampleBatch(signals=np.array([]))
        with pytest.raises(TransformationError):
            validator(batch)

    def test_scalar_tensor_raises_error(self) -> None:
        validator = SignalValidator()
        batch = SampleBatch(signals=np.array(5.0))
        with pytest.raises(TransformationError):
            validator(batch)

    def test_nan_detection(self) -> None:
        validator = SignalValidator(strict_validation=True)
        sig = np.zeros((2, 128))
        sig[0, 0] = np.nan
        batch = SampleBatch(signals=sig)
        with pytest.raises(TransformationError):
            validator(batch)

    def test_inf_detection(self) -> None:
        validator = SignalValidator(strict_validation=True)
        sig = np.zeros((2, 128))
        sig[0, 0] = np.inf
        batch = SampleBatch(signals=sig)
        with pytest.raises(TransformationError):
            validator(batch)


class TestNormalizers:
    """Test suite for signal normalization strategies."""

    def test_identity_normalizer(self) -> None:
        normalizer = IdentityNormalizer()
        sig = np.array([[1.0, 2.0], [3.0, 4.0]])
        batch = SampleBatch(signals=sig)
        res = normalizer(batch)
        np.testing.assert_allclose(res.signals, sig)
        assert res.metadata["normalization"] == "identity"

    def test_minmax_normalizer(self) -> None:
        normalizer = MinMaxNormalizer(feature_range=(0.0, 1.0))
        sig = np.array([[-10.0, 0.0], [5.0, 10.0]])
        batch = SampleBatch(signals=sig)
        res = normalizer(batch)
        assert np.min(res.signals) == pytest.approx(0.0, abs=1e-5)
        assert np.max(res.signals) == pytest.approx(1.0, abs=1e-5)
        assert res.metadata["normalization"] == "minmax"

    def test_zscore_normalizer(self) -> None:
        normalizer = ZScoreNormalizer()
        sig = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        batch = SampleBatch(signals=sig)
        res = normalizer(batch)
        assert np.mean(res.signals) == pytest.approx(0.0, abs=1e-5)
        assert np.std(res.signals) == pytest.approx(1.0, abs=1e-4)
        assert res.metadata["normalization"] == "zscore"

    def test_unit_power_normalizer(self) -> None:
        normalizer = UnitPowerNormalizer()
        sig = np.array([[2.0, -2.0], [2.0, -2.0]], dtype=np.float32)
        batch = SampleBatch(signals=sig)
        res = normalizer(batch)
        power = np.sqrt(np.mean(np.abs(res.signals) ** 2))
        assert power == pytest.approx(1.0, abs=1e-5)
        assert res.metadata["normalization"] == "unit_power"

    def test_normalizer_factory(self) -> None:
        ident = NormalizerFactory.create("identity")
        assert isinstance(ident, IdentityNormalizer)

        minmax = NormalizerFactory.create("minmax")
        assert isinstance(minmax, MinMaxNormalizer)

        zscore = NormalizerFactory.create("zscore")
        assert isinstance(zscore, ZScoreNormalizer)

        power = NormalizerFactory.create("unit_power")
        assert isinstance(power, UnitPowerNormalizer)

        with pytest.raises(ConfigurationError):
            NormalizerFactory.create("unsupported_strategy")


class TestTransforms:
    """Test suite for structural transformations."""

    def test_dtype_transform(self) -> None:
        transform = DTypeTransform(target_dtype="float32")
        sig = np.array([1, 2, 3], dtype=np.int64)
        batch = SampleBatch(signals=sig)
        res = transform(batch)
        assert res.signals.dtype == np.float32
        assert res.metadata["dtype_converted"] == "float32"

    def test_transpose_transform(self) -> None:
        transform = TransposeTransform(axes=(1, 0))
        sig = np.zeros((1024, 2))
        batch = SampleBatch(signals=sig)
        res = transform(batch)
        assert res.signals.shape == (2, 1024)
        assert res.metadata["transposed_axes"] == (1, 0)

    def test_transpose_invalid_axes_raises_error(self) -> None:
        transform = TransposeTransform(axes=(0, 1, 2))
        sig = np.zeros((1024, 2))
        batch = SampleBatch(signals=sig)
        with pytest.raises(TransformationError):
            transform(batch)

    def test_pad_transform(self) -> None:
        transform = PadTransform(pad_width=((0, 0), (0, 8)))
        sig = np.zeros((2, 128))
        batch = SampleBatch(signals=sig)
        res = transform(batch)
        assert res.signals.shape == (2, 136)

    def test_crop_transform(self) -> None:
        transform = CropTransform(crop_slices=((0, None), (0, 100)))
        sig = np.zeros((2, 128))
        batch = SampleBatch(signals=sig)
        res = transform(batch)
        assert res.signals.shape == (2, 100)


class TestPreprocessingPipeline:
    """Test suite for PreprocessingPipeline composition and metadata preservation."""

    def test_pipeline_execution_order(self) -> None:
        pipeline = PreprocessingPipeline([
            SignalValidator(),
            MinMaxNormalizer(),
            DTypeTransform("float32"),
            TransposeTransform((1, 0)),
        ])

        sig = np.array([[10.0, 20.0], [30.0, 40.0]])
        batch = SampleBatch(signals=sig, labels=1, snrs=10.0, metadata={"source": "test"})
        res = pipeline(batch)

        assert res.signals.shape == (2, 2)
        assert res.signals.dtype == np.float32
        assert res.labels == 1
        assert res.snrs == 10.0
        assert res.metadata["source"] == "test"
        assert res.metadata["preprocessing_history"] == [
            "SignalValidator",
            "MinMaxNormalizer",
            "DTypeTransform",
            "TransposeTransform",
        ]

    def test_pipeline_from_config(self) -> None:
        config = PreprocessingConfig(
            normalization_strategy="zscore",
            target_dtype="float32",
            transpose_axes=(1, 0),
            strict_validation=True,
        )

        pipeline = PreprocessingPipeline.from_config(config)
        sig = np.zeros((1024, 2), dtype=np.float64)
        batch = SampleBatch(signals=sig)
        res = pipeline(batch)

        assert res.signals.shape == (2, 1024)
        assert res.signals.dtype == np.float32
        assert "ZScoreNormalizer" in res.metadata["preprocessing_history"]


class TestPreprocessingErrors:
    """Test suite for configuration and error handling."""

    def test_invalid_config_strategy(self) -> None:
        with pytest.raises(ConfigurationError):
            PreprocessingConfig(normalization_strategy="unknown_strategy")

    def test_unsupported_input_type(self) -> None:
        normalizer = IdentityNormalizer()
        with pytest.raises(TransformationError):
            normalizer("invalid string input")  # type: ignore[arg-type]
