"""Unit tests for the Model Registry Subsystem."""

from dataclasses import FrozenInstanceError
import numpy as np
import pytest

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models import (
    BaseModel,
    CNNModel,
    MLPModel,
    ModelConfig,
    ModelFactory,
    ModelRegistry,
    PredictionArtifact,
)


class TestPredictionArtifact:
    """Test suite for PredictionArtifact dataclass."""

    def test_artifact_creation_and_immutability(self) -> None:
        logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        probs = np.array([0.09, 0.24, 0.67], dtype=np.float32)
        artifact = PredictionArtifact(
            logits=logits,
            probabilities=probs,
            predicted_classes=2,
            targets=1,
            snrs=10.0,
            metadata={"model_name": "mlp"},
        )

        assert artifact.predicted_classes == 2
        assert artifact.targets == 1
        assert artifact.snrs == 10.0
        assert artifact.metadata["model_name"] == "mlp"

        with pytest.raises(FrozenInstanceError):
            artifact.predicted_classes = 0  # type: ignore[misc]

    def test_artifact_to_dict_serialization(self) -> None:
        artifact = PredictionArtifact(
            logits=np.zeros(10),
            probabilities=np.ones(10) / 10.0,
            predicted_classes=0,
            metadata={"test": "val"},
        )
        d = artifact.to_dict()
        assert d["metadata"] == {"test": "val"}
        assert "logits" not in d
        assert "probabilities" not in d


class TestModelConfig:
    """Test suite for ModelConfig dataclass and validation."""

    def test_valid_config(self) -> None:
        config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        assert config.model_name == "mlp"
        assert config.num_classes == 11
        assert config.input_shape == (2, 128)

    def test_invalid_params_raise_error(self) -> None:
        with pytest.raises(ConfigurationError):
            ModelConfig(model_name="", num_classes=11, input_shape=(2, 128))
        with pytest.raises(ConfigurationError):
            ModelConfig(model_name="mlp", num_classes=0, input_shape=(2, 128))
        with pytest.raises(ConfigurationError):
            ModelConfig(model_name="mlp", num_classes=11, input_shape=())
        with pytest.raises(ConfigurationError):
            ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128), dropout_rate=-0.1)

    def test_config_serialization(self) -> None:
        config = ModelConfig(model_name="cnn", num_classes=24, input_shape=(1024, 2))
        d = config.to_dict()
        reconstructed = ModelConfig.from_dict(d)
        assert reconstructed == config


class TestModelRegistry:
    """Test suite for ModelRegistry."""

    def test_registered_models_list(self) -> None:
        registered = ModelRegistry.list_models()
        assert "mlp" in registered
        assert "cnn" in registered

    def test_duplicate_registration_raises_error(self) -> None:
        with pytest.raises(ConfigurationError):
            ModelRegistry.register("mlp", MLPModel)

    def test_unregistered_model_query_raises_error(self) -> None:
        with pytest.raises(ConfigurationError):
            ModelRegistry.get("unregistered_architecture")

    def test_custom_model_registration(self) -> None:
        @ModelRegistry.register_model("dummy_arch")
        class DummyModel(BaseModel):
            def _forward_tensor(self, tensor: np.ndarray) -> np.ndarray:
                return np.zeros((1, self.config.num_classes))

        assert "dummy_arch" in ModelRegistry.list_models()
        cls = ModelRegistry.get("dummy_arch")
        assert cls == DummyModel


class TestModelForwardPass:
    """Test suite for MLP and CNN model forward passes consuming FeatureArtifacts."""

    @pytest.fixture
    def mock_feature_artifact(self) -> FeatureArtifact:
        tensor = np.random.randn(2, 128).astype(np.float32)
        return FeatureArtifact(
            feature_type="raw_iq",
            tensor=tensor,
            tensor_shape=(2, 128),
            dtype="float32",
            labels=3,
            snrs=14.0,
            metadata={"origin": "unit_test"},
        )

    def test_mlp_model_forward(self, mock_feature_artifact: FeatureArtifact) -> None:
        config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        model = ModelFactory.create(config)

        prediction = model.forward(mock_feature_artifact)

        assert isinstance(prediction, PredictionArtifact)
        assert prediction.logits.shape == (11,)
        assert prediction.probabilities.shape == (11,)
        assert np.sum(prediction.probabilities) == pytest.approx(1.0, abs=1e-5)
        assert 0 <= prediction.predicted_classes < 11
        assert prediction.targets == 3
        assert prediction.snrs == 14.0
        assert prediction.metadata["model_name"] == "mlp"

    def test_cnn_model_forward(self, mock_feature_artifact: FeatureArtifact) -> None:
        config = ModelConfig(model_name="cnn", num_classes=11, input_shape=(2, 128))
        model = ModelFactory.create(config)

        prediction = model.forward(mock_feature_artifact)

        assert isinstance(prediction, PredictionArtifact)
        assert prediction.logits.shape == (11,)
        assert prediction.probabilities.shape == (11,)
        assert np.sum(prediction.probabilities) == pytest.approx(1.0, abs=1e-5)
        assert 0 <= prediction.predicted_classes < 11
        assert prediction.targets == 3
        assert prediction.snrs == 14.0

    def test_model_unsupported_input_type_raises_error(self) -> None:
        config = ModelConfig(model_name="mlp", num_classes=11, input_shape=(2, 128))
        model = ModelFactory.create(config)
        with pytest.raises(TransformationError):
            model.forward("invalid_raw_string")  # type: ignore[arg-type]
