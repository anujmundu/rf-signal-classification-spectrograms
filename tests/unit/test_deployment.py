"""Unit tests for the Deployment Subsystem."""

from pathlib import Path
import numpy as np
import pytest

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.deployment import (
    DeploymentArtifact,
    DeploymentConfig,
    DeploymentLoader,
    DeploymentManager,
    ExporterFactory,
    Predictor,
)
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.models import ModelConfig, ModelFactory


class TestDeploymentArtifactAndConfig:
    """Test suite for DeploymentArtifact and DeploymentConfig."""

    def test_artifact_serialization_and_summary(self) -> None:
        art = DeploymentArtifact(
            exported_model_path="outputs/model_weights.pt",
            deployment_format="pytorch",
            export_timestamp="2026-07-30T00:00:00Z",
            checksum="abc123sha256",
            package_version="1.0.0",
            framework_version="2.1.0",
            model_architecture="cnn",
            config_snapshot={"num_classes": 10},
        )

        d = art.to_dict()
        assert d["model_architecture"] == "cnn"
        assert d["checksum"] == "abc123sha256"

        summary = art.format_summary()
        assert "DEPLOYMENT ARTIFACT SUMMARY" in summary
        assert "abc123sha256" in summary

    def test_config_validation(self) -> None:
        cfg = DeploymentConfig(deployment_format="pytorch", batch_size=16)
        assert cfg.deployment_format == "pytorch"
        assert cfg.batch_size == 16

        with pytest.raises(ConfigurationError):
            DeploymentConfig(deployment_format="unsupported_fmt")

        with pytest.raises(ConfigurationError):
            DeploymentConfig(batch_size=0)

        with pytest.raises(ConfigurationError):
            DeploymentConfig(export_dir="")


class TestExporterAndLoader:
    """Test suite for model export, loading, and package validation."""

    @pytest.fixture
    def mock_model_and_sample(self):
        m_cfg = ModelConfig(model_name="cnn", num_classes=4, input_shape=(2, 128))
        model = ModelFactory.create(m_cfg)
        tensor = np.random.randn(2, 128).astype(np.float32)
        sample = FeatureArtifact(
            feature_type="raw_iq",
            tensor=tensor,
            tensor_shape=(2, 128),
            dtype="float32",
            labels=1,
            snrs=10.0,
        )
        return model, sample

    def test_export_and_load_success(self, mock_model_and_sample, tmp_path: Path) -> None:
        model, _ = mock_model_and_sample
        d_cfg = DeploymentConfig(export_dir=str(tmp_path), package_version="1.0.0")

        artifact = DeploymentManager.export_model(model, d_cfg)
        assert artifact.checksum is not None
        assert Path(artifact.exported_model_path).exists()

        restored_model, restored_artifact = DeploymentManager.load_model(artifact.exported_model_path)
        assert restored_artifact.checksum == artifact.checksum
        assert restored_model.config.model_name == "cnn"

    def test_corrupted_package_checksum_failure(self, mock_model_and_sample, tmp_path: Path) -> None:
        model, _ = mock_model_and_sample
        d_cfg = DeploymentConfig(export_dir=str(tmp_path))
        artifact = DeploymentManager.export_model(model, d_cfg)

        # Corrupt model_weights.pt file
        weights_path = Path(artifact.exported_model_path)
        with open(weights_path, "ab") as f:
            f.write(b"CORRUPTED_BYTES")

        # Load must fail with TransformationError due to checksum mismatch
        with pytest.raises(TransformationError) as exc_info:
            DeploymentLoader.load_package(str(weights_path.parent))
        assert "checksum mismatch" in str(exc_info.value).lower()

        # DeploymentManager.validate_package must return False
        assert not DeploymentManager.validate_package(str(weights_path.parent))

    def test_unsupported_export_format_raises_error(self) -> None:
        with pytest.raises(ConfigurationError):
            ExporterFactory.create("unsupported_format")


class TestPredictorAndInferenceConsistency:
    """Test suite for Predictor encapsulated inference and output consistency."""

    def test_predictor_inference_consistency(self, tmp_path: Path) -> None:
        m_cfg = ModelConfig(model_name="mlp", num_classes=3, input_shape=(2, 128))
        model = ModelFactory.create(m_cfg)
        tensor = np.random.randn(2, 128).astype(np.float32)
        sample = FeatureArtifact(
            feature_type="raw_iq",
            tensor=tensor,
            tensor_shape=(2, 128),
            dtype="float32",
            labels=0,
        )

        # Inference before export
        pred_before = model.forward(sample)

        # Export & reload via Predictor
        d_cfg = DeploymentConfig(export_dir=str(tmp_path))
        artifact = DeploymentManager.export_model(model, d_cfg)
        pkg_dir = str(Path(artifact.exported_model_path).parent)

        predictor = DeploymentManager.create_predictor(pkg_dir)
        pred_after = predictor.predict(sample)

        # Output predictions before export and after reload must match 100%
        np.testing.assert_allclose(pred_before.logits, pred_after.logits, rtol=1e-5)
        np.testing.assert_allclose(pred_before.probabilities, pred_after.probabilities, rtol=1e-5)
        assert pred_before.predicted_classes == pred_after.predicted_classes

    def test_predictor_invalid_sample_raises_error(self, tmp_path: Path) -> None:
        m_cfg = ModelConfig(model_name="mlp", num_classes=3, input_shape=(2, 128))
        model = ModelFactory.create(m_cfg)
        d_cfg = DeploymentConfig(export_dir=str(tmp_path))
        artifact = DeploymentManager.export_model(model, d_cfg)
        pkg_dir = str(Path(artifact.exported_model_path).parent)

        predictor = Predictor.from_package(pkg_dir)
        with pytest.raises(TransformationError):
            predictor.predict("not_a_sample")  # type: ignore[arg-type]
