"""Unit tests for the Evaluation Package."""

import hashlib
import numpy as np
import pytest
import torch

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.evaluation import (
    EvaluationConfig,
    EvaluationEngine,
    EvaluationReport,
)
from rf_signal_classification.feature_extraction import FeatureArtifact
from rf_signal_classification.metrics import MetricsConfig
from rf_signal_classification.models import ModelConfig, ModelFactory


class TestEvaluationReportAndConfig:
    """Test suite for EvaluationReport and EvaluationConfig."""

    def test_report_serialization_and_formatting(self) -> None:
        report = EvaluationReport(
            model_name="cnn",
            dataset_name="RadioML2016",
            total_samples=10,
            metrics={"accuracy": 0.90, "f1_score": 0.88},
            confusion_matrix=np.eye(2, dtype=np.int64),
            per_class_accuracy={"class_0": 0.90, "class_1": 0.90},
            metadata={"origin": "unit_test"},
        )

        d = report.to_dict()
        assert d["model_name"] == "cnn"
        assert d["metrics"]["accuracy"] == 0.90
        assert d["confusion_matrix"] == [[1, 0], [0, 1]]

        summary_text = report.format_summary()
        assert "EVALUATION REPORT" in summary_text
        assert "0.900000" in summary_text

    def test_config_validation(self) -> None:
        config = EvaluationConfig(eval_dataset_name="test_ds", batch_size=16)
        assert config.eval_dataset_name == "test_ds"
        assert config.batch_size == 16

        with pytest.raises(ConfigurationError):
            EvaluationConfig(eval_dataset_name="")

        with pytest.raises(ConfigurationError):
            EvaluationConfig(batch_size=0)


class TestEvaluationEngine:
    """Test suite for EvaluationEngine execution and pipeline orchestration."""

    @pytest.fixture
    def mock_artifacts(self) -> list:
        artifacts = []
        for i in range(12):
            tensor = np.random.randn(2, 128).astype(np.float32)
            art = FeatureArtifact(
                feature_type="raw_iq",
                tensor=tensor,
                tensor_shape=(2, 128),
                dtype="float32",
                labels=i % 4,
                snrs=10.0,
            )
            artifacts.append(art)
        return artifacts

    def test_evaluation_engine_pipeline(self, mock_artifacts: list) -> None:
        m_config = ModelConfig(model_name="mlp", num_classes=4, input_shape=(2, 128))
        model = ModelFactory.create(m_config)

        e_config = EvaluationConfig(eval_dataset_name="mock_test", batch_size=4)
        engine = EvaluationEngine(config=e_config)

        report = engine.evaluate(model, mock_artifacts)

        assert isinstance(report, EvaluationReport)
        assert report.model_name == "mlp"
        assert report.dataset_name == "mock_test"
        assert report.total_samples == 12
        assert "accuracy" in report.metrics
        assert "f1_score" in report.metrics
        assert report.confusion_matrix is not None
        assert report.confusion_matrix.shape == (4, 4)

    def test_read_only_model_preservation(self, mock_artifacts: list) -> None:
        m_config = ModelConfig(model_name="cnn", num_classes=4, input_shape=(2, 128))
        model = ModelFactory.create(m_config)

        # Hash model parameter state before evaluation
        param_bytes_before = b"".join(p.detach().cpu().numpy().tobytes() for p in model.net.parameters())
        hash_before = hashlib.sha256(param_bytes_before).hexdigest()

        engine = EvaluationEngine()
        _ = engine.evaluate(model, mock_artifacts)

        # Hash model parameter state after evaluation
        param_bytes_after = b"".join(p.detach().cpu().numpy().tobytes() for p in model.net.parameters())
        hash_after = hashlib.sha256(param_bytes_after).hexdigest()

        assert hash_before == hash_after

    def test_deterministic_evaluation(self, mock_artifacts: list) -> None:
        m_config = ModelConfig(model_name="mlp", num_classes=4, input_shape=(2, 128))
        model = ModelFactory.create(m_config)

        engine = EvaluationEngine()
        report1 = engine.evaluate(model, mock_artifacts)
        report2 = engine.evaluate(model, mock_artifacts)

        assert report1.metrics == report2.metrics
        np.testing.assert_array_equal(report1.confusion_matrix, report2.confusion_matrix)

    def test_error_handling(self) -> None:
        engine = EvaluationEngine()
        with pytest.raises(TransformationError):
            engine.evaluate("not_a_model", [])  # type: ignore[arg-type]
