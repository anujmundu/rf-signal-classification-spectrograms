"""Unit tests for the Metrics Engine Subsystem."""

import numpy as np
import pytest

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.metrics import (
    AccuracyMetric,
    BaseMetric,
    ConfusionMatrixMetric,
    F1ScoreMetric,
    MetricFactory,
    MetricRegistry,
    MetricsArtifact,
    MetricsConfig,
    MetricsEngine,
    PerClassAccuracyMetric,
    PrecisionMetric,
    RecallMetric,
)
from rf_signal_classification.models import PredictionArtifact


class TestMetricsArtifactAndConfig:
    """Test suite for MetricsArtifact and MetricsConfig."""

    def test_artifact_serialization(self) -> None:
        cm = np.array([[10, 2], [1, 15]])
        artifact = MetricsArtifact(
            metrics={"accuracy": 0.89},
            confusion_matrix=cm,
            per_class_accuracy={"class_0": 0.83, "class_1": 0.93},
            metadata={"test_run": "unit_test"},
        )

        d = artifact.to_dict()
        assert d["metrics"] == {"accuracy": 0.89}
        assert d["confusion_matrix"] == [[10, 2], [1, 15]]
        assert d["metadata"] == {"test_run": "unit_test"}

    def test_config_validation(self) -> None:
        config = MetricsConfig(average_method="macro")
        assert config.average_method == "macro"

        with pytest.raises(ConfigurationError):
            MetricsConfig(metrics_list=())

        with pytest.raises(ConfigurationError):
            MetricsConfig(average_method="invalid_avg")


class TestMetricRegistryAndFactory:
    """Test suite for MetricRegistry and MetricFactory."""

    def test_registered_metrics_list(self) -> None:
        registered = MetricRegistry.list_metrics()
        for name in ["accuracy", "precision", "recall", "f1_score", "confusion_matrix", "per_class_accuracy"]:
            assert name in registered

    def test_duplicate_registration_raises_error(self) -> None:
        with pytest.raises(ConfigurationError):
            MetricRegistry.register("accuracy", AccuracyMetric)

    def test_unregistered_metric_query_raises_error(self) -> None:
        with pytest.raises(ConfigurationError):
            MetricRegistry.get("unregistered_metric")

    def test_custom_metric_registration(self) -> None:
        @MetricRegistry.register_metric("custom_dummy_metric")
        class DummyMetric(BaseMetric):
            @property
            def name(self) -> str:
                return "custom_dummy_metric"

            def compute(self, artifact: PredictionArtifact) -> float:
                return 1.0

        assert "custom_dummy_metric" in MetricRegistry.list_metrics()
        inst = MetricFactory.create("custom_dummy_metric", MetricsConfig())
        assert isinstance(inst, DummyMetric)


class TestStatelessMetrics:
    """Test suite for individual stateless metric computations."""

    @pytest.fixture
    def mock_prediction_artifact(self) -> PredictionArtifact:
        preds = np.array([0, 1, 1, 0], dtype=np.int64)
        targets = np.array([0, 1, 0, 0], dtype=np.int64)
        logits = np.zeros((4, 2))
        probs = np.ones((4, 2)) * 0.5

        return PredictionArtifact(
            logits=logits,
            probabilities=probs,
            predicted_classes=preds,
            targets=targets,
            metadata={"origin": "unit_test"},
        )

    def test_accuracy_metric(self, mock_prediction_artifact: PredictionArtifact) -> None:
        metric = AccuracyMetric()
        val = metric.compute(mock_prediction_artifact)
        assert val == pytest.approx(0.75)  # 3 correct out of 4

    def test_precision_metric(self, mock_prediction_artifact: PredictionArtifact) -> None:
        metric = PrecisionMetric(average="macro")
        val = metric.compute(mock_prediction_artifact)
        assert 0.0 <= val <= 1.0

    def test_recall_metric(self, mock_prediction_artifact: PredictionArtifact) -> None:
        metric = RecallMetric(average="macro")
        val = metric.compute(mock_prediction_artifact)
        assert 0.0 <= val <= 1.0

    def test_f1_score_metric(self, mock_prediction_artifact: PredictionArtifact) -> None:
        metric = F1ScoreMetric(average="macro")
        val = metric.compute(mock_prediction_artifact)
        assert 0.0 <= val <= 1.0

    def test_confusion_matrix_metric(self, mock_prediction_artifact: PredictionArtifact) -> None:
        metric = ConfusionMatrixMetric()
        cm = metric.compute(mock_prediction_artifact)
        assert cm.shape == (2, 2)
        assert np.sum(cm) == 4

    def test_per_class_accuracy_metric(self, mock_prediction_artifact: PredictionArtifact) -> None:
        metric = PerClassAccuracyMetric()
        per_class = metric.compute(mock_prediction_artifact)
        assert "class_0" in per_class
        assert "class_1" in per_class

    def test_missing_targets_raises_error(self) -> None:
        artifact = PredictionArtifact(
            logits=np.zeros(2),
            probabilities=np.ones(2) * 0.5,
            predicted_classes=0,
            targets=None,
        )
        metric = AccuracyMetric()
        with pytest.raises(TransformationError):
            metric.compute(artifact)


class TestMetricsEngine:
    """Test suite for MetricsEngine consolidation."""

    def test_metrics_engine_compute(self) -> None:
        preds = np.array([0, 1, 2, 2], dtype=np.int64)
        targets = np.array([0, 1, 2, 0], dtype=np.int64)
        artifact = PredictionArtifact(
            logits=np.zeros((4, 3)),
            probabilities=np.ones((4, 3)) / 3.0,
            predicted_classes=preds,
            targets=targets,
            metadata={"source": "engine_test"},
        )

        engine = MetricsEngine(MetricsConfig())
        res = engine.compute(artifact)

        assert isinstance(res, MetricsArtifact)
        assert "accuracy" in res.metrics
        assert "precision" in res.metrics
        assert "recall" in res.metrics
        assert "f1_score" in res.metrics
        assert res.confusion_matrix is not None
        assert res.confusion_matrix.shape == (3, 3)
        assert res.per_class_accuracy is not None
        assert res.metadata["source"] == "engine_test"
