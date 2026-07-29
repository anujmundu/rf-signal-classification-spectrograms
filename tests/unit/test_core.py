"""Unit tests for the Core package of the RF Signal Classification framework."""

from dataclasses import FrozenInstanceError
import pytest

from rf_signal_classification.core import (
    BenchmarkReport,
    ConfigurationError,
    DatasetCorruptError,
    EvaluationReport,
    ExperimentRun,
    FormatUnsupportedError,
    IConfigurationManager,
    IDatasetAdapter,
    IDatasetInspector,
    IEvaluator,
    IModelExporter,
    IModelFactory,
    IONNXValidator,
    ITrainingEngine,
    ITransform,
    InspectionReport,
    InvalidModelConfigError,
    ModelNotRegisteredError,
    ONNXExportError,
    ONNXValidationError,
    PipelineExecutionError,
    RFClassificationError,
    SampleBatch,
    TransformationError,
)


class TestExceptions:
    """Test suite for custom exceptions."""

    def test_base_exception(self) -> None:
        err = RFClassificationError("Base error occurred")
        assert str(err) == "Base error occurred"
        assert err.message == "Base error occurred"

    def test_derived_exceptions_inheritance(self) -> None:
        exceptions = [
            ConfigurationError("Config error"),
            DatasetCorruptError("Corrupt dataset"),
            FormatUnsupportedError("Unsupported format"),
            TransformationError("Transform failed"),
            ModelNotRegisteredError("Model not registered"),
            InvalidModelConfigError("Invalid model config"),
            ONNXExportError("ONNX export failed"),
            ONNXValidationError("ONNX validation failed"),
            PipelineExecutionError("Pipeline execution failed"),
        ]

        for exc in exceptions:
            assert isinstance(exc, RFClassificationError)
            assert isinstance(exc, Exception)
            assert len(exc.message) > 0


class TestEntities:
    """Test suite for domain entities and serialization."""

    def test_sample_batch_creation_and_immutability(self) -> None:
        batch = SampleBatch(signals=[1, 2, 3], labels=[0, 1, 0], snrs=[10.0, 12.0, 14.0])
        assert batch.signals == [1, 2, 3]
        assert batch.labels == [0, 1, 0]
        assert batch.snrs == [10.0, 12.0, 14.0]
        assert batch.metadata == {}

        with pytest.raises(FrozenInstanceError):
            batch.signals = [4, 5, 6]  # type: ignore[misc]

    def test_inspection_report_serialization(self) -> None:
        report = InspectionReport(
            dataset_name="RadioML 2016.10A",
            file_format=".pkl",
            total_samples=220000,
            class_labels=["BPSK", "QPSK", "8PSK"],
            snr_range=[-20.0, -18.0, 0.0, 18.0],
            tensor_shape=(2, 128),
            data_type="float32",
            memory_footprint_mb=512.5,
            metadata={"notes": "Standard test file"},
        )

        d = report.to_dict()
        assert d["dataset_name"] == "RadioML 2016.10A"
        assert d["total_samples"] == 220000
        assert d["tensor_shape"] == (2, 128)

        reconstructed = InspectionReport.from_dict(d)
        assert reconstructed == report

        with pytest.raises(FrozenInstanceError):
            report.total_samples = 100  # type: ignore[misc]

    def test_evaluation_report_serialization(self) -> None:
        report = EvaluationReport(
            overall_accuracy=0.85,
            macro_precision=0.84,
            weighted_precision=0.85,
            macro_recall=0.83,
            weighted_recall=0.85,
            macro_f1=0.835,
            weighted_f1=0.85,
            per_class_metrics={"BPSK": {"precision": 0.9, "recall": 0.91, "f1": 0.905, "support": 100}},
            snr_metrics={"0.0": {"accuracy": 0.75, "f1": 0.74}},
            confusion_matrix={"normalized": [[0.9, 0.1], [0.1, 0.9]]},
            metadata={"eval_split": "test"},
        )

        d = report.to_dict()
        assert d["overall_accuracy"] == 0.85
        reconstructed = EvaluationReport.from_dict(d)
        assert reconstructed == report

    def test_benchmark_report_serialization(self) -> None:
        report = BenchmarkReport(
            model_name="BaselineCNN2D",
            export_format="ONNX",
            is_valid=True,
            max_abs_difference=1e-6,
            max_rel_difference=1e-5,
            latency_ms_per_sample=0.45,
            latency_ms_per_batch=12.3,
            throughput_samples_per_sec=2600.0,
            peak_vram_mb=450.0,
            metadata={"opset_version": 17},
        )

        d = report.to_dict()
        assert d["is_valid"] is True
        assert d["throughput_samples_per_sec"] == 2600.0
        reconstructed = BenchmarkReport.from_dict(d)
        assert reconstructed == report

    def test_experiment_run_serialization(self) -> None:
        exp = ExperimentRun(
            run_id="run_001",
            experiment_name="baseline_exp",
            timestamp="2026-07-30T00:00:00Z",
            config_snapshot={"lr": 0.001},
            git_commit_hash="abc1234",
            output_dir="outputs/experiments/run_001",
            status="INITIALIZED",
        )

        d = exp.to_dict()
        assert d["run_id"] == "run_001"
        assert d["status"] == "INITIALIZED"


class TestInterfaces:
    """Test suite ensuring abstract interfaces cannot be instantiated directly."""

    def test_abstract_interfaces_raise_type_error_on_instantiation(self) -> None:
        interfaces = [
            IDatasetInspector,
            IDatasetAdapter,
            ITransform,
            IModelFactory,
            ITrainingEngine,
            IEvaluator,
            IModelExporter,
            IONNXValidator,
            IConfigurationManager,
        ]

        for iface in interfaces:
            with pytest.raises(TypeError):
                iface()  # type: ignore[abstract]

    def test_concrete_interface_implementation(self) -> None:
        class DummyTransform(ITransform):
            def __call__(self, sample: str) -> str:
                return f"processed_{sample}"

        transform = DummyTransform()
        assert transform("iq_data") == "processed_iq_data"
