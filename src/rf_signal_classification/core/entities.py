"""Domain entities and data structures for the RF signal classification framework.

This module defines immutable dataclasses representing key artifacts and sample containers
exchanged across subsystem boundaries.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from rf_signal_classification.core.types import MetadataDict, MetricsDict, ShapeTuple


@dataclass(frozen=True)
class SampleBatch:
    """Container for raw or preprocessed signal sample batches.

    Attributes:
        signals: Signal data tensor or array (IQ or Spectrograms).
        labels: Optional tensor or array of target modulation class indices.
        snrs: Optional tensor or array of Signal-to-Noise Ratio (dB) values.
        metadata: Optional dictionary of sample-level metadata.
    """

    signals: Any
    labels: Optional[Any] = None
    snrs: Optional[Any] = None
    metadata: MetadataDict = field(default_factory=dict)


@dataclass(frozen=True)
class InspectionReport:
    """Artifact emitted by Dataset Inspection Subsystem detailing raw dataset attributes.

    Attributes:
        dataset_name: Identifier of inspected dataset (e.g. 'RadioML 2016.10A').
        file_format: Underlying storage format (e.g. '.pkl', '.hdf5').
        total_samples: Total count of signal samples present.
        class_labels: List of discovered modulation class names.
        snr_range: List of discovered SNR values (in dB).
        tensor_shape: Single sample tensor shape (e.g. (2, 128)).
        data_type: Data type descriptor string.
        memory_footprint_mb: Approximate dataset size in Megabytes.
        metadata: Additional inspection metadata.
    """

    dataset_name: str
    file_format: str
    total_samples: int
    class_labels: List[str]
    snr_range: List[float]
    tensor_shape: ShapeTuple
    data_type: str
    memory_footprint_mb: float
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InspectionReport":
        """Construct InspectionReport from dictionary."""
        return cls(
            dataset_name=str(data["dataset_name"]),
            file_format=str(data["file_format"]),
            total_samples=int(data["total_samples"]),
            class_labels=list(data["class_labels"]),
            snr_range=[float(x) for x in data["snr_range"]],
            tensor_shape=tuple(data["tensor_shape"]),
            data_type=str(data["data_type"]),
            memory_footprint_mb=float(data["memory_footprint_mb"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class EvaluationReport:
    """Artifact emitted by Evaluation Subsystem containing quantitative metrics.

    Attributes:
        overall_accuracy: Overall classification accuracy [0.0, 1.0].
        macro_precision: Unweighted mean precision across classes.
        weighted_precision: Support-weighted mean precision across classes.
        macro_recall: Unweighted mean recall across classes.
        weighted_recall: Support-weighted mean recall across classes.
        macro_f1: Unweighted mean F1 score across classes.
        weighted_f1: Support-weighted mean F1 score across classes.
        per_class_metrics: Class-wise dictionary of precision, recall, f1, support.
        snr_metrics: SNR-level dictionary of accuracy and F1 scores.
        confusion_matrix: Raw and normalized confusion matrix arrays/lists.
        metadata: Additional evaluation context.
    """

    overall_accuracy: float
    macro_precision: float
    weighted_precision: float
    macro_recall: float
    weighted_recall: float
    macro_f1: float
    weighted_f1: float
    per_class_metrics: MetricsDict
    snr_metrics: MetricsDict
    confusion_matrix: Dict[str, List[List[float]]]
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize evaluation report to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationReport":
        """Construct EvaluationReport from dictionary."""
        return cls(
            overall_accuracy=float(data["overall_accuracy"]),
            macro_precision=float(data["macro_precision"]),
            weighted_precision=float(data["weighted_precision"]),
            macro_recall=float(data["macro_recall"]),
            weighted_recall=float(data["weighted_recall"]),
            macro_f1=float(data["macro_f1"]),
            weighted_f1=float(data["weighted_f1"]),
            per_class_metrics=dict(data["per_class_metrics"]),
            snr_metrics=dict(data["snr_metrics"]),
            confusion_matrix=dict(data["confusion_matrix"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class BenchmarkReport:
    """Artifact emitted by Deployment Subsystem detailing ONNX equivalence and benchmark metrics.

    Attributes:
        model_name: Name of evaluated neural network architecture.
        export_format: Export format descriptor (e.g. 'ONNX').
        is_valid: Boolean indicating whether ONNX validation passed tolerance check.
        max_abs_difference: Maximum absolute difference between PyTorch and ONNX predictions.
        max_rel_difference: Maximum relative difference between PyTorch and ONNX predictions.
        latency_ms_per_sample: Mean per-sample inference latency in milliseconds.
        latency_ms_per_batch: Mean per-batch inference latency in milliseconds.
        throughput_samples_per_sec: Inference throughput in samples per second.
        peak_vram_mb: Peak GPU memory footprint in Megabytes.
        metadata: Additional benchmark metadata.
    """

    model_name: str
    export_format: str
    is_valid: bool
    max_abs_difference: float
    max_rel_difference: float
    latency_ms_per_sample: float
    latency_ms_per_batch: float
    throughput_samples_per_sec: float
    peak_vram_mb: float
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize benchmark report to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkReport":
        """Construct BenchmarkReport from dictionary."""
        return cls(
            model_name=str(data["model_name"]),
            export_format=str(data["export_format"]),
            is_valid=bool(data["is_valid"]),
            max_abs_difference=float(data["max_abs_difference"]),
            max_rel_difference=float(data["max_rel_difference"]),
            latency_ms_per_sample=float(data["latency_ms_per_sample"]),
            latency_ms_per_batch=float(data["latency_ms_per_batch"]),
            throughput_samples_per_sec=float(data["throughput_samples_per_sec"]),
            peak_vram_mb=float(data["peak_vram_mb"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ExperimentRun:
    """Record tracking execution metadata of an experiment run.

    Attributes:
        run_id: Unique identifier for experiment run.
        experiment_name: Descriptive experiment name.
        timestamp: Execution timestamp string (ISO format).
        config_snapshot: Immutable snapshot of configuration parameters used.
        git_commit_hash: Repository commit hash at time of run.
        output_dir: Path to run output directory.
        status: Execution status string ('INITIALIZED', 'RUNNING', 'COMPLETED', 'FAILED').
    """

    run_id: str
    experiment_name: str
    timestamp: str
    config_snapshot: Dict[str, Any]
    git_commit_hash: str
    output_dir: str
    status: str = "INITIALIZED"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize experiment run to dictionary."""
        return asdict(self)


__all__ = [
    "SampleBatch",
    "InspectionReport",
    "EvaluationReport",
    "BenchmarkReport",
    "ExperimentRun",
]
