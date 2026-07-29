"""Abstract base classes and interfaces for the RF signal classification framework.

This module defines abstract contract interfaces for all core subsystems, enforcing
Clean Architecture and Dependency Inversion across module boundaries.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from rf_signal_classification.core.entities import (
    BenchmarkReport,
    EvaluationReport,
    InspectionReport,
    SampleBatch,
)
from rf_signal_classification.core.types import PathLike


class IDatasetInspector(ABC):
    """Abstract interface for Dataset Inspection Subsystem."""

    @abstractmethod
    def inspect(self, file_path: PathLike) -> InspectionReport:
        """Inspect a raw dataset file and return an InspectionReport.

        Args:
            file_path: Path to raw dataset file (.pkl, .hdf5).

        Returns:
            InspectionReport containing verified dataset metadata.
        """
        pass


class IDatasetAdapter(ABC):
    """Abstract interface for Dataset Adapters."""

    @abstractmethod
    def load_dataset(self, dataset_path: PathLike) -> None:
        """Load raw dataset file into adapter index.

        Args:
            dataset_path: Path to dataset file.
        """
        pass

    @abstractmethod
    def get_sample(self, index: int) -> SampleBatch:
        """Retrieve sample at specified index.

        Args:
            index: Integer sample index.

        Returns:
            SampleBatch object containing signal, label, snr, and metadata.
        """
        pass

    @abstractmethod
    def get_num_samples(self) -> int:
        """Return total number of samples in dataset.

        Returns:
            Total sample count.
        """
        pass


class ITransform(ABC):
    """Abstract interface for signal preprocessing transformations."""

    @abstractmethod
    def __call__(self, sample: Any) -> Any:
        """Apply transformation to input sample.

        Args:
            sample: Input IQ array or tensor sample.

        Returns:
            Transformed feature array or tensor.
        """
        pass


class IModelFactory(ABC):
    """Abstract interface for Model Registry & Factory Subsystem."""

    @abstractmethod
    def create_model(self, model_name: str, hyperparams: Dict[str, Any]) -> Any:
        """Instantiate a neural network model from registry.

        Args:
            model_name: Registered model architecture identifier.
            hyperparams: Model hyperparameter dictionary.

        Returns:
            Initialized PyTorch neural network model object.
        """
        pass


class ITrainingEngine(ABC):
    """Abstract interface for Training Engine Subsystem."""

    @abstractmethod
    def train(
        self,
        model: Any,
        train_data: Any,
        val_data: Any,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute training loop.

        Args:
            model: PyTorch model instance.
            train_data: Training dataset / DataLoader.
            val_data: Validation dataset / DataLoader.
            config: Training configuration parameters.

        Returns:
            Dictionary containing training history metrics and checkpoint paths.
        """
        pass


class IEvaluator(ABC):
    """Abstract interface for Artifact-Driven Evaluation Subsystem."""

    @abstractmethod
    def evaluate(
        self,
        model_artifact_path: PathLike,
        test_data: Any,
        config: Dict[str, Any],
    ) -> EvaluationReport:
        """Evaluate saved model artifact on test split.

        Args:
            model_artifact_path: Path to model checkpoint (.pt) or exported model.
            test_data: Test dataset / DataLoader.
            config: Evaluation configuration parameters.

        Returns:
            EvaluationReport containing quantitative evaluation metrics.
        """
        pass


class IModelExporter(ABC):
    """Abstract interface for Model Exporter."""

    @abstractmethod
    def export(
        self,
        model: Any,
        export_path: PathLike,
        sample_input: Any,
    ) -> PathLike:
        """Export trained PyTorch model to ONNX format.

        Args:
            model: Trained PyTorch model instance.
            export_path: Target ONNX file path.
            sample_input: Sample input tensor for shape tracing.

        Returns:
            Path to exported ONNX file.
        """
        pass


class IONNXValidator(ABC):
    """Abstract interface for ONNX Equivalence & Latency Validator."""

    @abstractmethod
    def validate(
        self,
        pytorch_model: Any,
        onnx_path: PathLike,
        sample_input: Any,
        abs_tolerance: float,
        rel_tolerance: float,
    ) -> BenchmarkReport:
        """Validate PyTorch vs. ONNX Runtime output predictions.

        Args:
            pytorch_model: Native PyTorch model instance.
            onnx_path: Path to exported ONNX artifact.
            sample_input: Test input sample tensor.
            abs_tolerance: Absolute difference tolerance threshold.
            rel_tolerance: Relative difference tolerance threshold.

        Returns:
            BenchmarkReport containing equivalence validation status and latency benchmarks.
        """
        pass


class IConfigurationManager(ABC):
    """Abstract interface for Configuration Management Subsystem."""

    @abstractmethod
    def load_configuration(
        self,
        config_path: Optional[PathLike] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Parse, merge, and validate 3-tier configuration.

        Args:
            config_path: Optional path to user experiment configuration file.
            overrides: Optional CLI argument overrides dictionary.

        Returns:
            Verified configuration container object.
        """
        pass

    @abstractmethod
    def get_config(self) -> Any:
        """Return currently loaded active configuration.

        Returns:
            Active configuration container object.
        """
        pass


__all__ = [
    "IDatasetInspector",
    "IDatasetAdapter",
    "ITransform",
    "IModelFactory",
    "ITrainingEngine",
    "IEvaluator",
    "IModelExporter",
    "IONNXValidator",
    "IConfigurationManager",
]
