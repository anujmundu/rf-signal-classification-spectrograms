"""Core package initialization.

Exposes domain entities, interfaces, custom exceptions, and type aliases for the
RF Signal Classification framework.
"""

from rf_signal_classification.core.entities import (
    BenchmarkReport,
    EvaluationReport,
    ExperimentRun,
    InspectionReport,
    SampleBatch,
)
from rf_signal_classification.core.exceptions import (
    ConfigurationError,
    DatasetCorruptError,
    FormatUnsupportedError,
    InvalidModelConfigError,
    ModelNotRegisteredError,
    ONNXExportError,
    ONNXValidationError,
    PipelineExecutionError,
    RFClassificationError,
    TransformationError,
)
from rf_signal_classification.core.interfaces import (
    IConfigurationManager,
    IDatasetAdapter,
    IDatasetInspector,
    IEvaluator,
    IModelExporter,
    IModelFactory,
    IONNXValidator,
    ITrainingEngine,
    ITransform,
)
from rf_signal_classification.core.types import (
    FeatureTensor,
    IQArray,
    LabelTensor,
    MetadataDict,
    MetricsDict,
    PathLike,
    SNRTensor,
    ShapeTuple,
)

__all__ = [
    # Types
    "PathLike",
    "MetricsDict",
    "MetadataDict",
    "ShapeTuple",
    "IQArray",
    "FeatureTensor",
    "LabelTensor",
    "SNRTensor",
    # Exceptions
    "RFClassificationError",
    "ConfigurationError",
    "DatasetCorruptError",
    "FormatUnsupportedError",
    "TransformationError",
    "ModelNotRegisteredError",
    "InvalidModelConfigError",
    "ONNXExportError",
    "ONNXValidationError",
    "PipelineExecutionError",
    # Entities
    "SampleBatch",
    "InspectionReport",
    "EvaluationReport",
    "BenchmarkReport",
    "ExperimentRun",
    # Interfaces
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
