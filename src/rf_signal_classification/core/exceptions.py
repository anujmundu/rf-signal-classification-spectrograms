"""Custom exception hierarchy for the RF signal classification framework.

This module defines all framework-specific exceptions. All custom exceptions inherit from
the base exception `RFClassificationError` to enable fail-fast error handling and clean diagnostic reporting.
"""


class RFClassificationError(Exception):
    """Base exception class for all errors originating within the RF Signal Classification framework."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigurationError(RFClassificationError):
    """Raised when configuration validation, parsing, or merging fails."""

    pass


class DatasetCorruptError(RFClassificationError):
    """Raised when a raw dataset file is corrupted, incomplete, or missing expected keys."""

    pass


class FormatUnsupportedError(RFClassificationError):
    """Raised when an unsupported file format or dataset version is encountered."""

    pass


class TransformationError(RFClassificationError):
    """Raised when signal preprocessing or feature transformation fails."""

    pass


class ModelNotRegisteredError(RFClassificationError):
    """Raised when attempting to instantiate an unrecognised model architecture from the registry."""

    pass


class InvalidModelConfigError(RFClassificationError):
    """Raised when model initialization receives invalid or missing hyperparameter arguments."""

    pass


class ONNXExportError(RFClassificationError):
    """Raised when PyTorch to ONNX format conversion fails."""

    pass


class ONNXValidationError(RFClassificationError):
    """Raised when ONNX Runtime predictions fail numerical equivalence checks against PyTorch outputs."""

    pass


class PipelineExecutionError(RFClassificationError):
    """Raised when a workflow orchestrator pipeline step encounters an unrecoverable execution failure."""

    pass


__all__ = [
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
]
