"""Observability Subsystem.

Provides passive, structured logging, stage execution timing, memory profiling,
diagnostics collection, execution summaries, and telemetry reporting without modifying
pipeline data or execution control flow.
"""

from rf_signal_classification.observability.artifact import ExecutionSummary
from rf_signal_classification.observability.config import ObservabilityConfig
from rf_signal_classification.observability.diagnostics import DiagnosticsCollector
from rf_signal_classification.observability.events import PipelineEvent
from rf_signal_classification.observability.logger import StructuredLogger
from rf_signal_classification.observability.manager import ObservabilityManager
from rf_signal_classification.observability.profiler import Profiler
from rf_signal_classification.observability.reporter import ObservabilityReporter

__all__ = [
    "ExecutionSummary",
    "ObservabilityConfig",
    "DiagnosticsCollector",
    "PipelineEvent",
    "StructuredLogger",
    "ObservabilityManager",
    "Profiler",
    "ObservabilityReporter",
]
