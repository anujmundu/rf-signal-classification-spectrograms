"""Observability Manager coordinating event collection, logging, timing, and reporting.

Acts as the central orchestrator for passive pipeline observation without modifying
pipeline data or execution results.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import logging
from typing import Any, Dict, Generator, List, Optional
import uuid

from rf_signal_classification.observability.artifact import ExecutionSummary
from rf_signal_classification.observability.config import ObservabilityConfig
from rf_signal_classification.observability.diagnostics import DiagnosticsCollector
from rf_signal_classification.observability.events import PipelineEvent
from rf_signal_classification.observability.logger import StructuredLogger
from rf_signal_classification.observability.profiler import Profiler
from rf_signal_classification.observability.reporter import ObservabilityReporter

logger = logging.getLogger(__name__)


class ObservabilityManager:
    """Manager coordinating passive telemetry collection, logging, profiling, and report generation."""

    def __init__(self, config: Optional[ObservabilityConfig] = None) -> None:
        """Initialize ObservabilityManager.

        Args:
            config: Optional ObservabilityConfig instance.
        """
        self.config = config if config is not None else ObservabilityConfig()
        self.logger = StructuredLogger(level=self.config.log_level)
        self.profiler = Profiler()
        self.events: List[PipelineEvent] = []
        self.session_id: Optional[str] = None
        self.pipeline_name: str = "default_pipeline"
        self.start_timestamp: Optional[str] = None
        self._start_perf: Optional[float] = None

    def start_session(self, pipeline_name: str = "rf_signal_classification") -> str:
        """Start a new observability tracking session.

        Args:
            pipeline_name: Name identifier for the pipeline under observation.

        Returns:
            Generated unique session ID string.
        """
        import time

        self.pipeline_name = pipeline_name
        now_utc = datetime.now(timezone.utc).isoformat()
        short_id = uuid.uuid4().hex[:8]
        self.session_id = f"obs_{pipeline_name}_{short_id}"
        self.start_timestamp = now_utc
        self._start_perf = time.perf_counter()
        self.events = []
        self.profiler = Profiler()

        evt = PipelineEvent.create(
            event_type="session_start",
            stage_name="init",
            level="INFO",
            payload={"session_id": self.session_id, "pipeline_name": pipeline_name},
        )
        self.events.append(evt)
        self.logger.info(f"Started observability session '{self.session_id}'", stage_name="init")
        return self.session_id

    def record_event(
        self,
        event_type: str,
        stage_name: str,
        level: str = "INFO",
        duration_ms: Optional[float] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> PipelineEvent:
        """Record a telemetry event passively.

        Args:
            event_type: Category string ('stage_start', 'stage_end', 'warning', 'error').
            stage_name: Pipeline stage name.
            level: Severity level string ('INFO', 'WARNING', 'ERROR').
            duration_ms: Optional duration in milliseconds.
            payload: Optional telemetry payload dictionary.

        Returns:
            Created PipelineEvent instance.
        """
        evt = PipelineEvent.create(
            event_type=event_type,
            stage_name=stage_name,
            level=level,
            duration_ms=duration_ms,
            payload=payload or {},
        )
        self.events.append(evt)
        self.logger.log(level, f"[{event_type}] {evt.payload.get('message', '')}", stage_name=stage_name, payload=payload)
        return evt

    def record_warning(self, stage_name: str, message: str) -> PipelineEvent:
        """Record a warning telemetry event."""
        return self.record_event("warning", stage_name, level="WARNING", payload={"message": message})

    def record_error(self, stage_name: str, message: str) -> PipelineEvent:
        """Record an error telemetry event."""
        return self.record_event("error", stage_name, level="ERROR", payload={"message": message})

    @contextmanager
    def time_stage(self, stage_name: str) -> Generator[None, None, None]:
        """Context manager timing a pipeline stage and recording events."""
        with self.profiler.time_stage(stage_name):
            yield

    def end_session(self) -> ExecutionSummary:
        """End observability session and assemble immutable ExecutionSummary artifact."""
        import time

        end_perf = time.perf_counter()
        start_perf = self._start_perf if self._start_perf is not None else end_perf
        total_duration_ms = (end_perf - start_perf) * 1000.0
        end_timestamp = datetime.now(timezone.utc).isoformat()

        # Combine manager events and profiler events
        all_events = self.events + self.profiler.events

        health = DiagnosticsCollector.evaluate_health(all_events)

        evt = PipelineEvent.create(
            event_type="session_end",
            stage_name="shutdown",
            level="INFO",
            duration_ms=total_duration_ms,
            payload={"status": health["status"]},
        )
        all_events.append(evt)

        summary = ExecutionSummary(
            session_id=self.session_id or "obs_unknown",
            pipeline_name=self.pipeline_name,
            start_timestamp=self.start_timestamp or end_timestamp,
            end_timestamp=end_timestamp,
            total_duration_ms=total_duration_ms,
            total_events=len(all_events),
            stage_timings=dict(self.profiler.stage_timings),
            status=health["status"],
            warnings=tuple(health["warnings"]),
            errors=tuple(health["errors"]),
            resource_stats=health["resource_stats"],
            metadata=dict(self.config.metadata),
        )

        self.logger.info(f"Ended observability session '{summary.session_id}' -> Status: {summary.status}")
        return summary

    def export_summary(self, summary: ExecutionSummary, filepath: str) -> None:
        """Export ExecutionSummary artifact to JSON file."""
        ObservabilityReporter.export_json(summary, filepath)


__all__ = ["ObservabilityManager"]
