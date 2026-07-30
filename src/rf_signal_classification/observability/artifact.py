"""Observability execution summary artifact data container.

Defines the strongly-typed, immutable ExecutionSummary artifact representing session telemetry,
stage timings, resource usage statistics, warning/error logs, and pipeline health status.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class ExecutionSummary:
    """Strongly-typed, immutable record of an execution session summary.

    Attributes:
        session_id: Unique string identifier for the execution session.
        pipeline_name: Name of the executed pipeline.
        start_timestamp: Timezone-aware ISO 8601 timestamp string when session started.
        end_timestamp: Timezone-aware ISO 8601 timestamp string when session ended.
        total_duration_ms: Total session duration in milliseconds.
        total_events: Total number of telemetry events recorded.
        stage_timings: Dictionary mapping stage names to duration in milliseconds.
        status: Overall pipeline execution status ('SUCCESS', 'WARNING', 'FAILURE').
        warnings: Tuple of warning messages recorded during session.
        errors: Tuple of error messages recorded during session.
        resource_stats: System resource statistics dictionary (CPU, RAM).
        metadata: Optional summary metadata dictionary.
    """

    session_id: str
    pipeline_name: str
    start_timestamp: str
    end_timestamp: str
    total_duration_ms: float
    total_events: int
    stage_timings: Dict[str, float] = field(default_factory=dict)
    status: str = "SUCCESS"
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    errors: Tuple[str, ...] = field(default_factory=tuple)
    resource_stats: Dict[str, Any] = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize execution summary to dictionary."""
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        d["errors"] = list(self.errors)
        return d

    def format_summary(self) -> str:
        """Generate human-readable execution summary text."""
        lines = [
            "=" * 65,
            f" PIPELINE EXECUTION SUMMARY: {self.pipeline_name.upper()}",
            "=" * 65,
            f" Session ID        : {self.session_id}",
            f" Status            : {self.status}",
            f" Start Timestamp   : {self.start_timestamp}",
            f" End Timestamp     : {self.end_timestamp}",
            f" Total Duration    : {self.total_duration_ms:.2f} ms ({self.total_duration_ms / 1000.0:.3f} s)",
            f" Total Events      : {self.total_events}",
            "-" * 65,
            " STAGE EXECUTION TIMINGS:",
        ]
        for stage, duration in self.stage_timings.items():
            lines.append(f"   {stage:<25}: {duration:8.2f} ms ({duration / 1000.0:6.3f} s)")

        if self.warnings:
            lines.append("-" * 65)
            lines.append(" WARNINGS:")
            for w in self.warnings:
                lines.append(f"   [WARN] {w}")

        if self.errors:
            lines.append("-" * 65)
            lines.append(" ERRORS:")
            for e in self.errors:
                lines.append(f"   [ERR ] {e}")

        lines.append("=" * 65)
        return "\n".join(lines)


__all__ = ["ExecutionSummary"]
