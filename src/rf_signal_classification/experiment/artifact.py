"""Experiment run artifact data container.

Defines the strongly-typed, immutable ExperimentRun container representing completed or active
experiment run metadata, configuration snapshots, lightweight artifact references, and metrics summaries.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class ExperimentRun:
    """Strongly-typed, immutable record of an individual experiment run.

    Attributes:
        run_id: Unique string identifier for the run.
        experiment_name: Name grouping related experiment runs.
        timestamp: ISO 8601 timestamp string when run was created.
        status: Execution status ('running', 'completed', 'failed').
        config_snapshot: Full snapshot dictionary of all pipeline configurations.
        metrics_summary: Summary dictionary of final evaluation/training scalar metrics.
        artifact_references: Dictionary mapping artifact keys (checkpoint, report, log) to file paths.
        parent_run_id: Optional run_id of parent experiment run if resumed/derived.
        tags: Tuple of string tags for filtering.
        metadata: Optional execution metadata.
    """

    run_id: str
    experiment_name: str
    timestamp: str
    status: str = "completed"
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    metrics_summary: Dict[str, float] = field(default_factory=dict)
    artifact_references: Dict[str, str] = field(default_factory=dict)
    parent_run_id: Optional[str] = None
    tags: Tuple[str, ...] = field(default_factory=tuple)
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize experiment run record to dictionary."""
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    def format_summary(self) -> str:
        """Generate human-readable experiment run summary text."""
        lines = [
            "=" * 60,
            f" EXPERIMENT RUN SUMMARY: {self.run_id}",
            "=" * 60,
            f" Experiment Name  : {self.experiment_name}",
            f" Status           : {self.status.upper()}",
            f" Timestamp        : {self.timestamp}",
            f" Parent Run ID    : {self.parent_run_id or 'None'}",
            f" Tags             : {', '.join(self.tags) if self.tags else 'None'}",
            "-" * 60,
            " METRICS SUMMARY:",
        ]
        for m_name, val in self.metrics_summary.items():
            lines.append(f"   {m_name.upper():<20}: {val:.6f}")

        lines.append("-" * 60)
        lines.append(" ARTIFACT REFERENCES:")
        for key, path in self.artifact_references.items():
            lines.append(f"   {key:<20}: {path}")

        lines.append("=" * 60)
        return "\n".join(lines)


__all__ = ["ExperimentRun"]
