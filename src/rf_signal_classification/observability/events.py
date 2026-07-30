"""Pipeline event structures for structured observability logging.

Defines immutable PipelineEvent dataclass objects representing stage execution start/stop,
warning notifications, errors, and custom telemetry events with timezone-aware timestamps.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import uuid

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class PipelineEvent:
    """Strongly-typed, immutable record of a pipeline telemetry event.

    Attributes:
        event_id: Unique string identifier for the event.
        event_type: Category descriptor string (e.g. 'stage_start', 'stage_end', 'warning', 'error').
        stage_name: Pipeline stage identifier (e.g. 'inspection', 'preprocessing', 'training').
        timestamp: Timezone-aware ISO 8601 string timestamp.
        level: Event severity level string ('INFO', 'WARNING', 'ERROR').
        duration_ms: Optional duration in milliseconds for timed events.
        payload: Event payload dictionary containing telemetry details.
        metadata: Optional event metadata dictionary.
    """

    event_id: str
    event_type: str
    stage_name: str
    timestamp: str
    level: str = "INFO"
    duration_ms: Optional[float] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: MetadataDict = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        event_type: str,
        stage_name: str,
        level: str = "INFO",
        duration_ms: Optional[float] = None,
        payload: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "PipelineEvent":
        """Factory helper creating a new timezone-aware PipelineEvent instance."""
        now_utc = datetime.now(timezone.utc).isoformat()
        short_id = uuid.uuid4().hex[:8]
        return cls(
            event_id=f"evt_{stage_name}_{short_id}",
            event_type=event_type,
            stage_name=stage_name,
            timestamp=now_utc,
            level=level.upper(),
            duration_ms=duration_ms,
            payload=payload or {},
            metadata=metadata or {},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize event to dictionary."""
        return asdict(self)


__all__ = ["PipelineEvent"]
