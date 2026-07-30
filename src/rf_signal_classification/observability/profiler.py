"""Profiler and stage timing utilities.

Provides StageTimer context manager and Profiler utilities for precise, lightweight stage duration
timing and memory tracking without altering pipeline execution.
"""

from contextlib import contextmanager
import logging
import time
from typing import Dict, Generator, Optional

from rf_signal_classification.observability.events import PipelineEvent

logger = logging.getLogger(__name__)


class Profiler:
    """Profiler collecting stage timings and memory statistics."""

    def __init__(self) -> None:
        """Initialize Profiler."""
        self.stage_timings: Dict[str, float] = {}
        self.events: list[PipelineEvent] = []

    @contextmanager
    def time_stage(self, stage_name: str) -> Generator[None, None, None]:
        """Context manager for timing a pipeline stage execution.

        Args:
            stage_name: Name identifier of the stage being timed.

        Yields:
            None
        """
        start_event = PipelineEvent.create(
            event_type="stage_start",
            stage_name=stage_name,
            level="INFO",
        )
        self.events.append(start_event)

        start_time = time.perf_counter()
        try:
            yield
        finally:
            end_time = time.perf_counter()
            duration_ms = (end_time - start_time) * 1000.0
            self.stage_timings[stage_name] = self.stage_timings.get(stage_name, 0.0) + duration_ms

            end_event = PipelineEvent.create(
                event_type="stage_end",
                stage_name=stage_name,
                level="INFO",
                duration_ms=duration_ms,
                payload={"stage": stage_name, "duration_ms": duration_ms},
            )
            self.events.append(end_event)
            logger.debug(f"Stage '{stage_name}' completed in {duration_ms:.2f} ms")

    def get_timing(self, stage_name: str) -> Optional[float]:
        """Get accumulated duration in milliseconds for a stage."""
        return self.stage_timings.get(stage_name)


__all__ = ["Profiler"]
