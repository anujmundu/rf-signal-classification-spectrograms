"""Observability reporter for formatting and exporting telemetry reports.

Formats collected PipelineEvent streams and ExecutionSummary artifacts into JSON files,
structured dictionaries, and human-readable text summaries independently of event collection.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

from rf_signal_classification.core import TransformationError
from rf_signal_classification.observability.artifact import ExecutionSummary

logger = logging.getLogger(__name__)


class ObservabilityReporter:
    """Reporter producing structured JSON reports and formatted console summaries."""

    @staticmethod
    def to_json(summary: ExecutionSummary) -> str:
        """Format ExecutionSummary to JSON string."""
        return json.dumps(summary.to_dict(), indent=2)

    @staticmethod
    def export_json(summary: ExecutionSummary, filepath: str) -> None:
        """Export ExecutionSummary to a JSON file on disk."""
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(summary.to_dict(), f, indent=2)
            logger.info(f"Exported observability summary to '{filepath}'")
        except Exception as e:
            raise TransformationError(f"Failed to export summary to '{filepath}': {str(e)}") from e

    @staticmethod
    def format_console_summary(summary: ExecutionSummary) -> str:
        """Generate human-readable console summary string."""
        return summary.format_summary()


__all__ = ["ObservabilityReporter"]
