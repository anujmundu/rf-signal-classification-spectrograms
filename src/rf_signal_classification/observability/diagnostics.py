"""Diagnostics collector for evaluating pipeline health and resource statistics.

Collects system resource usage, checks event streams for warnings/errors,
and evaluates overall pipeline health status without mutating pipeline data.
"""

import logging
import platform
import sys
from typing import Any, Dict, List

from rf_signal_classification.observability.events import PipelineEvent

logger = logging.getLogger(__name__)


class DiagnosticsCollector:
    """Collector gathering pipeline diagnostics, system statistics, and health reports."""

    @staticmethod
    def get_resource_stats() -> Dict[str, Any]:
        """Gather system platform and resource statistics."""
        stats = {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
        }
        return stats

    @classmethod
    def evaluate_health(cls, events: List[PipelineEvent]) -> Dict[str, Any]:
        """Evaluate event stream to extract warnings, errors, and overall health status.

        Args:
            events: List of PipelineEvent instances.

        Returns:
            Health diagnostic dictionary containing status, warnings, errors, and counts.
        """
        warnings: List[str] = []
        errors: List[str] = []

        for evt in events:
            if evt.level == "WARNING":
                msg = evt.payload.get("message", f"Warning in stage {evt.stage_name}")
                warnings.append(msg)
            elif evt.level == "ERROR":
                msg = evt.payload.get("message", f"Error in stage {evt.stage_name}")
                errors.append(msg)

        if errors:
            status = "FAILURE"
        elif warnings:
            status = "WARNING"
        else:
            status = "SUCCESS"

        return {
            "status": status,
            "total_events": len(events),
            "warnings": warnings,
            "errors": errors,
            "resource_stats": cls.get_resource_stats(),
        }


__all__ = ["DiagnosticsCollector"]
