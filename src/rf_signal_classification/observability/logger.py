"""Structured logger for pipeline telemetry.

Provides a structured logging wrapper producing JSON or clean formatted log entries
with timezone-aware timestamps and structured event context.
"""

from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, Optional


class StructuredLogger:
    """Configurable structured logger emitting timezone-aware structured records."""

    def __init__(self, name: str = "rf_signal_classification", level: str = "INFO") -> None:
        """Initialize StructuredLogger.

        Args:
            name: Logger hierarchy name string.
            level: Minimum severity level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').
        """
        self.name = name
        self.logger = logging.getLogger(name)
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        self.logger.setLevel(numeric_level)

    def log(
        self,
        level: str,
        message: str,
        stage_name: str = "pipeline",
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Log a structured entry and return the structured record dictionary.

        Args:
            level: Severity level ('DEBUG', 'INFO', 'WARNING', 'ERROR').
            message: Text message string.
            stage_name: Pipeline stage identifier.
            payload: Optional payload dictionary.

        Returns:
            Structured record dictionary.
        """
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "logger": self.name,
            "level": level.upper(),
            "stage": stage_name,
            "message": message,
            "payload": payload or {},
        }

        num_lvl = getattr(logging, level.upper(), logging.INFO)
        formatted_msg = f"[{record['timestamp']}] [{record['level']}] [{stage_name}] {message}"
        self.logger.log(num_lvl, formatted_msg)

        return record

    def debug(self, message: str, stage_name: str = "pipeline", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("DEBUG", message, stage_name, payload)

    def info(self, message: str, stage_name: str = "pipeline", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("INFO", message, stage_name, payload)

    def warning(self, message: str, stage_name: str = "pipeline", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("WARNING", message, stage_name, payload)

    def error(self, message: str, stage_name: str = "pipeline", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("ERROR", message, stage_name, payload)


__all__ = ["StructuredLogger"]
