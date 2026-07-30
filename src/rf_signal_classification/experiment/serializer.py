"""Serializer for experiment run records and configuration snapshots.

Provides JSON serialization and deserialization helpers for ExperimentRun instances
and configuration snapshots.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.experiment.artifact import ExperimentRun

logger = logging.getLogger(__name__)


class ExperimentSerializer:
    """JSON serializer/deserializer for ExperimentRun records and configuration snapshots."""

    @staticmethod
    def save_run(run: ExperimentRun, filepath: str) -> None:
        """Save ExperimentRun record to JSON file on disk.

        Args:
            run: ExperimentRun instance.
            filepath: Target file path string.

        Raises:
            TransformationError: If serialization fails.
        """
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(path, "w", encoding="utf-8") as f:
                json.dump(run.to_dict(), f, indent=2)

            logger.info(f"Saved experiment run record: {path}")
        except Exception as e:
            raise TransformationError(f"Failed to serialize ExperimentRun to '{filepath}': {str(e)}") from e

    @staticmethod
    def load_run(filepath: str) -> ExperimentRun:
        """Load ExperimentRun record from JSON file on disk.

        Args:
            filepath: Source file path string.

        Returns:
            ExperimentRun instance.

        Raises:
            ConfigurationError: If file not found or invalid JSON.
        """
        path = Path(filepath)
        if not path.exists():
            raise ConfigurationError(f"Experiment run file '{filepath}' does not exist.")

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            return ExperimentRun(
                run_id=str(data["run_id"]),
                experiment_name=str(data["experiment_name"]),
                timestamp=str(data["timestamp"]),
                status=str(data.get("status", "completed")),
                config_snapshot=dict(data.get("config_snapshot", {})),
                metrics_summary=dict(data.get("metrics_summary", {})),
                artifact_references=dict(data.get("artifact_references", {})),
                parent_run_id=data.get("parent_run_id"),
                tags=tuple(data.get("tags", ())),
                metadata=dict(data.get("metadata", {})),
            )
        except Exception as e:
            if isinstance(e, ConfigurationError):
                raise
            raise TransformationError(f"Failed to deserialize ExperimentRun from '{filepath}': {str(e)}") from e

    @staticmethod
    def save_config_snapshot(snapshot: Dict[str, Any], filepath: str) -> None:
        """Save configuration snapshot dictionary to JSON file."""
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(path, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
        except Exception as e:
            raise TransformationError(f"Failed to save config snapshot to '{filepath}': {str(e)}") from e


__all__ = ["ExperimentSerializer"]
