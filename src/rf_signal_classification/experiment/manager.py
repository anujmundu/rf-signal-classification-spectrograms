"""Experiment Manager orchestrating run lifecycles and metadata tracking.

Manages experiment run creation, configuration snapshot saving, lightweight artifact reference
recording, immutable disk serialization, historical retrieval, and comparison.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from rf_signal_classification.core import ConfigurationError, TransformationError
from rf_signal_classification.experiment.artifact import ExperimentRun
from rf_signal_classification.experiment.config import ExperimentConfig
from rf_signal_classification.experiment.history import ExperimentHistory
from rf_signal_classification.experiment.serializer import ExperimentSerializer

logger = logging.getLogger(__name__)


class ExperimentManager:
    """Manager orchestrating experiment run lifecycles and lightweight metadata tracking."""

    def __init__(self, output_dir: str = "outputs/experiments") -> None:
        """Initialize ExperimentManager.

        Args:
            output_dir: Storage directory path for experiment metadata files.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._active_runs: Dict[str, Dict[str, Any]] = {}

    def start_run(
        self,
        config: ExperimentConfig,
        config_snapshot: Optional[Dict[str, Any]] = None,
    ) -> ExperimentRun:
        """Start a new experiment run session and save configuration snapshot.

        Args:
            config: ExperimentConfig instance.
            config_snapshot: Optional snapshot dictionary of all sub-component configs.

        Returns:
            Initial ExperimentRun instance with status 'running'.
        """
        now = datetime.now(timezone.utc)
        timestamp_str = now.isoformat()
        short_id = uuid.uuid4().hex[:8]
        run_id = f"{config.experiment_name}_{now.strftime('%Y%m%d_%H%M%S')}_{short_id}"

        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        snapshot = config_snapshot or {"experiment_config": config.to_dict()}
        snapshot_path = run_dir / "config_snapshot.json"
        ExperimentSerializer.save_config_snapshot(snapshot, str(snapshot_path))

        run = ExperimentRun(
            run_id=run_id,
            experiment_name=config.experiment_name,
            timestamp=timestamp_str,
            status="running",
            config_snapshot=snapshot,
            metrics_summary={},
            artifact_references={"config_snapshot": str(snapshot_path.resolve())},
            parent_run_id=config.parent_run_id,
            tags=config.tags,
            metadata=dict(config.metadata),
        )

        self._active_runs[run_id] = {
            "run": run,
            "metrics": {},
            "artifacts": {"config_snapshot": str(snapshot_path.resolve())},
            "run_dir": run_dir,
        }

        logger.info(f"Started experiment run '{run_id}' under group '{config.experiment_name}'")
        return run

    def record_artifact(self, run_id: str, key: str, filepath: str) -> None:
        """Record lightweight file path reference for an experiment output artifact.

        Args:
            run_id: Active experiment run ID.
            key: Artifact descriptor key (e.g. 'checkpoint', 'evaluation_report', 'log').
            filepath: Target file path string.

        Raises:
            ConfigurationError: If run_id is not active.
        """
        if run_id not in self._active_runs:
            raise ConfigurationError(f"Run ID '{run_id}' is not active in ExperimentManager.")

        self._active_runs[run_id]["artifacts"][key] = str(Path(filepath).resolve())

    def record_metrics(self, run_id: str, metrics: Dict[str, float]) -> None:
        """Record scalar metrics to active run.

        Args:
            run_id: Active experiment run ID.
            metrics: Dictionary mapping metric names to scalar float values.

        Raises:
            ConfigurationError: If run_id is not active.
        """
        if run_id not in self._active_runs:
            raise ConfigurationError(f"Run ID '{run_id}' is not active in ExperimentManager.")

        for k, v in metrics.items():
            self._active_runs[run_id]["metrics"][k] = float(v)

    def complete_run(
        self,
        run_id: str,
        final_metrics: Optional[Dict[str, float]] = None,
    ) -> ExperimentRun:
        """Complete an active experiment run and write immutable run record to disk.

        Args:
            run_id: Active experiment run ID.
            final_metrics: Optional final summary metrics dictionary.

        Returns:
            Immutable completed ExperimentRun instance.

        Raises:
            ConfigurationError: If run_id is not active.
        """
        if run_id not in self._active_runs:
            raise ConfigurationError(f"Run ID '{run_id}' is not active in ExperimentManager.")

        run_info = self._active_runs.pop(run_id)
        prev_run: ExperimentRun = run_info["run"]

        if final_metrics:
            run_info["metrics"].update(final_metrics)

        completed_run = ExperimentRun(
            run_id=prev_run.run_id,
            experiment_name=prev_run.experiment_name,
            timestamp=prev_run.timestamp,
            status="completed",
            config_snapshot=dict(prev_run.config_snapshot),
            metrics_summary=dict(run_info["metrics"]),
            artifact_references=dict(run_info["artifacts"]),
            parent_run_id=prev_run.parent_run_id,
            tags=prev_run.tags,
            metadata=dict(prev_run.metadata),
        )

        record_path = run_info["run_dir"] / "run.json"
        ExperimentSerializer.save_run(completed_run, str(record_path))

        logger.info(f"Completed experiment run '{run_id}' -> Saved {record_path}")
        return completed_run

    def fail_run(self, run_id: str, error_message: str) -> ExperimentRun:
        """Mark an active experiment run as failed and save immutable run record.

        Args:
            run_id: Active experiment run ID.
            error_message: Failure description message.

        Returns:
            Immutable failed ExperimentRun instance.
        """
        if run_id not in self._active_runs:
            raise ConfigurationError(f"Run ID '{run_id}' is not active in ExperimentManager.")

        run_info = self._active_runs.pop(run_id)
        prev_run: ExperimentRun = run_info["run"]

        failed_metadata = dict(prev_run.metadata)
        failed_metadata["error"] = error_message

        failed_run = ExperimentRun(
            run_id=prev_run.run_id,
            experiment_name=prev_run.experiment_name,
            timestamp=prev_run.timestamp,
            status="failed",
            config_snapshot=dict(prev_run.config_snapshot),
            metrics_summary=dict(run_info["metrics"]),
            artifact_references=dict(run_info["artifacts"]),
            parent_run_id=prev_run.parent_run_id,
            tags=prev_run.tags,
            metadata=failed_metadata,
        )

        record_path = run_info["run_dir"] / "run.json"
        ExperimentSerializer.save_run(failed_run, str(record_path))

        logger.warning(f"Failed experiment run '{run_id}': {error_message}")
        return failed_run

    def load_run(self, run_id: str) -> ExperimentRun:
        """Load historical experiment run record from disk.

        Args:
            run_id: Experiment run ID string.

        Returns:
            ExperimentRun instance.
        """
        target_file = self.output_dir / run_id / "run.json"
        if not target_file.exists():
            # Fallback search across directory tree
            found = list(self.output_dir.glob(f"**/{run_id}/run.json"))
            if found:
                target_file = found[0]
            else:
                raise ConfigurationError(f"Experiment run record for '{run_id}' not found.")

        return ExperimentSerializer.load_run(str(target_file))

    def list_history(self) -> ExperimentHistory:
        """Scan experiment storage directory and return loaded ExperimentHistory collection."""
        history = ExperimentHistory()
        for run_file in self.output_dir.glob("**/run.json"):
            try:
                run = ExperimentSerializer.load_run(str(run_file))
                history.add_run(run)
            except Exception as e:
                logger.warning(f"Skipping corrupt experiment record '{run_file}': {str(e)}")
        return history

    def compare(self, run_ids: List[str]) -> Dict[str, Any]:
        """Compare metrics across specified run IDs."""
        history = self.list_history()
        return history.compare_runs(run_ids)


__all__ = ["ExperimentManager"]
