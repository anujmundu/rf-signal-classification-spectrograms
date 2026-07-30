"""Experiment history query and comparison container.

Provides collection, searching, filtering, and comparative analysis across historical
ExperimentRun records.
"""

from typing import Any, Dict, List, Optional

from rf_signal_classification.core import ConfigurationError
from rf_signal_classification.experiment.artifact import ExperimentRun


class ExperimentHistory:
    """Container managing historical ExperimentRun collections and side-by-side comparisons."""

    def __init__(self, runs: Optional[List[ExperimentRun]] = None) -> None:
        """Initialize ExperimentHistory.

        Args:
            runs: Optional list of ExperimentRun instances.
        """
        self._runs: Dict[str, ExperimentRun] = {}
        if runs is not None:
            for r in runs:
                self.add_run(r)

    def add_run(self, run: ExperimentRun) -> None:
        """Add an ExperimentRun to history."""
        self._runs[run.run_id] = run

    def get_run(self, run_id: str) -> Optional[ExperimentRun]:
        """Retrieve ExperimentRun by run_id."""
        return self._runs.get(run_id)

    def list_runs(
        self,
        experiment_name: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[ExperimentRun]:
        """List experiment runs matching name and tag filters.

        Args:
            experiment_name: Optional filter by experiment_name.
            tag: Optional filter by tag string.

        Returns:
            Sorted list of ExperimentRun instances by timestamp.
        """
        results = list(self._runs.values())

        if experiment_name is not None:
            results = [r for r in results if r.experiment_name == experiment_name]

        if tag is not None:
            results = [r for r in results if tag in r.tags]

        return sorted(results, key=lambda r: r.timestamp)

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """Generate side-by-side metric and metadata comparison dictionary across run IDs.

        Args:
            run_ids: List of run_id strings to compare.

        Returns:
            Dictionary mapping run IDs to their respective summary metrics, statuses, and tags.

        Raises:
            ConfigurationError: If any requested run_id is missing.
        """
        comparison: Dict[str, Any] = {}
        for rid in run_ids:
            run = self.get_run(rid)
            if run is None:
                raise ConfigurationError(f"Run ID '{rid}' not found in ExperimentHistory.")

            comparison[rid] = {
                "experiment_name": run.experiment_name,
                "status": run.status,
                "parent_run_id": run.parent_run_id,
                "metrics": dict(run.metrics_summary),
                "tags": list(run.tags),
                "timestamp": run.timestamp,
            }

        return comparison


__all__ = ["ExperimentHistory"]
