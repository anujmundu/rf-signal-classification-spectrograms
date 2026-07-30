"""Experiment configuration dataclass.

Defines a strongly typed configuration container for experiment tracking setup,
experiment naming, tags, parent-child lineage references, and output directory settings.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

from rf_signal_classification.core import ConfigurationError


@dataclass(frozen=True)
class ExperimentConfig:
    """Strongly-typed configuration container for experiment runs.

    Attributes:
        experiment_name: Identifier name for grouping experiment runs.
        tags: Tuple of string tags for experiment classification/filtering.
        parent_run_id: Optional run_id of parent run if resuming or branching.
        output_dir: Storage directory for experiment run metadata files.
        metadata: Optional metadata dictionary.
    """

    experiment_name: str = "default_experiment"
    tags: Tuple[str, ...] = field(default_factory=tuple)
    parent_run_id: Optional[str] = None
    output_dir: str = "outputs/experiments"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration parameters upon instantiation."""
        if not self.experiment_name or not isinstance(self.experiment_name, str):
            raise ConfigurationError("experiment_name must be a non-empty string.")

        if not self.output_dir or not isinstance(self.output_dir, str):
            raise ConfigurationError("output_dir must be a non-empty string.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        """Construct ExperimentConfig from dictionary."""
        tags_list = data.get("tags", [])
        return cls(
            experiment_name=str(data.get("experiment_name", "default_experiment")),
            tags=tuple(tags_list) if isinstance(tags_list, (list, tuple)) else (),
            parent_run_id=data.get("parent_run_id"),
            output_dir=str(data.get("output_dir", "outputs/experiments")),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["ExperimentConfig"]
