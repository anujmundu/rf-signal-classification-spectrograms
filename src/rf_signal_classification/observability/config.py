"""Observability configuration dataclass.

Defines a strongly typed configuration container for structured logging levels,
profiling toggles, and output directory settings.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

from rf_signal_classification.core import ConfigurationError

SUPPORTED_LOG_LEVELS: Tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(frozen=True)
class ObservabilityConfig:
    """Strongly-typed configuration container for observability setup.

    Attributes:
        log_level: Logging severity level string ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL').
        enable_profiling: Boolean toggle to enable execution timing and memory profiling.
        output_dir: Storage directory path for observability reports and logs.
        metadata: Optional configuration metadata dictionary.
    """

    log_level: str = "INFO"
    enable_profiling: bool = True
    output_dir: str = "outputs/observability"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate configuration parameters upon instantiation."""
        lvl = self.log_level.upper()
        if lvl not in SUPPORTED_LOG_LEVELS:
            raise ConfigurationError(
                f"Unsupported log_level '{self.log_level}'. Must be one of {SUPPORTED_LOG_LEVELS}"
            )

        if not self.output_dir or not isinstance(self.output_dir, str):
            raise ConfigurationError("output_dir must be a non-empty string.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservabilityConfig":
        """Construct ObservabilityConfig from dictionary."""
        return cls(
            log_level=str(data.get("log_level", "INFO")),
            enable_profiling=bool(data.get("enable_profiling", True)),
            output_dir=str(data.get("output_dir", "outputs/observability")),
            metadata=dict(data.get("metadata", {})),
        )


__all__ = ["ObservabilityConfig", "SUPPORTED_LOG_LEVELS"]
