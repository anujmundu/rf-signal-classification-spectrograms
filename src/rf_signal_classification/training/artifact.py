"""Training artifact data container.

Defines the strongly-typed TrainingArtifact container representing training session outputs,
loss histories, checkpoint references, and optimization metadata.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from rf_signal_classification.core import MetadataDict
from rf_signal_classification.training.history import TrainingHistory


@dataclass(frozen=True)
class TrainingArtifact:
    """Strongly-typed container for training session results.

    Attributes:
        model_name: Identifier string of the trained model architecture.
        total_epochs: Total number of optimization epochs completed.
        best_loss: Minimum epoch loss achieved during training.
        final_loss: Final epoch loss upon training completion.
        history: TrainingHistory instance tracking step and epoch losses.
        checkpoint_paths: List of saved checkpoint file paths.
        metadata: Metadata dictionary.
    """

    model_name: str
    total_epochs: int
    best_loss: float
    final_loss: float
    history: TrainingHistory
    checkpoint_paths: List[str] = field(default_factory=list)
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize artifact to dictionary."""
        d = asdict(self)
        d["history"] = self.history.to_dict()
        return d


__all__ = ["TrainingArtifact"]
