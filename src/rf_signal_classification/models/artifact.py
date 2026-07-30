"""Prediction artifact data structure.

Defines the strongly-typed PredictionArtifact container representing model logits,
softmax probabilities, predicted class indices, target labels, and metadata.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from rf_signal_classification.core import MetadataDict


@dataclass(frozen=True)
class PredictionArtifact:
    """Strongly-typed container for model prediction outputs.

    Attributes:
        logits: Raw unnormalized model output logits array/tensor.
        probabilities: Softmax probability distribution array/tensor.
        predicted_classes: Predicted class index or array of indices.
        targets: Optional ground-truth target labels.
        snrs: Optional SNR values preserved from sample.
        metadata: Sample and model metadata dictionary.
    """

    logits: Any
    probabilities: Any
    predicted_classes: Any
    targets: Optional[Any] = None
    snrs: Optional[Any] = None
    metadata: MetadataDict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prediction artifact metadata to a dictionary."""
        d = asdict(self)
        # Exclude raw tensor arrays from dictionary export for clean serialization
        d.pop("logits", None)
        d.pop("probabilities", None)
        d.pop("predicted_classes", None)
        d.pop("targets", None)
        d.pop("snrs", None)
        return d


__all__ = ["PredictionArtifact"]
